"""Reproducible SIMULATED data for a Kerala grocery wholesaler. Nothing here is real."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

SEED = 42
AS_OF = pd.Timestamp("2026-12-29")          # "today" in the simulated business
HISTORY_DAYS = 560
OPENING_CASH = 750_000.0                    # simulated bank balance today
SUPPLIER_CREDIT_DAYS = 7
MONTHLY_EXPENSES = {"Salaries": (1, 175_000), "Rent": (5, 60_000),
                    "Transport": (10, 45_000), "Utilities": (15, 18_000),
                    "Loan EMI": (20, 40_000)}  # name: (day of month, rupees)
FESTIVALS = ["2025-09-05", "2025-12-25", "2026-04-15", "2026-08-26", "2026-12-25"]

# name, unit, cost, price, average daily units, shelf life (days), case size, stock cover (days)
PRODUCTS = [
    ("Matta Rice", "25kg bag", 1180, 1270, 34, 240, 5, 12),
    ("Jaya Rice", "25kg bag", 1020, 1095, 26, 240, 5, 14),
    ("Coconut Oil", "1L pouch", 262, 282, 130, 180, 20, 9),
    ("Sunflower Oil", "1L pouch", 134, 143, 120, 270, 20, 11),
    ("Sugar", "50kg bag", 2050, 2150, 9, 365, 2, 16),
    ("Atta", "10kg bag", 395, 436, 40, 90, 10, 13),
    ("Toor Dal", "1kg", 128, 143, 85, 270, 25, 18),
    ("Urad Dal", "1kg", 122, 137, 55, 270, 25, 20),
    ("Green Gram", "1kg", 102, 115, 45, 270, 25, 22),
    ("Tea Powder", "500g", 190, 224, 60, 300, 20, 24),
    ("Coffee Powder", "500g", 250, 298, 22, 300, 20, 26),
    ("Milk Powder", "500g", 215, 243, 30, 120, 12, 75),
    ("Biscuits", "carton", 480, 552, 18, 75, 4, 48),
    ("Chilli Powder", "500g", 150, 182, 50, 180, 20, 17),
    ("Turmeric Powder", "500g", 105, 130, 32, 240, 20, 28),
    ("Salt", "1kg", 19, 23, 110, 720, 50, 30),
    ("Banana Chips", "1kg", 265, 325, 16, 45, 10, 30),
    ("Rava", "1kg", 48, 56, 70, 100, 25, 15),
]
SHOPS = ["Sree Stores", "Malabar Mart", "Kochi Fresh", "Lakshmi Traders", "Al Ameen Stores",
         "St. Mary's Supermarket", "Periyar Provisions", "Nila Bazaar", "Thrissur Daily Needs",
         "Backwater Foods", "Calicut Corner", "Green Valley Mart", "Devi Stores", "Harbour Grocers",
         "Kairali Stores", "Meenachil Traders", "Royal Provisions", "Sahya Supermart",
         "Vembanad Stores", "Alleppey Agencies", "Palakkad Wholesale Point", "Kannur Kirana",
         "Munnar Hill Stores", "Ashtamudi Mart"]


@dataclass(frozen=True)
class Dataset:
    products: pd.DataFrame
    sales: pd.DataFrame
    customers: pd.DataFrame
    invoices: pd.DataFrame
    stock: pd.DataFrame      # batches: product, qty, days_to_expiry
    payables: pd.DataFrame


def generate(seed: int = SEED) -> Dataset:
    rng = np.random.default_rng(seed)
    cols = ["product", "unit", "cost", "price", "base_demand", "shelf_life", "case_size", "cover"]
    products = pd.DataFrame(PRODUCTS, columns=cols)

    dates = pd.date_range(end=AS_OF - pd.Timedelta(days=1), periods=HISTORY_DAYS)
    weekday = np.array([1.08, 1.0, 0.95, 1.0, 1.12, 1.2, 0.65])[dates.dayofweek]
    fest = np.ones(len(dates))
    for f in pd.to_datetime(FESTIVALS):
        gap = (f - dates).days.to_numpy()
        fest += np.where((gap >= 0) & (gap <= 10), 0.30 * (1 - gap / 14), 0)
    trend = np.linspace(0.93, 1.05, len(dates))
    frames = []
    for p in products.itertuples():
        mean = p.base_demand * weekday * fest * trend
        noisy = rng.poisson(mean * rng.gamma(30, 1 / 30, len(dates)))
        frames.append(pd.DataFrame({"date": dates, "product": p.product, "units": noisy}))
    sales = pd.concat(frames, ignore_index=True)

    n = len(SHOPS)
    customers = pd.DataFrame({
        "customer": SHOPS,
        "credit_days": rng.choice([7, 15, 30], n, p=[0.3, 0.5, 0.2]),
        "typical_delay": np.round(rng.gamma(1.4, 5, n)).astype(int),
        "size": rng.lognormal(0, 0.7, n),
    })

    # Credit sales = 60% of revenue, split into weekly invoices per customer.
    revenue = sales.merge(products[["product", "price"]]).assign(value=lambda d: d.units * d.price)
    weekly = revenue.groupby(pd.Grouper(key="date", freq="7D"))["value"].sum() * 0.60
    share = customers["size"] / customers["size"].sum()
    rows = []
    for week, total in weekly.items():
        for c, s in zip(customers.itertuples(), share):
            day = week + pd.Timedelta(days=int(rng.integers(0, 7)))
            if day >= AS_OF:
                continue
            delay = max(0, int(round(rng.normal(c.typical_delay, 4))))
            due = day + pd.Timedelta(days=int(c.credit_days))
            paid = due + pd.Timedelta(days=delay)
            rows.append((c.customer, day, due, round(total * s * rng.uniform(0.8, 1.2), 2),
                         paid if paid < AS_OF else pd.NaT))
    invoices = pd.DataFrame(rows, columns=["customer", "date", "due_date", "amount", "paid_date"])
    invoices.insert(0, "invoice", [f"INV{i:05d}" for i in range(len(invoices))])

    batches = []
    for p in products.itertuples():
        qty = int(p.base_demand * p.cover)
        old = int(qty * 0.4)
        batches.append((p.product, old, max(8, int(p.shelf_life * rng.uniform(0.12, 0.3)))))
        batches.append((p.product, qty - old, int(p.shelf_life * rng.uniform(0.6, 0.9))))
    stock = pd.DataFrame(batches, columns=["product", "qty", "days_to_expiry"])

    payables = pd.DataFrame({
        "supplier": ["Palakkad Rice Mills", "Kerafed Oils", "Malabar Pulses", "Highrange Spices"],
        "due_date": [AS_OF + pd.Timedelta(days=d) for d in (3, 6, 10, 13)],
        "amount": [420_000.0, 360_000.0, 240_000.0, 130_000.0],
    })
    return Dataset(products, sales, customers, invoices, stock, payables)
