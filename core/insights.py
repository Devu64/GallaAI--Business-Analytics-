"""Business Health Score, today's decisions and the advisor."""
import numpy as np
import pandas as pd
from .data import MONTHLY_EXPENSES
from .format import inr


def health_score(base_run, customers):
    m, plan = base_run["metrics"], base_run["plan"]
    monthly = sum(a for _, a in MONTHLY_EXPENSES.values())
    stock_value = float(((plan.usable_stock + plan.buy_units) * plan.cost).sum())
    parts = {
        "Cash safety": (np.clip(m["min_cash"] / monthly, 0, 1), 30,
                        f"Lowest 60-day balance {inr(m['min_cash'])} against {inr(monthly)} monthly expenses"),
        "Collections": (np.clip(1 - customers.overdue.sum() / customers.outstanding.sum() / 0.6, 0, 1), 25,
                        f"{inr(customers.overdue.sum())} of {inr(customers.outstanding.sum())} is overdue"),
        "Stock availability": (np.clip(1 - m["stockout_risk"] / 0.4, 0, 1), 20,
                               f"{m['stockout_risk']:.0%} demand-weighted stockout risk"),
        "Expiry control": (np.clip(1 - m["expiry_value"] / stock_value / 0.1, 0, 1), 10,
                           f"{inr(m['expiry_value'])} of stock likely to expire"),
        "Margin": (np.clip(m["gross_margin"] / 0.12, 0, 1), 15, f"Gross margin {m['gross_margin']:.1%}"),
    }
    table = pd.DataFrame([(k, round(float(s) * w, 1), w, why) for k, (s, w, why) in parts.items()],
                         columns=["Area", "Points", "Out of", "Why"])
    return int(round(table.Points.sum())), table


def buy_list(base_run):
    p = base_run["plan"]
    t = p[p.buy_cases > 0].copy()
    t["why"] = [f"Expected demand {r.demand:,.0f}, usable stock {r.usable_stock:,.0f}" for r in t.itertuples()]
    t["expected_profit"] = (t.price - t.cost) * np.minimum(t.buy_units, (t.demand - t.usable_stock).clip(lower=0))
    return t.sort_values("spend", ascending=False)[["buy_cases", "buy_units", "spend", "expected_profit", "why"]]


def clear_list(data, demand30: pd.Series):
    """Batches that will not sell before expiry at the forecast rate."""
    rows = []
    products = data.products.set_index("product")
    for name, g in data.stock.groupby("product"):
        rate, sold = demand30[name] / 30, 0.0
        for b in g.sort_values("days_to_expiry").itertuples():
            sell = min(b.qty, max(rate * b.days_to_expiry - sold, 0))
            sold += sell
            waste = b.qty - sell
            if waste >= 1:
                p = products.loc[name]
                offer = max(p.cost, round(p.price * 0.93))
                rows.append((name, int(waste), int(b.days_to_expiry), waste * p.cost, offer,
                             f"Only about {sell:,.0f} of {b.qty:,} sell in {b.days_to_expiry} days; "
                             f"offering at {inr(offer)} recovers up to {inr(waste * offer)}"))
    cols = ["product", "units_at_risk", "days_left", "value_at_cost", "offer_price", "why"]
    return pd.DataFrame(rows, columns=cols).sort_values("value_at_cost", ascending=False)


def advice(base_run, customers, clear, trend_pct):
    out = []
    m = base_run["metrics"]
    if base_run["first_negative"] is not None:
        out.append(("Cash", f"Cash is projected to turn negative on {base_run['first_negative']:%d %b}. "
                            "Collect dues and delay non-urgent purchases."))
    else:
        out.append(("Cash", f"Cash stays positive for 60 days; the tightest point is {inr(m['min_cash'])}."))
    top = customers.head(3)
    out.append(("Collect", f"Follow up with {', '.join(top.index)}: {inr(top.outstanding.sum())} outstanding, "
                           f"{inr(top.overdue.sum())} already overdue."))
    risk = base_run["plan"].stockout_prob.sort_values(ascending=False)
    if risk.iloc[0] > 0.2:
        out.append(("Buy", f"{risk.index[0]} has a {risk.iloc[0]:.0%} chance of running out even after this "
                           "month's plan. Order it first."))
    if len(clear):
        r = clear.iloc[0]
        out.append(("Clear", f"{r['product']}: {r.units_at_risk} units ({inr(r.value_at_cost)}) may expire. "
                             "Push them to fast-moving customers."))
    out.append(("Demand", f"Forecast demand for the next 30 days is {trend_pct:+.1%} versus the last 30 days."))
    return out
