"""Inventory maths: stock expiry (FEFO), stockout risk and the PuLP purchase optimiser."""
import numpy as np
import pandas as pd
import pulp
from scipy.stats import norm

PLAN_DAYS = 30
SAFETY_DAYS_Z = 1.28   # about 90% service level


def usable_stock(stock: pd.DataFrame, daily: pd.Series) -> pd.Series:
    """Units of current stock that can sell within the planning period before expiring."""
    out = {}
    for name, rate in daily.items():
        used = 0.0
        for b in stock[stock["product"] == name].sort_values("days_to_expiry").itertuples():
            window = min(b.days_to_expiry, PLAN_DAYS)
            used += min(b.qty, max(rate * window - used, 0))
        out[name] = used
    return pd.Series(out)


def expiry_units(batches: list[tuple[float, float]], rate: float) -> float:
    """First-expiry-first-out: units left unsold when each (qty, days_left) batch expires."""
    sold, wasted = 0.0, 0.0
    for qty, days in sorted(batches, key=lambda b: b[1]):
        sell = min(qty, max(rate * days - sold, 0))
        sold += sell
        wasted += qty - sell
    return wasted


def requirement_table(products, stock, demand30: pd.Series, sigma_daily: pd.Series,
                      cost_multiplier: float = 1.0) -> pd.DataFrame:
    t = products.set_index("product").copy()
    t["cost"] = t["cost"] * cost_multiplier
    t["demand"] = demand30.reindex(t.index)
    daily = t["demand"] / PLAN_DAYS
    t["usable_stock"] = usable_stock(stock, daily).reindex(t.index)
    t["sigma"] = sigma_daily.reindex(t.index) * np.sqrt(PLAN_DAYS) * t["demand"] / demand30.reindex(t.index)
    # Buffer to hold at the end of the month: normal stock cover (max 14 days) plus safety stock,
    # so the plan does not flatter cash by running the warehouse empty.
    t["safety"] = SAFETY_DAYS_Z * t["sigma"] + daily * t["cover"].clip(upper=14)
    t["shortfall"] = (t["demand"] - t["usable_stock"]).clip(lower=0)
    t["required_units"] = (t["demand"] + t["safety"] - t["usable_stock"]).clip(lower=0)
    t["required_cases"] = np.ceil(t["required_units"] / t["case_size"] - 1e-9).astype(int)
    return t


def optimise(table: pd.DataFrame, budget: float | None) -> pd.DataFrame:
    """Choose whole cases to maximise gross margin within `budget` (None = buy all required)."""
    t = table.copy()
    full_cost = float((t["required_cases"] * t["case_size"] * t["cost"]).sum())
    if budget is None or budget >= full_cost:
        t["buy_cases"] = t["required_cases"]
    else:
        prob = pulp.LpProblem("purchasing", pulp.LpMaximize)
        x, y, w, objective = {}, {}, {}, []
        for i, (name, r) in enumerate(t.iterrows()):
            x[name] = pulp.LpVariable(f"x{i}", 0, int(r.required_cases), cat="Integer")
            y[name] = pulp.LpVariable(f"y{i}", 0, float(r.shortfall))       # units that meet demand
            w[name] = pulp.LpVariable(f"w{i}", 0, float(r.safety))          # safety stock units
            prob += y[name] + w[name] <= x[name] * int(r.case_size)
            # Margin on sales, a small value for safety stock, and a tiny cash-holding charge.
            # A price below cost still earns a token value (keeping the customer supplied).
            margin = max(r.price - r.cost, 0.002 * r.cost)
            objective.append(margin * y[name] + 0.15 * margin * w[name]
                             - 0.001 * r.cost * r.case_size * x[name])
        prob += pulp.lpSum(objective)
        prob += pulp.lpSum(x[n] * float(t.cost[n] * t.case_size[n]) for n in t.index) <= max(budget, 0)
        prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=3, gapRel=0.0005))
        t["buy_cases"] = [int(round(x[n].value() or 0)) for n in t.index]
    t["buy_units"] = t["buy_cases"] * t["case_size"]
    t["spend"] = t["buy_units"] * t["cost"]
    return t


def evaluate_plan(plan: pd.DataFrame, stock: pd.DataFrame) -> pd.DataFrame:
    """Expected sales, stockout probability and expiry for a purchase plan."""
    t = plan.copy()
    avail = t["usable_stock"] + t["buy_units"]
    sigma = t["sigma"].clip(lower=1e-6)
    z = (avail - t["demand"]) / sigma
    lost = sigma * (norm.pdf(z) - z * (1 - norm.cdf(z)))    # standard normal loss function
    t["served"] = (t["demand"] - lost).clip(lower=0)
    t["stockout_prob"] = 1 - norm.cdf(z)
    expiring = []
    for name, r in t.iterrows():
        batches = [(b.qty, b.days_to_expiry) for b in stock[stock["product"] == name].itertuples()]
        if r.buy_units:
            batches.append((r.buy_units, r.shelf_life))
        expiring.append(expiry_units(batches, r.demand / PLAN_DAYS))
    t["expiry_units"] = expiring
    t["expiry_value"] = t["expiry_units"] * t["cost"]
    return t
