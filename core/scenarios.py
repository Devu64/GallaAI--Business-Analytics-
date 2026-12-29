"""What-if engine. Pure functions over copies: the source dataset is never modified."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from . import cashflow, inventory

MIN_MARGIN = 0.03   # recommended prices keep at least 3% over the revised cost


@dataclass(frozen=True)
class Baseline:
    """Trained once, shared by every scenario."""
    data: object
    forecast: pd.DataFrame     # next 60 days, date x product
    sigma: pd.Series           # daily forecast error from the holdout test
    budget: float              # the owner's current 30-day purchasing budget


def make_baseline(data, forecaster, sigma) -> Baseline:
    fc = forecaster.forecast(cashflow.HORIZON)
    table = inventory.requirement_table(data.products, data.stock, fc.head(inventory.PLAN_DAYS).sum(), sigma)
    full = float((table.required_cases * table.case_size * table.cost).sum())
    return Baseline(data, fc, sigma, float(round(full * 0.85, -4)))


def run(base: Baseline, growth: float = 0.0, delay: int = 0, price_increase: float = 0.0,
        budget: float | None = -1) -> dict:
    """budget: -1 = current budget, None = buy everything required, else rupees."""
    budget = base.budget if budget == -1 else budget
    d = base.data
    fc = base.forecast * (1 + growth)
    demand30 = fc.head(inventory.PLAN_DAYS).sum()
    table = inventory.requirement_table(d.products, d.stock, demand30, base.sigma, 1 + price_increase)
    plan = inventory.evaluate_plan(inventory.optimise(table, budget), d.stock)

    price = plan["price"]
    fill = (plan.served / plan.demand).fillna(1)
    n = inventory.PLAN_DAYS
    # Daily revenue: forecast x fill rate. After day 30 assume normal restocking continues.
    daily_revenue = (fc * price.reindex(fc.columns)).mul(fill.reindex(fc.columns), axis=1).sum(axis=1)
    purchases = pd.Series(0.0, index=fc.index)
    spend = float(plan.spend.sum())
    for week in range(4):                      # this month's plan is bought in four weekly orders
        purchases.iloc[week * 7] = spend / 4
    later = (fc.iloc[n:] * (plan.cost * fill).reindex(fc.columns)).sum(axis=1)
    for start in range(n, len(fc), 7):         # later months replace what is sold
        purchases.iloc[start] = later.iloc[start - n:start - n + 7].sum()
    cash, collections = cashflow.project(d, daily_revenue, purchases, delay)

    revenue = float((plan.served * price).sum())
    gross = float((plan.served * (price - plan.cost)).sum())
    metrics = {
        "revenue": revenue, "gross_profit": gross,
        "gross_margin": gross / revenue if revenue else 0.0,
        "units_demanded": float(plan.demand.sum()), "units_served": float(plan.served.sum()),
        "purchase_cost": spend, "purchase_units": float(plan.buy_units.sum()),
        "stockout_risk": float(np.average(plan.stockout_prob, weights=plan.demand)),
        "high_risk_products": int((plan.stockout_prob > 0.5).sum()),
        "expiry_value": float(plan.expiry_value.sum()),
        "min_cash": float(cash.balance.min()), "end_cash": float(cash.balance.iloc[-1]),
        "unused_budget": None if budget is None else max(budget - spend, 0.0),
    }
    return {"metrics": metrics, "plan": plan, "cash": cash, "collections": collections,
            "first_negative": cashflow.first_negative(cash), "budget": budget,
            "daily_revenue": daily_revenue, "purchases": purchases}


def delay_contributors(base_run: dict, sim_run: dict) -> pd.DataFrame:
    """Cash each customer no longer delivers by the scenario's lowest-balance date."""
    trough = sim_run["cash"].balance.idxmin()
    def received(run_):
        c = run_["collections"]
        return c[c.expected_date.between(sim_run["cash"].index[0], trough)].groupby("customer").amount.sum()
    gap = received(base_run).sub(received(sim_run), fill_value=0).clip(lower=0)
    return gap.sort_values(ascending=False).rename("cash_missing").to_frame()


def price_impact(base_run: dict, sim_run: dict) -> pd.DataFrame:
    b, s = base_run["plan"], sim_run["plan"]
    t = pd.DataFrame({"old_cost": b.cost, "new_cost": s.cost, "price": b.price, "demand": b.demand})
    t["old_margin_pct"] = (t.price - t.old_cost) / t.price
    t["new_margin_pct"] = (t.price - t.new_cost) / t.price
    t["profit_lost"] = (t.new_cost - t.old_cost) * t.demand
    keep_rupee_margin = t.price + (t.new_cost - t.old_cost)
    floor = t.new_cost * (1 + MIN_MARGIN)
    target = np.maximum(keep_rupee_margin, floor)
    changed = t.new_cost > t.old_cost + 1e-9
    t["recommended_price"] = np.where(changed, np.ceil(target - 1e-9), t.price)
    t["price_change_pct"] = t.recommended_price / t.price - 1
    t["status"] = np.select([t.new_cost > t.price, t.new_margin_pct < MIN_MARGIN],
                            ["Loss-making", "Thin margin"], "Profitable")
    return t.sort_values("profit_lost", ascending=False)


COMPARE = [("revenue", "Revenue (30 days)", "₹"), ("gross_profit", "Gross profit (30 days)", "₹"),
           ("purchase_cost", "Purchasing cost", "₹"), ("min_cash", "Lowest cash (60 days)", "₹"),
           ("end_cash", "Cash on day 60", "₹"), ("stockout_risk", "Stockout risk", "%"),
           ("expiry_value", "Stock likely to expire", "₹")]


def comparison(base_m: dict, sims: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for key, label, unit in COMPARE:
        row = {"measure": label, "unit": unit, "Current business": base_m[key]}
        for name, m in sims.items():
            diff = m[key] - base_m[key]
            row[name] = m[key]
            row[f"{name}: difference"] = diff
            row[f"{name}: % change"] = diff / abs(base_m[key]) if abs(base_m[key]) > 1e-9 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def max_safe_delay(base: Baseline, run_: dict, limit: int = 30):
    """Longest extra payment delay (days) with no negative balance; None if already negative."""
    best = None
    for d in range(limit + 1):
        cash, _ = cashflow.project(base.data, run_["daily_revenue"], run_["purchases"], d)
        if cash.balance.min() < 0:
            break
        best = d
    return best
