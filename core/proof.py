"""60-day replay: the same real (held-out) demand, stock, cash and limits for both methods."""
import numpy as np
import pandas as pd
import pulp
from .data import MONTHLY_EXPENSES
from .forecasting import Forecaster, backtest

DAYS, REVIEW, LEAD, COVER = 60, 7, 2, 12


def _order_optimised(need, prod, budget):
    """PuLP: whole cases that maximise margin on forecast need within the weekly limit."""
    prob = pulp.LpProblem("week", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", 0, int(np.ceil(n / c)), cat="Integer")
         for i, (n, c) in enumerate(zip(need, prod.case_size))]
    y = [pulp.LpVariable(f"y{i}", 0, float(n)) for i, n in enumerate(need)]
    for xi, yi, c in zip(x, y, prod.case_size):
        prob += yi <= xi * int(c)
    margin = (prod.price - prod.cost).to_numpy()
    prob += pulp.lpSum(float(m) * yi - 0.001 * float(c * s) * xi
                       for m, yi, xi, c, s in zip(margin, y, x, prod.cost, prod.case_size))
    prob += pulp.lpSum(float(c * s) * xi for xi, c, s in zip(x, prod.cost, prod.case_size)) <= budget
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=3, gapRel=0.001))
    return np.array([int(round(v.value() or 0)) for v in x]) * prod.case_size.to_numpy()


def simulate(data):
    wide = data.sales.pivot(index="date", columns="product", values="units").sort_index()
    start = wide.index[-DAYS]
    past = data.sales[data.sales.date < start]
    model = Forecaster(past)                                   # sees nothing from the test window
    sigma = backtest(past)["residual_std"][model.names].to_numpy()
    names = model.names
    prod = data.products.set_index("product").loc[names]
    cost, price = prod.cost.to_numpy(float), prod.price.to_numpy(float)
    avg = wide.loc[wide.index < start, names].tail(28).mean().to_numpy()
    limit = float((avg * 7 * cost).sum() * 1.1)                # same weekly purchasing limit
    start_cash = 2_000_000.0
    results, daily = {}, {}
    for method in ("Traditional", "GallaAI"):
        stock = [[[float(round(a * COVER)), int(s)]] for a, s in zip(avg, prod.shelf_life)]
        pending, cash, rows = {}, start_cash, []
        sold_u = lost_u = wasted = revenue = cogs = bought = 0.0
        for t in range(DAYS):
            day = wide.index[-DAYS + t]
            for i, q in enumerate(pending.pop(t, [])):
                if q:
                    stock[i].append([float(q), int(prod.shelf_life.iloc[i])])
            if t % REVIEW == 0:
                known = wide.loc[wide.index < day, names]
                on_hand = np.array([sum(b[0] for b in s) for s in stock])
                on_way = np.sum(list(pending.values()), axis=0) if pending else 0
                if method == "Traditional":     # recent average, order up to 12 days
                    need = np.clip(known.tail(28).mean().to_numpy() * COVER - on_hand - on_way, 0, None)
                    order = np.ceil(need / prod.case_size.to_numpy()) * prod.case_size.to_numpy()
                    total = (order * cost).sum()
                    if total > limit:
                        order = np.floor(order * limit / total / prod.case_size) * prod.case_size
                        order = order.to_numpy()
                else:                            # forecast + safety stock + optimiser
                    ahead = model.forecast(COVER, history=known).sum().to_numpy()
                    ahead = ahead + 1.28 * sigma * np.sqrt(REVIEW + LEAD)
                    need = np.clip(ahead - on_hand - on_way, 0, None)
                    order = _order_optimised(need, prod, limit)
                pending[t + LEAD] = order
                spend = float((order * cost).sum())
                cash -= spend
                bought += spend
            for i, name in enumerate(names):
                want = float(wide.at[day, name])
                left = want
                for b in sorted(stock[i], key=lambda b: b[1]):
                    take = min(b[0], left)
                    b[0] -= take
                    left -= take
                sold = want - left
                sold_u += sold
                lost_u += left
                revenue += sold * price[i]
                cogs += sold * cost[i]
                cash += sold * price[i]
                for b in stock[i]:
                    b[1] -= 1
                wasted += sum(b[0] for b in stock[i] if b[1] <= 0) * cost[i]
                stock[i] = [b for b in stock[i] if b[1] > 0 and b[0] > 0]
            cash -= sum(a for d, a in MONTHLY_EXPENSES.values() if d == day.day)
            value = sum(sum(b[0] for b in s) * c for s, c in zip(stock, cost))
            rows.append((day, cash, value, lost_u))
        results[method] = {
            "Units sold": sold_u, "Units of lost sales": lost_u,
            "Demand fulfilled": sold_u / (sold_u + lost_u), "Revenue": revenue,
            "Gross profit": revenue - cogs, "Expired stock (cost)": wasted,
            "Purchases": bought, "Closing stock (cost)": value, "Closing cash": cash,
            "Profit after expiry and expenses": revenue - cogs - wasted - 2 * sum(a for _, a in MONTHLY_EXPENSES.values()),
        }
        daily[method] = pd.DataFrame(rows, columns=["date", "cash", "stock_value", "lost_units"]).set_index("date")
    return results, daily, {"start": start, "end": wide.index[-1], "weekly_limit": limit, "start_cash": start_cash}
