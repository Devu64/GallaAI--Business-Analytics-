"""Plain-language advice, built only from calculated scenario results."""
from .format import inr
from . import cashflow


def _names(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _date(d):
    return d.strftime("%d %b %Y")


def growth(g, base_full, sim_budget, sim_full, budget):
    pct = f"{g:.0%}"
    extra = sim_full["metrics"]["purchase_cost"] - base_full["metrics"]["purchase_cost"]
    need = sim_full["metrics"]["purchase_cost"]
    out = []
    if need > budget:
        p = sim_budget["plan"]
        short = ((p.required_cases - p.buy_cases) * p.case_size * p.cost).sort_values(ascending=False)
        tail = f" The biggest gaps are {_names(short[short > 0].head(2).index)}." if (short > 0).any() else ""
        out.append(f"To serve {pct} more demand you need to purchase {inr(need)} this month, which is "
                   f"{inr(need - budget)} more than your current budget of {inr(budget)}.{tail}")
    else:
        out.append(f"Your current budget of {inr(budget)} covers the {inr(need)} needed for {pct} more demand.")
    low = sim_full["metrics"]["min_cash"]
    if low < 0:
        out.append(f"Buying it all would take cash below zero on {_date(sim_full['first_negative'])}. "
                   f"Arrange about {inr(-low)} of short-term credit or collect dues earlier before you expand.")
    else:
        out.append(f"Cash stays positive even if you buy it all (lowest point {inr(low)}).")
    if g > 0:
        out.append(f"The extra stock costs {inr(extra)} more than today's requirement.")
    return " ".join(out)


def delay(days, base_run, sim_run, contributors, safe_days):
    m = sim_run["metrics"]
    if sim_run["first_negative"] is None:
        return (f"With a {days}-day extra delay your cash stays positive; the lowest balance is "
                f"{inr(m['min_cash'])}. Keep following up with customers on their due dates.")
    top = contributors.head(3)
    covered = top.cash_missing.sum()
    text = (f"If payments slip by {days} more days, cash turns negative on {_date(sim_run['first_negative'])} "
            f"and falls to {inr(m['min_cash'])}. Start collecting from {_names(top.index)}: keeping them on "
            f"their usual dates protects {inr(covered)}")
    gap = -m["min_cash"]
    text += (", enough to close the gap." if covered >= gap else
             f" of the {inr(gap)} gap, so also plan credit or defer purchases for the remaining {inr(gap - covered)}.")
    if safe_days is None:
        text += " Cash is already short without any extra delay."
    else:
        text += f" You can absorb up to {safe_days} extra day{'' if safe_days == 1 else 's'} before cash goes negative."
    return text


def price(pct, base_run, sim_run, impact):
    if pct == 0:
        return "Move the slider to see which products a supplier price rise would hurt."
    lost = impact.profit_lost.sum()
    recovered = ((impact.recommended_price - impact.price) * sim_run["plan"].served.reindex(impact.index)).sum()
    text = (f"A {pct:.0%} supplier increase removes about {inr(lost)} of profit a month at today's prices. "
            f"{_names(impact.head(3).index)} are hit hardest. ")
    bad = impact[impact.status == "Loss-making"]
    if len(bad):
        text += f"{len(bad)} product(s) would sell below cost, so reprice these first. "
    return text + (f"The suggested prices would recover about {inr(recovered)}, assuming customers buy the same "
                   "quantity. Check local market rates before raising them.")


def budget(value, current, base_run, sim_run):
    p, m, b = sim_run["plan"], sim_run["metrics"], base_run["metrics"]
    short = p[p.required_cases > p.buy_cases]
    text = f"With {inr(value)}, "
    if len(short):
        worst = short.stockout_prob.sort_values(ascending=False).head(2).index
        text += f"{len(short)} product(s) are bought below requirement; watch {_names(worst)} for stockouts. "
    else:
        text += f"every requirement is covered and {inr(m['unused_budget'])} is left unspent. "
    if abs(value - current) < 1:
        return text + "This is your current budget; move the slider to compare."
    d_gp = m["gross_profit"] - b["gross_profit"]
    d_cash = m["min_cash"] - b["min_cash"]
    text += (f"Against your current budget of {inr(current)}, gross profit changes by {inr(d_gp)} and the lowest "
             f"cash balance by {inr(d_cash)}. ")
    if m["min_cash"] < 0:
        text += f"This level drives cash negative on {_date(sim_run['first_negative'])}; do not spend it without credit."
    elif value > current and d_gp < (value - current) * 0.01:
        text += "The extra money mostly buys buffer stock, not extra sales, so spend it only if supply is uncertain."
    return text.strip()
