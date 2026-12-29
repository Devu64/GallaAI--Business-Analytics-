import pandas as pd
import streamlit as st
import ui
from core import recommend, scenarios
from core.format import inr

base = ui.baseline()[0]
KEYS = {"growth": 0, "delay": 0, "price": 0, "budget": int(base.budget)}


def reset(*names):
    for n in names:
        st.session_state[f"s_{n}"] = KEYS[n]


for n, v in KEYS.items():
    st.session_state.setdefault(f"s_{n}", v)


def band(number, colour, title, question):
    st.markdown(f"<div class='band'><div class='num' style='background:{colour}'>{number}</div>"
                f"<div><h3>{title}</h3><p>{question}</p></div></div>", unsafe_allow_html=True)


def before_after(rows, basis="Current business → scenario"):
    """rows: (label, value now, value in scenario). Display only."""
    ui.cards([{"title": label, "tone": ui.GREY if now == then else ui.BLUE, "tag": "Before → After",
               "big": f"{now} → {then}", "why": f"{basis}: no change" if now == then else basis}
              for label, now, then in rows])


def reset_button(name):
    st.button("↺ Reset scenario", key=f"r_{name}", on_click=reset, args=(name,))


@st.fragment
def sales_growth():
    with st.container(border=True):
        band(1, "#047857", "Sales growth", "What happens if customer demand increases?")
        g = st.slider("Sales demand increase", 0, 50, step=1, format="%d%%", key="s_growth") / 100
        reset_button("growth")
        cur, sim = ui.run(), ui.run(growth=g)
        cur_full, sim_full = ui.run(budget=None), ui.run(growth=g, budget=None)
        a, b, f, cf = cur["metrics"], sim["metrics"], sim_full["metrics"], cur_full["metrics"]
        more_units = f["units_demanded"] - a["units_demanded"]
        price = sim_full["plan"].price
        more_sales = float(((sim_full["plan"].demand - cur_full["plan"].demand) * price).sum())
        ui.kpis([
            ("Additional sales", inr(more_sales), f"{more_units:+,.0f} units", "off"),
            ("Additional inventory", f"{f['purchase_units'] - cf['purchase_units']:+,.0f} units", None),
            ("Additional purchase cost", inr(f["purchase_cost"] - cf["purchase_cost"]), None),
            ("Expected revenue (30 days)", inr(f["revenue"]), inr(f["revenue"] - cf["revenue"])),
            ("Expected gross profit", inr(f["gross_profit"]), inr(f["gross_profit"] - cf["gross_profit"])),
            ("Stockout risk, budget unchanged", f"{b['stockout_risk']:.0%}",
             f"{(b['stockout_risk'] - a['stockout_risk']) * 100:+.1f} pts", "inverse"),
            ("Purchase cash required", inr(f["purchase_cost"]), None),
            ("Extra funding needed", inr(max(-f["min_cash"], 0)), None),
        ])
        before_after([(label, inr(cf[k]), inr(f[k])) for label, k in
                      (("Revenue", "revenue"), ("Gross profit", "gross_profit"), ("Lowest cash", "min_cash"))],
                     "Buying all needed stock: today's demand → grown demand")
        names = ["Revenue", "Gross profit", "Purchase cost"]
        keys = ["revenue", "gross_profit", "purchase_cost"]
        ui.chart(ui.bars(names, {"Current business": [a[k] for k in keys],
                                 "Growth, same budget": [b[k] for k in keys],
                                 "Growth, buy all needed": [f[k] for k in keys]},
                         "Current vs simulated (30 days)"), "g_main")
        ui.action(recommend.growth(g, cur_full, sim, sim_full, base.budget))
        with st.expander("Full comparison: baseline vs simulated"):
            ui.full_comparison({"Current business": cur, "Same budget": sim, "Buy all needed": sim_full}, "g_")


@st.fragment
def payment_delay():
    with st.container(border=True):
        band(2, "#B45309", "Customer payment delay", "What happens if customers delay their payments?")
        d = st.slider("Additional payment delay (days)", 0, 30, step=1, key="s_delay")
        reset_button("delay")
        cur, sim = ui.run(), ui.run(delay=d)
        gap = scenarios.delay_contributors(cur, sim)
        horizon = sim["cash"].index[29]
        received = lambda r: r["collections"].amount[r["collections"].expected_date <= horizon].sum()
        delayed = received(cur) - received(sim)
        first = sim["first_negative"]
        ui.kpis([
            ("Receipts pushed past day 30", inr(delayed), None),
            ("Lowest cash balance", inr(sim["metrics"]["min_cash"]),
             inr(sim["metrics"]["min_cash"] - cur["metrics"]["min_cash"])),
            ("Cash on day 60", inr(sim["metrics"]["end_cash"]),
             inr(sim["metrics"]["end_cash"] - cur["metrics"]["end_cash"])),
            ("First negative date", first.strftime("%d %b %Y") if first is not None else "None in 60 days", None),
        ])
        before_after([(label, inr(cur["metrics"][k]), inr(sim["metrics"][k])) for label, k in
                      (("Lowest cash", "min_cash"), ("Cash on day 60", "end_cash"))])
        ui.chart(ui.cash_lines({"Current business": cur["cash"], f"Simulated: +{d} days": sim["cash"]},
                               "Cash-flow comparison"), "d_main")
        ui.action(recommend.delay(d, cur, sim, gap, scenarios.max_safe_delay(base, cur)))
        risk = ui.customer_table()[0]
        if d and gap.cash_missing.sum() > 0:
            st.markdown("**Collection priorities** — ranked by cash missing at the lowest-balance date, then late risk")
            t = gap[gap.cash_missing > 0].join(risk[["outstanding", "overdue", "late_risk"]]).fillna(0)
            t = t.sort_values(["cash_missing", "late_risk"], ascending=False).head(6)
            t["action"] = ["Call today" if o > 0 else "Remind before due date" for o in t.overdue]
            st.dataframe(pd.DataFrame({
                "Customer": t.index, "Cash missing": t.cash_missing.map(inr), "Owes now": t.outstanding.map(inr),
                "Overdue": t.overdue.map(inr), "Late-payment risk": t.late_risk.map("{:.0%}".format),
                "Action": t.action}), hide_index=True, width="stretch")
        with st.expander("Revised collection dates for open invoices"):
            o = sim["collections"].iloc[: ui.dataset().invoices.paid_date.isna().sum()]
            st.dataframe(o.sort_values("expected_date"), hide_index=True, width="stretch", column_config={
                "amount": st.column_config.NumberColumn("Amount (₹)", format="%.0f"),
                "baseline_date": st.column_config.DateColumn("Usual date"),
                "expected_date": st.column_config.DateColumn("Revised date")})
        with st.expander("Full comparison: baseline vs simulated"):
            ui.full_comparison({"Current business": cur, "Simulated": sim}, "d_")


@st.fragment
def supplier_price():
    with st.container(border=True):
        band(3, "#B42318", "Supplier price increase", "What happens if purchasing costs increase?")
        p = st.slider("Supplier cost increase", 0, 20, step=1, format="%d%%", key="s_price") / 100
        reset_button("price")
        cur, sim = ui.run(), ui.run(price_increase=p)
        t = scenarios.price_impact(cur, sim)
        a, b = cur["metrics"], sim["metrics"]
        ui.kpis([
            ("Gross margin", f"{b['gross_margin']:.1%}", f"{(b['gross_margin'] - a['gross_margin']) * 100:+.1f} pts"),
            ("Profit change (30 days)", inr(b["gross_profit"] - a["gross_profit"]), None),
            ("Loss-making products", int((t.status == "Loss-making").sum()), None),
            ("Thin-margin products (<3%)", int((t.status == "Thin margin").sum()), None),
        ])
        before_after([("Gross profit", inr(a["gross_profit"]), inr(b["gross_profit"])),
                      ("Gross margin", f"{a['gross_margin']:.1%}", f"{b['gross_margin']:.1%}"),
                      ("Lowest cash", inr(a["min_cash"]), inr(b["min_cash"]))])
        top = t.head(8)
        ui.chart(ui.bars(top.index, {"Margin now": top.old_margin_pct, "Margin after increase": top.new_margin_pct},
                         "Most affected products: margin at current selling price", ".0%"), "p_main")
        ui.action(recommend.price(p, cur, sim, t))
        st.markdown("**Revised costs and suggested selling prices** (never below the revised cost)")
        st.dataframe(pd.DataFrame({
            "Product": t.index, "Cost now": t.old_cost, "Revised cost": t.new_cost.round(2), "Price now": t.price,
            "Suggested price": t.recommended_price, "Price change": t.price_change_pct.map("{:+.1%}".format),
            "Profit lost / month": t.profit_lost.map(inr), "At current price": t.status}),
            hide_index=True, width="stretch")
        with st.expander("Full comparison: baseline vs simulated (selling prices unchanged)"):
            ui.full_comparison({"Current business": cur, "Simulated": sim}, "p_")


@st.fragment
def purchasing_budget():
    with st.container(border=True):
        band(4, "#2A3FA8", "Purchasing budget", "What if you have more or less cash to buy stock?")
        top = int(round(base.budget * 1.6, -4))
        value = st.slider("Purchasing budget for the next 30 days (₹)", 0, top, step=10_000, format="₹%d", key="s_budget")
        reset_button("budget")
        cur, sim = ui.run(), ui.run(budget=value)
        plan, m = sim["plan"], sim["metrics"]
        none = plan[(plan.required_cases > 0) & (plan.buy_cases == 0)]
        ui.kpis([
            ("Expected gross margin", inr(m["gross_profit"]), inr(m["gross_profit"] - cur["metrics"]["gross_profit"])),
            ("Stockout risk", f"{m['stockout_risk']:.0%}",
             f"{(m['stockout_risk'] - cur['metrics']['stockout_risk']) * 100:+.1f} pts", "inverse"),
            ("Budget left unspent", inr(m["unused_budget"]), None),
            ("Lowest cash (60 days)", inr(m["min_cash"]), inr(m["min_cash"] - cur["metrics"]["min_cash"])),
            ("Products not purchased", len(none), None),
            ("Spend", inr(m["purchase_cost"]), None),
            ("Stock likely to expire", inr(m["expiry_value"]),
             inr(m["expiry_value"] - cur["metrics"]["expiry_value"]), "inverse"),
        ])
        before_after([(label, fmt(cur["metrics"][k]), fmt(m[k])) for label, k, fmt in
                      (("Purchase spend", "purchase_cost", inr), ("Gross profit", "gross_profit", inr),
                       ("Stockout risk", "stockout_risk", "{:.0%}".format))])
        if len(none):
            st.warning("Cannot be purchased at this budget: " + ", ".join(none.index))
        ui.chart(ui.bars(plan.index, {"Current budget": cur["plan"].buy_cases, "Simulated budget": plan.buy_cases},
                         "Recommended purchase quantities (cases)"), "b_main")
        ui.action(recommend.budget(value, base.budget, cur, sim))
        st.dataframe(pd.DataFrame({
            "Product": plan.index, "Cases needed": plan.required_cases, "Current plan": cur["plan"].buy_cases,
            "Simulated plan": plan.buy_cases, "Units": plan.buy_units, "Spend": plan.spend.map(inr),
            "Stockout risk": plan.stockout_prob.map("{:.0%}".format)}), hide_index=True, width="stretch")
        with st.expander("Full comparison: baseline vs simulated"):
            ui.full_comparison({"Current business": cur, "Simulated": sim}, "b_")


ui.header("GallaAI Scenario Simulator", "Test your business decisions before you make them")
st.info("Everything below is a **simulation of the next 30–60 days**, not actual results. All four scenarios "
        f"start from the same baseline: forecast demand and a current purchasing budget of {inr(base.budget)}. "
        "Each card changes one thing at a time.")
st.button("↺ Reset all scenarios", on_click=reset, args=tuple(KEYS))
sales_growth()
payment_delay()
supplier_price()
purchasing_budget()
with st.expander("How these figures are calculated (assumptions)"):
    st.markdown("""
- **Demand:** XGBoost forecast trained on past sales only. Growth multiplies it.
- **Purchasing:** PuLP picks whole cases to maximise gross margin within the budget. The target keeps up to 14 days of stock plus safety stock.
- **Stockout risk:** chance demand exceeds available stock in 30 days (normal forecast error), weighted by demand.
- **Cash:** 40% of sales are cash, the rest is collected after each customer's credit terms plus usual delay. Suppliers are paid 7 days after purchase. Fixed expenses fall on set dates.
- **Supplier price rise:** costed at replacement cost, selling prices unchanged, demand assumed unchanged.
""")
