import plotly.graph_objects as go
import streamlit as st
import ui
from core.format import inr

cur = ui.run()
c = cur["cash"]
money_in = c.cash_sales + c.collections
money_out = c.purchases + c.supplier_dues + c.expenses
ui.header("Cash Flow Intelligence", "Money in and out over the next 60 days",
          export=(c.round(2).rename_axis("date"), "gallaai_cash_flow.csv"))
ui.kpis([("Lowest balance", inr(cur["metrics"]["min_cash"]), None),
         ("Tightest day", f"{c.balance.idxmin():%d %b}", None),
         ("Money in", inr(money_in.sum()), None),
         ("Money out", inr(money_out.sum()), None),
         ("Balance on day 60", inr(cur["metrics"]["end_cash"]), None)], 5)
if cur["first_negative"] is not None:
    st.error(f"Cash shortage warning: the balance turns negative on {cur['first_negative']:%d %b %Y}.",
             icon=":material/error:")
else:
    st.success(f"No shortage projected in 60 days. The tightest day is {c.balance.idxmin():%d %b %Y} "
               f"at {inr(c.balance.min())}.", icon=":material/check_circle:")

ui.chart(ui.cash_lines({"Projected balance": c}, "Projected cash balance"), "c_bal")
w = c.resample("W").sum()
fig = go.Figure([go.Bar(x=w.index, y=w.cash_sales + w.collections, name="In", marker_color=ui.SIM),
                 go.Bar(x=w.index, y=-(w.purchases + w.supplier_dues + w.expenses), name="Out", marker_color=ui.ALT)])
fig.update_layout(barmode="relative", hovermode="x unified")
ui.chart(ui.layout(fig, "Weekly money in and out (first and last weeks may be partial)"), "c_week")

st.subheader("Financial insights")
outflows = {"Stock purchases": c.purchases.sum(), "Existing supplier dues": c.supplier_dues.sum(),
            "Fixed expenses": c.expenses.sum()}
biggest = max(outflows, key=outflows.get)
ui.cards([
    {"title": "Where money comes from", "tone": ui.GREEN, "tag": "Inflow", "big": inr(money_in.sum()),
     "rows": [("Cash sales", inr(c.cash_sales.sum())), ("Customer collections", inr(c.collections.sum()))],
     "why": f"Collections are {c.collections.sum() / money_in.sum():.0%} of money in."},
    {"title": "Where money goes", "tone": ui.AMBER, "tag": "Outflow", "big": inr(money_out.sum()),
     "rows": [(k, inr(v)) for k, v in outflows.items()], "why": f"The largest item is {biggest.lower()}."},
    {"title": "Net change", "tone": ui.BLUE, "tag": "60 days", "big": inr(money_in.sum() - money_out.sum()),
     "why": "Money in minus money out over the projection."},
])
with st.expander("Daily cash table"):
    money = {k: st.column_config.NumberColumn(v, format="%.0f") for k, v in
             {"cash_sales": "Cash sales", "collections": "Collections", "purchases": "Purchases",
              "supplier_dues": "Supplier dues", "expenses": "Expenses", "net": "Net", "balance": "Balance"}.items()}
    money["_index"] = st.column_config.DateColumn("Date", format="DD MMM YYYY")
    st.dataframe(c.round(0), width="stretch", column_config=money)
