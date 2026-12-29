import plotly.graph_objects as go
import streamlit as st
import ui
from core import insights
from core.format import inr

d = ui.dataset()
base = ui.baseline()[0]
cur = ui.run()
customers = ui.customer_table()[0]

s = d.sales.merge(d.products[["product", "price", "cost"]])
s["revenue"] = s.units * s.price
s["profit"] = s.units * (s.price - s.cost)
daily = s.groupby("date")[["revenue", "profit"]].sum()
last, prev = daily.tail(30).sum(), daily.iloc[-60:-30].sum()
score, parts = insights.health_score(cur, customers)
stock_value = float((d.stock.merge(d.products)[["qty", "cost"]].prod(axis=1)).sum())

ui.header("Executive Overview", "How the business is doing and what needs attention",
          export=(daily.round(2), "gallaai_daily_revenue.csv"))
ui.kpis([
    ("Business Health Score", f"{score}/100", None),
    ("Actual revenue, last 30 days", inr(last.revenue), f"{last.revenue / prev.revenue - 1:+.1%}"),
    ("Actual gross profit, last 30 days", inr(last.profit), f"{last.profit / prev.profit - 1:+.1%}"),
    ("Available inventory (cost)", inr(stock_value), None),
    ("Customers owe you", inr(customers.outstanding.sum()), None),
    ("Projected cash, day 60", inr(cur["metrics"]["end_cash"]), None),
], 3)

st.subheader("Business alerts")
trend = base.forecast.head(30).sum().sum() / d.sales[d.sales.date > daily.index[-31]].units.sum() - 1
clear = insights.clear_list(d, base.forecast.head(30).sum())
tones = {"Cash": ui.RED if cur["first_negative"] is not None else ui.GREEN, "Collect": ui.AMBER,
         "Buy": ui.RED, "Clear": ui.AMBER, "Demand": ui.BLUE}
ui.cards([{"title": {"Cash": "Cash position", "Collect": "Payments to collect", "Buy": "Stock to order",
                     "Clear": "Stock to clear", "Demand": "Demand outlook"}[tag],
           "tone": tones[tag], "tag": "Business Advisor · " + tag, "why": text}
          for tag, text in insights.advice(cur, customers, clear, trend)])

a, b = st.columns([3, 2])
with a:
    w = daily.revenue.resample("W").sum().iloc[1:-1]
    fig = go.Figure(go.Scatter(x=w.index, y=w.values, name="Revenue", line=dict(color=ui.SIM, width=2.5),
                               fill="tozeroy", fillcolor="rgba(5,150,105,.08)",
                               hovertemplate="Week to %{x|%d %b %Y}<br>₹%{y:,.0f}<extra></extra>"))
    fig.update_yaxes(title="Revenue (₹)")
    ui.chart(ui.layout(fig, "Actual weekly revenue (historical)"), "o_rev")
    ui.chart(ui.cash_lines({"Projected": cur["cash"]}, "Projected cash (next 60 days)"), "o_cash")
with b:
    gauge = go.Figure(go.Indicator(mode="gauge+number", value=score, number={"suffix": "/100"},
                                   gauge={"axis": {"range": [0, 100]}, "bar": {"color": ui.SIM},
                                          "bgcolor": ui.GRID, "borderwidth": 0}))
    ui.chart(ui.layout(gauge, "Business health score", 260), "o_gauge")
    st.markdown("**Health score breakdown**")
    with st.container(border=True):
        for area, points, out_of, why in parts.itertuples(index=False):
            st.progress(min(max(points / out_of, 0.0), 1.0), text=f"**{area}** · {points:g} of {out_of}")
            st.caption(why.replace("$", "\\$"))
