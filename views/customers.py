import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui
from core.format import inr

# Display bands for the model's late-payment probability.
HIGH, MEDIUM = 0.50, 0.25
BANDS = {"High": ("🔴", "#D92D20", ui.RED), "Medium": ("🟠", "#D97706", ui.AMBER), "Low": ("🟢", "#059669", ui.GREEN)}

t, auc = ui.customer_table()
risk = t.late_risk.map(lambda v: "High" if v >= HIGH else "Medium" if v >= MEDIUM else "Low")
table = pd.DataFrame({"Priority": range(1, len(t) + 1), "Customer": t.index,
                      "Risk": [f"{BANDS[r][0]} {r}" for r in risk], "Late risk": (t.late_risk * 100).round(0),
                      "Outstanding": t.outstanding.map(inr), "Overdue": t.overdue.map(inr),
                      "Avg days late": t.avg_days_late.round(1), "Sales (12 months)": t.sales_12m.map(inr)})

ui.header("Customer Intelligence", "Who buys, who pays late, who to follow up",
          export=(table.set_index("Priority"), "gallaai_customers.csv"))
ui.kpis([("Outstanding", inr(t.outstanding.sum()), None), ("Overdue", inr(t.overdue.sum()), None),
         ("High-risk customers", int((risk == "High").sum()), None),
         ("Risk model accuracy (AUC)", f"{auc:.2f}", None)])

a, b = st.columns([3, 2])
with a:
    ui.chart(ui.bars(t.head(10).index, {"Outstanding": t.head(10).outstanding, "Overdue": t.head(10).overdue},
                     "Top follow-ups: amount owed (₹)").update_layout(barmode="group"), "cu")
with b:
    owed = t.outstanding.groupby(risk).sum().reindex(BANDS).fillna(0)
    donut = go.Figure(go.Pie(labels=[f"{k} risk" for k in owed.index], values=owed.values, hole=0.62, sort=False,
                             marker=dict(colors=[BANDS[k][1] for k in owed.index], line=dict(color="#fff", width=2)),
                             textinfo="percent", hovertemplate="%{label}: ₹%{value:,.0f}<extra></extra>"))
    ui.chart(ui.layout(donut, "Money owed by risk category"), "cu_risk")

st.subheader("Follow-up priorities")
ui.cards([{"title": n, "tone": BANDS[risk[n]][2], "tag": f"Priority {i} · {risk[n]} risk", "big": inr(r.outstanding),
           "rows": [("Overdue", inr(r.overdue)), ("Late risk", f"{r.late_risk:.0%}")],
           "why": f"Usually pays {r.avg_days_late:.0f} days after the due date."}
          for i, (n, r) in enumerate(t.head(3).iterrows(), 1)])
st.dataframe(table, hide_index=True, width="stretch",
             column_config={"Late risk": st.column_config.NumberColumn(format="%d%%")})

st.subheader("Payment history")
name = st.selectbox("Customer", list(t.index))
h = ui.dataset().invoices
h = h[h.customer == name].sort_values("date", ascending=False)
paid = h.dropna(subset=["paid_date"]).sort_values("due_date").tail(26)
late = (paid.paid_date - paid.due_date).dt.days
fig = go.Figure(go.Bar(x=paid.due_date, y=late, name="Days paid after due date", marker_color=ui.NOW,
                       hovertemplate="Due %{x|%d %b %Y}: %{y} days late<extra></extra>"))
fig.update_yaxes(title="Days after due date")
ui.chart(ui.layout(fig, f"{name}: last {len(paid)} paid invoices"), "cu_hist")
st.dataframe(h.head(15).drop(columns="customer"), hide_index=True, width="stretch", column_config={
    "invoice": "Invoice", "date": st.column_config.DateColumn("Raised"),
    "due_date": st.column_config.DateColumn("Due"), "amount": st.column_config.NumberColumn("Amount (₹)", format="%.0f"),
    "paid_date": st.column_config.DateColumn("Paid (blank = open)")})
st.caption(f"Late risk is the predicted chance of payment more than 7 days after the due date. High is {HIGH:.0%} or "
           f"more, medium {MEDIUM:.0%}–{HIGH:.0%}, low below that. AUC is measured on newer simulated invoices held "
           "out from training: 0.5 is guessing, 1.0 is perfect.")
