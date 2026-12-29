import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui
from core import insights
from core.format import inr

# Display labels only, based on days of stock on hand. They do not change the purchase plan.
STOCKOUT_DAYS, LOW_DAYS, OVER_DAYS = 10, 14, 45
STATUS = {"Expiry risk": ("#7C3AED", "🟣"), "Stockout risk": ("#B42318", "⛔"), "Low stock": ("#D97706", "🟠"),
          "Healthy": ("#059669", "🟢"), "Overstock": ("#3B5BDB", "🔵")}

d = ui.dataset()
base = ui.baseline()[0]
cur = ui.run()
p = cur["plan"]
value = float((d.stock.merge(d.products)[["qty", "cost"]].prod(axis=1)).sum())
on_hand = d.stock.groupby("product").qty.sum().reindex(p.index)
cover = on_hand / (p.demand / 30)
expiring = set(insights.clear_list(d, base.forecast.head(30).sum())["product"])


def status(name):
    if name in expiring:
        return "Expiry risk"
    if cover[name] < STOCKOUT_DAYS:
        return "Stockout risk"
    if cover[name] < LOW_DAYS:
        return "Low stock"
    return "Overstock" if cover[name] > OVER_DAYS else "Healthy"


state = pd.Series({n: status(n) for n in p.index})
table = pd.DataFrame({"Product": p.index, "Status": [f"{STATUS[s][1]} {s}" + (" + overstock" if s == "Expiry risk" and cover[n] > OVER_DAYS else "")
                                 for n, s in state.items()],
                      "Days of cover": cover.round(1), "On hand": on_hand, "30-day demand": p.demand.round(0),
                      "Order (cases)": p.buy_cases, "Stockout risk": p.stockout_prob.map("{:.0%}".format),
                      "Expiry value": p.expiry_value.map(inr)})

ui.header("Inventory Intelligence", "Stock cover, stockout risk and expiry",
          export=(table.set_index("Product"), "gallaai_inventory.csv"))
ui.kpis([("Stock on hand (cost)", inr(value), None),
         ("Stockout risk after plan", f"{p.stockout_prob.mul(p.demand).sum() / p.demand.sum():.0%}", None),
         ("Likely to expire", inr(p.expiry_value.sum()), None)], 3)
counts = state.value_counts().to_dict()
counts["Overstock"] = int((cover > OVER_DAYS).sum())      # includes overstock that also risks expiry
st.markdown(" ".join(ui.badge(f"{s}: {counts.get(s, 0)}", tone) for s, tone in
                     (("Expiry risk", ui.RED), ("Stockout risk", ui.RED), ("Low stock", ui.AMBER),
                      ("Healthy", ui.GREEN), ("Overstock", ui.BLUE))), unsafe_allow_html=True)
over = [n for n in p.index if cover[n] > OVER_DAYS and n in expiring]
if expiring:
    st.error(f"Expiry risk: {', '.join(sorted(expiring))}. See Today's Decisions → CLEAR."
             + (f" Also overstocked: {', '.join(over)}." if over else ""), icon=":material/event_busy:")

ordered = cover.sort_values()
fig = go.Figure()
for s, (colour, _) in STATUS.items():
    names = [n for n in ordered.index if state[n] == s]
    if names:
        fig.add_bar(y=names, x=ordered[names].round(1), name=s, orientation="h", marker_color=colour,
                    hovertemplate="%{y}: %{x} days<extra>" + s + "</extra>")
fig.update_yaxes(categoryorder="array", categoryarray=list(ordered.index[::-1]))
fig.update_xaxes(title="Days of stock on hand")
ui.chart(ui.layout(fig, "Days of cover today", 560), "i_cover")

choice = st.segmented_control("Show", ["All", *STATUS], default="All") or "All"
shown = cover > OVER_DAYS if choice == "Overstock" else state == choice
st.dataframe(table if choice == "All" else table[shown], hide_index=True, width="stretch")
st.caption(f"Status labels: expiry risk = a batch will not sell in time at the forecast rate; stockout risk = under "
           f"{STOCKOUT_DAYS} days of stock; low = {STOCKOUT_DAYS}–{LOW_DAYS} days; overstock = over {OVER_DAYS} days. "
           "'Stockout risk' in the table is the chance of running out after the recommended order.")
