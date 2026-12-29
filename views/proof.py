import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui
from core import proof
from core.format import inr


@st.cache_data(show_spinner="Replaying 60 days...")
def results():
    return proof.simulate(ui.dataset())


res, daily, info = results()
t, g = res["Traditional"], res["GallaAI"]


def fmt(k, v):
    if k == "Demand fulfilled":
        return f"{v:.2%}"
    return f"{v:,.0f}" if "Units" in k else inr(v)


table = pd.DataFrame({"Measure": list(t), "Traditional": [fmt(k, v) for k, v in t.items()],
                      "GallaAI": [fmt(k, g[k]) for k in t]})
ui.header("Business Performance / Proof", "Traditional ordering vs GallaAI over 60 days",
          export=(table.set_index("Measure"), "gallaai_replay_60_days.csv"))
st.write(f"Both methods replay the same demand from **{info['start']:%d %b} to {info['end']:%d %b %Y}**, with the "
         f"same opening stock, opening cash ({inr(info['start_cash'])}), weekly purchase limit "
         f"({inr(info['weekly_limit'])}), 2-day delivery and expenses. The model sees nothing from these 60 days "
         "in advance. The demand is simulated.")
ui.cards([
    {"title": "Traditional purchasing", "tone": ui.BLUE, "tag": "Baseline rule",
     "big": f"{t['Demand fulfilled']:.2%} demand met",
     "rows": [(k, fmt(k, t[k])) for k in ("Units of lost sales", "Closing stock (cost)", "Closing cash",
                                          "Profit after expiry and expenses")],
     "why": "Orders up to 12 days of the recent 28-day average."},
    {"title": "GallaAI-assisted purchasing", "tone": ui.GREEN, "tag": "Forecast + optimiser",
     "big": f"{g['Demand fulfilled']:.2%} demand met",
     "rows": [(k, fmt(k, g[k])) for k in ("Units of lost sales", "Closing stock (cost)", "Closing cash",
                                          "Profit after expiry and expenses")],
     "why": "Orders from the forecast plus safety stock, using the optimiser."},
])
better = "earned more" if g["Profit after expiry and expenses"] > t["Profit after expiry and expenses"] else "did not earn more"
st.warning(f"Honest reading: in this replay GallaAI {better} than the simple rule. It lost "
           f"{g['Units of lost sales']:,.0f} units of sales against {t['Units of lost sales']:,.0f}, and closed with "
           f"{inr(g['Closing stock (cost)'])} of stock against {inr(t['Closing stock (cost)'])}. "
           "This is one simulated period, not evidence of real-world gains.", icon=":material/info:")
ui.kpis([("Lost sales (units)", f"{g['Units of lost sales']:,.0f}",
          f"{g['Units of lost sales'] - t['Units of lost sales']:+,.0f} vs traditional", "inverse"),
         ("Profit after expiry and expenses", inr(g["Profit after expiry and expenses"]),
          inr(g["Profit after expiry and expenses"] - t["Profit after expiry and expenses"])),
         ("Closing stock", inr(g["Closing stock (cost)"]),
          inr(g["Closing stock (cost)"] - t["Closing stock (cost)"]), "off"),
         ("Closing cash", inr(g["Closing cash"]), inr(g["Closing cash"] - t["Closing cash"]))])
colours = {"Traditional": ui.NOW, "GallaAI": ui.SIM}
a, b = st.columns(2)
for col, key, title in ((a, "cash", "Cash balance (₹)"), (b, "stock_value", "Stock value at cost (₹)"),
                        (a, "lost_units", "Lost sales, running total (units)")):
    with col:
        fig = go.Figure([go.Scatter(x=v.index, y=v[key], name=n, line=dict(color=colours[n], width=2.5))
                         for n, v in daily.items()])
        fig.update_layout(hovermode="x unified")
        ui.chart(ui.layout(fig, title), key)
with b:
    st.markdown("**All measures**")
    st.dataframe(table, hide_index=True, width="stretch")
