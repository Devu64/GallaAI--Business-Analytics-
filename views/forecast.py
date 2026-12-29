import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui

base, bt = ui.baseline()
d = ui.dataset()
ui.header("Demand Forecast", "What customers are likely to buy next",
          export=(base.forecast.round(1).rename_axis("date"), "gallaai_forecast_60_days.csv"))
a, b = st.columns([2, 3])
name = a.selectbox("Product", list(base.forecast.columns))
days = b.radio("Forecast horizon (days)", [7, 14, 30, 60], index=2, horizontal=True)
hist = d.sales[d.sales["product"] == name].tail(120)
fc = base.forecast[name].head(days)
actual, predicted = bt["actual"][name], bt["predicted"][name]
product_wape = float(np.abs(actual - predicted).sum() / actual.sum())
recent = float(hist.units.tail(28).mean())
ui.kpis([(f"Expected units, next {days} days", f"{fc.sum():,.0f}", None),
         ("Average per day", f"{fc.mean():,.1f}", f"{fc.mean() / recent - 1:+.1%} vs last 28 days"),
         ("Model error (30-day test, WAPE)", f"{bt['wape']:.1%}", None),
         ("Simple 28-day average error", f"{bt['wape_naive']:.1%}", None)])

fig = go.Figure([go.Scatter(x=hist.date, y=hist.units, name="Historical demand", line=dict(color=ui.NOW, width=1.8)),
                 go.Scatter(x=predicted.index, y=predicted, name="Test prediction",
                            line=dict(color=ui.ALT, dash="dot", width=2)),
                 go.Scatter(x=fc.index, y=fc, name="Forecast", line=dict(color=ui.SIM, width=3))])
fig.add_vline(x=d.sales.date.max(), line_dash="dash", line_color="#94A3B8")
fig.update_layout(hovermode="x unified")
fig.update_yaxes(title="Units per day")
ui.chart(ui.layout(fig, f"{name}: daily units", 430), "f_main")

direction = "above" if fc.mean() >= recent else "below"
ui.action(f"<b>{name}</b> is forecast to average {fc.mean():,.1f} units a day over the next {days} days, "
          f"{abs(fc.mean() / recent - 1):.1%} {direction} the last 28 days ({recent:,.1f}). "
          f"The busiest forecast day is {fc.idxmax():%a %d %b} with about {fc.max():,.0f} units.")

st.subheader("Actual vs predicted: the 30-day test")
compare = go.Figure([go.Bar(x=actual.index, y=actual, name="Actual", marker_color=ui.NOW),
                     go.Bar(x=predicted.index, y=predicted, name="Predicted", marker_color=ui.ALT)])
ui.chart(ui.layout(compare, f"{name}: held-out days (error for this product {product_wape:.1%})"), "f_test")
st.caption("The model learns from weekday, month, festival timing and recent sales levels. WAPE is the total "
           "absolute error divided by total sales; lower is better. The test period was hidden from the model "
           "while it was scored. All data is simulated.")
