import pandas as pd
import streamlit as st
import ui
from core import insights
from core.format import inr

# Display labels only: they decide which cards are marked urgent, never what is recommended.
LOW_COVER_DAYS, SOON_EXPIRY_DAYS = 10, 14

d = ui.dataset()
base = ui.baseline()[0]
cur = ui.run()
customers = ui.customer_table()[0]
buys = insights.buy_list(cur)
collects = customers.head(8)
clears = insights.clear_list(d, base.forecast.head(30).sum())
cover = d.stock.groupby("product").qty.sum() / (cur["plan"].demand / 30)

ui.header("Today's Decisions", "Buy · Collect · Clear",
          export=(buys.rename_axis("product"), "gallaai_buy_list.csv"))
ui.kpis([("Buy: planned spend", inr(buys.spend.sum()), None),
         ("Collect: top 8 customers", inr(collects.outstanding.sum()), None),
         ("Clear: stock at risk (cost)", inr(clears.value_at_cost.sum()), None)], 3)
buy, collect, clear = st.tabs([":material/shopping_cart: BUY", ":material/payments: COLLECT",
                               ":material/sell: CLEAR"])

with buy:
    st.write(f"Spend **{inr(buys.spend.sum())}** of the {inr(base.budget)} budget. Sales of new stock are expected "
             f"to earn about **{inr(buys.expected_profit.sum())}** gross profit this month.")
    urgent = sorted((n for n in buys.index if cover[n] < LOW_COVER_DAYS), key=lambda n: cover[n])
    order = urgent + [n for n in buys.index if n not in urgent]
    ui.cards([{"title": n, "tone": ui.RED if n in urgent else ui.GREEN,
               "tag": "Urgent buy" if n in urgent else "Buy", "big": f"{buys.buy_cases[n]:,.0f} cases",
               "rows": [("Units", f"{buys.buy_units[n]:,.0f}"), ("Cost", inr(buys.spend[n])),
                        ("Expected profit", inr(buys.expected_profit[n])), ("Days of stock", f"{cover[n]:.1f}")],
               "why": buys.why[n]} for n in order[:6]])
    st.caption(f"Cards show urgent items first (under {LOW_COVER_DAYS} days of stock), then the largest spends. "
               "The full list is below.")
    st.dataframe(buys.rename(columns={"buy_cases": "Cases", "buy_units": "Units", "spend": "Cost (₹)",
                                      "expected_profit": "Profit (₹)", "why": "Why"}), width="stretch",
                 column_config={"Cost (₹)": st.column_config.NumberColumn(format="%.0f"),
                                "Profit (₹)": st.column_config.NumberColumn(format="%.0f")})

with collect:
    st.write(f"These {len(collects)} customers hold **{inr(collects.outstanding.sum())}**, "
             "which would add directly to your cash.")
    ui.cards([{"title": n, "tone": ui.RED if r.overdue > 0 and r.late_risk >= 0.5 else ui.AMBER,
               "tag": f"#{i} · " + ("Call today" if r.overdue > 0 else "Remind before due date"),
               "big": inr(r.outstanding),
               "rows": [("Overdue", inr(r.overdue)), ("Late-payment risk", f"{r.late_risk:.0%}")],
               "why": f"Usually pays {r.avg_days_late:.0f} days after due date"}
              for i, (n, r) in enumerate(collects.iterrows(), 1)])

with clear:
    if clears.empty:
        st.success("No stock is expected to expire unsold.")
    else:
        st.write(f"**{inr(clears.value_at_cost.sum())}** of stock (at cost) is likely to expire unsold.")
        ui.cards([{"title": r["product"], "tone": ui.RED if r.days_left <= SOON_EXPIRY_DAYS else ui.AMBER,
                   "tag": "Urgent clear" if r.days_left <= SOON_EXPIRY_DAYS else "Clear",
                   "big": f"{r.units_at_risk:,} units",
                   "rows": [("Days left", r.days_left), ("Value at cost", inr(r.value_at_cost)),
                            ("Suggested offer price", inr(r.offer_price))], "why": r.why}
                  for _, r in clears.iterrows()])
        st.dataframe(clears, hide_index=True, width="stretch")
