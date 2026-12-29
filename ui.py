"""Shared styling, cached analytics and small components."""
from html import escape

import plotly.graph_objects as go
import streamlit as st
from core import cashflow, customers, data, forecasting, insights, inventory, scenarios
from core.format import inr

NOW, SIM, ALT = "#3B5BDB", "#059669", "#D97706"
RED, GREEN, AMBER, BLUE, GREY = "red", "green", "amber", "blue", "grey"       # badge tones
INK, MUTED, GRID = "#0F1B2D", "#526077", "#E8EDF4"

HELP = {
    "Business Health Score": "Weighted score of cash safety, collections, stock availability, expiry and margin.",
    "Stockout risk after plan": "Demand-weighted chance of running out in 30 days if the plan is bought.",
    "Stockout risk": "Demand-weighted chance of running out in the next 30 days.",
    "Lowest balance": "The smallest projected cash balance in the next 60 days.",
    "Risk model accuracy (AUC)": "0.5 is guessing, 1.0 is perfect. Measured on held-out simulated invoices.",
    "Model error (30-day test, WAPE)": "Total absolute error divided by total sales. Lower is better.",
}


@st.cache_data
def dataset():
    return data.generate()


@st.cache_resource(show_spinner="Training the demand model (once)...")
def baseline():
    d = dataset()
    bt = forecasting.backtest(d.sales)
    model = forecasting.Forecaster(d.sales)
    return scenarios.make_baseline(d, model, bt["residual_std"]), bt


@st.cache_data(show_spinner=False)
def run(growth=0.0, delay=0, price_increase=0.0, budget=-1):
    return scenarios.run(baseline()[0], growth, delay, price_increase, budget)


@st.cache_data
def customer_table():
    return customers.analyse(dataset().invoices)


CSS = """<style>
.block-container{padding:3.2rem 2rem 3rem;max-width:1280px}
h1,h2,h3{letter-spacing:-.01em}
h3{font-size:1.15rem!important}
.hero{background:#fff;border:1px solid #E2E8F0;border-left:5px solid #047857;border-radius:14px;
  padding:16px 22px;box-shadow:0 1px 3px rgba(15,27,45,.06);display:flex;justify-content:space-between;
  gap:16px;flex-wrap:wrap;align-items:center;margin-bottom:4px}
.hero h1{font-size:1.65rem;margin:0;padding:0;color:#0F1B2D}
.hero p{margin:4px 0 0;color:#526077}
.stElementContainer:has(.hero){margin-bottom:6px}
.chips{display:flex;gap:8px;flex-wrap:wrap}
.badge{display:inline-block;border-radius:999px;padding:2px 10px;font-size:.76rem;font-weight:600;white-space:nowrap}
.red{background:#FEE4E2;color:#B42318}.green{background:#D9F5E8;color:#05603A}.amber{background:#FFEDD0;color:#93370D}
.blue{background:#E5EBFF;color:#2A3FA8}.grey{background:#EEF1F6;color:#3F4B60}
div[data-testid="stMetric"]{background:#fff;box-shadow:0 1px 3px rgba(15,27,45,.06);height:100%}
div[data-testid="stMetricValue"]{font-size:1.55rem}
div[data-testid="stVerticalBlockBorderWrapper"]{background:#fff}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:14px;margin:6px 0 14px}
.card{background:#fff;border:1px solid #E2E8F0;border-top:4px solid #94A3B8;border-radius:12px;padding:14px 16px;
  box-shadow:0 1px 3px rgba(15,27,45,.06)}
.card.red-top{border-top-color:#D92D20}.card.green-top{border-top-color:#059669}.card.amber-top{border-top-color:#D97706}
.card.blue-top{border-top-color:#3B5BDB}
.card .red,.card .green,.card .amber,.card .blue,.card .grey{margin-bottom:6px}
.card h4{margin:0 0 2px;padding:0;font-size:1.02rem;color:#0F1B2D}
.card .big{font-size:1.45rem;font-weight:700;color:#0F1B2D;margin:2px 0}
.card dl{display:grid;grid-template-columns:auto auto;gap:2px 10px;margin:8px 0;font-size:.86rem}
.card dt{color:#526077}.card dd{margin:0;text-align:right;font-weight:600;color:#0F1B2D}
.card .why{font-size:.84rem;color:#526077;border-top:1px solid #EEF1F6;padding-top:8px;margin:0}
.band{display:flex;gap:12px;align-items:center;margin-bottom:6px}
.band .num{width:38px;height:38px;border-radius:10px;color:#fff;font-weight:700;display:flex;
  align-items:center;justify-content:center;flex:none}
.band h3{margin:0;padding:0}.band p{margin:0;color:#526077}
.action{border:1px solid #A7E3C9;border-left:5px solid #047857;background:#ECFDF5;border-radius:10px;
  padding:12px 16px;color:#134E3A;margin:6px 0}
div[data-testid="stChatMessage"]{background:#fff;border:1px solid #E2E8F0;border-radius:14px;padding:12px 16px}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
div[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]){background:#EAF0FF;border-color:#C9D6FF}
.team{border-top:1px solid #213657;margin-top:8px;padding-top:12px;font-size:.82rem;color:#9FB3CF}
.team b{color:#fff;font-size:.95rem;letter-spacing:.08em}
</style>"""


def style():
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_footer():
    st.sidebar.markdown("<div class='team'><b>NEXORA</b><br>KLWIC Business Analytics Hackathon<br>"
                        "All data is simulated.</div>", unsafe_allow_html=True)


def header(title, subtitle, export=None, ask=True):
    """Page title, business context and actions. `export` is (DataFrame, file name)."""
    st.markdown(f"<div class='hero'><div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div><div class='chips'>"
                f"<span class='badge blue'>Kerala grocery wholesaler</span>"
                f"<span class='badge grey'>Today in dataset: {data.AS_OF:%d %b %Y}</span>"
                f"<span class='badge amber'>Simulated data</span></div></div>", unsafe_allow_html=True)
    if export is None and not ask:
        return
    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
        if export is not None:
            frame, name = export
            st.download_button("Download CSV", frame.to_csv().encode("utf-8-sig"), name, "text/csv",
                               icon=":material/download:", on_click="ignore")
        if ask:
            st.page_link("views/assistant.py", label="Ask GallaAI", icon=":material/forum:", width="content")


def kpis(items, per_row=4):
    for start in range(0, len(items), per_row):
        for col, item in zip(st.columns(per_row), items[start:start + per_row]):
            label, value, delta, good = (list(item) + [None, "normal"])[:4]
            col.metric(label, value, delta, delta_color=good or "normal", border=True, help=HELP.get(label))


def badge(text, tone=GREY):
    return f"<span class='badge {tone}'>{escape(str(text))}</span>"


def cards(items):
    """items: dicts with title, tone, tag, big, rows [(label, value)], why."""
    html = []
    for c in items:
        rows = "".join(f"<dt>{escape(str(k))}</dt><dd>{escape(str(v))}</dd>" for k, v in c.get("rows", []))
        html.append(f"<div class='card {c['tone']}-top'>{badge(c['tag'], c['tone'])}<h4>{escape(c['title'])}</h4>"
                    f"<div class='big'>{escape(str(c.get('big', '')))}</div>"
                    f"{f'<dl>{rows}</dl>' if rows else ''}<p class='why'>{escape(c['why'])}</p></div>")
    # "$" would trigger maths rendering.
    st.markdown(f"<div class='grid'>{''.join(html)}</div>".replace("$", "&#36;"), unsafe_allow_html=True)


def action(text):
    # "$" would trigger maths rendering; text is built from our own results only.
    st.markdown(f"<div class='action'><b>Recommended action</b><br>{text}</div>", unsafe_allow_html=True)


def layout(fig, title, height=340):
    fig.update_layout(title=dict(text=title, x=0.015, xref="container", y=0.97, yref="container", yanchor="top",
                                 font=dict(size=15, color=INK)),
                      height=height, margin=dict(l=10, r=10, t=78, b=10),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""),
                      font=dict(color=MUTED), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      barcornerradius=4)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def bars(x, series, title, fmt=None):
    colours = [NOW, SIM, ALT]
    fig = go.Figure([go.Bar(name=n, x=list(x), y=list(y), marker_color=colours[i % 3])
                     for i, (n, y) in enumerate(series.items())])
    if fmt:
        fig.update_yaxes(tickformat=fmt)
    return layout(fig, title)


def cash_lines(series, title):
    colours, dashes = [NOW, SIM, ALT], ["solid", "solid", "dash"]
    fig = go.Figure([go.Scatter(name=n, x=c.index, y=c.balance, line=dict(color=colours[i % 3], width=2.5,
                                                                          dash=dashes[i % 3]))
                     for i, (n, c) in enumerate(series.items())])
    fig.add_hline(y=0, line_dash="dot", line_color="#D92D20", annotation_text="Zero cash",
                  annotation_font_color="#B42318")
    fig.update_yaxes(title="Cash balance (₹)")
    fig.update_layout(hovermode="x unified")
    return layout(fig, title)


def chart(fig, key):
    with st.container(border=True):
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def full_comparison(runs: dict, key: str):
    """runs: name -> result; the first one is always the current business."""
    names = list(runs)
    base = runs[names[0]]
    table = scenarios.comparison(base["metrics"], {n: runs[n]["metrics"] for n in names[1:]})
    show = table.copy()
    for col in show.columns[2:]:
        if col.endswith("% change"):
            show[col] = show[col].map(lambda v: "n/a" if v != v else f"{v:+.1%}")
        else:
            diff = col.endswith("difference")
            show[col] = [(f"{v * 100:+.1f} pts" if diff else f"{v:.1%}") if u == "%" else inr(v)
                         for v, u in zip(table[col], table.unit)]
    st.dataframe(show.drop(columns="unit").rename(columns={"measure": "Measure"}), hide_index=True, width="stretch")
    m = {n: r["metrics"] for n, r in runs.items()}
    a, b = st.columns(2)
    with a:
        chart(bars(names, {"Revenue": [m[n]["revenue"] for n in names]}, "Revenue comparison (30 days)"), f"{key}r")
        chart(cash_lines({n: runs[n]["cash"] for n in names}, "Cash-flow comparison (60 days)"), f"{key}c")
    with b:
        chart(bars(names, {"Gross profit": [m[n]["gross_profit"] for n in names]},
                   "Gross profit comparison (30 days)"), f"{key}g")
        chart(bars(names, {"Stockout risk": [m[n]["stockout_risk"] for n in names]},
                   "Inventory risk comparison", ".0%"), f"{key}i")
