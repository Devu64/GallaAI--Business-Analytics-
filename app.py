import streamlit as st
import ui

st.set_page_config(page_title="GallaAI", page_icon="assets/icon.svg", layout="wide")
ui.style()
st.logo("assets/logo.svg", icon_image="assets/icon.svg", size="large")


def page(name, title, icon, **kwargs):
    return st.Page(f"views/{name}.py", title=title, icon=f":material/{icon}:", **kwargs)


pages = [page("overview", "Executive Overview", "dashboard", default=True),
         page("today", "Today's Decisions", "task_alt"),
         page("forecast", "Demand Forecast", "trending_up"),
         page("inventory", "Inventory Intelligence", "inventory_2"),
         page("cash", "Cash Flow Intelligence", "account_balance_wallet"),
         page("customers", "Customer Intelligence", "groups"),
         page("simulator", "Scenario Simulator", "tune"),
         page("proof", "Performance / Proof", "verified"),
         page("assistant", "GallaAI Assistant", "forum")]
current = st.navigation(pages)
ui.sidebar_footer()
current.run()
