"""Runs every page headlessly and drives the hackathon demo."""
import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["overview", "today", "forecast", "inventory", "cash", "customers", "simulator", "proof", "assistant"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.switch_page(f"views/{page}.py").run()
    assert not at.exception, at.exception


def test_demo_flow_and_reset():
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.switch_page("views/simulator.py").run()
    start = at.slider(key="s_budget").value
    at.slider(key="s_growth").set_value(20).run()
    at.slider(key="s_delay").set_value(15).run()
    at.slider(key="s_price").set_value(20).run()
    at.slider(key="s_budget").set_value(start + 600_000).run()
    assert not at.exception, at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["First negative date"] != "None in 60 days"
    at.slider(key="s_budget").set_value(0).run()
    assert not at.exception, at.exception
    next(b for b in at.button if "Reset all" in b.label).click().run()
    assert at.slider(key="s_growth").value == 0 and at.slider(key="s_budget").value == start
