import pandas as pd
import pytest
from core import customers, data, forecasting, inventory, proof, scenarios as S


@pytest.fixture(scope="module")
def base():
    d = data.generate()
    bt = forecasting.backtest(d.sales)
    return S.make_baseline(d, forecasting.Forecaster(d.sales), bt["residual_std"])


def test_data_reproducible():
    pd.testing.assert_frame_equal(data.generate().sales, data.generate().sales)


def test_forecast_beats_average_and_has_no_future_leak():
    d = data.generate()
    bt = forecasting.backtest(d.sales)
    assert bt["wape"] < bt["wape_naive"]
    changed = d.sales.copy()
    cut = changed.date.max() - pd.Timedelta(days=30)
    changed.loc[changed.date > cut, "units"] *= 9          # changing the future...
    other = forecasting.backtest(changed)
    pd.testing.assert_frame_equal(bt["predicted"], other["predicted"])   # ...changes no prediction


def test_scenarios_leave_data_unchanged_and_repeat(base):
    d = base.data
    before = [x.copy() for x in (d.products, d.sales, d.invoices, d.stock)]
    first = S.run(base, growth=.2, delay=15, price_increase=.1)["metrics"]
    for old, new in zip(before, (d.products, d.sales, d.invoices, d.stock)):
        pd.testing.assert_frame_equal(old, new)
    assert S.run(base, growth=.2, delay=15, price_increase=.1)["metrics"] == first


def test_growth(base):
    now, up = S.run(base, budget=None), S.run(base, growth=.2, budget=None)
    assert up["metrics"]["units_demanded"] == pytest.approx(now["metrics"]["units_demanded"] * 1.2)
    assert up["metrics"]["purchase_cost"] > now["metrics"]["purchase_cost"]
    assert S.run(base, growth=.2)["metrics"]["stockout_risk"] > S.run(base)["metrics"]["stockout_risk"]


def test_delay(base):
    now, late = S.run(base), S.run(base, delay=15)
    assert now["first_negative"] is None and late["first_negative"] is not None
    assert late["metrics"]["revenue"] == now["metrics"]["revenue"]
    assert (late["cash"].balance <= now["cash"].balance + 1e-6).all()
    assert S.delay_contributors(now, late).cash_missing.sum() > 0


@pytest.mark.parametrize("pct", [0, .05, .1, .2])
def test_price_never_below_cost(base, pct):
    t = S.price_impact(S.run(base), S.run(base, price_increase=pct))
    assert (t.recommended_price >= t.new_cost).all()
    assert (t.profit_lost >= -1e-9).all()


@pytest.mark.parametrize("share", [0, .3, .7, 1.0, 1.6])
def test_budget_respected(base, share):
    budget = base.budget * share
    plan = S.run(base, budget=budget)["plan"]
    assert plan.spend.sum() <= budget + 1
    assert (plan.buy_cases <= plan.required_cases).all() and (plan.buy_cases >= 0).all()


def test_more_budget_never_raises_risk_much(base):
    risk = [S.run(base, budget=base.budget * s)["metrics"]["stockout_risk"] for s in (.5, .8, 1.0, 1.2)]
    assert all(b <= a + .01 for a, b in zip(risk, risk[1:]))


def test_expiry_fefo():
    assert inventory.expiry_units([(100, 10)], rate=5) == 50
    assert inventory.expiry_units([(30, 10), (100, 100)], rate=5) == 0


def test_customers_and_proof():
    d = data.generate()
    table, auc = customers.analyse(d.invoices)
    assert 0.5 < auc <= 1 and table.late_risk.between(0, 1).all()
    res, _, info = proof.simulate(d)
    for r in res.values():
        assert r["Units sold"] > 0 and r["Purchases"] >= 0
    assert (res["Traditional"]["Units sold"] + res["Traditional"]["Units of lost sales"]
            == res["GallaAI"]["Units sold"] + res["GallaAI"]["Units of lost sales"])
