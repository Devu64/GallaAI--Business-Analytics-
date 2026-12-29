"""Figures recorded before the assistant was added must still be produced."""
import json
from pathlib import Path

import pytest

from core import data, forecasting, proof, scenarios as S


def test_calculations_unchanged():
    want = json.loads((Path(__file__).parent / "golden.json").read_text())
    d = data.generate()
    bt = forecasting.backtest(d.sales)
    base = S.make_baseline(d, forecasting.Forecaster(d.sales), bt["residual_std"])
    cases = [{}, {"growth": .2}, {"delay": 15}, {"price_increase": .05}, {"budget": 6480000}]
    # Loose tolerance: XGBoost can differ very slightly between computers.
    for i, kwargs in enumerate(cases):
        got = S.run(base, **kwargs)["metrics"]
        for key, value in want[str(i)].items():
            assert got[key] == pytest.approx(value, rel=0.02, abs=0.02), (i, key)
    assert bt["wape"] == pytest.approx(want["wape"], rel=0.02)
    assert base.forecast.values.sum() == pytest.approx(want["fc"], rel=0.01)
    for method, values in proof.simulate(d)[0].items():
        for key, value in values.items():
            assert value == pytest.approx(want["proof"][method][key], rel=0.05, abs=50), (method, key)
