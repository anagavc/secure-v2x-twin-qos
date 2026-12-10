"""Group-conditional (Mondrian) calibration and decision-time regimes (round-2 comment 6)."""

import numpy as np
import pandas as pd

from qostwin.calib.conformal import (
    MondrianCalibration,
    SplitCQR,
    forecast_regimes,
    weak_gain_threshold,
)
from qostwin.experiments.e1 import calibrate, regime_masks

TAUS = np.array([0.05, 0.5, 0.95])


def _data(n, rng):
    """Two groups: the forecast is right for 'a' and three times too narrow for 'b'."""
    g = np.where(rng.random(n) < 0.7, "a", "b")
    y = rng.normal(0, np.where(g == "a", 1.0, 3.0))
    q = np.stack([np.full(n, -1.645), np.zeros(n), np.full(n, 1.645)], axis=1)
    return q, y, g


def _cov(q, y):
    return float(np.mean((y >= q[:, 0]) & (y <= q[:, 2])))


def test_mondrian_split_covers_each_group_where_pooled_does_not():
    rng = np.random.default_rng(0)
    q_cal, y_cal, g_cal = _data(4000, rng)
    q, y, g = _data(20000, rng)
    pooled = SplitCQR(TAUS).fit(q_cal, y_cal).transform(q)
    mond = MondrianCalibration(TAUS).fit(q_cal, y_cal, g_cal).transform(q, g)
    assert abs(_cov(pooled, y) - 0.9) < 0.02  # pooled is right on average ...
    assert _cov(pooled[g == "b"], y[g == "b"]) < 0.85  # ... but not for the hard group
    for grp in ("a", "b"):
        assert abs(_cov(mond[g == grp], y[g == grp]) - 0.9) < 0.02


def test_mondrian_small_group_falls_back_to_pooled():
    rng = np.random.default_rng(1)
    q_cal, y_cal, _ = _data(500, rng)
    g_cal = np.array(["a"] * 490 + ["c"] * 10)
    mc = MondrianCalibration(TAUS, min_n=50).fit(q_cal, y_cal, g_cal)
    assert "c" not in mc.by_group
    q = q_cal[:5]
    np.testing.assert_allclose(mc.transform(q, np.array(["c"] * 5)), mc.pooled.transform(q))


def test_mondrian_aci_runs_per_group_and_keeps_shape():
    rng = np.random.default_rng(2)
    q_cal, y_cal, g_cal = _data(1000, rng)
    q, y, g = _data(600, rng)
    te = pd.DataFrame({"t": np.repeat(np.arange(300), 2), "run_id": "r0"})
    out = calibrate("mondrian_aci", q_cal, y_cal, q, y, te, TAUS, 1, 0.01, g_cal, g)
    assert out.shape == q.shape and np.all(np.diff(out, axis=1) >= 0)
    assert abs(_cov(out[g == "b"], y[g == "b"]) - 0.9) < 0.06


def test_forecast_regimes_use_only_decision_time_inputs():
    f = pd.DataFrame(
        {
            "twin_rt_best_gain_db": [-90.0, -130.0, np.nan, -90.0],
            "twin_rt_n_bs_with_path": [3, 2, 0, 3],
            "hist_pdr_last": [1.0, 1.0, 1.0, 0.05],
        }
    )
    assert list(forecast_regimes(f, -120.0)) == ["normal", "weak", "outage", "outage"]
    assert weak_gain_threshold(f, 0.0) == -130.0


def test_regime_masks_split_rows_by_outcome_and_forecast():
    te = pd.DataFrame(
        {"y_pdr": [1.0, 0.5, 0.0, np.nan], "target_no_path": [False, False, False, True]}
    )
    m = regime_masks(te, np.array(["normal", "weak", "outage", "outage"]))
    assert list(m["regime_normal@main"]) == [True, False, False, False]
    assert list(m["regime_degraded@main"]) == [False, True, False, False]
    assert list(m["regime_outage@main"]) == [False, False, True, False]
    assert m["forecast_outage@main"].sum() == 2
