"""Tests for the two-part PDR forecaster and its scores (SYNTHETIC data, made-up values)."""

import numpy as np
import pandas as pd
import pytest

from qostwin.eval import DEFAULT_TAUS, brier_score, expected_calibration_error
from qostwin.experiments.e1 import two_part_scores

pytest.importorskip("lightgbm")
from qostwin.models.two_part import TwoPartPDR, combine_quantiles  # noqa: E402


def test_brier_score_and_calibration_error_by_hand():
    p = np.array([0.0, 0.5, 1.0, 1.0])
    event = np.array([0, 1, 1, 0])
    assert brier_score(p, event) == pytest.approx((0 + 0.25 + 0 + 1) / 4)
    # Bins: {0.0} forecast 0, observed 0; {0.5} forecast 0.5, observed 1; {1.0, 1.0} forecast 1,
    # observed 0.5. ECE = 1/4 * 0 + 1/4 * 0.5 + 2/4 * 0.5.
    assert expected_calibration_error(p, event) == pytest.approx(0.375)


def test_calibration_error_is_small_for_calibrated_probabilities():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=50000)
    event = rng.uniform(size=p.size) < p
    assert expected_calibration_error(p, event) < 0.01


def test_combine_quantiles_puts_the_upper_levels_at_one():
    taus = np.array([0.25, 0.5, 0.75])
    q_drop = np.array([[0.2, 0.4, 0.6]])
    # p1 = 0.5: levels below 0.5 map to G at tau / 0.5; levels from 0.5 up are 1.
    out = combine_quantiles(np.array([0.5]), q_drop, taus, np.array([0.125, 0.25, 0.375, 0.5, 0.9]))
    np.testing.assert_allclose(out, [[0.2, 0.4, 0.6, 1.0, 1.0]])
    # p1 = 0: the mixture is G itself.
    np.testing.assert_allclose(combine_quantiles(np.array([0.0]), q_drop, taus, taus), q_drop)


def test_combine_quantiles_matches_the_mixture_cdf():
    """Check the combined quantiles against the CDF F(y) = (1 - p1) y for G uniform on [0, 1)."""
    taus = DEFAULT_TAUS
    p1 = np.array([0.3, 0.7])
    q_drop = np.tile(taus, (2, 1))  # G = uniform: its tau-quantile is tau
    out = combine_quantiles(p1, q_drop, taus, taus)
    for i, p in enumerate(p1):
        inside = (taus < 1 - p) & (taus / (1 - p) >= taus[0]) & (taus / (1 - p) <= taus[-1])
        np.testing.assert_allclose(out[i, inside], taus[inside] / (1 - p))
        assert (out[i, taus >= 1 - p] == 1).all()


def synthetic_pdr(n, seed):
    """One feature x in [0, 1]: P(PDR = 1) = 1 - x; given a loss, PDR ~ uniform(0.5 - x/2, 1)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=n)
    full = rng.uniform(size=n) > x
    drop = rng.uniform(0.5 - x / 2, 1.0)
    return pd.DataFrame({"x": x, "noise": rng.normal(size=n)}), np.where(full, 1.0, drop), x


def test_two_part_model_recovers_both_parts():
    X, y, _ = synthetic_pdr(6000, 1)
    X_cal, y_cal, _ = synthetic_pdr(3000, 2)
    X_te, y_te, x_te = synthetic_pdr(6000, 3)
    model = TwoPartPDR(params={"n_estimators": 200}, seed=0)
    model.fit(X, y)
    model.fit_calibration(X_cal, y_cal)
    for calibrated in (False, True):
        p1, q_drop = model.predict_parts(X_te, calibrated)
        scores = two_part_scores(p1, q_drop, y_te, DEFAULT_TAUS)
        assert np.mean(np.abs(p1 - (1 - x_te))) < 0.1
        assert scores["ece_p1"] < 0.05
    # Raw LightGBM quantiles under-cover here (about 0.80 with this little data); split CQR on
    # the cal rows with a loss brings the drop interval back to its nominal level.
    assert scores["coverage_90_drop"] == pytest.approx(0.9, abs=0.03)
    q = model.predict_quantiles(X_te, DEFAULT_TAUS, calibrated=True)
    assert q.shape == (len(X_te), len(DEFAULT_TAUS))
    assert q.min() >= 0 and q.max() <= 1
    assert (np.diff(q, axis=1) >= 0).all()


def test_two_part_scores_without_losses_skip_the_drop_part():
    out = two_part_scores(
        np.full(3, 0.9), np.zeros((3, len(DEFAULT_TAUS))), np.ones(3), DEFAULT_TAUS
    )
    assert out["n_drop"] == 0 and "coverage_90_drop" not in out
    assert out["brier_p1"] == pytest.approx(0.01)
