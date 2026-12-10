"""Tests for the calibration layers and the randomised PIT (PRD milestone M3)."""

import numpy as np
import pytest
from scipy import stats

from qostwin.calib.conformal import (
    AdaptiveCQR,
    IsotonicRecalibration,
    SplitCQR,
    conformal_quantile,
)
from qostwin.eval import (
    DEFAULT_TAUS,
    central_interval,
    coverage,
    pit_calibration_error,
    pit_from_quantiles,
    pit_randomized_from_quantiles,
)

pytest.importorskip("sklearn")


def gaussian_quantiles(mu, sigma, taus=DEFAULT_TAUS):
    return mu[:, None] + sigma * stats.norm.ppf(taus)[None, :]


def overconfident(n, seed, believed_sd=0.5):
    """Outcomes with noise sd 1; the forecaster believes the sd is ``believed_sd``."""
    rng = np.random.default_rng(seed)
    mu = rng.uniform(-3, 3, n)
    y = mu + rng.standard_normal(n)
    return gaussian_quantiles(mu, believed_sd), y


def test_conformal_quantile_uses_the_finite_sample_rank():
    scores = np.arange(1.0, 10.0)  # n = 9
    assert conformal_quantile(scores, 0.1) == 9.0  # ceil(10 * 0.9) = 9th smallest
    assert conformal_quantile(scores, 0.5) == 5.0  # ceil(10 * 0.5) = 5th smallest
    assert conformal_quantile(scores, 0.01) == 9.0  # rank beyond n: largest score


def test_split_cqr_restores_nominal_coverage():
    q_cal, y_cal = overconfident(4000, 0)
    q_te, y_te = overconfident(20000, 1)
    assert coverage(y_te, *central_interval(q_te, DEFAULT_TAUS, 0.9)) < 0.7
    q_cal_new = SplitCQR(DEFAULT_TAUS).fit(q_cal, y_cal).transform(q_te)
    for level in (0.8, 0.9, 0.95):
        cov = coverage(y_te, *central_interval(q_cal_new, DEFAULT_TAUS, level))
        assert cov == pytest.approx(level, abs=0.015)


def test_split_cqr_rejects_an_asymmetric_grid():
    with pytest.raises(ValueError):
        SplitCQR(np.array([0.1, 0.5, 0.8]))


def test_aci_tracks_a_shift_that_split_cqr_misses():
    """PRD M3 check: noise doubles halfway through the test stream. Split CQR, fitted before the
    shift, under-covers; ACI stays within 2 points of the 90% target."""
    q_cal, y_cal = overconfident(2000, 2)
    n = 6000
    rng = np.random.default_rng(3)
    mu = rng.uniform(-3, 3, n)
    noise = np.where(np.arange(n) < n // 2, 1.0, 2.0)
    y = mu + noise * rng.standard_normal(n)
    q = gaussian_quantiles(mu, 0.5)
    t = np.arange(n)

    split = SplitCQR(DEFAULT_TAUS).fit(q_cal, y_cal).transform(q)
    aci = AdaptiveCQR(DEFAULT_TAUS, gamma=0.005).fit(q_cal, y_cal).transform_stream(q, y, t, h=1)
    cov_split = coverage(y, *central_interval(split, DEFAULT_TAUS, 0.9))
    cov_aci = coverage(y, *central_interval(aci, DEFAULT_TAUS, 0.9))
    assert cov_split < 0.85
    assert cov_aci == pytest.approx(0.9, abs=0.02)


def test_aci_uses_outcomes_only_after_they_are_revealed():
    """The target of a forecast made at second t for horizon h is the window ending at t + h, so
    it is known from decision time t + h on (the history features at t include second t itself).
    Changing that outcome must not change any forecast made before then."""
    q_cal, y_cal = overconfident(500, 4)
    q, y = overconfident(50, 5)
    t = np.arange(50)
    aci = AdaptiveCQR(DEFAULT_TAUS, gamma=0.05).fit(q_cal, y_cal)
    base = aci.transform_stream(q, y, t, h=3)
    y2 = y.copy()
    y2[20] += 100.0  # target second 23, so usable from decision time 23
    changed = aci.transform_stream(q, y2, t, h=3)
    np.testing.assert_allclose(base[:23], changed[:23])
    assert not np.allclose(base[23:], changed[23:])


def test_aci_streams_are_independent():
    q_cal, y_cal = overconfident(500, 6)
    q, y = overconfident(100, 7)
    t = np.tile(np.arange(50), 2)
    stream = np.repeat([0, 1], 50)
    aci = AdaptiveCQR(DEFAULT_TAUS, gamma=0.05).fit(q_cal, y_cal)
    both = aci.transform_stream(q, y, t, h=1, stream=stream)
    first = aci.transform_stream(q[:50], y[:50], t[:50], h=1)
    np.testing.assert_allclose(both[:50], first)


def test_isotonic_recalibration_fixes_an_overconfident_forecaster():
    # Mildly over-confident: isotonic recalibration can only move within the quantile grid, so
    # it cannot widen a forecast whose 2.5% quantile is already above the true 10% quantile.
    q_cal, y_cal = overconfident(4000, 8, believed_sd=0.75)
    q_te, y_te = overconfident(20000, 9, believed_sd=0.75)
    before = pit_calibration_error(pit_from_quantiles(y_te, q_te, DEFAULT_TAUS))
    q_new = IsotonicRecalibration(DEFAULT_TAUS).fit(q_cal, y_cal).transform(q_te)
    after = pit_calibration_error(pit_from_quantiles(y_te, q_new, DEFAULT_TAUS))
    assert after < before / 3
    cov = coverage(y_te, *central_interval(q_new, DEFAULT_TAUS, 0.8))
    assert cov == pytest.approx(0.8, abs=0.03)


def test_randomized_pit_is_uniform_with_a_point_mass_at_one():
    """Like PDR: y = 1 with probability 0.8, else uniform on [0, 1). A perfect forecast has
    quantile tau / 0.2 for tau <= 0.2 and 1 above. The plain PIT is far from uniform; the
    randomised one is uniform."""
    rng = np.random.default_rng(10)
    n = 20000
    y = np.where(rng.uniform(size=n) < 0.8, 1.0, rng.uniform(size=n))
    row = np.where(DEFAULT_TAUS <= 0.2, DEFAULT_TAUS / 0.2, 1.0)
    q = np.repeat(row[None, :], n, axis=0)
    plain = pit_calibration_error(pit_from_quantiles(y, q, DEFAULT_TAUS))
    randomized = pit_calibration_error(pit_randomized_from_quantiles(y, q, DEFAULT_TAUS))
    assert plain > 0.2
    # The grid stops at 0.975, so the randomised PIT cannot be perfectly uniform near 1.
    assert randomized < 0.03
