"""Tests for qostwin.eval.metrics on synthetic data with known answers (PRD milestone M1)."""

import numpy as np
import pytest
from scipy import stats

from qostwin.eval import (
    DEFAULT_TAUS,
    block_bootstrap_ci,
    central_interval,
    coverage,
    coverage_by_group,
    crps_from_quantiles,
    crps_from_samples,
    crps_gaussian,
    evaluate_quantile_forecast,
    mean_width,
    pinball_loss,
    pit_calibration_error,
    pit_from_quantiles,
    pit_histogram,
    pit_randomized_from_quantiles,
    quantile_weights,
    reliability_curve,
)

N = 20_000


@pytest.fixture
def gaussian_data():
    """Outcomes y ~ N(mu, 1) with a varying mean, so a correct forecaster must use mu."""
    rng = np.random.default_rng(0)
    mu = rng.uniform(-3, 3, size=N)
    y = mu + rng.standard_normal(N)
    return mu, y


def gaussian_quantiles(mu, sigma, taus=DEFAULT_TAUS):
    return mu[:, None] + sigma * stats.norm.ppf(taus)[None, :]


def test_calibrated_forecaster_has_nominal_coverage(gaussian_data):
    mu, y = gaussian_data
    q = gaussian_quantiles(mu, 1.0)
    for level in (0.8, 0.9, 0.95):
        lo, hi = central_interval(q, DEFAULT_TAUS, level)
        assert coverage(y, lo, hi) == pytest.approx(level, abs=0.01)


def test_overconfident_forecaster_undercovers(gaussian_data):
    mu, y = gaussian_data
    lo, hi = central_interval(gaussian_quantiles(mu, 0.5), DEFAULT_TAUS, 0.9)
    # A half-width interval covers P(|Z| < 0.5 * 1.645) = about 0.59.
    assert coverage(y, lo, hi) == pytest.approx(0.59, abs=0.02)


def test_mean_width_matches_gaussian_interval(gaussian_data):
    mu, _ = gaussian_data
    lo, hi = central_interval(gaussian_quantiles(mu, 1.0), DEFAULT_TAUS, 0.9)
    assert mean_width(lo, hi) == pytest.approx(2 * stats.norm.ppf(0.95))


def test_crps_of_point_forecast_equals_mae():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(500)
    point = rng.standard_normal(500)
    mae = np.abs(y - point)
    np.testing.assert_allclose(crps_from_samples(y, point[:, None]), mae)
    # A quantile forecast with every quantile equal to the point, on a grid symmetric about
    # 0.5, also reduces to the absolute error.
    q = np.repeat(point[:, None], DEFAULT_TAUS.size, axis=1)
    np.testing.assert_allclose(crps_from_quantiles(y, q, DEFAULT_TAUS), mae)


def test_crps_quantile_approximation_matches_closed_form(gaussian_data):
    mu, y = gaussian_data
    taus = np.linspace(0.005, 0.995, 199)
    approx = crps_from_quantiles(y, gaussian_quantiles(mu, 1.0, taus), taus).mean()
    exact = crps_gaussian(y, mu, np.ones_like(mu)).mean()
    assert approx == pytest.approx(exact, rel=0.02)


def test_crps_on_the_uneven_default_grid_matches_closed_form(gaussian_data):
    # The default grid is denser in the tails; equal weights would understate this by ~15%.
    mu, y = gaussian_data
    approx = crps_from_quantiles(y, gaussian_quantiles(mu, 1.0), DEFAULT_TAUS).mean()
    exact = crps_gaussian(y, mu, np.ones_like(mu)).mean()
    assert approx == pytest.approx(exact, rel=0.01)
    for sigma in (0.5, 2.0):
        approx = crps_from_quantiles(y, gaussian_quantiles(mu, sigma), DEFAULT_TAUS).mean()
        exact = crps_gaussian(y, mu, np.full_like(mu, sigma)).mean()
        assert approx == pytest.approx(exact, rel=0.01)


def test_quantile_weights_cover_the_unit_interval():
    w = quantile_weights(DEFAULT_TAUS)
    assert w.sum() == pytest.approx(1.0)
    assert w[0] == pytest.approx(0.0375) and w[6] == pytest.approx(0.1)
    np.testing.assert_allclose(w, w[::-1])


def test_randomised_pit_is_uniform_with_a_point_mass_at_the_upper_bound():
    # A correct forecast of a target that equals 1 with probability 0.8, else U(0, 1).
    rng = np.random.default_rng(3)
    n, p1 = 50_000, 0.8
    y = np.where(rng.uniform(size=n) < p1, 1.0, rng.uniform(size=n))
    q = np.tile(np.where(DEFAULT_TAUS <= 1 - p1, DEFAULT_TAUS / (1 - p1), 1.0), (n, 1))
    hist = pit_histogram(pit_randomized_from_quantiles(y, q, DEFAULT_TAUS, upper=1.0))
    np.testing.assert_allclose(hist, 1.0, atol=0.08)
    # Without the bound the PIT stops at the top grid level and the top bin is too light.
    light = pit_histogram(pit_randomized_from_quantiles(y, q, DEFAULT_TAUS))
    assert light[-1] < 0.85


def test_crps_samples_matches_closed_form():
    rng = np.random.default_rng(2)
    n, m = 2_000, 400
    mu = rng.uniform(-1, 1, n)
    y = mu + rng.standard_normal(n)
    samples = mu[:, None] + rng.standard_normal((n, m))
    exact = crps_gaussian(y, mu, np.ones(n)).mean()
    assert crps_from_samples(y, samples).mean() == pytest.approx(exact, rel=0.02)


def test_crps_prefers_calibrated_over_overconfident(gaussian_data):
    mu, y = gaussian_data
    good = crps_from_quantiles(y, gaussian_quantiles(mu, 1.0), DEFAULT_TAUS).mean()
    narrow = crps_from_quantiles(y, gaussian_quantiles(mu, 0.3), DEFAULT_TAUS).mean()
    wide = crps_from_quantiles(y, gaussian_quantiles(mu, 3.0), DEFAULT_TAUS).mean()
    assert good < narrow
    assert good < wide


def test_pinball_loss_known_values():
    y = np.array([1.0, 1.0])
    q = np.array([[0.0, 2.0], [0.0, 2.0]])
    taus = np.array([0.1, 0.9])
    # u = y - q: [1, -1]; rho_0.1(1) = 0.1, rho_0.9(-1) = 0.1.
    np.testing.assert_allclose(pinball_loss(y, q, taus), [[0.1, 0.1], [0.1, 0.1]])


def test_pit_uniform_for_calibrated_forecaster(gaussian_data):
    mu, y = gaussian_data
    taus = np.linspace(0.005, 0.995, 199)
    pit = pit_from_quantiles(y, gaussian_quantiles(mu, 1.0, taus), taus)
    hist = pit_histogram(pit, bins=10)
    np.testing.assert_allclose(hist, np.ones(10), atol=0.1)
    assert pit_calibration_error(pit) < 0.01


def test_pit_detects_overconfidence(gaussian_data):
    mu, y = gaussian_data
    taus = np.linspace(0.005, 0.995, 199)
    pit = pit_from_quantiles(y, gaussian_quantiles(mu, 0.5, taus), taus)
    hist = pit_histogram(pit, bins=10)
    # Over-confident forecasts give a U-shaped PIT histogram.
    assert hist[0] > 1.5 and hist[-1] > 1.5
    assert pit_calibration_error(pit) > 0.05


def test_reliability_curve_on_diagonal_when_calibrated(gaussian_data):
    mu, y = gaussian_data
    nominal, observed = reliability_curve(y, gaussian_quantiles(mu, 1.0), DEFAULT_TAUS)
    np.testing.assert_allclose(observed, nominal, atol=0.01)


def test_coverage_by_group_separates_conditions():
    y = np.array([0.0, 0.0, 5.0, 5.0])
    lo = np.full(4, -1.0)
    hi = np.full(4, 1.0)
    groups = np.array(["los", "los", "nlos", "nlos"])
    assert coverage_by_group(y, lo, hi, groups) == {"los": 1.0, "nlos": 0.0}


def test_central_interval_requires_levels_on_grid():
    with pytest.raises(ValueError):
        central_interval(np.zeros((3, DEFAULT_TAUS.size)), DEFAULT_TAUS, 0.5)


def test_block_bootstrap_contains_true_mean():
    rng = np.random.default_rng(3)
    # AR(1) series with mean 2: serially correlated like consecutive QoS windows.
    x = np.empty(5_000)
    x[0] = 0.0
    for t in range(1, x.size):
        x[t] = 0.8 * x[t - 1] + rng.standard_normal()
    x += 2.0
    mean, lo, hi = block_bootstrap_ci(x, block_len=50, n_boot=500)
    assert lo < 2.0 < hi
    assert lo < mean < hi


def test_evaluate_quantile_forecast_keys_and_values(gaussian_data):
    mu, y = gaussian_data
    out = evaluate_quantile_forecast(y, gaussian_quantiles(mu, 1.0))
    for key in (
        "crps",
        "pinball",
        "pit_calibration_error",
        "coverage_90",
        "width_90",
        "mae_median",
    ):
        assert key in out
    assert out["coverage_90"] == pytest.approx(0.9, abs=0.01)
    assert out["mae_median"] == pytest.approx(np.sqrt(2 / np.pi), rel=0.02)


def test_shape_errors_are_raised():
    with pytest.raises(ValueError):
        pinball_loss(np.zeros(3), np.zeros((3, 2)), np.array([0.1, 0.5, 0.9]))
    with pytest.raises(ValueError):
        pinball_loss(np.zeros(3), np.zeros((3, 2)), np.array([0.9, 0.1]))


# --- CDF reconstruction, tail exceedance, event forecasts (reviewer comment 6) ------------


def test_cdf_from_quantiles_interpolates_and_has_the_stated_tails():
    from qostwin.eval.metrics import cdf_from_quantiles

    taus = np.array([0.1, 0.5, 0.9])
    q = np.array([[10.0, 20.0, 40.0]])
    at = lambda x, **kw: cdf_from_quantiles(q, taus, x, **kw)[0]  # noqa: E731
    assert at(20.0) == pytest.approx(0.5)
    assert at(15.0) == pytest.approx(0.3)  # halfway between 0.1 and 0.5
    assert at(5.0, lower=0.0) == pytest.approx(0.05)  # linear from 0 at the lower bound
    assert at(-1.0, lower=0.0) == 0.0
    assert at(50.0, upper=60.0) == pytest.approx(0.95)  # linear to 1 at the upper bound
    # exponential tail through the two highest quantiles: b = 20 / ln(0.5 / 0.1)
    b = 20.0 / np.log(5.0)
    assert at(60.0) == pytest.approx(1 - 0.1 * np.exp(-20.0 / b))
    # the tail reproduces the 0.5 level it was fitted through, extended backwards
    assert 1 - 0.1 * np.exp(-(20.0 - 40.0) / b) == pytest.approx(0.5)


def test_cdf_from_quantiles_handles_a_point_mass_at_the_upper_bound():
    from qostwin.eval.metrics import cdf_from_quantiles

    taus = np.array([0.1, 0.5, 0.9])
    q = np.array([[0.8, 1.0, 1.0], [0.2, 0.6, 0.9]])
    out = cdf_from_quantiles(q, taus, np.array([0.99, 0.95]), lower=0.0, upper=1.0)
    assert out[0] == pytest.approx(0.1 + 0.4 * 0.19 / 0.2)
    assert out[1] == pytest.approx(0.9 + 0.1 * 0.05 / 0.1)
    assert cdf_from_quantiles(q[:1], taus, 1.0, lower=0.0, upper=1.0)[0] == 1.0


def test_exceedance_rate_and_event_scores():
    from qostwin.eval.metrics import event_forecast_scores, exceedance_rate

    taus = np.array([0.5, 0.975])
    q = np.tile([0.0, 1.96], (4, 1))
    assert exceedance_rate(np.array([0.0, 2.0, 3.0, 1.0]), q, taus, 0.975) == 0.5
    with pytest.raises(ValueError):
        exceedance_rate(np.zeros(4), q, taus, 0.99)
    s = event_forecast_scores(np.array([0.0, 1.0, 0.5, 0.5]), np.array([0, 1, 1, 0]))
    assert s["brier"] == pytest.approx(0.125)
    assert s["base_rate"] == 0.5 and s["mean_p"] == 0.5


# --- p-values and multiple-comparison corrections (reviewer comment 11) -------------------


def test_bootstrap_means_reproduce_the_interval_function():
    from qostwin.eval.metrics import stratified_block_bootstrap_ci, stratified_block_bootstrap_means

    rng = np.random.default_rng(0)
    series = [rng.normal(size=120), rng.normal(size=90)]
    mean, boot = stratified_block_bootstrap_means(series, 10, 500, seed=3)
    m2, lo, hi = stratified_block_bootstrap_ci(series, 10, 500, seed=3)
    assert mean == m2
    assert (lo, hi) == tuple(np.quantile(boot, [0.025, 0.975]))


def test_bootstrap_pvalue_by_hand():
    from qostwin.eval.metrics import bootstrap_pvalue

    assert bootstrap_pvalue(np.array([1.0, 2.0, 3.0, -1.0])) == pytest.approx(0.5)
    assert bootstrap_pvalue(np.ones(100)) == pytest.approx(0.01)  # floored at 1 / n_boot
    assert bootstrap_pvalue(np.array([-1.0, 1.0])) == 1.0


def test_holm_and_bh_by_hand():
    from qostwin.eval.metrics import bh_adjust, holm_adjust

    p = np.array([0.01, 0.04, 0.03, 0.005])
    # Holm: sorted 0.005, 0.01, 0.03, 0.04 times 4, 3, 2, 1 -> 0.02, 0.03, 0.06, 0.06 (monotone)
    np.testing.assert_allclose(holm_adjust(p), [0.03, 0.06, 0.06, 0.02])
    # BH: sorted p * 4 / rank -> 0.02, 0.02, 0.04, 0.04 (monotone from the top)
    np.testing.assert_allclose(bh_adjust(p), [0.02, 0.04, 0.04, 0.02])
