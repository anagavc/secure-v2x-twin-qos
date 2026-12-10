"""Tests for the E1 forecasters on synthetic data with known answers (PRD milestone M2)."""

import importlib.util

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from qostwin.baselines.persistence import Persistence
from qostwin.eval import DEFAULT_TAUS, central_interval, coverage
from qostwin.models.base import finalize_quantiles
from qostwin.models.mixture import mixture_quantiles

needs_lightgbm = pytest.mark.skipif(
    importlib.util.find_spec("lightgbm") is None, reason="needs the ml extra (lightgbm)"
)
needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs the ml extra (torch)"
)


def heteroscedastic(n, seed):
    """y = 2 x + noise whose spread grows with |x|, so a good model must vary its width."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, size=n)
    y = 2 * x + (0.2 + 0.5 * np.abs(x)) * rng.standard_normal(n)
    return pd.DataFrame({"x": x, "noise": rng.standard_normal(n)}), y


@pytest.fixture(scope="module")
def data():
    X_tr, y_tr = heteroscedastic(3000, 0)
    X_val, y_val = heteroscedastic(800, 1)
    X_te, y_te = heteroscedastic(3000, 2)
    return X_tr, y_tr, X_val, y_val, X_te, y_te


def test_finalize_quantiles_sorts_and_clips():
    q = np.array([[0.9, 0.2, 1.4], [-0.1, 0.5, 0.4]])
    out = finalize_quantiles(q, 0.0, 1.0)
    np.testing.assert_allclose(out, [[0.2, 0.9, 1.0], [0.0, 0.4, 0.5]])


def test_persistence_uses_the_window_and_falls_back_to_training_marginal():
    X = pd.DataFrame({"lag_0": [1.0, np.nan], "lag_1": [0.0, np.nan], "lag_2": [0.5, np.nan]})
    model = Persistence(["lag_0", "lag_1", "lag_2"])
    model.fit(None, np.array([0.0, 10.0]))
    q = model.predict_quantiles(X, np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(q[0], [0.0, 0.5, 1.0])
    np.testing.assert_allclose(q[1], [0.0, 5.0, 10.0])


def test_persistence_converts_lag_units():
    X = pd.DataFrame({"lag_0": [0.010], "lag_1": [0.020]})  # seconds
    model = Persistence(["lag_0", "lag_1"], scale=1000.0)  # target in ms
    model.fit(None, np.array([10.0]))
    np.testing.assert_allclose(model.predict_quantiles(X, np.array([0.0, 1.0])), [[10.0, 20.0]])


@needs_lightgbm
def test_lgbm_quantile_reaches_nominal_coverage(data):
    from qostwin.models.lgbm_quantile import LGBMQuantile

    X_tr, y_tr, X_val, y_val, X_te, y_te = data
    model = LGBMQuantile(params={"n_estimators": 200})
    model.fit(X_tr, y_tr, X_val, y_val)
    q = finalize_quantiles(model.predict_quantiles(X_te, DEFAULT_TAUS))
    assert q.shape == (len(X_te), DEFAULT_TAUS.size)
    lo, hi = central_interval(q, DEFAULT_TAUS, 0.9)
    # Raw quantile boosting is known to under-cover somewhat (one reason the calibration
    # layers exist), so only a loose band is required here.
    assert 0.8 <= coverage(y_te, lo, hi) <= 0.95
    # The interval must widen where the noise is larger.
    x = X_te["x"].to_numpy()
    assert (hi - lo)[np.abs(x) > 1.5].mean() > 2 * (hi - lo)[np.abs(x) < 0.5].mean()
    with pytest.raises(ValueError):
        model.predict_quantiles(X_te, np.array([0.5]))


@needs_torch
def test_stenhammar_mlp_learns_mean_and_spread(data):
    from qostwin.baselines.stenhammar_mlp import StenhammarMLP

    X_tr, y_tr, X_val, y_val, X_te, y_te = data
    model = StenhammarMLP(max_epochs=30, patience=5, batch_size=64)
    model.fit(X_tr, y_tr, X_val, y_val)
    mean, std = model.predict_mean_std(X_te)
    assert np.sqrt(np.mean((mean - 2 * X_te["x"]) ** 2)) < 0.3
    # The predicted spread should be larger where the true noise is larger.
    assert std[np.abs(X_te["x"]) > 1.5].mean() > std[np.abs(X_te["x"]) < 0.5].mean()
    q = model.predict_quantiles(X_te, DEFAULT_TAUS)
    assert coverage(y_te, *central_interval(q, DEFAULT_TAUS, 0.9)) == pytest.approx(0.9, abs=0.06)


def test_mixture_quantiles_match_scipy_for_one_component():
    mu, sigma = np.array([[1.0], [-2.0]]), np.array([[0.5], [2.0]])
    q = mixture_quantiles(np.ones((2, 1)), mu, sigma, DEFAULT_TAUS)
    expected = mu + sigma * stats.norm.ppf(DEFAULT_TAUS)[None, :]
    np.testing.assert_allclose(q, expected, atol=1e-6)


def test_mixture_quantiles_of_two_point_like_components():
    # Half the mass near 0, half near 10: the 25% quantile is near 0 and the 75% near 10.
    w = np.array([[0.5, 0.5]])
    q = mixture_quantiles(w, np.array([[0.0, 10.0]]), np.array([[0.01, 0.01]]), [0.25, 0.75])
    np.testing.assert_allclose(q, [[0.0, 10.0]], atol=0.05)


@needs_torch
def test_mdn_fits_a_two_valued_target():
    """Like PDR: most targets are exactly 1, some are low. The MDN must cover both."""
    from qostwin.models.mdn import MDN

    rng = np.random.default_rng(3)
    n = 3000
    x = rng.uniform(0, 1, size=n)
    low = rng.uniform(size=n) < x * 0.5
    y = np.where(low, rng.uniform(0, 0.3, size=n), 1.0)
    X = pd.DataFrame({"x": x})
    model = MDN(max_epochs=40, patience=8, batch_size=64)
    model.fit(X[:2400], y[:2400], X[2400:], y[2400:])
    q = finalize_quantiles(model.predict_quantiles(X, DEFAULT_TAUS), 0.0, 1.0)
    assert q.shape == (n, DEFAULT_TAUS.size)
    # Median is 1 where low targets are rare, and the lower tail drops where they are common.
    assert np.median(q[x < 0.2, DEFAULT_TAUS.tolist().index(0.5)]) == pytest.approx(1.0, abs=0.05)
    assert q[x > 0.8, 0].mean() < 0.5


@needs_torch
def test_mlp_quantile_reaches_nominal_coverage(data):
    from qostwin.models.mlp_quantile import MLPQuantile

    X_tr, y_tr, X_val, y_val, X_te, y_te = data
    model = MLPQuantile(max_epochs=60, patience=8)
    model.fit(X_tr, y_tr, X_val, y_val)
    q = model.predict_quantiles(X_te, DEFAULT_TAUS)
    assert (np.diff(q, axis=1) >= 0).all()
    assert coverage(y_te, *central_interval(q, DEFAULT_TAUS, 0.9)) == pytest.approx(0.9, abs=0.06)
    lo, hi = central_interval(q, DEFAULT_TAUS, 0.9)
    wide = np.abs(X_te["x"]) > 1.5
    assert (hi - lo)[wide].mean() > (hi - lo)[~wide].mean()


@needs_torch
def test_pinball_loss_torch_matches_numpy():
    import torch

    from qostwin.eval.metrics import pinball_loss
    from qostwin.models.mlp_quantile import pinball_loss_torch

    rng = np.random.default_rng(4)
    y, q = rng.normal(size=50), np.sort(rng.normal(size=(50, DEFAULT_TAUS.size)), axis=1)
    got = pinball_loss_torch(torch.tensor(q), torch.tensor(y), torch.tensor(DEFAULT_TAUS))
    expected = pinball_loss(y, q, DEFAULT_TAUS).sum(axis=1).mean()
    assert float(got) == pytest.approx(float(expected))


def test_pool_mixtures_averages_the_members():
    from qostwin.models.ensemble import pool_mixtures

    a = (np.ones((2, 1)), np.zeros((2, 1)), np.ones((2, 1)))
    b = (np.ones((2, 1)), np.full((2, 1), 4.0), np.ones((2, 1)))
    w, mu, sigma = pool_mixtures([a, b])
    np.testing.assert_allclose(w, 0.5)
    np.testing.assert_allclose(mu, [[0.0, 4.0], [0.0, 4.0]])
    # Two equally weighted members at 0 and 4: the median of the pooled mixture is 2.
    np.testing.assert_allclose(mixture_quantiles(w, mu, sigma, [0.5]), 2.0, atol=1e-6)


@needs_torch
def test_mdn_ensemble_is_wider_than_one_member(data):
    from qostwin.models.ensemble import MDNEnsemble

    X_tr, y_tr, X_val, y_val, X_te, _ = data
    ens = MDNEnsemble(n_members=3, max_epochs=15, patience=5)
    ens.fit(X_tr, y_tr, X_val, y_val)
    w, _, _ = ens.predict_mixture(X_te)
    assert w.shape[1] == 3 * 3 and np.allclose(w.sum(axis=1), 1.0)
    q_ens = ens.predict_quantiles(X_te, DEFAULT_TAUS)
    q_one = ens.members[0].predict_quantiles(X_te, DEFAULT_TAUS)
    width = lambda q: np.mean(np.subtract(*central_interval(q, DEFAULT_TAUS, 0.9)[::-1]))  # noqa: E731
    assert width(q_ens) >= 0.95 * width(q_one)


def channel_data(n, seed, noise_db=3.0):
    """Ray-traced gain g; measured target-time gain = g + noise; PDR = logistic(measured gain)."""
    from qostwin.baselines.twin_point import logistic_curve

    rng = np.random.default_rng(seed)
    g = rng.uniform(-120, -80, n)
    measured = g + noise_db * rng.standard_normal(n)
    # Given the measured gain, PDR is exactly the curve: all uncertainty is in the channel.
    pdr = logistic_curve(measured, -100.0, 2.0)
    X = pd.DataFrame(
        {
            "oracle_rt_best_gain_db": g,
            "oracle_rt_los_any": (g > -95).astype(float),
            "oracle_rt_n_bs_with_path": 1.0,
            "hist_path_gain_db_last": g + noise_db * rng.standard_normal(n),
        }
    )
    return X, pdr, measured


def test_pdr_curve_fit_recovers_the_logistic():
    from qostwin.baselines.twin_point import fit_pdr_curve, logistic_curve

    g = np.linspace(-130, -70, 400)
    g0, s = fit_pdr_curve(g, logistic_curve(g, -101.0, 3.0))
    assert g0 == pytest.approx(-101.0, abs=0.1) and s == pytest.approx(3.0, abs=0.05)


def test_twin_point_gives_zero_width_forecasts():
    from qostwin.baselines.twin_point import TwinPoint

    X, pdr, _ = channel_data(2000, 5, noise_db=0.5)
    model = TwinPoint()
    model.fit(X, pdr)
    q = model.predict_quantiles(X, DEFAULT_TAUS)
    assert np.ptp(q, axis=1).max() == 0
    assert np.mean(np.abs(q[:, 0] - pdr)) < 0.05


def test_twin_point_needs_the_ray_traced_gain():
    from qostwin.baselines.twin_point import TwinPoint

    with pytest.raises(ValueError):
        TwinPoint().fit(pd.DataFrame({"x": [1.0, 2.0]}), np.array([1.0, 0.5]))


def test_gp_channel_learns_the_gain_noise_and_covers_pdr():
    pytest.importorskip("sklearn")
    from qostwin.baselines.gp_channel import GPChannel

    X, pdr, measured = channel_data(1500, 6)
    X_te, pdr_te, _ = channel_data(1500, 7)
    model = GPChannel(max_train=800, n_samples=300)
    model.set_aux(pd.DataFrame({"y_path_gain_db": measured}))
    model.fit(X, pdr)
    _, std = model.predict_gain(X_te)
    # Measured gain = ray-traced gain + N(0, 3 dB); the GP should find a spread near 3 dB.
    assert np.median(std) == pytest.approx(3.0, rel=0.25)
    q = model.predict_quantiles(X_te, DEFAULT_TAUS)
    assert (np.diff(q, axis=1) >= -1e-12).all() and q.min() >= 0 and q.max() <= 1
    assert coverage(pdr_te, *central_interval(q, DEFAULT_TAUS, 0.9)) == pytest.approx(0.9, abs=0.04)


def test_gp_channel_needs_the_measured_gain():
    from qostwin.baselines.gp_channel import GPChannel

    X, pdr, _ = channel_data(50, 8)
    with pytest.raises(RuntimeError):
        GPChannel().fit(X, pdr)


def test_packet_grid_is_inferred_and_snaps_near_one_to_one():
    from qostwin.baselines.twin_point import infer_packets_per_window, snap_to_packet_grid

    assert infer_packets_per_window(np.array([1.0, 0.9, 0.5, 1.0, 0.0])) == 10
    np.testing.assert_allclose(
        snap_to_packet_grid(np.array([0.96, 0.94, 0.999]), 10), [1.0, 0.9, 1.0]
    )
