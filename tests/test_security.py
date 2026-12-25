"""Tests for the position attacks, the error models, the detectors and the trust gate."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from qostwin.calib.conformal import AdaptiveCQR
from qostwin.security.detect import (
    EmpiricalScore,
    RobustResidual,
    cusum,
    detection_metrics,
    episodes,
    hold,
    kalman_nis,
    pit_z,
    two_sided_cusum,
)
from qostwin.security.gate import gate_quantiles
from qostwin.sim.attacks import AttackEpisode, apply_position_attacks, schedule_attacks
from qostwin.sim.forecaster import KalmanCV
from qostwin.sim.noise import add_position_error


def straight_tracks(n_cars=2, n_s=100, speed=10.0):
    rows = []
    for c in range(n_cars):
        for t in range(n_s):
            rows.append((f"car{c}", t, speed * t, 5.0 * c))
    return pd.DataFrame(rows, columns=["car_id", "t", "x", "y"])


# --- attacks -----------------------------------------------------------------------------


def test_offset_attack_shifts_only_the_attacked_car_and_seconds():
    tracks = straight_tracks()
    ep = AttackEpisode("car0", "offset", start=10, duration_s=5, angle_deg=90, magnitude_m=25)
    out = apply_position_attacks(tracks, [ep])
    moved = out["y"].to_numpy() - tracks["y"].to_numpy()
    expect = ((tracks["car_id"] == "car0") & tracks["t"].between(10, 14)).to_numpy()
    np.testing.assert_allclose(moved[expect], 25.0)
    np.testing.assert_allclose(moved[~expect], 0.0, atol=1e-12)
    np.testing.assert_allclose(out["x"], tracks["x"], atol=1e-9)  # 90 degrees: y only
    assert (out["attacked"].to_numpy() == expect).all()


def test_drag_attack_grows_linearly_at_the_given_speed():
    ep = AttackEpisode("c", "drag", start=5, duration_s=4, angle_deg=0, speed_mps=2.0)
    shift = ep.shift(np.arange(3, 11))
    np.testing.assert_allclose(shift[:, 0], [0, 0, 2, 4, 6, 8, 0, 0])
    np.testing.assert_allclose(shift[:, 1], 0.0, atol=1e-12)


def test_attack_episode_rejects_bad_input():
    with pytest.raises(ValueError):
        AttackEpisode("c", "teleport", 0, 5, 0)
    with pytest.raises(ValueError):
        AttackEpisode("c", "offset", 0, 0, 0)


def test_schedule_attacks_is_reproducible_and_inside_the_range():
    cars = [f"car{i}" for i in range(10)]
    a = schedule_attacks(cars, 100, 400, "offset", n_cars=3, duration_s=30, gap_s=20, seed=7)
    b = schedule_attacks(cars, 100, 400, "offset", n_cars=3, duration_s=30, gap_s=20, seed=7)
    assert a == b
    assert len({e.car_id for e in a}) == 3
    for e in a:
        assert e.start >= 100 and e.start + e.duration_s <= 401
    per_car = {}
    for e in a:
        per_car.setdefault(e.car_id, []).append(e.start)
    for starts in per_car.values():
        assert np.all(np.diff(starts) == 50)  # duration + gap


# --- position error models ----------------------------------------------------------------


@pytest.mark.parametrize("kind", ["gaussian", "bias", "ar1", "student"])
def test_position_error_has_the_requested_standard_deviation(kind):
    # bias draws one offset per car, so it needs many cars for a precise standard deviation
    tracks = straight_tracks(n_cars=4000, n_s=10) if kind == "bias" else straight_tracks(200, 200)
    out = add_position_error(tracks, kind, sigma_p=2.0, seed=1)
    err = out["x"].to_numpy() - tracks["x"].to_numpy()
    assert np.std(err) == pytest.approx(2.0, rel=0.08)


@pytest.mark.parametrize("kind", ["gnss", "gnss_odo"])
def test_realistic_position_errors(kind):
    # one long straight track per car; the gnss error has standard deviation sigma_p, and the
    # fused track (GNSS + odometry) is no worse than the fixes it fuses
    tracks = straight_tracks(60, 600)
    gnss = add_position_error(tracks, "gnss", sigma_p=3.0, seed=4)
    out = add_position_error(tracks, kind, sigma_p=3.0, seed=4)
    err = np.hypot(out["x"] - tracks["x"], out["y"] - tracks["y"])
    err_gnss = np.hypot(gnss["x"] - tracks["x"], gnss["y"] - tracks["y"])
    if kind == "gnss":
        assert np.std(out["x"] - tracks["x"]) == pytest.approx(3.0, rel=0.15)
    else:
        assert np.median(err) <= np.median(err_gnss) * 1.05


def test_gaussian_error_reproduces_add_position_noise():
    from qostwin.sim.noise import add_position_noise

    tracks = straight_tracks(n_cars=3, n_s=50)
    pd.testing.assert_frame_equal(
        add_position_error(tracks, "gaussian", 1.0, seed=5), add_position_noise(tracks, 1.0, seed=5)
    )


def test_bias_is_constant_per_car_and_ar1_is_correlated():
    tracks = straight_tracks(n_cars=3, n_s=300)
    bias = add_position_error(tracks, "bias", 1.0, seed=2)
    e = (bias["x"] - tracks["x"]).groupby(tracks["car_id"]).std()
    assert (e < 1e-9).all()
    ar = add_position_error(tracks, "ar1", 1.0, seed=2, rho=0.9)
    one = (ar["x"] - tracks["x"])[tracks["car_id"] == "car0"].to_numpy()
    assert np.corrcoef(one[:-1], one[1:])[0, 1] == pytest.approx(0.9, abs=0.1)


def test_position_error_rejects_bad_input():
    tracks = straight_tracks()
    with pytest.raises(ValueError):
        add_position_error(tracks, "uniform", 1.0)
    with pytest.raises(ValueError):
        add_position_error(tracks, "student", 1.0, df=2.0)
    pd.testing.assert_frame_equal(add_position_error(tracks, "ar1", 0.0), tracks)


# --- D1: Kalman NIS -----------------------------------------------------------------------


def test_nis_is_chi2_with_two_dof_on_clean_reports():
    rng = np.random.default_rng(0)
    t = np.arange(2000)
    track = pd.DataFrame(
        {"t": t, "x": 10.0 * t + rng.normal(0, 1, t.size), "y": rng.normal(0, 1, t.size)}
    )
    _, nis = KalmanCV(accel_std=0.01, pos_std=1.0).nis(track)
    assert np.mean(nis[100:]) == pytest.approx(2.0, rel=0.1)
    assert np.mean(nis[100:] > stats.chi2.ppf(0.99, 2)) == pytest.approx(0.01, abs=0.01)


def test_nis_jumps_at_an_offset_attack():
    tracks = straight_tracks(n_cars=1, n_s=60)
    ep = AttackEpisode("car0", "offset", start=30, duration_s=10, angle_deg=45, magnitude_m=25)
    nis = kalman_nis(apply_position_attacks(tracks, [ep]), KalmanCV(pos_std=1.0))
    at = nis.set_index("t")["nis"]
    assert at.loc[30] > 100
    assert at.loc[20:29].max() < 1


# --- CUSUM, D2, D3 ------------------------------------------------------------------------


def test_cusum_hand_computed():
    score = np.array([0.0, 2.0, 2.0, 0.0, 3.0, 0.0])
    stat, alarm = cusum(score, np.zeros(6), np.arange(6), drift=1.0, threshold=2.5, reset=False)
    np.testing.assert_allclose(stat, [0, 1, 2, 1, 3, 2])
    assert alarm.tolist() == [False, False, False, False, True, False]
    stat, alarm = cusum(score, np.zeros(6), np.arange(6), drift=1.0, threshold=2.5, reset=True)
    np.testing.assert_allclose(stat, [0, 1, 2, 1, 3, 0])  # reset after the alarm


def test_cusum_runs_per_stream_in_time_order():
    score = np.array([2.0, 2.0, 2.0, 2.0])
    stream = np.array([0, 1, 0, 1])
    t = np.array([1, 1, 0, 0])
    stat, _ = cusum(score, stream, t, drift=1.0, threshold=10)
    np.testing.assert_allclose(stat, [2, 2, 1, 1])


def test_two_sided_cusum_flags_both_directions():
    stream, t = np.zeros(20), np.arange(20)
    _, up = two_sided_cusum(np.full(20, 2.0), stream, t, drift=0.5, threshold=4)
    _, down = two_sided_cusum(np.full(20, -2.0), stream, t, drift=0.5, threshold=4)
    _, flat = two_sided_cusum(np.zeros(20), stream, t, drift=0.5, threshold=4)
    assert up.any() and down.any() and not flat.any()


def test_robust_residual_standardises_with_median_and_mad():
    r = np.array([-1.0, 0.0, 1.0, 100.0, np.nan])
    rr = RobustResidual().fit(r)
    assert rr.center == pytest.approx(0.5)
    assert rr.scale == pytest.approx(1.4826 * 1.0)
    assert rr.zscore(np.array([0.5]))[0] == pytest.approx(0.0)


def test_pit_z_has_unit_variance_under_uniformity():
    z = pit_z(np.random.default_rng(3).uniform(size=100_000))
    assert np.mean(z) == pytest.approx(0, abs=0.02)
    assert np.std(z) == pytest.approx(1, abs=0.02)


# --- detection metrics, hold, gate --------------------------------------------------------


def test_episodes_and_detection_metrics_by_hand():
    t = np.tile(np.arange(10), 2)
    stream = np.repeat([0, 1], 10)
    attacked = np.zeros(20, bool)
    attacked[2:5] = True  # stream 0, t 2-4
    attacked[7:9] = True  # stream 0, t 7-8
    attacked[13:16] = True  # stream 1, t 3-5
    assert [list(t[e]) for e in episodes(attacked, stream, t)] == [[2, 3, 4], [7, 8], [3, 4, 5]]
    alarm = np.zeros(20, bool)
    alarm[3] = True  # episode 1 detected after 1 s
    alarm[13] = True  # episode 3 detected at once
    alarm[0] = True  # false alarm
    m = detection_metrics(alarm, attacked, stream, t)
    assert m["detection_rate"] == pytest.approx(2 / 3)
    assert m["delay_s"] == pytest.approx(0.5)
    assert m["false_alarm_rate"] == pytest.approx(1 / 12)
    assert m["n_episodes"] == 3 and m["n_clean"] == 12


def test_hold_keeps_the_flag_for_hold_seconds_per_stream():
    t = np.tile(np.arange(6), 2)
    stream = np.repeat([0, 1], 6)
    alarm = np.zeros(12, bool)
    alarm[1] = True
    out = hold(alarm, stream, t, hold_s=3)
    assert out[:6].tolist() == [False, True, True, True, False, False]
    assert not out[6:].any()


def test_gate_uses_the_fallback_on_flagged_rows():
    q_twin = np.array([[1.0, 2.0], [3.0, 4.0]])
    q_fb = np.array([[0.0, 9.0], [0.0, 9.0]])
    out = gate_quantiles(q_twin, q_fb, np.array([False, True]))
    np.testing.assert_allclose(out, [[1, 2], [0, 9]])
    with pytest.raises(ValueError):
        gate_quantiles(q_twin, q_fb[:1], np.array([True]))


def test_aci_ignores_untrusted_outcomes():
    taus = np.array([0.05, 0.5, 0.95])
    rng = np.random.default_rng(0)
    q_cal = np.tile([-1.645, 0.0, 1.645], (500, 1))
    aci = AdaptiveCQR(taus, gamma=0.05).fit(q_cal, rng.normal(size=500))
    n = 400
    t = np.arange(n)
    q = np.tile([-1.645, 0.0, 1.645], (n, 1))
    y = rng.normal(size=n)
    poisoned = y.copy()
    liar = t % 2 == 0
    poisoned[liar] = 50.0  # false reports far outside every interval
    clean = aci.transform_stream(q, y, t, h=1)
    hit = aci.transform_stream(q, poisoned, t, h=1)
    guarded = aci.transform_stream(q, poisoned, t, h=1, trust=~liar)
    width = lambda out: np.mean(out[-100:, 2] - out[-100:, 0])  # noqa: E731
    assert width(hit) > 2 * width(clean)  # the lies blow the intervals up
    # with the liar's reports ignored, only half the outcomes are seen; the width stays close
    assert width(guarded) == pytest.approx(width(clean), rel=0.25)


def test_empirical_score_maps_clean_data_to_exp1_and_normal():
    rng = np.random.default_rng(5)
    fit = rng.standard_t(2, 20_000) ** 2 * 7  # heavy-tailed, far from chi-square
    new = rng.standard_t(2, 20_000) ** 2 * 7
    es = EmpiricalScore().fit(np.append(fit, np.nan))
    u = es.exp_score(new)
    assert np.mean(u) == pytest.approx(1.0, abs=0.05) and np.isfinite(u).all()
    z = es.normal_score(new)
    assert np.mean(z) == pytest.approx(0.0, abs=0.05) and np.std(z) == pytest.approx(1, abs=0.05)
    assert np.isnan(es.exp_score(np.array([np.nan])))[0]
    assert es.exp_score(np.array([1e9]))[0] == pytest.approx(-np.log(0.5 / fit.size))
