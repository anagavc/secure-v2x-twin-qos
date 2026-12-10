"""Tests for the twin-loop glue (PRD milestone M4): forecasters, noise, twin log converter."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qostwin.experiments.e1 import feature_columns
from qostwin.sim.forecaster import ConstantVelocity, KalmanCV, forecast_all, forecast_error
from qostwin.sim.noise import add_position_noise, sample_positions
from qostwin.sim.twin_log import (
    QUERY_COLUMNS,
    attach_twin_features,
    make_queries,
    twin_features,
    validate_twin_log,
)

FIXTURE = Path(__file__).parent / "fixtures" / "twin_log_synthetic.csv"


def straight_tracks(n=60, speed=(10.0, -5.0), noise=0.0, seed=0):
    """Two cars driving straight at constant velocity (m/s), sampled every second."""
    rng = np.random.default_rng(seed)
    parts = []
    for i, car in enumerate(("car4", "car5")):
        t = np.arange(n)
        x = 100 * i + speed[0] * t + noise * rng.standard_normal(n)
        y = 50 * i + speed[1] * t + noise * rng.standard_normal(n)
        parts.append(pd.DataFrame({"car_id": car, "t": t, "x": x, "y": y}))
    return pd.concat(parts, ignore_index=True)


def test_constant_velocity_is_exact_on_a_straight_line():
    tracks = straight_tracks()
    fc = forecast_all(tracks, ConstantVelocity(window=3), horizons=(1, 5))
    err = forecast_error(fc[fc["t"] >= 3], tracks)
    assert err["err_m"].dropna().max() == pytest.approx(0.0, abs=1e-9)
    assert set(fc.columns) == {"car_id", "t", "h", "x_hat", "y_hat"}


def test_constant_velocity_handles_missing_seconds():
    track = pd.DataFrame({"t": [0, 1, 4, 5], "x": [0.0, 2.0, 8.0, 10.0], "y": 0.0})
    fc = ConstantVelocity(window=3).forecast(track, horizons=(1,))
    # At t = 5 the window reaches back to t = 4 only (t = 2 and 3 are missing): v = 2 m/s.
    assert fc.loc[fc["t"] == 5, "x_hat"].item() == pytest.approx(12.0)


def test_kalman_beats_constant_velocity_on_noisy_positions():
    clean = straight_tracks(n=200)
    noisy = straight_tracks(n=200, noise=2.0, seed=1)
    cv = forecast_error(forecast_all(noisy, ConstantVelocity(window=1), (5,)), clean)
    kf = forecast_error(forecast_all(noisy, KalmanCV(accel_std=0.1, pos_std=2.0), (5,)), clean)
    late = lambda d: d[d["t"] > 20]["err_m"].mean()  # noqa: E731
    assert late(kf) < 0.5 * late(cv)


def test_kalman_forecast_variance_grows_with_horizon():
    fc = KalmanCV().forecast(straight_tracks(n=30).query("car_id == 'car4'"), (1, 3, 5), True)
    last = fc[fc["t"] == 29].set_index("h")
    assert last.loc[1, "var_x"] < last.loc[3, "var_x"] < last.loc[5, "var_x"]


def test_position_noise_has_the_requested_spread():
    tracks = straight_tracks(n=5000)
    noisy = add_position_noise(tracks, 2.0, seed=3)
    assert (noisy["x"] - tracks["x"]).std() == pytest.approx(2.0, rel=0.05)
    pd.testing.assert_frame_equal(add_position_noise(tracks, 0.0), tracks)
    with pytest.raises(ValueError):
        add_position_noise(tracks, -1.0)


def test_sampled_positions_follow_the_forecast_covariance():
    fc = pd.DataFrame(
        {
            "car_id": "car4",
            "t": [0],
            "h": [1],
            "x_hat": [10.0],
            "y_hat": [-5.0],
            "var_x": [4.0],
            "var_y": [1.0],
            "cov_xy": [1.0],
        }
    )
    s = sample_positions(fc, 20000, seed=4)
    assert len(s) == 20000 and s["sample"].nunique() == 20000
    cov = np.cov(s["x_hat"], s["y_hat"])
    np.testing.assert_allclose(cov, [[4.0, 1.0], [1.0, 1.0]], atol=0.1)
    assert s["x_hat"].mean() == pytest.approx(10.0, abs=0.05)


def test_make_queries_has_the_query_columns():
    fc = forecast_all(straight_tracks(n=5), ConstantVelocity(), (1, 2))
    q = make_queries(fc, "run1", "cv", 0.5, "low")
    assert list(q.columns) == list(QUERY_COLUMNS)
    assert (q["sample"] == 0).all() and len(q) == 2 * 5 * 2


def test_twin_features_from_the_fixture():
    feats = twin_features(pd.read_csv(FIXTURE)).set_index(["car_id", "t", "h"])
    assert len(feats) == 2 * 2 * 2
    # car4, t = 10, h = 1: best gains per sample are -92 (s=0) and -93 (s=1), both from bs 1.
    row = feats.loc[("car4", 10, 1)]
    assert row["rt_best_gain_db"] == pytest.approx(-92.5)
    assert row["rt_best_gain_db_std"] == pytest.approx(0.5)
    assert row["rt_best_bs"] == 1
    assert row["rt_los_any"] == pytest.approx(0.5)  # line of sight in one of two samples
    assert row["rt_n_bs_with_path"] == 2
    assert row["rt_n_samples"] == 2
    assert row["rt_time_ms"] == pytest.approx(4 * 12.5)
    # car5, t = 11, h = 2: no path to bs 2.
    assert feats.loc[("car5", 11, 2), "rt_n_bs_with_path"] == 1


def test_validate_twin_log_rejects_bad_logs():
    log = pd.read_csv(FIXTURE)
    with pytest.raises(ValueError, match="missing"):
        validate_twin_log(log.drop(columns="rt_time_ms"))
    with pytest.raises(ValueError, match="duplicate"):
        validate_twin_log(pd.concat([log, log.iloc[:1]]))


def test_attach_twin_features_and_use_them_as_inputs():
    feats = twin_features(pd.read_csv(FIXTURE))
    ds = pd.DataFrame(
        {
            "run_id": "synthetic-run",
            "car_id": ["car4", "car4", "car5"],
            "t": [10, 12, 11],
            "h": [1, 1, 2],
            "hist_pdr_last": [1.0, 0.9, 0.8],
            "oracle_rt_best_gain_db": -90.0,
            "y_pdr": 1.0,
        }
    )
    out = attach_twin_features(ds, feats)
    assert len(out) == 3
    assert out.loc[1, "twin_rt_best_gain_db"] != out.loc[1, "twin_rt_best_gain_db"]  # no query
    cols = feature_columns(out, use_oracle=False, use_twin=True)
    assert "twin_rt_best_gain_db" in cols and "twin_rt_best_gain_db_std" in cols
    assert "twin_rt_time_ms" not in cols and "oracle_rt_best_gain_db" not in cols
    assert "twin_rt_best_gain_db" not in feature_columns(out, use_oracle=True)


def test_query_and_attach_scripts_end_to_end(tmp_path):
    """FlowMonitor CSV -> twin queries -> (fake ray tracer) -> twin log -> horizon dataset."""
    import subprocess
    import sys

    from test_source_a import FM_HEADER, fm_row

    from qostwin.data.horizon import build_horizon_dataset
    from qostwin.data.source_a import load_flowmonitor

    root = Path(__file__).resolve().parents[1]
    csv = tmp_path / "fm.csv"
    csv.write_text("\n".join([FM_HEADER, *[fm_row(t, 1, 100, 100, 0.01) for t in range(1, 31)]]))
    queries = tmp_path / "queries.parquet"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/data/make_twin_queries.py"),
            "--flowmonitor",
            str(csv),
            "--run-id",
            "r1",
            "--forecaster",
            "kalman",
            "--sigma-p",
            "1.0",
            "--samples",
            "3",
            "--every",
            "5",
            "--out",
            str(queries),
        ],
        check=True,
        capture_output=True,
    )
    q = pd.read_parquet(queries)
    assert set(q["sample"]) == {0, 1, 2} and (q["t"] % 5 == 0).all()
    # Stand-in for the ray tracer: one base station, gain falling with distance from x = 0.
    log = q.assign(bs_id=1, gain_rt_db=-80 - 0.1 * q["x_hat"].abs(), los=True, rt_time_ms=5.0)
    log_path = tmp_path / "log.parquet"
    log.to_parquet(log_path, index=False)
    ds = build_horizon_dataset(load_flowmonitor(csv), horizons=(1, 2, 3, 4, 5)).assign(run_id="r1")
    ds_path, out = tmp_path / "ds.parquet", tmp_path / "ds_twin.parquet"
    ds.to_parquet(ds_path, index=False)
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts/data/attach_twin.py"),
            "--dataset",
            str(ds_path),
            "--twin-log",
            str(log_path),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    joined = pd.read_parquet(out)
    assert len(joined) == len(ds)
    has = joined["twin_rt_best_gain_db"].notna()
    assert has.any() and (joined.loc[has, "t"] % 5 == 0).all()
    assert (joined.loc[has, "twin_rt_n_samples"] == 3).all()


def test_twin_best_gain_is_nan_when_no_base_station_has_a_path():
    log = pd.read_csv(FIXTURE)
    # car5, t = 11, h = 2: remove the path to bs 1 in sample 0 only, then in both samples.
    sel = (log["car_id"] == "car5") & (log["t"] == 11) & (log["h"] == 2) & (log["bs_id"] == 1)
    one = log.copy()
    one.loc[sel & (one["sample"] == 0), "gain_rt_db"] = -300.0
    row = twin_features(one).set_index(["car_id", "t", "h"]).loc[("car5", 11, 2)]
    # The no-path sample is skipped, not averaged in as -300 dB.
    assert row["rt_best_gain_db"] == pytest.approx(-105.5)
    assert row["rt_best_gain_db_std"] == pytest.approx(0.0)
    assert row["rt_n_bs_with_path"] == pytest.approx(0.5)
    both = log.copy()
    both.loc[sel, "gain_rt_db"] = -300.0
    row = twin_features(both).set_index(["car_id", "t", "h"]).loc[("car5", 11, 2)]
    assert np.isnan(row["rt_best_gain_db"])
    assert row["rt_n_bs_with_path"] == 0


def test_forecast_lagged_h1_is_filtered_position_and_keeps_horizons():
    import numpy as np
    import pandas as pd

    from qostwin.sim.forecaster import KalmanCV, forecast_all, forecast_lagged

    t = np.arange(1, 21)
    tracks = pd.DataFrame({"car_id": "c", "t": t, "x": 10.0 * t, "y": 0.0 * t})
    kf = KalmanCV(pos_std=0.5)
    lagged = forecast_lagged(tracks, kf, (1, 2, 3, 4, 5), lag_s=1)
    assert sorted(lagged["h"].unique()) == [1, 2, 3, 4, 5]
    _, states, _ = kf.filter(tracks[["t", "x", "y"]])
    h1 = lagged[lagged["h"] == 1].sort_values("t")
    np.testing.assert_allclose(h1["x_hat"].to_numpy(), states[:, 0])
    # h with lag 1 equals the unlagged (h - 1)-step forecast
    plain = forecast_all(tracks, kf, (2,))
    h3 = lagged[lagged["h"] == 3].sort_values("t")
    np.testing.assert_allclose(h3["x_hat"].to_numpy(), plain.sort_values("t")["x_hat"].to_numpy())


def test_query_script_attack_options_and_attack_log(tmp_path):
    """An offset attack in the test block: ground truth, NIS and the atk_* columns."""
    import subprocess
    import sys

    from test_source_a import FM_HEADER, fm_row

    from qostwin.data.horizon import build_horizon_dataset
    from qostwin.data.source_a import load_flowmonitor

    root = Path(__file__).resolve().parents[1]
    csv = tmp_path / "fm.csv"
    csv.write_text("\n".join([FM_HEADER, *[fm_row(t, 1, 100, 100, 0.01) for t in range(1, 51)]]))
    queries = tmp_path / "queries.parquet"
    args = [sys.executable, str(root / "scripts/data/make_twin_queries.py"), "--flowmonitor"]
    args += [str(csv), "--run-id", "r1", "--attack", "offset", "--attack-magnitude", "40"]
    args += ["--attack-duration", "5", "--attack-gap", "2", "--only-test", "--out", str(queries)]
    subprocess.run(args, check=True, capture_output=True)
    q = pd.read_parquet(queries)
    t_test = 1 + int(0.8 * 50)
    assert q["t"].min() == t_test - 1  # only the test block, plus one second for D2
    side = pd.read_parquet(tmp_path / "queries_attack.parquet").set_index("t")
    first = side.index[side["attacked"]].min()
    assert t_test <= first <= t_test + 2
    assert not side.loc[: first - 1, "attacked"].any()
    assert side.loc[first, "nis"] > 50 * side.loc[t_test - 5 : first - 1, "nis"].max()

    log = q.assign(bs_id=1, gain_rt_db=-80.0, los=True, rt_time_ms=5.0)
    log_path = tmp_path / "log.parquet"
    log.to_parquet(log_path, index=False)
    ds = build_horizon_dataset(load_flowmonitor(csv), horizons=(1, 2, 3, 4, 5)).assign(run_id="r1")
    ds_path, out = tmp_path / "ds.parquet", tmp_path / "ds_twin.parquet"
    ds.to_parquet(ds_path, index=False)
    args = [sys.executable, str(root / "scripts/data/attach_twin.py"), "--dataset", str(ds_path)]
    args += ["--twin-log", str(log_path), "--attack-log", str(tmp_path / "queries_attack.parquet")]
    subprocess.run([*args, "--reported-positions", "--out", str(out)], check=True)
    joined = pd.read_parquet(out)
    assert len(joined) == len(ds)
    # the learner's current position is the reported (attacked) one, 40 m off during the attack
    moved = joined.merge(ds[["car_id", "t", "h", "now_x", "now_y"]], on=["car_id", "t", "h"])
    dist = np.hypot(moved["now_x_x"] - moved["now_x_y"], moved["now_y_x"] - moved["now_y_y"])
    np.testing.assert_allclose(dist[moved["atk_attacked"]], 40.0)
    np.testing.assert_allclose(dist[~moved["atk_attacked"]], 0.0, atol=1e-9)
    assert joined["atk_attacked"].dtype == bool
    assert joined.loc[joined["t"] == first, "atk_attacked"].all()
    assert joined["atk_nis"].notna().any()


def test_schedule_attacks_coordinated_shares_times_and_direction():
    from qostwin.sim.attacks import schedule_attacks

    eps = schedule_attacks(["a", "b", "c", "d"], 0, 300, "drag", n_cars=3, seed=5, coordinated=True)
    by_car = {}
    for e in eps:
        by_car.setdefault(e.car_id, []).append((e.start, round(e.angle_deg, 9)))
    assert len(by_car) == 3
    assert len({tuple(v) for v in by_car.values()}) == 1
    free = schedule_attacks(["a", "b", "c", "d"], 0, 300, "drag", n_cars=3, seed=5)
    assert len({e.angle_deg for e in free}) == len(free)
