"""End-to-end test of the E6 security experiment on a small synthetic dataset.

The fixture is built in code and is clearly synthetic: the 'true' path gain of each car is a
slow sine, the measured gain follows it with one second of lag, and the delay falls with the
gain. The attacked copy shifts the twin gain of one car by -20 dB in the test block (what a
spoofed position does to the ray-traced channel) and sets a large NIS at the attack start.
"""

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from qostwin.experiments.e6 import d2_residual, lie, run_e6, threshold_for_far  # noqa: E402


def synthetic(n_runs=2, n_cars=4, n_s=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_runs):
        for c in range(n_cars):
            t = np.arange(1, n_s + 1)
            gain = -90 + 10 * np.sin(2 * np.pi * (t + 37 * c + 11 * r) / 120)
            for h in (1, 2):
                g_target = np.roll(gain, -h)
                delay = 0.02 * np.exp(-(g_target + 90) / 15) + rng.exponential(0.002, n_s)
                rows.append(
                    pd.DataFrame(
                        {
                            "run_id": f"r{r}",
                            "car_id": f"car{c}",
                            "t": t,
                            "h": h,
                            "hist_path_gain_db_last": np.roll(gain, 1) + rng.normal(0, 0.3, n_s),
                            "hist_noise": rng.normal(size=n_s),
                            "twin_rt_best_gain_db": np.roll(gain, h - 1),
                            "y_delay_s": delay,
                            "target_no_path": False,
                            "atk_nis": rng.chisquare(2, n_s),
                            "atk_attacked": False,
                        }
                    )
                )
    ds = pd.concat(rows, ignore_index=True)
    ds["split"] = np.select(
        [ds["t"] <= 0.6 * n_s, ds["t"] <= 0.8 * n_s], ["train", "cal"], default="test"
    )
    return ds


def attacked_copy(ds, car="car1", start=250, dur=30):
    a = ds.copy()
    on = (a["car_id"] == car) & a["t"].between(start, start + dur - 1)
    a.loc[on, "twin_rt_best_gain_db"] -= 20.0
    a.loc[on, "atk_attacked"] = True
    a.loc[on & (a["t"] == start), "atk_nis"] = 500.0
    return a


def test_threshold_for_far_meets_the_target_on_clean_data():
    rng = np.random.default_rng(1)
    score = rng.exponential(1.0, 5000)
    stream, t = np.repeat(np.arange(5), 1000), np.tile(np.arange(1000), 5)
    th = threshold_for_far(score, stream, t, drift=1.5, far=0.01)
    from qostwin.security.detect import cusum

    assert cusum(score, stream, t, 1.5, th)[1].mean() <= 0.01
    assert cusum(score, stream, t, 1.5, th - 0.5)[1].mean() > 0.01 or th <= 0.5


def test_threshold_for_far_searches_beyond_the_grid():
    # A score that drifts upwards persistently needs a threshold far above the default grid.
    score = np.full(2000, 3.0)
    stream, t = np.zeros(2000), np.arange(2000)
    th = threshold_for_far(score, stream, t, drift=1.0, far=0.005)
    from qostwin.security.detect import cusum

    assert th > 60 and cusum(score, stream, t, 1.0, th)[1].mean() <= 0.005
    with pytest.raises(ValueError):
        threshold_for_far(score, stream, t, drift=1.0, far=0.0001, h_max=100)


def test_d2_residual_compares_with_the_previous_seconds_h1_twin_gain():
    rows = pd.DataFrame(
        {"run_id": "r", "car_id": "c", "t": [5, 6], "hist_path_gain_db_last": [-80.0, -81.0]}
    )
    h1 = pd.DataFrame(
        {"run_id": "r", "car_id": "c", "t": [4, 5, 6], "twin_rt_best_gain_db": [-79.0, -85.0, 0.0]}
    )
    np.testing.assert_allclose(d2_residual(rows, h1), [-1.0, 4.0])


def test_lie_values():
    y = np.array([5.0, 10.0, 20.0])
    assert lie("optimistic", "pdr", y, 1.0) == 1.0
    assert lie("pessimistic", "pdr", y, 1.0) == 0.0
    assert lie("optimistic", "delay_ms", y, 1000.0) == 5.0
    assert lie("pessimistic", "delay_ms", y, 1000.0) == pytest.approx(10 * np.percentile(y, 99))


def test_e6_end_to_end(tmp_path):
    ds = synthetic()
    clean, atk = tmp_path / "clean.parquet", tmp_path / "atk.parquet"
    ds.to_parquet(clean)
    attacked_copy(ds).to_parquet(atk)
    small = {"n_estimators": 60, "learning_rate": 0.1, "num_leaves": 7}
    cfg = {
        "data": {"paths": [str(clean)]},
        "attacks": {"S1": [str(atk)]},
        "targets": ["delay_ms"],
        "horizons": [1, 2],
        "val_fraction": 0.2,
        "calibration": ["none", "aci"],
        "models": [
            {
                "id": "M1",
                "twin": {"kind": "lgbm_quantile", "use_twin": True, "params": small},
                "fallback": {"kind": "lgbm_quantile", "params": small},
            }
        ],
        "detectors": {"false_alarm_rate": 0.02},
        "s3": {"n_cars": 1, "modes": ["optimistic"]},
        "s4": {"n_cars": 1, "delta_db": [6.0]},
    }
    run = run_e6(cfg, seed=0, out_root=tmp_path / "runs")
    m = pd.DataFrame(json.loads((run / "metrics.json").read_text()))
    det = json.loads((run / "detection.json").read_text())

    # The attack is detected (D2 sees the 20 dB gap; D1 the NIS spike) and nothing on clean data
    # exceeds about the target false-alarm rate.
    assert det["S1"]["D1+D2"]["detection_rate"] == 1.0
    assert det["clean"]["D1+D2"]["false_alarm_rate"] < 0.06

    def crps(scenario, variant, subset, h=1):
        sel = m[
            (m["scenario"] == scenario)
            & (m["variant"] == variant)
            & (m["calibration"] == "none")
            & (m["subset"] == subset)
            & (m["h"] == h)
        ]
        return float(sel["crps"].iloc[0])

    # Under attack the twin model is hurt, and the gate recovers most of the damage.
    hurt = crps("S1", "twin", "under_attack")
    assert hurt > 1.2 * crps("clean", "twin", "all")
    assert crps("S1", "gated", "under_attack") < hurt
    # Honest cars are untouched by S1 in this fixture, so they score like clean data.
    assert crps("S1", "twin", "honest_cars") == pytest.approx(crps("clean", "twin", "all"), rel=0.1)
    for scen in ("S3-optimistic", "S4-6dB"):
        assert (m["scenario"] == scen).any()
    s4 = m[m["scenario"] == "S4-6dB"]
    assert (s4["crps_change_pct"] >= 0).all()  # worst case cannot help
