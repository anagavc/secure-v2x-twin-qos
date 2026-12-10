"""Round-2 analyses of the trust gate (experiments.e6r2) on the synthetic E6 fixture."""

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from test_e6 import attacked_copy, synthetic  # noqa: E402

from qostwin.experiments.e6r2 import (  # noqa: E402
    consistent_reports,
    delay_cost,
    episode_clock,
    run_e6r2,
    shift_features,
    tamper_schedule,
)


def test_episode_clock_counts_seconds_from_each_episode_start():
    att = np.array([0, 1, 1, 1, 0, 1, 1], bool)
    ep, since = episode_clock(att, np.zeros(7), np.arange(7))
    assert list(ep) == [-1, 0, 0, 0, -1, 1, 1]
    assert list(since) == [-1, 0, 1, 2, -1, 0, 1]


def test_delay_cost_shares_and_extra_crps():
    ep = np.array([0, 0, 0, 0, -1])
    since = np.array([0, 1, 5, 6, -1])
    flagged = np.array([False, False, True, True, False])
    c_fb = np.array([1.0, 1.0, 1.0, 1.0, 9.0])
    c_g = np.array([2.0, 2.0, 1.0, 1.0, 9.0])  # worse than fallback until the flag
    c_tw = np.full(5, 2.0)
    out = delay_cost(c_g, c_fb, c_tw, flagged, ep, since)
    assert out["unflagged_share"] == 0.5
    assert out["unflagged_per_episode"] == 2.0
    assert out["extra_crps_gated_pct"] == pytest.approx(50.0)
    assert out["extra_crps_twin_pct"] == pytest.approx(100.0)
    assert out["ratio_0_5"] == pytest.approx(2.0) and out["ratio_5_10"] == pytest.approx(1.0)


def test_consistent_reports_hide_the_attack_from_d2():
    ds = synthetic(n_runs=1, n_cars=2, n_s=60)
    a = attacked_copy(ds, start=40, dur=10)
    h1 = a[a["h"] == 1]
    out = consistent_reports(h1, h1, np.zeros(10), seed=0)
    att = h1["atk_attacked"].to_numpy(bool) & (h1["t"].to_numpy() > 40)
    twin_prev = h1.set_index(["car_id", "t"])["twin_rt_best_gain_db"]
    keys = list(zip(h1["car_id"][att], h1["t"][att] - 1, strict=True))
    np.testing.assert_allclose(out["hist_path_gain_db_last"].to_numpy()[att], twin_prev.loc[keys])
    np.testing.assert_array_equal(
        out["hist_path_gain_db_last"].to_numpy()[~h1["atk_attacked"].to_numpy(bool)],
        h1["hist_path_gain_db_last"].to_numpy()[~h1["atk_attacked"].to_numpy(bool)],
    )


def test_tamper_schedule_and_shift():
    f = pd.DataFrame(
        {"run_id": "r0", "car_id": np.repeat(["a", "b", "c"], 100), "t": np.tile(np.arange(100), 3)}
    )
    on = tamper_schedule(f, n_cars=2, seed=0)
    assert f.loc[on, "car_id"].nunique() == 2
    per_car = f[on].groupby("car_id").size()
    assert (per_car >= 30).all() and on.mean() < 2 / 3
    g = f.assign(twin_rt_best_gain_db=-90.0)
    s = shift_features(g, on, 6.0)
    assert (s.loc[on, "twin_rt_best_gain_db"] == -84.0).all()
    assert (s.loc[~on, "twin_rt_best_gain_db"] == -90.0).all()


def test_e6r2_end_to_end(tmp_path):
    ds = synthetic()
    ds_path, atk_path = tmp_path / "clean.parquet", tmp_path / "atk.parquet"
    ds.to_parquet(ds_path)
    attacked_copy(ds).to_parquet(atk_path)
    cfg = {
        "data": {"paths": [str(ds_path)]},
        "attacks": {"S1": [str(atk_path)]},
        "targets": ["delay_ms"],
        "horizons": [1],
        "gate_hold_s": 10,
        "detectors": {"false_alarm_rate": 0.01},
        "far_sweep": [0.02],
        "s3": {"n_cars_list": [1, 2]},
        "s4": {"n_cars_list": [1], "delta_db": [6.0], "audit_rates": [0.05]},
        "models": [
            {
                "id": "M1",
                "twin": {"kind": "lgbm_quantile", "use_twin": True, "params": {"n_estimators": 30}},
                "fallback": {"kind": "lgbm_quantile", "params": {"n_estimators": 30}},
            }
        ],
    }
    run = run_e6r2(cfg, seed=0, out_root=tmp_path / "runs")
    rec = json.loads((run / "records.json").read_text())
    det = json.loads((run / "detection.json").read_text())
    kinds = {r["analysis"] for r in rec}
    assert kinds == {"gate", "delay", "combined", "s3_scale", "s4"}
    assert {"D1@0.01", "D2@0.01", "D1+D2@0.01", "D1+D2@0.02"} <= set(det["S1"])
    assert "D2@0.01/consistent" in det["S1"]
    gate = [r for r in rec if r["analysis"] == "gate" and r["scenario"] == "S1"]
    assert {r["gate"] for r in gate} >= {"D1@0.01", "D2@0.01", "D1+D2@0.01", "D1+D2@0.02"}
    s4 = [r for r in rec if r["analysis"] == "s4" and r["gate"] == "D2"]
    assert {r["delta_db"] for r in s4} == {6.0, -6.0}
    # lowering the only channel feature by 6 dB predicts too much delay; D2 sees the shift
    down = next(r for r in s4 if r["delta_db"] == -6.0)
    assert down["crps_tampered_twin"] > 1.2 * down["crps_clean_twin"]
    assert down["crps_gated"] < down["crps_tampered_twin"]
    assert all(r["det_detection_rate"] == 1.0 for r in s4)
    assert {r["n_attackers"] for r in rec if r["analysis"] == "s3_scale"} == {1, 2}


def test_escalating_hold_lengthens_for_repeat_alarms_and_forgives():
    from qostwin.security.detect import hold_escalating

    t = np.arange(200)
    alarm = np.zeros(200, bool)
    alarm[[0, 10, 30]] = True  # repeat offender: 10 s, then 20 s, then 40 s
    f = hold_escalating(alarm, np.zeros(200), t, 10, forgive_s=50)
    assert f[:70].all() and not f[70]
    alarm2 = np.zeros(400, bool)
    alarm2[[0, 300]] = True  # far apart: both are first offences
    f2 = hold_escalating(alarm2, np.zeros(400), np.arange(400), 10, forgive_s=50)
    assert f2[:10].all() and not f2[10] and f2[300:310].all() and not f2[310]


def test_audit_has_no_false_alarms_and_the_expected_hit_rate():
    from qostwin.security.detect import audit_alarms

    tampered = np.zeros(100_000, bool)
    tampered[:50_000] = True
    audited, alarm = audit_alarms(tampered, 5, 0.05, seed=1)
    assert not alarm[~tampered].any()
    assert alarm[tampered].mean() == pytest.approx(1 - 0.95**5, abs=0.01)


def test_e6r2_reports_new_defences(tmp_path):
    ds = synthetic()
    ds_path, atk_path = tmp_path / "clean.parquet", tmp_path / "atk.parquet"
    ds.to_parquet(ds_path)
    attacked_copy(ds).to_parquet(atk_path)
    cfg = {
        "data": {"paths": [str(ds_path)]},
        "attacks": {"S1": [str(atk_path)]},
        "targets": ["delay_ms"],
        "horizons": [1],
        "detectors": {"false_alarm_rate": 0.01},
        "s3": {"n_cars_list": [3]},
        "s4": {"n_cars_list": [1], "delta_db": [6.0], "audit_rates": [0.05]},
        "models": [
            {
                "id": "M1",
                "twin": {"kind": "lgbm_quantile", "use_twin": True, "params": {"n_estimators": 20}},
                "fallback": {"kind": "lgbm_quantile", "params": {"n_estimators": 20}},
            }
        ],
    }
    run = run_e6r2(cfg, seed=0, out_root=tmp_path / "runs")
    rec = json.loads((run / "records.json").read_text())
    det = json.loads((run / "detection.json").read_text())
    assert "D1+D2@0.01/consistent/network" in det["S1"]
    assert det["S1"]["D1+D2@0.01/consistent/network"] == det["S1"]["D1+D2@0.01"]
    gates = {r["gate"] for r in rec if r["analysis"] == "s4"}
    assert {"D2", "D4@0.05", "D2+D4@0.05", "D2+D4@0.05/esc"} <= gates
    d4 = [r for r in rec if r["analysis"] == "s4" and r["gate"] == "D4@0.05"]
    assert all(r["det_false_alarm_rate"] == 0.0 for r in d4)
    v = {r["variant"] for r in rec if r["analysis"] == "s3_scale"}
    assert "aci_guarded_escalating" in v
    assert any(r["gate"].endswith("/esc") for r in rec if r["analysis"] == "gate")
