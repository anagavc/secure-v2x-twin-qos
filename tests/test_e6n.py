"""Security-paper experiments: twin-aware attacker (N2), multi-cell check (N3), decisions (N5)."""

import json

import numpy as np
import pandas as pd
import pytest

from qostwin.experiments.e6n import (
    cell_residuals,
    decide,
    decision_stats,
    gain_floor,
    realised_ok,
)
from qostwin.sim.attacks import AttackEpisode, schedule_attacks
from qostwin.sim.mimic import GainDatabase, apply_angles, choose_angles, mismatch

# --- N2 -------------------------------------------------------------------------------------


def _db_east_strong():
    """Gains on a grid: enb1 strong to the east (x > 0), weak to the west; enb2 flat."""
    xs, ys = np.meshgrid(np.arange(-50, 51, 2.0), np.arange(-50, 51, 2.0))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    g1 = np.where(xy[:, 0] > 0, -70.0, -110.0)
    g2 = np.full(len(xy), -100.0)
    return GainDatabase(xy, np.column_stack([g1, g2]), ("enb1", "enb2"))


def test_lookup_averages_nearby_points_and_is_nan_far_away():
    db = _db_east_strong()
    g = db.lookup(np.array([[20.0, 0.0], [500.0, 500.0]]), radius_m=3.0)
    assert g[0, 0] == pytest.approx(-70.0) and g[0, 1] == pytest.approx(-100.0)
    assert np.isnan(g[1]).all()


def test_mismatch_serving_uses_the_strongest_cell_and_floors_no_path():
    looked = np.array([[-70.0, -100.0], [np.nan, np.nan]])
    meas = np.array([[-72.0], [-80.0]])
    err, cov = mismatch(looked, meas, "serving", no_path_db=-160.0)
    assert cov == 0.5 and err == pytest.approx(4.0)
    err_all, _ = mismatch(looked, np.array([[np.nan, -100.0], [0, 0]]), "all", -160.0)
    assert err_all == pytest.approx((90.0**2 + 0.0) / 2)


def test_choose_angles_hides_the_shift_in_the_matching_direction():
    db = _db_east_strong()
    # A car standing at x = 10 (east, strong enb1) measures -70 dB; a 25 m shift west would
    # land at x = -15 (weak) and an east shift at x = 35 (strong): the attacker goes east.
    t = np.arange(100, 110)
    track = pd.DataFrame({"car_id": "car4", "t": t, "x": 10.0, "y": 0.0})
    meas = pd.DataFrame({"car_id": "car4", "t": t, "serving": -70.0})
    ep = AttackEpisode("car4", "offset", start=100, duration_s=10, angle_deg=180.0, magnitude_m=25)
    new, table = choose_angles([ep], track, meas, db, "serving", n_angles=8)
    shift = new[0].shift(np.array([100.0]))[0]
    assert shift[0] > 0  # an eastward direction
    assert np.hypot(*shift) == pytest.approx(25.0)
    assert table.loc[0, "mismatch_db2"] == pytest.approx(0.0)
    assert not table.loc[0, "fallback"]


def test_choose_angles_falls_back_without_coverage():
    db = _db_east_strong()
    t = np.arange(10)
    track = pd.DataFrame({"car_id": "c", "t": t, "x": 1000.0, "y": 0.0})
    meas = pd.DataFrame({"car_id": "c", "t": t, "serving": -70.0})
    ep = AttackEpisode("c", "drag", start=0, duration_s=10, angle_deg=33.0, speed_mps=1.0)
    new, table = choose_angles([ep], track, meas, db, "serving")
    assert new[0].angle_deg == 33.0 and table.loc[0, "fallback"]


def test_apply_angles_matches_the_schedule_and_rejects_other_schedules():
    eps = schedule_attacks(["a", "b", "c"], 100, 300, "offset", seed=3)
    angles = pd.DataFrame(
        {"car_id": [e.car_id for e in eps], "start": [e.start for e in eps], "angle_deg": 7.0}
    )
    out = apply_angles(eps, angles)
    assert [e.angle_deg for e in out] == [7.0] * len(eps)
    assert [(e.car_id, e.start) for e in out] == [(e.car_id, e.start) for e in eps]
    with pytest.raises(ValueError):
        apply_angles(schedule_attacks(["a", "b", "c"], 100, 300, "offset", seed=4), angles[:1])


# --- N3 -------------------------------------------------------------------------------------


def test_cell_residuals_align_with_the_previous_twin_query_and_floor_no_path():
    rows = pd.DataFrame(
        {
            "run_id": "r",
            "car_id": "c",
            "t": [1, 2, 3],
            "mc_twin_enb1": [-80.0, -81.0, -82.0],
            "mc_twin_enb2": [np.nan, -100.0, -100.0],
            "mc_meas_enb1": [-79.0, -79.0, -85.0],
            "mc_meas_enb2": [-100.0, -100.0, np.nan],
        }
    )
    assert gain_floor(rows, 10.0) == pytest.approx(-110.0)
    r = cell_residuals(rows, rows, floor_db=-110.0)
    assert np.isnan(r[0]).all()  # no twin query at t = 0
    np.testing.assert_allclose(r[1], [-79.0 + 80.0, -100.0 + 110.0])
    np.testing.assert_allclose(r[2], [-85.0 + 81.0, -110.0 + 100.0])


# --- N5 -------------------------------------------------------------------------------------


def test_decisions_and_their_rates():
    taus = np.array([0.1, 0.5, 0.9])
    q = np.array([[0.96, 1, 1], [0.5, 0.9, 1], [0.97, 1, 1], [0.2, 0.6, 0.9]])
    go = decide(q, taus, 0.1, 0.95, "lower")
    assert list(go) == [True, False, True, False]
    ok = realised_ok(np.array([1.0, 1.0, 0.5, 0.3]), 0.95, "lower")
    s = decision_stats(go, ok)
    assert s["unsafe_go_rate"] == 0.25 and s["missed_go_rate"] == 0.25
    assert s["wrong_rate"] == 0.5 and s["go_rate"] == 0.5
    d = decide(np.array([[10.0, 20, 30]]), taus, 0.9, 25.0, "upper")
    assert not d[0]
    with pytest.raises(ValueError):
        decide(q, taus, 0.2, 0.9, "lower")


# --- end to end ---------------------------------------------------------------------------


def test_e6n_end_to_end(tmp_path):
    pytest.importorskip("lightgbm")
    from test_e6 import attacked_copy, synthetic

    from qostwin.experiments.e6n import run_e6n

    ds = synthetic()
    rng = np.random.default_rng(0)
    for b, off in (("enb1", 0.0), ("enb2", -15.0)):
        ds[f"mc_twin_{b}"] = ds["twin_rt_best_gain_db"] + off
        ds[f"mc_meas_{b}"] = ds["hist_path_gain_db_last"] + off + rng.normal(0, 0.3, len(ds))
    atk = attacked_copy(ds)
    on = atk["atk_attacked"]
    atk.loc[on, "mc_twin_enb2"] += 20.0  # the false position also changes the second cell
    atk.loc[on, "mc_twin_enb1"] -= 20.0
    p_clean, p_atk = tmp_path / "clean.parquet", tmp_path / "atk.parquet"
    ds.to_parquet(p_clean)
    atk.to_parquet(p_atk)
    cfg = {
        "data": {"paths": [str(p_clean)]},
        "attacks": {"S1": [str(p_atk)]},
        "targets": ["delay_ms"],
        "horizons": [1],
        "gate_hold_s": 10,
        "detectors": {"false_alarm_rate": 0.01},
        "models": [
            {
                "id": "M1",
                "twin": {"kind": "lgbm_quantile", "use_twin": True, "params": {"n_estimators": 30}},
                "fallback": {"kind": "lgbm_quantile", "params": {"n_estimators": 30}},
            }
        ],
        "decisions": [
            {"id": "d75", "target": "delay_ms", "kind": "upper", "tau": 0.9, "train_quantile": 0.75}
        ],
    }
    run = run_e6n(cfg, seed=0, out_root=tmp_path / "runs")
    det = json.loads((run / "detection.json").read_text())
    rec = json.loads((run / "records.json").read_text())
    assert {"D1", "D2", "D2m", "D1+D2", "D1+D2m", "D1+D2+D2m"} <= set(det["S1"])
    assert det["S1"]["D2m"]["detection_rate"] == 1.0
    assert det["clean"]["D2m"]["false_alarm_rate"] <= 0.02
    crps = [r for r in rec if r["analysis"] == "crps" and r["scenario"] == "S1"]
    assert {r["subset"] for r in crps} == {"under_attack", "honest_cars"}
    assert "crps|D1+D2m" in crps[0]
    dec = [r for r in rec if r["analysis"] == "decision"]
    assert {r["forecast"] for r in dec} >= {"twin", "fallback", "D1+D2", "D1+D2m"}
    # mc_ columns are never model inputs
    from qostwin.experiments.e1 import feature_columns

    assert not [c for c in feature_columns(ds, False, True) if c.startswith("mc_")]


def test_attach_cells_aligns_twin_query_and_measurement(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "attach_cells", Path(__file__).parents[1] / "scripts/data/attach_cells.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ds = pd.DataFrame({"run_id": "r", "car_id": "car4", "t": [5, 5, 6], "h": [1, 2, 1]})
    twin = pd.DataFrame(
        {
            "car_id": "car4",
            "t": [5, 5, 5, 6],
            "h": [1, 1, 2, 1],
            "sample": 0,
            "bs_id": ["enb1", "enb2", "enb1", "enb1"],
            "gain_rt_db": [-80.0, -300.0, -99.0, -81.0],
        }
    )
    sionna = pd.DataFrame(
        {"car_id": "car4", "t": [4, 5], "bs_id": "enb1", "gain_rt_db": [-70.0, -71.0]}
    )
    out = mod.cell_columns(ds, twin, sionna)
    assert list(out["mc_twin_enb1"]) == [-80.0, -80.0, -81.0]  # the h = 1 query only
    assert np.isnan(out["mc_twin_enb2"]).all()  # -300 = no path
    assert list(out["mc_meas_enb1"]) == [-70.0, -70.0, -71.0]  # Sionna log of t - 1


def test_gain_database_keeps_one_row_per_real_position():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-500, 500, size=(300, 2))  # scattered: every x and y value is distinct
    rows = pd.DataFrame(
        {
            "x": np.repeat(xy[:, 0], 2),
            "y": np.repeat(xy[:, 1], 2),
            "bs_id": np.tile(["enb1", "enb2"], 300),
            "gain_db": np.tile([-80.0, np.nan], 300),
        }
    )
    db = GainDatabase.from_frame(rows)
    assert len(db.xy) == 300 and db.bs_ids == ("enb1", "enb2")
    assert np.isnan(db.gains[:, 1]).all() and (db.gains[:, 0] == -80.0).all()
