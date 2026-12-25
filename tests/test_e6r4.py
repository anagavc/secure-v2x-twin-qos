"""Round-4 detectors and soft gate (experiments.e6r4) on the synthetic E6 fixture."""

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from test_e6 import attacked_copy, synthetic  # noqa: E402

from qostwin.experiments.e6r2 import run_e6r2  # noqa: E402
from qostwin.experiments.e6r4 import (  # noqa: E402
    blend_quantiles,
    impact_score,
    robust_standardiser,
    run_e6r4,
    soft_weight,
)


def test_robust_standardiser_median_and_mad():
    med, s = robust_standardiser(np.array([1.0, 2.0, 3.0, 4.0, 100.0, np.nan]))
    assert med == 3.0
    assert s == pytest.approx(1.4826 * 1.0)


def test_robust_standardiser_falls_back_to_std_when_mad_is_zero():
    x = np.array([0.0] * 8 + [1.0, -1.0])
    med, s = robust_standardiser(x)
    assert med == 0.0
    assert s == pytest.approx(np.std(x))


def test_impact_score_is_max_abs_z_over_columns():
    idx = pd.MultiIndex.from_tuples([("r", "a", 0), ("r", "a", 1)], names=["run_id", "car_id", "t"])
    diffs = pd.DataFrame({"pdr|h1": [1.0, 0.0], "pdr|h2": [0.0, -6.0]}, index=idx)
    std = {"pdr|h1": (0.0, 1.0), "pdr|h2": (0.0, 2.0)}
    np.testing.assert_allclose(impact_score(diffs, std).to_numpy(), [1.0, 3.0])


def test_soft_weight_and_blend():
    np.testing.assert_allclose(
        soft_weight(np.array([0.0, 1.0, 2.0, 3.0, 9.0]), 1.0, 3.0), [0, 0, 0.5, 1, 1]
    )
    q = blend_quantiles(np.array([[0.0, 2.0]]), np.array([[4.0, 6.0]]), np.array([0.25]))
    np.testing.assert_allclose(q, [[1.0, 3.0]])


def _cfg(tmp_path):
    ds = synthetic()
    ds_path, atk_path = tmp_path / "clean.parquet", tmp_path / "atk.parquet"
    ds.to_parquet(ds_path)
    attacked_copy(ds).to_parquet(atk_path)
    return {
        "data": {"paths": [str(ds_path)]},
        "attacks": {"S1": [str(atk_path)]},
        "targets": ["delay_ms"],
        "horizons": [1, 2],
        "gate_hold_s": 10,
        "detectors": {"false_alarm_rate": 0.01},
        "far_sweep": [0.02],
        "gate_only": True,
        "models": [
            {
                "id": "M1",
                "twin": {"kind": "lgbm_quantile", "use_twin": True, "params": {"n_estimators": 30}},
                "fallback": {"kind": "lgbm_quantile", "params": {"n_estimators": 30}},
            }
        ],
    }


def test_e6r4_end_to_end_and_matches_e6r2_gate(tmp_path):
    cfg = _cfg(tmp_path)
    run = run_e6r4(cfg, seed=0, out_root=tmp_path / "runs")
    rec = pd.DataFrame(json.loads((run / "records.json").read_text()))
    gates = set(rec["gate"])
    for g in ("D1+D2@0.01", "D1+D2+D5@0.01", "D1+D2c@0.01", "D1+D2@0.01/soft", "D1+D2+D5@0.02"):
        assert g in gates
    al = pd.read_parquet(run / "alarms.parquet")
    w = al["w|D1+D2@0.01/soft"]
    assert ((w >= 0) & (w <= 1)).all()
    assert (w[al["flag|D1+D2@0.01"]] == 1).all()
    th = json.loads((run / "thresholds.json").read_text())
    assert set(th["0.01"]) == {"D1", "D2", "D2c", "D5"}
    rows = pd.read_parquet(run / "rows.parquet")
    assert {"crps_twin", "crps_fallback", "crps_gated|D1+D2@0.01/soft"} <= set(rows.columns)
    # the D1+D2 gate reproduces e6r2's
    ref = run_e6r2(cfg, seed=0, out_root=tmp_path / "runs")
    r2 = pd.DataFrame(json.loads((ref / "records.json").read_text()))
    r2 = r2[(r2["analysis"] == "gate") & (r2["gate"] == "D1+D2@0.01") & (r2["pair"] == "M1")]
    k = ["target", "h", "scenario", "subset"]
    a = r2.set_index(k)[["crps_twin", "crps_gated", "crps_fallback"]].sort_index()
    b = rec[rec["gate"] == "D1+D2@0.01"].set_index(k)[a.columns].sort_index()
    pd.testing.assert_frame_equal(a, b, rtol=1e-9)
