"""End-to-end test of the E1 runner on a SYNTHETIC Source A run (made-up values, real layout)."""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import yaml
from test_source_a import FM_HEADER, fm_row

from qostwin.data.horizon import build_horizon_dataset, split_time_blocks
from qostwin.data.source_a import load_flowmonitor
from qostwin.experiments.e1 import (
    crps_interval,
    feature_columns,
    results_table,
    run_e1,
    split_validation_tail,
)

pytest.importorskip("lightgbm")
HAS_TORCH = importlib.util.find_spec("torch") is not None


@pytest.fixture(scope="module")
def horizon_parquet(tmp_path_factory):
    """4 cars x 240 s. PDR falls when the path gain is low; gain -300 every 15th second."""
    rng = np.random.default_rng(0)
    rows = [FM_HEADER]
    for flow in range(1, 5):
        gain, cum_rx, cum_delay = -80.0, 0, 0.0
        for t in range(1, 241):
            gain = float(np.clip(gain + rng.normal(0, 2), -110, -70))
            no_path = t % 15 == 0
            pdr = 0.0 if no_path else float(np.clip(1 - max(0, -95 - gain) / 15, 0, 1))
            rx = int(rng.binomial(100, pdr))
            delay = 0.005 + 0.0005 * max(0, -90 - gain)
            cum_rx += rx
            cum_delay += rx * delay
            avg = cum_delay / cum_rx if cum_rx else 0.0
            rows.append(fm_row(t, flow, 100, rx, avg, gain=-300.0 if no_path else gain))
    root = tmp_path_factory.mktemp("e1")
    csv = root / "fm.csv"
    csv.write_text("\n".join(rows) + "\n")
    ds = build_horizon_dataset(load_flowmonitor(csv), horizons=(1, 3), window=5)
    ds["split"] = split_time_blocks(ds)
    ds["run_id"] = "synthetic"
    path = root / "ds.parquet"
    ds.to_parquet(path, index=False)
    return path


def small_config(path):
    return {
        "experiment": "e1",
        "data": {"paths": [str(path)]},
        "targets": ["pdr", "delay_ms"],
        "horizons": [1, 3],
        "mask_no_path": True,
        "val_fraction": 0.2,
        "taus": None,
        "bootstrap": {"block_len_s": 5, "n_boot": 50},
        "models": [
            {"id": "B1", "kind": "persistence"},
            {"id": "B2", "kind": "lgbm_quantile", "params": {"n_estimators": 30}},
        ]
        + (
            [
                {"id": "B4", "kind": "stenhammar_mlp", "params": {"max_epochs": 3}},
                {"id": "M3", "kind": "mdn", "params": {"max_epochs": 3}},
            ]
            if HAS_TORCH
            else []
        ),
    }


def test_feature_columns_exclude_targets_and_ids(horizon_parquet):
    ds = pd.read_parquet(horizon_parquet)
    cols = feature_columns(ds, use_oracle=True)
    assert cols and not any(c.startswith(("y_", "target_")) for c in cols)
    assert not {"car_id", "t", "h", "split", "run_id"} & set(cols)
    assert "lag_pdr_0" in cols


def test_validation_tail_has_no_label_overlap(horizon_parquet):
    ds = pd.read_parquet(horizon_parquet)
    train = ds[(ds["h"] == 3) & (ds["split"] == "train")]
    fit, val = split_validation_tail(train, 0.2, h=3)
    assert (fit["t"] + 3).max() < val["t"].min()
    assert len(val) > 0 and len(fit) > len(val)


def test_e1_runs_end_to_end(horizon_parquet, tmp_path):
    run_dir = run_e1(small_config(horizon_parquet), seed=0, out_root=tmp_path)
    for name in ("config.yaml", "metrics.json", "predictions.parquet", "table.md", "log.txt"):
        assert (run_dir / name).exists()
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["seed"] == 0
    metrics = pd.DataFrame(json.loads((run_dir / "metrics.json").read_text()))
    main = metrics[metrics["subset"] == "main"]
    assert set(main["model"]) == {m["id"] for m in small_config(horizon_parquet)["models"]}
    assert set(main["target"]) == {"pdr", "delay_ms"}
    assert (main["crps"] >= 0).all()
    assert main["coverage_90"].between(0, 1).all()
    # No-path seconds are scored only as their own subset, and only where a target exists.
    no_path = metrics[metrics["subset"] == "no_path"]
    assert set(no_path["target"]) == {"pdr"}
    preds = pd.read_parquet(run_dir / "predictions.parquet")
    pdr = preds[preds["target"] == "pdr"]
    q_cols = [c for c in preds.columns if c.startswith("q")]
    assert pdr[q_cols].to_numpy().min() >= 0 and pdr[q_cols].to_numpy().max() <= 1
    assert (np.diff(preds[q_cols].to_numpy(), axis=1) >= 0).all()
    # Every model's delay quantiles are in ms, like y (B1 once reported seconds).
    delay = preds[(preds["target"] == "delay_ms") & (preds["subset"] == "main")]
    for model, part in delay.groupby("model"):
        ratio = part["q0.500"].median() / part["y"].median()
        assert 0.2 < ratio < 5, f"{model} delay quantiles look like the wrong unit"
    # Only test-block rows are scored.
    ds = pd.read_parquet(horizon_parquet)
    test_t = ds.loc[ds["split"] == "test", "t"]
    assert preds["t"].min() >= test_t.min()


def test_results_table_lists_models_in_config_order():
    metrics = pd.DataFrame(
        [
            {
                "target": "pdr",
                "subset": "main",
                "h": h,
                "model": m,
                "n": 10,
                "crps": 0.1,
                "coverage_90": 0.9,
                "width_90": 0.2,
            }
            for m in ("M1", "B1")
            for h in (1, 2)
        ]
    )
    text = results_table(metrics, ["B1", "M1"])
    assert text.index("| B1 |") < text.index("| M1 |")
    assert "h=2" in text


def test_e1_skips_tail_latency_when_the_data_lack_it(horizon_parquet, tmp_path):
    cfg = small_config(horizon_parquet)
    cfg["targets"] = ["pdr", "lat95_ms"]
    cfg["models"] = [{"id": "B1", "kind": "persistence"}]
    run_dir = run_e1(cfg, seed=0, out_root=tmp_path)
    metrics = pd.DataFrame(json.loads((run_dir / "metrics.json").read_text()))
    assert set(metrics["target"]) == {"pdr"}
    assert "skipping target lat95_ms" in (run_dir / "log.txt").read_text()


def test_crps_interval_keeps_runs_apart():
    """Two independent runs over the same 40 seconds must stay two series, not 40 merged
    seconds, and no bootstrap block may straddle them. Each run is resampled on its own, so
    with one run all 1s and the other all 0s every draw has the same pooled mean (zero width),
    while noise within the runs gives a real spread."""
    t = np.tile(np.arange(40), 2)
    run = np.repeat(["a", "b"], 40)
    crps = np.r_[np.ones(40), np.zeros(40)]
    lo, hi = crps_interval(t, crps, block_len=5, n_boot=200, seed=0, run_id=run)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.5)
    noisy = crps + np.random.default_rng(0).normal(0, 0.5, crps.size)
    lo, hi = crps_interval(t, noisy, block_len=5, n_boot=200, seed=0, run_id=run)
    assert hi - lo > 0.1 and lo < noisy.mean() < hi


def test_e1_reports_every_calibration_layer(horizon_parquet, tmp_path):
    cfg = small_config(horizon_parquet)
    cfg["targets"] = ["pdr"]
    cfg["models"] = [{"id": "B2", "kind": "lgbm_quantile", "params": {"n_estimators": 30}}]
    cfg["calibration"] = ["none", "split_cqr", "aci", "isotonic"]
    run_dir = run_e1(cfg, seed=0, out_root=tmp_path)
    metrics = pd.DataFrame(json.loads((run_dir / "metrics.json").read_text()))
    main = metrics[metrics["subset"] == "main"]
    assert set(main["calibration"]) == set(cfg["calibration"])
    assert main[["crps", "coverage_90", "width_90"]].notna().all().all()
    # Calibrated PDR quantiles still respect [0, 1].
    preds = pd.read_parquet(run_dir / "predictions.parquet")
    q_cols = [c for c in preds.columns if c.startswith("q")]
    assert preds[q_cols].to_numpy().min() >= 0 and preds[q_cols].to_numpy().max() <= 1
    assert "B2 / split_cqr" in (run_dir / "table.md").read_text()


def test_e1_scores_both_parts_of_a_two_part_model(horizon_parquet, tmp_path):
    cfg = small_config(horizon_parquet)
    cfg["models"] = [
        {"id": "B1", "kind": "persistence"},
        {
            "id": "M1-2P",
            "kind": "two_part_lgbm",
            "use_oracle": True,
            "targets": ["pdr"],
            "params": {"n_estimators": 30},
        },
    ]
    cfg["calibration"] = ["none", "split_cqr", "parts"]
    run_dir = run_e1(cfg, seed=0, out_root=tmp_path)
    metrics = pd.DataFrame(json.loads((run_dir / "metrics.json").read_text()))
    main = metrics[metrics["subset"] == "main"]
    # The two-part model runs only on pdr; "parts" applies only to it.
    assert set(main.loc[main["model"] == "M1-2P", "target"]) == {"pdr"}
    assert set(main.loc[main["model"] == "B1", "calibration"]) == {"none", "split_cqr"}
    two = main[main["model"] == "M1-2P"]
    assert set(two["calibration"]) == {"none", "split_cqr", "parts"}
    scored = two[two["calibration"].isin(["none", "parts"])]
    assert scored[["brier_p1", "ece_p1"]].notna().all().all()
    assert "two-part scores" in (run_dir / "table.md").read_text()


@pytest.fixture(scope="module")
def oracle_parquet(horizon_parquet, tmp_path_factory):
    """The same synthetic run with fake oracle ray-traced features: the measured gain plus noise."""
    ds = pd.read_parquet(horizon_parquet)
    rng = np.random.default_rng(1)
    gain = ds["y_path_gain_db"].where(ds["y_path_gain_db"] > -299, -110.0)
    ds["oracle_rt_best_gain_db"] = gain + rng.normal(0, 1.0, len(ds))
    ds["oracle_rt_los_any"] = (gain > -90).astype(float)
    ds["oracle_rt_n_bs_with_path"] = 1.0
    path = tmp_path_factory.mktemp("e1o") / "ds_oracle.parquet"
    ds.to_parquet(path, index=False)
    return path


def test_e1_runs_the_twin_point_and_gp_baselines(oracle_parquet, tmp_path):
    cfg = small_config(oracle_parquet)
    cfg["targets"] = ["pdr"]
    cfg["models"] = [
        {"id": "B3", "kind": "twin_point", "use_oracle": True, "targets": ["pdr"]},
        {
            "id": "B5",
            "kind": "gp_channel",
            "use_oracle": True,
            "targets": ["pdr"],
            "params": {"max_train": 300, "n_samples": 100},
        },
    ]
    cfg["calibration"] = ["none", "split_cqr"]
    run_dir = run_e1(cfg, seed=0, out_root=tmp_path)
    metrics = pd.DataFrame(json.loads((run_dir / "metrics.json").read_text()))
    main = metrics[metrics["subset"] == "main"]
    assert set(main["model"]) == {"B3", "B5"}
    raw = main[main["calibration"] == "none"].set_index(["model", "h"])
    assert (raw.loc["B3", "width_90"] == 0).all()  # a point forecast
    assert (raw.loc["B5", "width_90"] > 0).any()
    # Split CQR widens the zero-width twin point forecast.
    cqr = main[(main["model"] == "B3") & (main["calibration"] == "split_cqr")]
    assert (cqr["width_90"] > 0).all()


def test_e1_skips_a_model_whose_auxiliary_target_is_missing(horizon_parquet, tmp_path):
    ds = pd.read_parquet(horizon_parquet).drop(columns="y_path_gain_db")
    path = tmp_path / "old.parquet"
    ds.to_parquet(path, index=False)
    cfg = small_config(path)
    cfg["targets"] = ["pdr"]
    cfg["models"] = [
        {"id": "B1", "kind": "persistence"},
        {"id": "B5", "kind": "gp_channel", "use_oracle": True, "targets": ["pdr"]},
    ]
    run_dir = run_e1(cfg, seed=0, out_root=tmp_path)
    metrics = pd.DataFrame(json.loads((run_dir / "metrics.json").read_text()))
    assert set(metrics["model"]) == {"B1"}
    assert "skipping B5" in (run_dir / "log.txt").read_text()


def test_e5_scores_every_held_out_row_as_the_shift_subset(horizon_parquet, tmp_path):
    ds = pd.read_parquet(horizon_parquet)
    held_out = ds.assign(run_id="new-sites")
    held_out_path = tmp_path / "held_out.parquet"
    held_out.to_parquet(held_out_path, index=False)
    cfg = small_config(horizon_parquet)
    cfg["experiment"] = "e5"
    cfg["data"]["test_paths"] = [str(held_out_path)]
    cfg["models"] = cfg["models"][:2]
    cfg["calibration"] = ["none", "aci"]
    run_dir = run_e1(cfg, seed=0, out_root=tmp_path / "runs")
    assert run_dir.parent.name == "e5"
    metrics = pd.DataFrame(json.loads((run_dir / "metrics.json").read_text()))
    assert {"main", "no_path", "shift", "shift_no_path"} <= set(metrics["subset"])
    # Every held-out row is scored, whatever its split label, and only once per model.
    pdr = held_out[(held_out["h"] == 1) & held_out["y_pdr"].notna()]
    shift = metrics[(metrics["subset"] == "shift") & (metrics["target"] == "pdr")]
    row = shift[(shift["h"] == 1) & (shift["model"] == "B2") & (shift["calibration"] == "none")]
    assert int(row["n"].iloc[0]) == int((~pdr["target_no_path"]).sum())
    assert (pdr["split"] != "test").any()
    preds = pd.read_parquet(run_dir / "predictions.parquet")
    assert set(preds.loc[preds["subset"] == "shift", "run_id"]) == {"new-sites"}
    assert set(preds.loc[preds["subset"] == "main", "run_id"]) == {"synthetic"}


def test_e5_rejects_held_out_runs_that_reuse_a_training_run_id(horizon_parquet, tmp_path):
    cfg = small_config(horizon_parquet)
    cfg["data"]["test_paths"] = [str(horizon_parquet)]
    with pytest.raises(ValueError, match="run_id"):
        run_e1(cfg, seed=0, out_root=tmp_path)


def test_calibration_sensitivity_variants():
    from qostwin.experiments.e1 import _last_fraction, calibrate

    taus = np.array([0.05, 0.5, 0.95])
    rng = np.random.default_rng(0)
    n = 400
    q_cal = np.tile([-1.0, 0.0, 1.0], (n, 1))
    # the early calibration rows are wide, the late ones narrow
    y_cal = np.concatenate([rng.normal(0, 3, n // 2), rng.normal(0, 0.5, n // 2)])
    te = pd.DataFrame({"t": np.arange(50), "run_id": "r"})
    q = np.tile([-1.0, 0.0, 1.0], (50, 1))
    y = rng.normal(0, 0.5, 50)
    full = calibrate("split_cqr", q_cal, y_cal, q, y, te, taus, 1, 0.005)
    late = calibrate("split_cqr:0.5", q_cal, y_cal, q, y, te, taus, 1, 0.005)
    assert (late[:, 2] - late[:, 0]).mean() < (full[:, 2] - full[:, 0]).mean()
    np.testing.assert_allclose(
        calibrate("aci:0.005", q_cal, y_cal, q, y, te, taus, 1, 0.9),
        calibrate("aci", q_cal, y_cal, q, y, te, taus, 1, 0.005),
    )
    assert list(_last_fraction(10, 0.3)) == [7, 8, 9]
    with pytest.raises(ValueError):
        calibrate("split_cqr:0.5:2", q_cal, y_cal, q, y, te, taus, 1, 0.005)


def test_tail_scores_and_regimes():
    from qostwin.experiments.e1 import regime_subsets, tail_scores

    taus = np.array([0.025, 0.05, 0.5, 0.95, 0.975])
    q = np.tile([1.0, 2.0, 10.0, 40.0, 60.0], (4, 1))
    y = np.array([5.0, 50.0, 70.0, 120.0])
    out = tail_scores(y, q, taus, {"deadlines_ms": [100]}, 0.0, None)
    assert out["exceed_950"] == 0.75 and out["exceed_975"] == 0.5
    assert out["miss100_base_rate"] == 0.25
    assert 0 < out["miss100_mean_p"] < 0.025  # beyond the 0.975 quantile: the exponential tail
    pdr = tail_scores(
        np.array([0.05, 1.0]), np.tile([0.0, 0.0, 0.5, 1, 1], (2, 1)), taus, {}, 0.0, 1.0
    )
    assert pdr["severe_loss_base_rate"] == 0.5
    assert pdr["severe_loss_mean_p"] == pytest.approx(0.05 + 0.45 * 0.1 / 0.5)

    d = pd.DataFrame(
        {
            "split": ["test"] * 5 + ["train"],
            "y_pdr": [1.0, 0.5, 0.05, 1.0, np.nan, 0.0],
            "target_no_path": [False, False, False, True, False, False],
        }
    )
    reg = {k: list(v.index) for k, v in regime_subsets(d).items()}
    assert reg == {"regime_normal": [0], "regime_degraded": [1], "regime_outage": [2, 3]}
