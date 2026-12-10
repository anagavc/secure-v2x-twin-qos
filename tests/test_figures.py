"""Tests for the figure helpers and an end-to-end smoke run of every figure and table script
on a SYNTHETIC E1 run (made-up values)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qostwin.eval import reliability_bins, stratified_block_bootstrap_ci
from qostwin.eval.figures import central_band, paired_crps_difference

ROOT = Path(__file__).resolve().parents[1]

# The synthetic horizon dataset of the E1 tests.
from test_e1 import horizon_parquet, oracle_parquet  # noqa: E402, F401


def test_stratified_bootstrap_weights_runs_by_length_and_keeps_constants_exact():
    mean, lo, hi = stratified_block_bootstrap_ci([np.ones(30), np.zeros(10)], block_len=5)
    assert mean == pytest.approx(0.75)
    # Each run is constant, so resampling within runs never changes the pooled mean.
    assert lo == pytest.approx(0.75) and hi == pytest.approx(0.75)


def test_stratified_bootstrap_interval_covers_zero_for_noise_and_not_for_a_shift():
    rng = np.random.default_rng(0)
    noise = [rng.normal(size=400) for _ in range(3)]
    _, lo, hi = stratified_block_bootstrap_ci(noise, block_len=10, seed=1)
    assert lo < 0 < hi
    _, lo, hi = stratified_block_bootstrap_ci([x - 0.5 for x in noise], block_len=10, seed=1)
    assert hi < 0


def test_reliability_bins_by_hand():
    p = np.array([0.05, 0.05, 0.95, 0.95, 0.95, 0.95])
    event = np.array([0, 1, 1, 1, 1, 0])
    mean_p, freq, count = reliability_bins(p, event)
    np.testing.assert_allclose(mean_p, [0.05, 0.95])
    np.testing.assert_allclose(freq, [0.5, 0.75])
    np.testing.assert_array_equal(count, [2, 4])


def synthetic_predictions(n_seconds=300, seed=0):
    """Two runs x 2 cars x 1 horizon. Model A knows the mean; model B is off by 0.5."""
    rng = np.random.default_rng(seed)
    taus = np.array([0.05, 0.2, 0.5, 0.8, 0.95])
    z = np.array([-1.645, -0.842, 0.0, 0.842, 1.645])
    rows = []
    for run in ("r1", "r2"):
        for car in (1, 2):
            t = np.arange(n_seconds)
            mu = np.sin(t / 20)
            y = mu + rng.normal(size=n_seconds)
            for model, shift in (("A", 0.0), ("B", 0.5)):
                frame = pd.DataFrame(
                    {
                        "run_id": run,
                        "car_id": car,
                        "t": t,
                        "h": 1,
                        "target": "delay_ms",
                        "model": model,
                        "calibration": "none",
                        "subset": "main",
                        "y": y,
                    }
                )
                q = (mu + shift)[:, None] + z[None, :]
                rows.append(
                    pd.concat([frame, pd.DataFrame(q, columns=[f"q{x:.3f}" for x in taus])], axis=1)
                )
    return pd.concat(rows, ignore_index=True)


def test_paired_difference_finds_the_better_model():
    preds = synthetic_predictions()
    out = paired_crps_difference(preds, "delay_ms", "A", "B", n_boot=300)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["diff"] < 0 and row["hi"] < 0
    assert row["rel"] == pytest.approx(row["diff"] / row["crps_b"])
    same = paired_crps_difference(preds, "delay_ms", "A", "A", n_boot=100).iloc[0]
    assert same["diff"] == pytest.approx(0) and same["lo"] == pytest.approx(0)


def test_central_band_reads_the_matching_quantiles():
    preds = synthetic_predictions(10)
    lo, hi = central_band(preds, 0.9)
    np.testing.assert_allclose(lo, preds["q0.050"])
    np.testing.assert_allclose(hi, preds["q0.950"])
    with pytest.raises(ValueError):
        central_band(preds, 0.5)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "figures" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def e1_run(horizon_parquet, tmp_path_factory):  # noqa: F811
    pytest.importorskip("lightgbm")
    from test_e1 import small_config

    from qostwin.experiments.e1 import run_e1

    cfg = small_config(horizon_parquet)
    cfg["models"] = [
        {"id": "B1", "kind": "persistence"},
        {"id": "B2", "kind": "lgbm_quantile", "params": {"n_estimators": 20}},
        {"id": "M1", "kind": "lgbm_quantile", "use_oracle": True, "params": {"n_estimators": 20}},
        {
            "id": "B2-2P",
            "kind": "two_part_lgbm",
            "targets": ["pdr"],
            "params": {"n_estimators": 20},
        },
        {
            "id": "M1-2P",
            "kind": "two_part_lgbm",
            "use_oracle": True,
            "targets": ["pdr"],
            "params": {"n_estimators": 20},
        },
    ]
    cfg["calibration"] = ["none", "split_cqr", "aci", "parts"]
    cfg["bootstrap"] = {"block_len_s": 5, "n_boot": 20}
    return run_e1(cfg, seed=0, out_root=tmp_path_factory.mktemp("runs"))


def test_every_figure_and_table_script_runs(e1_run, tmp_path):
    pytest.importorskip("matplotlib")
    figs, tabs = tmp_path / "figures", tmp_path / "tables"
    for name in (
        "fig_crps_vs_horizon",
        "fig_coverage",
        "fig_pit",
        "fig_p1_reliability",
        "fig_example",
    ):
        assert load_script(name).main(str(e1_run), str(figs)).exists()
    assert load_script("fig_twin_gain").main(str(e1_run), str(figs), str(tabs)).exists()
    gain = pd.read_csv(tabs / "e1_twin_gain.csv")
    assert {"pdr", "delay_ms"} <= set(gain["target"])
    assert (gain["lo"] <= gain["diff"]).all() and (gain["diff"] <= gain["hi"]).all()
    main_tex, two_tex, no_path_tex = load_script("tab_e1").main(str(e1_run), str(tabs))
    assert "ACI" in no_path_tex.read_text()
    text = main_tex.read_text()
    assert "\\toprule" in text and "M1-2P" in text
    assert "per part" in two_tex.read_text()


def test_retained_share():
    share = load_script("fig_e2_twin_vs_oracle").retained_share
    np.testing.assert_allclose(share([-0.5, -1.0, 0.2], [-1.0, -1.0, -1.0]), [0.5, 1.0, -0.2])
    assert np.isnan(share([-0.5], [0.0])).all() and np.isnan(share([-0.5], [0.3])).all()


def test_format_change_marks_significance():
    from qostwin.eval.figures import format_change as fmt

    assert fmt(-0.076, -0.09, -0.06) == "\\textbf{-7.6}"
    assert fmt(0.032, 0.01, 0.05) == "+3.2$^{*}$"
    assert fmt(0.004, -0.01, 0.02) == "+0.4"
    assert fmt(-0.0002, -0.01, 0.01) == "0.0"


@pytest.fixture(scope="module")
def e2_run(oracle_parquet, tmp_path_factory):  # noqa: F811
    """E2 on the synthetic data, with twin features = oracle features plus 3 dB of noise."""
    pytest.importorskip("lightgbm")
    from test_e1 import small_config

    from qostwin.experiments.e1 import run_e1

    ds = pd.read_parquet(oracle_parquet)
    rng = np.random.default_rng(1)
    for col in [c for c in ds.columns if c.startswith("oracle_")]:
        twin = "twin_" + col.removeprefix("oracle_")
        ds[twin] = ds[col]
        if col == "oracle_rt_best_gain_db":
            ds[twin] = ds[col] + rng.normal(0, 3, len(ds))
    root = tmp_path_factory.mktemp("e2")
    path = root / "twin.parquet"
    ds.to_parquet(path, index=False)
    lgbm = {"n_estimators": 20}
    cfg = small_config(path)
    cfg["experiment"] = "e2"
    cfg["models"] = [
        {"id": "B2", "kind": "lgbm_quantile", "params": lgbm},
        {"id": "M1o", "kind": "lgbm_quantile", "use_oracle": True, "params": lgbm},
        {"id": "M1", "kind": "lgbm_quantile", "use_twin": True, "params": lgbm},
        {"id": "B2-2P", "kind": "two_part_lgbm", "targets": ["pdr"], "params": lgbm},
        {
            "id": "M1-2Po",
            "kind": "two_part_lgbm",
            "use_oracle": True,
            "targets": ["pdr"],
            "params": lgbm,
        },
        {
            "id": "M1-2P",
            "kind": "two_part_lgbm",
            "use_twin": True,
            "targets": ["pdr"],
            "params": lgbm,
        },
    ]
    cfg["calibration"] = ["none"]
    cfg["bootstrap"] = {"block_len_s": 5, "n_boot": 20}
    return run_e1(cfg, seed=0, out_root=root / "runs")


def test_e2_figure_script_runs(e2_run, tmp_path):
    pytest.importorskip("matplotlib")
    assert e2_run.parent.name == "e2"
    script = load_script("fig_e2_twin_vs_oracle")
    runs = script.parse_runs([f"0={e2_run}", f"1={e2_run}"])
    assert script.main(runs, str(tmp_path / "figures"), str(tmp_path / "tables")).exists()
    table = pd.read_csv(tmp_path / "tables" / "e2_twin_vs_oracle.csv")
    assert {"oracle", "twin"} == set(table["kind"])
    assert set(table["panel"]) >= {"PDR, two-part", "Mean delay (ms)"}
    oracle = table[table["kind"] == "oracle"]
    np.testing.assert_allclose(oracle["retained"].dropna(), 1.0)
    tex = (tmp_path / "tables" / "e2_twin_gain.tex").read_text()
    assert "\\toprule" in tex and "$\\sigma_p = 1$~m" in tex and "PDR, two-part" in tex


def test_e3_coverage_table_averages_over_horizons():
    script = load_script("fig_e3_calibration")
    summary = pd.DataFrame(
        {
            "sigma_p": ["0"] * 4,
            "target": ["delay_ms", "delay_ms", "lat95_ms", "lat95_ms"],
            "model": ["M1"] * 4,
            "calibration": ["none"] * 4,
            "h": [1, 2, 1, 2],
            "coverage_90": [0.80, 0.90, 0.92, 0.94],
            "width_90": [1.0, 3.0, 10.0, 20.0],
        }
    )
    tex = script.latex_coverage_table(summary)
    assert "M1 & raw & 0.850 & 0.930 & 15.0 \\\\" in tex
    assert "$\\sigma_p = 0$~m" in tex


def test_e3_script_runs(e2_run, tmp_path):
    pytest.importorskip("matplotlib")
    script = load_script("fig_e3_calibration")
    runs = script.parse_runs([f"0={e2_run}", f"1={e2_run}"])
    assert script.main(runs, str(tmp_path / "figures"), str(tmp_path / "tables")).exists()
    summary = pd.read_csv(tmp_path / "tables" / "e3_coverage.csv")
    assert set(summary["sigma_p"]) == {0, 1} and set(summary["model"]) == {"M1"}
    assert summary["coverage_90"].between(0, 1).all()
    assert "\\toprule" in (tmp_path / "tables" / "e3_coverage.tex").read_text()


@pytest.fixture(scope="module")
def e5_run(e2_run, tmp_path_factory):
    """E5 on the synthetic data: the E2 twin dataset for training and, as the held-out scenario,
    the same rows under a new run_id with the twin gain shifted by 6 dB."""
    import yaml

    from qostwin.experiments.e1 import run_e1

    cfg = yaml.safe_load((e2_run / "config.yaml").read_text())
    train_path = cfg["data"]["paths"][0]
    held = pd.read_parquet(train_path).assign(run_id="new-sites")
    held["twin_rt_best_gain_db"] = held["twin_rt_best_gain_db"] - 6.0
    root = tmp_path_factory.mktemp("e5")
    held_path = root / "held_out.parquet"
    held.to_parquet(held_path, index=False)
    cfg.pop("seed", None)
    cfg["experiment"] = "e5"
    cfg["data"]["test_paths"] = [str(held_path)]
    cfg["calibration"] = ["none", "split_cqr", "aci"]
    return run_e1(cfg, seed=0, out_root=root / "runs")


def test_e5_script_runs(e5_run, tmp_path):
    pytest.importorskip("matplotlib")
    script = load_script("fig_e5_shift")
    assert script.main(str(e5_run), str(tmp_path / "figures"), str(tmp_path / "tables")).exists()
    crps = (tmp_path / "tables" / "e5_crps.tex").read_text()
    assert "before & after" in crps and "M1-2P" in crps
    gains = pd.read_csv(tmp_path / "tables" / "e5_twin_gain.csv")
    assert set(gains["subset"]) == {"main", "shift"}
    assert {"PDR, two-part", "Mean delay"} <= set(gains["pair"])
    assert "after" in (tmp_path / "tables" / "e5_twin_gain.tex").read_text()


def test_e5_crps_table_averages_over_horizons():
    script = load_script("fig_e5_shift")
    metrics = pd.DataFrame(
        {
            "target": ["delay_ms"] * 4,
            "model": ["B2"] * 4,
            "calibration": ["none"] * 4,
            "subset": ["main", "main", "shift", "shift"],
            "h": [1, 2, 1, 2],
            "crps": [7.0, 9.0, 16.0, 20.0],
        }
    )
    assert "B2 & 8.00 & 18.00 \\\\" in script.crps_table(metrics)


def test_e4_script_runs(e2_run, tmp_path):
    pytest.importorskip("matplotlib")
    script = load_script("fig_e4_fidelity")
    runs = script.parse_pairs([f"reference={e2_run}", f"low={e2_run}"])
    rt = {"reference": 34.5, "low": 16.4}
    assert script.main(runs, rt, str(tmp_path / "figures"), str(tmp_path / "tables")).exists()
    table = pd.read_csv(tmp_path / "tables" / "e4_fidelity.csv")
    assert set(table["level"]) == {"reference", "low"}
    # The same run under two labels gives the same CRPS change.
    two_part = table[table["pair"] == "PDR, two-part"].set_index("level")["rel_mean"]
    assert two_part["reference"] == pytest.approx(two_part["low"])
    tex = (tmp_path / "tables" / "e4_fidelity.tex").read_text()
    assert "reference & 34.5" in tex and "low & 16.4" in tex


def test_e4_table_formats_change_and_significance_counts():
    script = load_script("fig_e4_fidelity")
    table = pd.DataFrame(
        [
            {
                "level": "low-B",
                "rt_ms": 16.4,
                "pair": "Mean delay",
                "rel_mean": -0.031,
                "n_better": 4,
                "n_worse": 0,
                "n_h": 5,
                "aci_coverage_90": 0.9,
            },
        ]
    )
    assert "low-B & 16.4 & -3.1\\% & 4/0 \\\\" in script.latex_fidelity_table(table)


def test_rescore_reproduces_the_scores_of_a_fresh_run(horizon_parquet, tmp_path):  # noqa: F811
    import json

    from test_e1 import small_config

    from qostwin.experiments.e1 import run_e1

    cfg = small_config(horizon_parquet)
    cfg["targets"] = ["pdr", "delay_ms"]
    cfg["models"] = [{"id": "B2", "kind": "lgbm_quantile", "params": {"n_estimators": 30}}]
    cfg["calibration"] = ["none", "split_cqr"]
    run = run_e1(cfg, seed=0, out_root=tmp_path)
    fresh = json.loads((run / "metrics.json").read_text())
    # Corrupt the scores the rescore recomputes; it must restore them from the predictions.
    corrupt = [{**rec, "crps": -1.0, "pit_calibration_error": -1.0} for rec in fresh]
    (run / "metrics.json").write_text(json.dumps(corrupt))
    spec = importlib.util.spec_from_file_location(
        "rescore_run", ROOT / "scripts" / "rescore_run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(str(run))
    after = json.loads((run / "metrics.json").read_text())
    assert (run / "metrics.before_rescore.json").exists()
    for a, f in zip(after, fresh, strict=True):
        for key in ("crps", "pinball", "pit_calibration_error", "crps_ci_lo", "crps_ci_hi"):
            assert a[key] == pytest.approx(f[key], nan_ok=True), key
