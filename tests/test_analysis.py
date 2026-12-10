"""Tests for scripts/analysis/reviewer_analyses.py on synthetic predictions."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    path = ROOT / "scripts" / "analysis" / "reviewer_analyses.py"
    spec = importlib.util.spec_from_file_location("reviewer_analyses", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TAUS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])


def synthetic_preds(seed=0):
    """Two Gaussian forecasters of N(0, 1) outcomes: 'T' is right, 'B' is too wide (worse)."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(3):
        for car in range(4):
            for h in (1, 2):
                t = np.arange(200)
                y = rng.normal(size=t.size)
                for model, sd in (("T", 1.0), ("B", 2.0)):
                    q = stats.norm.ppf(TAUS)[None, :] * sd * np.ones((t.size, 1))
                    f = pd.DataFrame(q, columns=[f"q{x:.3f}" for x in TAUS])
                    f = f.assign(
                        run_id=f"r{r}",
                        car_id=f"c{car}",
                        t=t,
                        h=h,
                        target="delay_ms",
                        model=model,
                        calibration="none",
                        subset="main",
                        y=y,
                    )
                    rows.append(f)
                    rows.append(f.assign(calibration="aci"))
    return pd.concat(rows, ignore_index=True)


def test_per_seed_and_multiple_testing():
    mod = load_script()
    preds = mod.row_crps(synthetic_preds())
    crps, gains = mod.per_seed(preds, [("T", "B")])
    assert len(gains) == 3 and (gains["change_pct"] < 0).all()  # T beats B in every run
    mt = mod.multiple_testing(preds, [("T", "B")], n_boot=500)
    assert len(mt) == 2  # two horizons
    assert (mt["ci_hi_pct"] < 0).all() and (mt["p_holm"] <= 0.01).all()
    assert (mt["p_holm"] >= mt["p"]).all() and (mt["p_bh"] >= mt["p"]).all()


def test_conditional_coverage_groups():
    mod = load_script()
    preds = mod.row_crps(synthetic_preds())
    keys = preds[["run_id", "car_id", "t", "h"]].drop_duplicates()
    data = keys.assign(
        now_speed_kmh=np.where(keys["car_id"] == "c0", 72.0, 30.0),
        now_los=(keys["t"] % 2).astype(float),
        now_cell_load=keys["t"].astype(float),
    )
    cc = mod.conditional_coverage(preds, data)
    t_speed = cc[(cc["model"] == "T") & (cc["by"] == "speed")].set_index("group")
    assert set(t_speed.index) == {"30 km/h", "72 km/h"}
    assert t_speed.loc["30 km/h", "coverage"] == pytest.approx(0.9, abs=0.03)
    b = cc[(cc["model"] == "B") & (cc["by"] == "h")]
    assert (b["coverage"] > 0.99).all()  # twice too wide
    assert set(cc["by"]) == {"speed", "path", "load", "h"}


def test_scalability_helpers():
    path = ROOT / "scripts" / "bench" / "scalability.py"
    spec = importlib.util.spec_from_file_location("scalability", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pool = pd.DataFrame({"x_hat": np.arange(10.0), "y_hat": np.arange(10.0)})
    xy = mod.sample_positions(pool, 4, np.random.default_rng(0))
    assert xy.shape == (4, 2) and len(set(xy[:, 0])) == 4
    with pytest.raises(ValueError):
        mod.sample_positions(pool, 11, np.random.default_rng(0))
    s = mod.summarize({"total": [100.0] * 19 + [2000.0], "raytrace": [50.0] * 20})
    assert s["total_median_ms"] == 100.0 and s["raytrace_p95_ms"] == 50.0
    assert s["total_p95_ms"] == pytest.approx(100.0 + 0.05 * 1900.0)
    assert s["meets_deadline"] is True
    assert mod.peak_memory_mb() > 0


def load_tab_jtit():
    path = ROOT / "scripts" / "figures" / "tab_jtit.py"
    spec = importlib.util.spec_from_file_location("tab_jtit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tab_jtit_twin_gain_and_formatting():
    mod = load_tab_jtit()
    rows = []
    for model, crps in (("B2", 2.0), ("M1", 1.5), ("B2-2P", 1.0), ("M1-2P", 1.1)):
        for h in (1, 2):
            for cal in ("none", "aci"):
                rows.append(
                    {
                        "target": "pdr",
                        "model": model,
                        "h": h,
                        "subset": "main",
                        "calibration": cal,
                        "crps": crps * (h if cal == "none" else 10),
                    }
                )
    g = mod.twin_gain(pd.DataFrame(rows))
    assert g["M1/pdr"] == pytest.approx(-25.0) and g["M1-2P/pdr"] == pytest.approx(10.0)
    assert "M1/delay_ms" not in g
    assert mod.fmt_pct(-0.04) == "0.0" and mod.fmt_pct(2.26) == "+2.3"
    assert mod.fmt_pct(float("nan")) == "--"


def test_tab_jtit_d3_summary_averages_horizons():
    mod = load_tab_jtit()
    det = {
        "S3-x": {
            "pdr/h1/D3": {"detection_rate": 0.2, "delay_s": 2.0, "false_alarm_rate": 0.004},
            "pdr/h2/D3": {"detection_rate": 0.4, "delay_s": 4.0, "false_alarm_rate": 0.002},
        }
    }
    s = mod.d3_summary(det, "S3-x")
    assert s.loc["pdr", "detection_rate"] == pytest.approx(0.3)
    assert s.loc["pdr", "delay_s"] == pytest.approx(3.0)


def test_tab_jtit_holm_wins_counts_significant_improvements_only():
    mod = load_tab_jtit()
    tests = pd.DataFrame(
        {
            "target": ["pdr"] * 4 + ["delay_ms"],
            "pair": ["M1 vs B2"] * 3 + ["M1-2P vs B2-2P", "M1 vs B2"],
            "change_pct": [-3.0, -1.0, +2.0, -5.0, -4.0],
            "p_holm": [0.01, 0.2, 0.01, 0.01, 0.01],
        }
    )
    assert mod.holm_wins(tests, "pdr", "M1 vs B2") == 1  # worse-but-significant not counted
    assert mod.holm_wins(tests, "pdr", "M1-2P vs B2-2P") == 1
    assert mod.holm_wins(tests, "lat95_ms", "M1 vs B2") == 0


def test_tab_jtit_scalability_table_reads_bench(tmp_path):
    import json

    mod = load_tab_jtit()
    keys = ["raytrace", "features", "learner", "calibration", "total"]
    r = {f"{k}_median_ms": 1000.0 * (i + 1) for i, k in enumerate(keys)}
    r.update(n_cars=10, total_p95_ms=12345.6)
    (tmp_path / "11-scalability").mkdir()
    (tmp_path / "11-scalability" / "bench.json").write_text(json.dumps({"results": [r]}))
    tex = mod.scalability_table(tmp_path)
    assert "10 & 1\\,000 & 2\\,000 & 3\\,000 & 4\\,000 & 5\\,000 & 12\\,346 \\\\" in tex
    assert "Fewer rays" not in tex  # missing runs are skipped


def test_select_subset_relabels_and_drops_other_subsets():
    mod = load_script()
    preds = pd.DataFrame({"subset": ["main", "shift", "shift_no_path"], "v": [1, 2, 3]})
    assert mod.select_subset(preds, "main") is preds
    out = mod.select_subset(preds, "shift")
    assert out["v"].tolist() == [2] and out["subset"].tolist() == ["main"]
    with pytest.raises(ValueError):
        mod.select_subset(preds, "missing")


def test_tab_jtit_highload_table(tmp_path):
    mod = load_tab_jtit()
    comp = tmp_path / "17-highload" / "compare"
    comp.mkdir(parents=True)
    keys = [
        ("pdr", "M1 vs B2"),
        ("delay_ms", "M1 vs B2"),
        ("lat95_ms", "M1 vs B2"),
        ("pdr", "M1-2P vs B2-2P"),
    ]
    rows, cov, tests = [], [], []
    for subset, run in (("main", "normal"), ("main", "highload"), ("shift", "e5")):
        for i, (t, pair) in enumerate(keys):
            rows.append(
                {"subset": subset, "target": t, "pair": pair, "change_pct": -1.0 - i, "run": run}
            )
        for t in ("delay_ms", "lat95_ms"):
            cov.append(
                {
                    "subset": subset,
                    "target": t,
                    "model": "M1",
                    "calibration": "aci",
                    "coverage_90": 0.9,
                    "run": run,
                }
            )
    pd.DataFrame(rows).to_csv(comp / "crps_pairs.csv", index=False)
    pd.DataFrame(cov).to_csv(comp / "coverage.csv", index=False)
    for t, pair in keys:
        tests.append({"target": t, "pair": pair, "change_pct": -2.0, "p_holm": 0.01})
    for d in (
        "15-analyses/08-sigma0-s147",
        "17-highload/e2-analyses",
        "17-highload/e5-shift-analyses-shift",
    ):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(tests).to_csv(tmp_path / d / "multiple_testing.csv", index=False)
    tex = mod.highload_table(tmp_path)
    assert (
        "High load, retrained & -1.0$^{1}$ & -2.0$^{1}$ & -3.0$^{1}$ & -4.0$^{1}$ "
        "& 0.900 & 0.900 \\\\" in tex
    )
