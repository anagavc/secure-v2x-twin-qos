"""Tests for scripts/analysis/highload_compare.py."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    path = ROOT / "scripts" / "analysis" / "highload_compare.py"
    spec = importlib.util.spec_from_file_location("highload_compare", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def metrics():
    rows = []
    for h, (m1, b2) in enumerate([(0.8, 1.0), (1.2, 1.0)], start=1):
        for model, crps in (("M1", m1), ("B2", b2)):
            for cal, cov in (("none", 0.8), ("aci", 0.9)):
                rows.append(
                    {
                        "subset": "main",
                        "target": "pdr",
                        "h": h,
                        "model": model,
                        "calibration": cal,
                        "crps": crps if cal == "none" else 9.0,
                        "coverage_90": cov + 0.02 * h,
                        "width_90": float(h),
                    }
                )
    return pd.DataFrame(rows)


def test_crps_pairs_means_over_horizons_uncalibrated_only():
    m = load_script()
    out = m.crps_pairs(metrics())
    assert len(out) == 1
    r = out.iloc[0]
    assert r["pair"] == "M1 vs B2"
    assert r["crps_twin"] == pytest.approx(1.0) and r["crps_base"] == pytest.approx(1.0)
    assert r["change_pct"] == pytest.approx(0.0)


def test_coverage_means_over_horizons():
    m = load_script()
    out = m.coverage(metrics())
    r = out[(out["model"] == "M1") & (out["calibration"] == "aci")].iloc[0]
    assert r["coverage_90"] == pytest.approx(0.93)
    assert r["width_90"] == pytest.approx(1.5)
