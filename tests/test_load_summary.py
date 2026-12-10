"""Tests for scripts/analysis/load_summary.py (high-load setting, reviewer comment 9)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    path = ROOT / "scripts" / "analysis" / "load_summary.py"
    spec = importlib.util.spec_from_file_location("load_summary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_flow_summary_means_and_from_t():
    m = load_script()
    fm = pd.DataFrame(
        {
            "t": [1, 2, 3, 4],
            "pdr": [0.0, 1.0, 0.5, np.nan],
            "mean_delay_s": [np.nan, 0.010, 0.020, 0.030],
            "delay_p95_s": [np.nan, 0.020, 0.040, 0.060],
            "sinr_db": [0.0, 10.0, 20.0, 30.0],
        }
    )
    s = m.flow_summary(fm, from_t=2)
    assert s["car_seconds"] == 3
    assert s["mean_pdr"] == pytest.approx(0.75)  # NaN row (nothing sent) left out
    assert s["share_pdr_1"] == pytest.approx(0.5)
    assert s["mean_delay_ms"] == pytest.approx(20.0)
    assert s["mean_lat95_ms"] == pytest.approx(40.0)
    assert s["mean_sinr_db"] == pytest.approx(20.0)


def test_rb_summary_per_cell_then_over_cells():
    m = load_script()
    rb = pd.DataFrame(
        {
            "Time": [1, 1, 2, 2, 3, 3],
            "CellId": [1, 2, 1, 2, 1, 2],
            "DlRbUtil": [0.9, 0.9, 0.2, 0.4, 0.4, 0.8],
            "DlRbUtilBackground": [0.0, 0.0, 0.1, 0.2, 0.1, 0.4],
            "TransportBlocks": [10, 10, 10, 10, 10, 10],
            "UnmatchedTbs": [5, 5, 1, 0, 0, 1],
        }
    )
    s = m.rb_summary(rb, from_t=2)
    assert s["rb_util_per_cell"] == {1: 0.3, 2: 0.6}
    assert s["rb_util_mean"] == pytest.approx(0.45)
    assert s["rb_util_background_mean"] == pytest.approx(0.2)
    assert s["unmatched_tb_share"] == pytest.approx(2 / 40)
