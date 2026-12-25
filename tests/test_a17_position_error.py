"""scripts/audit/a17_round3_position_error.py: summary of the reported-position error."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

AUDIT = Path(__file__).resolve().parents[1] / "scripts/audit"


def _mod():
    sys.path.insert(0, str(AUDIT))
    spec = importlib.util.spec_from_file_location("a17", AUDIT / "a17_round3_position_error.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_error_stats_known_values():
    s = _mod().error_stats(np.array([3.0, 0.0, -3.0, 0.0]), np.array([4.0, 1.0, -4.0, -1.0]))
    assert s["n"] == 4
    assert s["median_2d_m"] == pytest.approx(3.0)  # 2-D errors 5, 1, 5, 1
    assert s["mean_2d_m"] == pytest.approx(3.0)
    assert s["p95_2d_m"] == pytest.approx(5.0)
    assert s["rms_x_m"] == pytest.approx(np.sqrt(4.5))
    assert s["rms_y_m"] == pytest.approx(np.sqrt(8.5))
