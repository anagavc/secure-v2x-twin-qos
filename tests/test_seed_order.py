"""scripts/sweeps/seed_order.py: numeric seed order for data file lists."""

import importlib.util
from pathlib import Path

import pytest


def _mod():
    path = Path(__file__).resolve().parents[1] / "scripts/sweeps/seed_order.py"
    spec = importlib.util.spec_from_file_location("seed_order", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reorder_is_numeric_not_text():
    m = _mod()
    glob_order = [f"/d/clean/scenA-seed{s}.parquet" for s in (1, 10, 2, 3, 4, 5, 6, 7, 8, 9)]
    attacked = [p.replace("clean", "S1") for p in glob_order]
    cfg = {"data": {"paths": glob_order}, "attacks": {"S1": attacked}, "seed": 0}
    out = m.reorder(cfg)
    want = [f"/d/clean/scenA-seed{s}.parquet" for s in range(1, 11)]
    assert out["data"]["paths"] == want
    assert out["attacks"]["S1"] == [p.replace("clean", "S1") for p in want]
    assert out["seed"] == 0
    assert cfg["data"]["paths"] == glob_order  # input untouched


def test_seed_key_needs_a_seed():
    m = _mod()
    assert m.seed_key("/x/seed7-batched/scenA-seed7.parquet") == 7
    with pytest.raises(ValueError):
        m.seed_key("/x/data.parquet")
