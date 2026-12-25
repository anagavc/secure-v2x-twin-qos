"""Rewrite an experiment config so every data file list is in numeric seed order.

Usage: python scripts/sweeps/seed_order.py <config.yaml>

A shell glob such as scenA-seed*.parquet sorts as text (seed1, seed10, seed2, ...). LightGBM's
fit depends on the order of the training rows, so the file order changes the forecasts slightly.
07-e6-v2 used seed1..seed10; this puts a config into that order (see results-jtit/audit/a16).
"""

import re
import sys
from pathlib import Path

import yaml


def seed_key(path: str) -> int:
    """Seed number in a file name such as scenA-seed10.parquet."""
    m = re.search(r"seed(\d+)", Path(path).name)
    if m is None:
        raise ValueError(f"no seed number in {path}")
    return int(m.group(1))


def reorder(cfg: dict) -> dict:
    """Same config with data.paths and every attacks list sorted by seed number."""
    cfg = {**cfg, "data": {**cfg["data"], "paths": sorted(cfg["data"]["paths"], key=seed_key)}}
    if cfg.get("attacks"):
        cfg["attacks"] = {k: sorted(v, key=seed_key) for k, v in cfg["attacks"].items()}
    return cfg


if __name__ == "__main__":
    p = Path(sys.argv[1])
    p.write_text(yaml.safe_dump(reorder(yaml.safe_load(p.read_text())), sort_keys=False))
