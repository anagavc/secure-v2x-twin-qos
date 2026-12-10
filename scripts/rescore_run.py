"""Recompute the quantile-based scores of a saved run from its predictions, without refitting.

After a change to how a score is computed (2026-10-29: CRPS weights each quantile level by its
share of (0, 1), and the randomised PIT reaches 1 at the upper bound of PDR), this updates
``crps``, ``pinball``, ``pit_calibration_error`` and ``crps_ci_lo``/``crps_ci_hi`` in
``metrics.json`` from ``predictions.parquet``. Every other field is kept. The old file is kept
as ``metrics.before_rescore.json``.

Not covered: ``crps_drop`` of the two-part models, whose conditional quantiles are not saved;
rerun the experiment for that field. The record gets ``crps_drop_stale: true``.

Usage: python scripts/rescore_run.py runs/e2/<timestamp>_<seed> [more run dirs]
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from qostwin.eval.figures import quantile_columns
from qostwin.eval.metrics import crps_from_quantiles, evaluate_quantile_forecast
from qostwin.experiments.e1 import TARGETS, crps_interval

KEYS = ["target", "h", "model", "calibration", "subset"]


def rescore(metrics: list[dict], preds: pd.DataFrame, cfg: dict, seed: int = 0) -> list[dict]:
    """``metrics`` with the quantile-based scores recomputed from ``preds``.

    ``seed`` is the run's seed (the bootstrap uses it, as in ``experiments.e1``).
    """
    cols, taus = quantile_columns(preds)
    boot = cfg.get("bootstrap", {})
    groups = {key: part for key, part in preds.groupby(KEYS, sort=False)}
    out = []
    for rec in metrics:
        key = tuple(rec[k] for k in KEYS)
        part = groups.get(key)
        if part is None:
            raise ValueError(f"no predictions for {dict(zip(KEYS, key, strict=True))}")
        part = part.sort_values(["run_id", "t", "car_id"])
        y, q = part["y"].to_numpy(float), part[cols].to_numpy(float)
        spec = TARGETS[rec["target"]]
        scores = evaluate_quantile_forecast(y, q, taus, lower=spec["lower"], upper=spec["upper"])
        lo, hi = crps_interval(
            part["t"].to_numpy(),
            crps_from_quantiles(y, q, taus),
            block_len=int(boot.get("block_len_s", 10)),
            n_boot=int(boot.get("n_boot", 1000)),
            seed=seed,
            run_id=part["run_id"].to_numpy(),
        )
        new = dict(rec)
        new.update({k: scores[k] for k in ("crps", "pinball", "pit_calibration_error")})
        new["crps_ci_lo"], new["crps_ci_hi"] = lo, hi
        if "crps_drop" in rec:
            new["crps_drop_stale"] = True
        out.append(new)
    return out


def main(run_dir: str) -> Path:
    run = Path(run_dir).expanduser()
    path = run / "metrics.json"
    metrics = json.loads(path.read_text())
    cfg_path = run / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
    backup = run / "metrics.before_rescore.json"
    if not backup.exists():
        backup.write_text(path.read_text())
    suffix = run.name.rsplit("_", 1)[-1]  # run directories are <timestamp>_<seed>
    seed = int(suffix) if suffix.isdigit() else 0
    new = rescore(metrics, pd.read_parquet(run / "predictions.parquet"), cfg, seed)
    path.write_text(json.dumps(new, indent=2, default=float))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="run directories")
    for r in parser.parse_args().runs:
        print(main(r))
