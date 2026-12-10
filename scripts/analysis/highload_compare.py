"""Compare saved runs' metrics side by side (high-load setting, reviewer comment 9).

Reads the ``metrics.json`` of several runs and writes, per run label and scored subset:

- ``crps_pairs.csv``: CRPS (no calibration) of each twin model and its no-twin baseline per target,
  averaged over the horizons, and the relative change in percent;
- ``coverage.csv``: coverage and width of the 90% interval per target, model and calibration,
  averaged over the horizons.

    python scripts/analysis/highload_compare.py --run normal=results-jtit/08-sigma0-s147 \\
        --run highload=results-jtit/17-highload/e2 --run shift=results-jtit/17-highload/e5-shift \\
        --out results-jtit/17-highload/compare
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PAIRS = [("M1", "B2"), ("M1-2P", "B2-2P")]
COVERAGE_MODELS = ["B2", "M1", "B2-2P", "M1-2P"]


def crps_pairs(metrics: pd.DataFrame, pairs=PAIRS) -> pd.DataFrame:
    """Mean CRPS over horizons (calibration none) of each pair, with the change in percent."""
    m = metrics[metrics["calibration"] == "none"]
    mean = m.groupby(["subset", "target", "model"])["crps"].mean()
    rows = []
    for (subset, target), g in mean.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        for twin, base in pairs:
            if twin in g and base in g:
                rows.append(
                    {
                        "subset": subset,
                        "target": target,
                        "pair": f"{twin} vs {base}",
                        "crps_twin": g[twin],
                        "crps_base": g[base],
                        "change_pct": 100 * (g[twin] - g[base]) / g[base],
                    }
                )
    return pd.DataFrame(rows)


def coverage(metrics: pd.DataFrame, models=COVERAGE_MODELS) -> pd.DataFrame:
    """Coverage and width of the 90% interval, averaged over horizons."""
    m = metrics[metrics["model"].isin(models)]
    return (
        m.groupby(["subset", "target", "model", "calibration"])[["coverage_90", "width_90"]]
        .mean()
        .reset_index()
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="label=folder with metrics.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    crps, cov = [], []
    for spec in args.run:
        label, folder = spec.split("=", 1)
        metrics = pd.DataFrame(json.loads((Path(folder) / "metrics.json").read_text()))
        metrics = metrics[metrics["subset"].isin(["main", "shift"])]
        crps.append(crps_pairs(metrics).assign(run=label))
        cov.append(coverage(metrics).assign(run=label))
    args.out.mkdir(parents=True, exist_ok=True)
    crps_df = pd.concat(crps, ignore_index=True)
    cov_df = pd.concat(cov, ignore_index=True)
    crps_df.to_csv(args.out / "crps_pairs.csv", index=False)
    cov_df.to_csv(args.out / "coverage.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(crps_df.to_string(index=False))
        sel = cov_df[cov_df["calibration"].isin(["none", "split_cqr", "aci"])]
        print(sel.to_string(index=False))


if __name__ == "__main__":
    main()
