"""Analyses of a saved E1/E2 run for the reviewer (comments 7 and 11). No refitting.

    python scripts/analysis/reviewer_analyses.py --run runs/e2/<timestamp>_0 \\
        --data <the run's horizon datasets>.parquet --out results/reviewer

Writes CSV files (and LaTeX tables for the paper) to ``--out``:

- ``per_seed.csv``: CRPS of every model per simulator run, and the twin's relative CRPS change
  per run for each pair (twin model, model without twin), with the number of runs in which
  the twin helps (comment 11.1).
- ``multiple_testing.csv``: for each target, horizon and pair, the relative CRPS change, its
  95% paired block-bootstrap interval, the bootstrap p-value and the Holm and
  Benjamini-Hochberg adjusted p-values over all comparisons of the file (comments 11.4, 11.5).
- ``conditional_coverage.csv``: 90% coverage by speed band, by short-path indicator, by cell
  load tertile and by horizon, for each calibrated model and target (comment 7).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qostwin.eval.figures import quantile_columns
from qostwin.eval.metrics import (
    bh_adjust,
    bootstrap_pvalue,
    central_interval,
    crps_from_quantiles,
    holm_adjust,
    stratified_block_bootstrap_means,
)

KEYS = ["run_id", "car_id", "t", "h"]


def row_crps(preds: pd.DataFrame) -> pd.DataFrame:
    """Predictions with a per-row ``crps`` column."""
    cols, taus = quantile_columns(preds)
    out = preds.copy()
    out["crps"] = crps_from_quantiles(out["y"].to_numpy(float), out[cols].to_numpy(float), taus)
    return out


def paired(preds: pd.DataFrame, twin: str, base: str) -> pd.DataFrame:
    """Rows scored by both models (calibration none, subset main), with both CRPS values."""
    sel = preds[(preds["calibration"] == "none") & (preds["subset"] == "main")]
    a = sel[sel["model"] == twin][[*KEYS, "target", "crps"]]
    b = sel[sel["model"] == base][[*KEYS, "target", "crps"]]
    return a.merge(b, on=[*KEYS, "target"], suffixes=("_twin", "_base"))


def per_seed(preds: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    sel = preds[(preds["calibration"] == "none") & (preds["subset"] == "main")]
    crps = sel.groupby(["target", "model", "run_id"])["crps"].mean().rename("crps").reset_index()
    rows = []
    for twin, base in pairs:
        p = paired(preds, twin, base)
        g = p.groupby(["target", "run_id"])[["crps_twin", "crps_base"]].mean()
        g["change_pct"] = 100 * (g["crps_twin"] - g["crps_base"]) / g["crps_base"]
        for (target, run), r in g.iterrows():
            rows.append(
                {
                    "target": target,
                    "pair": f"{twin} vs {base}",
                    "run_id": run,
                    "change_pct": r["change_pct"],
                }
            )
    gains = pd.DataFrame(rows)
    return crps, gains


def multiple_testing(
    preds: pd.DataFrame, pairs: list[tuple[str, str]], block_len: int = 10, n_boot: int = 2000
) -> pd.DataFrame:
    rows = []
    for twin, base in pairs:
        p = paired(preds, twin, base)
        for (target, h), g in p.groupby(["target", "h"]):
            diff = (g["crps_twin"] - g["crps_base"]).to_numpy()
            per_sec = pd.Series(diff).groupby([g["run_id"].to_numpy(), g["t"].to_numpy()]).mean()
            series = [s.to_numpy() for _, s in per_sec.groupby(level=0)]
            mean, boot = stratified_block_bootstrap_means(series, block_len, n_boot, seed=0)
            base_mean = g["crps_base"].mean()
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(
                {
                    "target": target,
                    "h": int(h),
                    "pair": f"{twin} vs {base}",
                    "change_pct": 100 * diff.mean() / base_mean,
                    "ci_lo_pct": 100 * lo / base_mean,
                    "ci_hi_pct": 100 * hi / base_mean,
                    "p": bootstrap_pvalue(boot),
                }
            )
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p"].to_numpy())
    out["p_bh"] = bh_adjust(out["p"].to_numpy())
    return out


def conditional_coverage(
    preds: pd.DataFrame, data: pd.DataFrame, level: float = 0.9
) -> pd.DataFrame:
    cols, taus = quantile_columns(preds)
    cond = data[[*KEYS, "now_speed_kmh", "now_los", "now_cell_load"]].drop_duplicates(KEYS)
    sel = preds[(preds["calibration"] != "none") & (preds["subset"] == "main")]
    sel = sel.merge(cond, on=KEYS, how="left")
    sel["speed"] = pd.cut(
        sel["now_speed_kmh"], [-1, 40, 63, 1e9], labels=["30 km/h", "54 km/h", "72 km/h"]
    ).astype(str)
    sel["path"] = np.where(sel["now_los"] > 0.5, "short path", "long/no path")
    sel["load"] = pd.qcut(
        sel["now_cell_load"].rank(method="first"), 3, labels=["low", "mid", "high"]
    ).astype(str)
    lo, hi = central_interval(sel[cols].to_numpy(float), taus, level)
    sel["covered"] = (sel["y"] >= lo) & (sel["y"] <= hi)
    rows = []
    for by in ("speed", "path", "load", "h"):
        g = sel.groupby(["target", "model", "calibration", by])["covered"].agg(["mean", "size"])
        for (target, model, cal, group), r in g.iterrows():
            rows.append(
                {
                    "target": target,
                    "model": model,
                    "calibration": cal,
                    "by": by,
                    "group": str(group),
                    "coverage": r["mean"],
                    "n": int(r["size"]),
                }
            )
    return pd.DataFrame(rows)


def select_subset(preds: pd.DataFrame, subset: str) -> pd.DataFrame:
    """The predictions of one scored subset, relabelled ``main`` so the analyses above use it."""
    if subset == "main":
        return preds
    if subset not in set(preds["subset"]):
        raise ValueError(f"no rows with subset {subset!r}")
    return preds[preds["subset"] == subset].assign(subset="main")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--pairs", default="M1:B2,M1-2P:B2-2P,M2:B2")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--subset",
        default="main",
        help="scored subset to analyse; 'shift' for the held-out rows of an E5 run",
    )
    args = parser.parse_args()

    preds = row_crps(select_subset(pd.read_parquet(args.run / "predictions.parquet"), args.subset))
    data = pd.concat([pd.read_parquet(p) for p in args.data], ignore_index=True)
    models = set(preds["model"])
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",")]
    pairs = [(a, b) for a, b in pairs if a in models and b in models]
    args.out.mkdir(parents=True, exist_ok=True)

    crps, gains = per_seed(preds, pairs)
    crps.to_csv(args.out / "per_seed_crps.csv", index=False)
    gains.to_csv(args.out / "per_seed.csv", index=False)
    summary = gains.groupby(["target", "pair"])["change_pct"].agg(
        runs_better=lambda s: int((s < 0).sum()),
        n_runs="size",
        min="min",
        median="median",
        max="max",
    )
    print(summary.to_string())

    mt = multiple_testing(preds, pairs)
    mt.to_csv(args.out / "multiple_testing.csv", index=False)
    print(
        f"subset {args.subset}: {len(mt)} comparisons; "
        f"significant at 5%: raw {(mt['p'] < 0.05).sum()}, "
        f"Holm {(mt['p_holm'] < 0.05).sum()}, BH {(mt['p_bh'] < 0.05).sum()}"
    )

    cc = conditional_coverage(preds, data)
    cc.to_csv(args.out / "conditional_coverage.csv", index=False)
    worst = cc[cc["n"] >= 200].sort_values("coverage").head(10)
    print("lowest conditional coverage (n >= 200):")
    print(worst.to_string(index=False))


if __name__ == "__main__":
    main()
