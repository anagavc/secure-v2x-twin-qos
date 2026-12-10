"""Traffic-load summary of ns3-rt-mobility runs (reviewer comment 9, high-load setting).

For each run folder (one ``run_scenario_a.sh`` output) it reports, from the FlowMonitor CSV:
mean PDR over car-seconds, share of car-seconds with PDR = 1, mean per-second delay and mean
per-second 95th-percentile delay (ms), mean SINR; and, when the run wrote
``*-rbstats.csv`` (pilot option ``--rbStats=1``), the mean downlink resource-block utilisation per
cell and the part of it used by the background UEs.

    python scripts/analysis/load_summary.py RUN_DIR [RUN_DIR ...] [--from-t 2] [--out summary.json]

Rows before ``--from-t`` seconds are left out (the background traffic starts at 1 s).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qostwin.data.source_a import load_flowmonitor


def flow_summary(fm: pd.DataFrame, from_t: int = 0) -> dict:
    """Load-related means over the car-seconds of a FlowMonitor table (``load_flowmonitor``).

    PDR is the per-row clipped ``pdr`` (rows with nothing sent are left out), delays are the
    per-row ``mean_delay_s`` and ``delay_p95_s`` in ms (rows with nothing received are left out).
    """
    d = fm[fm["t"] >= from_t]
    pdr = d["pdr"].dropna()
    out = {
        "car_seconds": int(len(d)),
        "mean_pdr": float(pdr.mean()),
        "share_pdr_1": float((pdr >= 1.0).mean()),
        "mean_delay_ms": float(d["mean_delay_s"].mean() * 1e3),
        "mean_sinr_db": float(d["sinr_db"].mean()),
    }
    if "delay_p95_s" in d.columns:
        out["mean_lat95_ms"] = float(d["delay_p95_s"].mean() * 1e3)
    return out


def rb_summary(rb: pd.DataFrame, from_t: int = 0) -> dict:
    """Mean downlink RB utilisation (fraction of RBs) per cell and over cells, from rbstats rows."""
    d = rb[rb["Time"] >= from_t]
    per_cell = d.groupby("CellId")[["DlRbUtil", "DlRbUtilBackground"]].mean()
    return {
        "rb_util_mean": float(per_cell["DlRbUtil"].mean()),
        "rb_util_background_mean": float(per_cell["DlRbUtilBackground"].mean()),
        "rb_util_per_cell": {int(c): round(float(v), 4) for c, v in per_cell["DlRbUtil"].items()},
        "rb_util_p95_cell_seconds": float(np.quantile(d["DlRbUtil"], 0.95)),
        "unmatched_tb_share": float(d["UnmatchedTbs"].sum() / max(d["TransportBlocks"].sum(), 1)),
    }


def run_summary(run_dir: str | Path, from_t: int = 0) -> dict:
    """``flow_summary`` and, if present, ``rb_summary`` of one run folder."""
    run_dir = Path(run_dir)
    fm_path = glob.glob(str(run_dir / "*-flowmonitor-*.csv"))
    if len(fm_path) != 1:
        raise FileNotFoundError(f"{run_dir}: expected one FlowMonitor CSV, found {fm_path}")
    out = {"run": str(run_dir), **flow_summary(load_flowmonitor(fm_path[0]), from_t)}
    rb_path = glob.glob(str(run_dir / "*-rbstats.csv"))
    if rb_path:
        out.update(rb_summary(pd.read_csv(rb_path[0]), from_t))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--from-t", type=int, default=2)
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = [run_summary(r, args.from_t) for r in args.runs]
    text = json.dumps(rows, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
