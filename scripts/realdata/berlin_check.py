"""Run the real-data check on Berlin V2X (round 2, comment 1); see qostwin.realdata.berlin.

python scripts/realdata/berlin_check.py --data <cellular_dataframe.parquet> --out berlin/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from qostwin.realdata.berlin import (
    calibration_check,
    d1_check,
    d3_check,
    horizon_dataset,
    prepare,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(args.data)
    summary = {}
    records = []
    for target, kind in (("delay_ms", "delay"), ("datarate_mbps", "datarate")):
        d = prepare(raw, kind)
        ds = horizon_dataset(d, target)
        summary[target] = {
            "streams": int(d["stream"].nunique()),
            "stream_seconds": int(len(d)),
            "rows_per_h": ds.groupby("h").size().to_dict(),
            "missing_target_share": float(ds["y"].isna().mean()),
        }
        print(target, summary[target], flush=True)
        records += calibration_check(ds, target, seed=args.seed)
        summary[target]["d3"] = d3_check(ds, target, seed=args.seed)
        if target == "delay_ms":
            summary["d1"] = d1_check(d, seed=args.seed)
    (args.out / "calibration.json").write_text(json.dumps(records, indent=2, default=float))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
