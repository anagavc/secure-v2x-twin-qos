"""Load one Source A run, print a data report, and write the horizon dataset to Parquet.

Usage (from the repo root, with the package installed):

    python scripts/data/build_source_a.py \
        --flowmonitor <work>/pilot-run/pilot-flowmonitor-....csv \
        --sionna-log <work>/pilot-run/pilot-sionna_log.csv \
        --out data/processed/source_a/pilot.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

from qostwin.data.horizon import HORIZONS, build_horizon_dataset, split_time_blocks
from qostwin.data.source_a import best_server_features, load_flowmonitor, load_sionna_log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flowmonitor", type=Path, required=True)
    parser.add_argument("--sionna-log", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Parquet file, or a directory (then <run-id>.parquet is written inside it)",
    )
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    fm = load_flowmonitor(args.flowmonitor.expanduser())
    n_cars = fm["car_id"].nunique()
    span = fm["t"].max() - fm["t"].min() + 1
    print(f"FlowMonitor: {len(fm)} rows, {n_cars} cars, {span} s")
    print(f"  car-seconds missing (no serving cell): {n_cars * span - len(fm)}")
    print(f"  rows after a gap (deltas span the gap): {int(fm['gap_before'].sum())}")
    print(f"  rows with no ray path on the serving link: {int(fm['no_path'].sum())}")
    print(
        f"  PDR: mean {fm['pdr'].mean():.3f}, share of rows with PDR < 0.9: "
        f"{(fm['pdr'] < 0.9).mean():.3f}"
    )

    rt = None
    if args.sionna_log:
        log = load_sionna_log(args.sionna_log.expanduser())
        print(f"Sionna log: {len(log)} rows, no-path share {log['no_path'].mean():.3f}")
        rt = best_server_features(log)

    ds = build_horizon_dataset(fm, horizons=HORIZONS, window=args.window, oracle_rt=rt)
    ds["split"] = split_time_blocks(ds)
    ds["run_id"] = args.run_id or args.flowmonitor.stem
    print(f"Horizon dataset: {len(ds)} rows")
    print(ds.groupby(["h", "split"]).size().unstack(fill_value=0).to_string())

    out = (
        args.out if args.out.suffix == ".parquet" else args.out / f"{ds['run_id'].iloc[0]}.parquet"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
