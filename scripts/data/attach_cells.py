"""Add per-base-station gains to a horizon dataset, for the multi-cell check D2m (experiment N3).

D2 compares one number: the gain the car measures on its serving cell with the strongest gain
the twin predicts at the reported position. D2m compares the gain of every base station. This
script adds, per (run, car, decision second t), two columns per base station b:

- ``mc_twin_<b>``: the twin's gain of b at its h = 1 query of second t (the filtered reported
  position of t), from the twin log;
- ``mc_meas_<b>``: the gain of b the car measures for the scene of second t - 1, from the
  reference world's Sionna log (the same alignment as the serving gain ``hist_path_gain_db_last``:
  FlowMonitor row t carries the Sionna log of t - 1).

No path is NaN. The ``mc_`` prefix is not a model-feature prefix (``experiments.e1``), so the
learners never see these columns.

    python scripts/data/attach_cells.py --dataset <scenA-seed1>.parquet \\
        --twin-log <log-seed1>.parquet --sionna-log <seed1 sionna log>.csv --out <out>.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from qostwin.data.source_a import gain_or_nan, load_sionna_log

KEYS = ["run_id", "car_id", "t"]


def cell_columns(ds: pd.DataFrame, twin_log: pd.DataFrame, sionna: pd.DataFrame) -> pd.DataFrame:
    """``ds`` with ``mc_twin_<bs>`` and ``mc_meas_<bs>`` columns (see module doc)."""
    run_ids = ds["run_id"].unique()
    if len(run_ids) != 1:
        raise ValueError("one run per dataset file is expected")
    tw = twin_log[(twin_log["h"] == 1) & (twin_log["sample"] == 0)]
    tw = tw.assign(g=gain_or_nan(tw["gain_rt_db"].astype(float)))
    tw = tw.pivot_table(
        index=["car_id", "t"], columns="bs_id", values="g", aggfunc="mean", dropna=False
    )
    tw.columns = [f"mc_twin_{c}" for c in tw.columns]
    me = sionna.assign(g=gain_or_nan(sionna["gain_rt_db"].astype(float)), t=sionna["t"] + 1)
    me = me.pivot_table(
        index=["car_id", "t"], columns="bs_id", values="g", aggfunc="mean", dropna=False
    )
    me.columns = [f"mc_meas_{c}" for c in me.columns]
    out = ds.drop(columns=[c for c in ds.columns if c.startswith("mc_")])
    out = out.merge(tw.reset_index(), on=["car_id", "t"], how="left")
    return out.merge(me.reset_index(), on=["car_id", "t"], how="left")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--twin-log", type=Path, required=True)
    p.add_argument("--sionna-log", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    ds = pd.read_parquet(a.dataset.expanduser())
    tl = a.twin_log.expanduser()
    twin = pd.read_parquet(tl) if tl.suffix == ".parquet" else pd.read_csv(tl)
    out = cell_columns(ds, twin, load_sionna_log(a.sionna_log.expanduser()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    tw = [c for c in out.columns if c.startswith("mc_twin_")]
    me = [c for c in out.columns if c.startswith("mc_meas_")]
    h1 = out["h"] == 1
    print(
        f"{a.out}: {len(tw)} twin and {len(me)} measured cell columns; h = 1 rows with any twin"
        f" cell gain {out.loc[h1, tw].notna().any(axis=1).mean():.1%}, with any measured"
        f" {out.loc[h1, me].notna().any(axis=1).mean():.1%}"
    )


if __name__ == "__main__":
    main()
