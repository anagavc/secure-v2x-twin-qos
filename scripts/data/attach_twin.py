"""Add twin features (ray tracing at forecast positions) to a horizon dataset (PRD M4).

    python scripts/data/attach_twin.py --dataset datasets/scenA-seed1.parquet \\
        --twin-log data/twin/scenA-seed1_kalman_s1.0_log.parquet \\
        --out datasets/twin/scenA-seed1_kalman_s1.0.parquet

The twin log is the ray tracer's output for the queries of ``make_twin_queries.py`` (columns
``qostwin.sim.twin_log.TWIN_LOG_COLUMNS``; CSV or Parquet).

``--attack-log`` (the ``*_attack.parquet`` of ``make_twin_queries.py``) adds the columns
``atk_attacked`` (ground truth) and ``atk_nis`` (detector D1) per (car, t). Their prefix is not
a feature prefix, so no model ever uses them as inputs. With ``--reported-positions`` the
current-position features ``now_x, now_y`` are replaced by the reported position of the side
file (with position error and attack), as a deployed twin would see them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from qostwin.sim.twin_log import attach_twin_features, twin_features


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def attach_attack_log(
    ds: pd.DataFrame, side: pd.DataFrame, reported_positions: bool = False
) -> pd.DataFrame:
    """Add ``atk_attacked`` and ``atk_nis`` by (car_id, t); rows not in ``side`` are clean.

    With ``reported_positions``, ``now_x`` and ``now_y`` become the side file's reported
    position ``x_rep, y_rep`` (every row of ``ds`` must have one).
    """
    keys = ["car_id", "t"] + (["run_id"] if "run_id" in ds and "run_id" in side else [])
    cols = {"attacked": "atk_attacked", "nis": "atk_nis", "x_rep": "x_rep", "y_rep": "y_rep"}
    side = side[[*keys, *[c for c in cols if c in side]]].rename(columns=cols)
    out = ds.merge(side, on=keys, how="left")
    out["atk_attacked"] = out["atk_attacked"].fillna(False).astype(bool)
    if reported_positions:
        if out[["x_rep", "y_rep"]].isna().any().any():
            raise ValueError("some rows have no reported position in the side file")
        out["now_x"], out["now_y"] = out["x_rep"], out["y_rep"]
    return out.drop(columns=[c for c in ("x_rep", "y_rep") if c in out])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--twin-log", type=Path, required=True)
    parser.add_argument("--attack-log", type=Path, default=None)
    parser.add_argument("--reported-positions", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    ds = pd.read_parquet(args.dataset.expanduser())
    feats = twin_features(read_table(args.twin_log.expanduser()))
    out = attach_twin_features(ds, feats)
    if args.attack_log is not None:
        side = pd.read_parquet(args.attack_log.expanduser())
        out = attach_attack_log(out, side, reported_positions=args.reported_positions)
    elif args.reported_positions:
        raise SystemExit("--reported-positions needs --attack-log")
    covered = out["twin_rt_best_gain_db"].notna().mean()
    print(f"{len(out)} rows; {covered:.1%} have twin features")
    print(f"mean twin ray-tracing time per forecast: {out['twin_rt_time_ms'].mean():.1f} ms")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)


if __name__ == "__main__":
    main()
