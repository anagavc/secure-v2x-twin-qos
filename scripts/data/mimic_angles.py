"""Choose the attack directions of the twin-aware attacker for one run (experiment N2).

Schedules the same episodes as ``make_twin_queries.py --attack offset|drag`` (same cars, times
and seed), then picks for each episode the direction whose shifted track best matches the gains
the car really measures, using a wardriving database built from *other* runs
(``qostwin.sim.mimic``). Writes one row per episode; pass the file to
``make_twin_queries.py --attack-angles``.

Time alignment (``qostwin.data.source_a``): the FlowMonitor row t carries the serving gain of
the Sionna log at t - 1, and D2 compares the measurement at t with the twin's channel at the
reported position of t - 1. So the attacker matches, for each attacked second s, the database
gain at its shifted position of s with the serving gain of FlowMonitor row s + 1 (mode
"serving") or with the Sionna log gains of s (mode "all").

    python scripts/data/mimic_angles.py --flowmonitor <seed1>.csv --sionna-log <seed1 log>.csv \\
        --db <seed2>.csv:<seed2 log>.csv ... --run-id scenA-seed1 --seed 1 \\
        --attack offset --attack-magnitude 25 --mode serving --out angles-seed1.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qostwin.data.source_a import gain_or_nan, load_flowmonitor, load_sionna_log
from qostwin.sim.attacks import schedule_attacks
from qostwin.sim.mimic import MODES, GainDatabase, choose_angles


def wardriving_rows(fm: pd.DataFrame, sionna: pd.DataFrame) -> pd.DataFrame:
    """Long rows ``x, y, bs_id, gain_db``: true position of second s and the gains logged at s."""
    pos = fm[["car_id", "t", "x", "y"]]
    g = sionna[["car_id", "t", "bs_id", "gain_rt_db"]].merge(pos, on=["car_id", "t"])
    return g.assign(gain_db=gain_or_nan(g["gain_rt_db"]))[["x", "y", "bs_id", "gain_db"]]


def measured_gains(fm: pd.DataFrame, sionna: pd.DataFrame, mode: str, bs_ids) -> pd.DataFrame:
    """Per ``car_id, t``: what the car measures for the scene of second t (see module doc)."""
    if mode == "serving":
        nxt = fm[["car_id", "t", "path_gain_db"]].assign(t=fm["t"] - 1)
        return nxt.assign(serving=gain_or_nan(nxt["path_gain_db"]))[["car_id", "t", "serving"]]
    wide = sionna.assign(g=gain_or_nan(sionna["gain_rt_db"])).pivot_table(
        index=["car_id", "t"], columns="bs_id", values="g", aggfunc="mean", dropna=False
    )
    return wide.reindex(columns=list(bs_ids)).reset_index()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--flowmonitor", type=Path, required=True)
    p.add_argument("--sionna-log", type=Path, required=True)
    p.add_argument(
        "--db",
        nargs="+",
        default=[],
        help="other runs: FLOWMONITOR:SIONNA pairs, or .parquet files from --dump-wardriving",
    )
    p.add_argument(
        "--dump-wardriving",
        type=Path,
        default=None,
        help="only write this run's wardriving rows (x, y, bs_id, gain_db) to this file and exit",
    )
    p.add_argument("--run-id", default=None)
    p.add_argument("--seed", type=int, default=None, help="the --seed of make_twin_queries")
    p.add_argument("--attack", choices=("offset", "drag"), default=None)
    p.add_argument("--attack-cars", type=int, default=2)
    p.add_argument("--attack-duration", type=int, default=30)
    p.add_argument("--attack-gap", type=int, default=20)
    p.add_argument("--attack-magnitude", type=float, default=25.0)
    p.add_argument("--attack-speed", type=float, default=1.0)
    p.add_argument("--test-from-frac", type=float, default=0.8)
    p.add_argument("--mode", choices=MODES, default=None)
    p.add_argument("--n-angles", type=int, default=72)
    p.add_argument("--radius-m", type=float, default=3.0)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    fm = load_flowmonitor(a.flowmonitor.expanduser())
    sionna = load_sionna_log(a.sionna_log.expanduser())
    if a.dump_wardriving is not None:
        a.dump_wardriving.parent.mkdir(parents=True, exist_ok=True)
        wardriving_rows(fm, sionna).to_parquet(a.dump_wardriving, index=False)
        print(f"wardriving rows -> {a.dump_wardriving}")
        return
    if None in (a.run_id, a.seed, a.attack, a.mode, a.out) or not a.db:
        p.error("--run-id, --seed, --attack, --mode, --out and --db are needed")
    db_rows = []
    for item in a.db:
        if item.endswith(".parquet"):
            db_rows.append(pd.read_parquet(item))
        else:
            f, s = item.split(":")
            db_rows.append(wardriving_rows(load_flowmonitor(f), load_sionna_log(s)))
    db = GainDatabase.from_frame(pd.concat(db_rows, ignore_index=True))
    print(f"wardriving database: {len(db.xy)} positions from {len(a.db)} runs, {db.bs_ids}")

    # The same schedule as make_twin_queries.py (sigma_p = 0: the track keeps all seconds).
    t_min, t_max = int(fm["t"].min()), int(fm["t"].max())
    t_test = t_min + int(np.floor(a.test_from_frac * (t_max - t_min + 1)))
    episodes = schedule_attacks(
        sorted(fm["car_id"].unique()),
        t_test,
        t_max,
        a.attack,
        n_cars=a.attack_cars,
        duration_s=a.attack_duration,
        magnitude_m=a.attack_magnitude,
        speed_mps=a.attack_speed,
        gap_s=a.attack_gap,
        seed=a.seed,
    )
    meas = measured_gains(fm, sionna, a.mode, db.bs_ids)
    _, table = choose_angles(
        episodes, fm[["car_id", "t", "x", "y"]], meas, db, a.mode, a.n_angles, a.radius_m
    )
    table = table.assign(run_id=a.run_id, mode=a.mode)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(a.out, index=False)
    print(
        f"{len(table)} episodes, {int(table['fallback'].sum())} kept a random direction; "
        f"median mismatch {np.nanmedian(table['mismatch_db2'].replace(np.inf, np.nan)):.1f} dB^2"
        f" -> {a.out}"
    )


if __name__ == "__main__":
    main()
