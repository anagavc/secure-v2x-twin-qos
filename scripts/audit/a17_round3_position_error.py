"""Item 17: the position error each round-3 (and round-4 map-matched) setting actually produced.

    python a17_round3_position_error.py            # round 3
    python a17_round3_position_error.py round4     # round 4 (map matched, mm-*)

For each round-3 tag (seeds 1, 4, 7), compares the reported positions the twin and the learner
saw (``x_rep, y_rep`` in ``<tag>/q-seed<s>_attack.parquet``, written by make_twin_queries.py
after the error model) with the true positions in the run's FlowMonitor CSV, over every
reported (car, second). Writes results-jtit/round3/<tag>/position_error.json with the median,
mean and 95th percentile of the 2-D error |reported - true| and the RMS error per axis, in
metres, overall and per seed.
"""

import json
import subprocess
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from _common import HOME, OUT, world_flowmonitor_csvs

from qostwin.data.source_a import load_flowmonitor

DATA = HOME / "runs-scenario-a/datasets-jtit"
SEEDS = (1, 4, 7)
TAGS = {  # tag: (error kind, sigma_p in m), as in scripts/sweeps/round3_positioning.sh
    "gnss-3m": ("gnss", 3),
    "gnss-5m": ("gnss", 5),
    "gnssodo-3m": ("gnss_odo", 3),
    "gnssodo-5m": ("gnss_odo", 5),
    "err-bias-2m": ("bias", 2),
    "err-ar1-2m": ("ar1", 2),
    "err-student-2m": ("student", 2),
}
TAGS4 = {  # scripts/sweeps/round4_mapmatch.sh
    "mm-gnss-3m": ("gnss", 3),
    "mm-gnss-5m": ("gnss", 5),
    "mm-gnssodo-3m": ("gnss_odo", 3),
    "mm-gnssodo-5m": ("gnss_odo", 5),
}


def error_stats(dx: np.ndarray, dy: np.ndarray) -> dict:
    """Median, mean and 95th percentile of the 2-D error, RMS per axis (m)."""
    e = np.hypot(dx, dy)
    return {
        "n": int(len(e)),
        "median_2d_m": float(np.median(e)),
        "mean_2d_m": float(e.mean()),
        "p95_2d_m": float(np.percentile(e, 95)),
        "rms_x_m": float(np.sqrt(np.mean(dx**2))),
        "rms_y_m": float(np.sqrt(np.mean(dy**2))),
    }


def seed_errors(tag: str, seed: int, truth: pd.DataFrame) -> pd.DataFrame:
    rep = pd.read_parquet(DATA / tag / f"q-seed{seed}_attack.parquet")
    if rep["attacked"].any():
        raise SystemExit(f"{tag} seed {seed}: round-3 data should have no attacks")
    m = rep.merge(truth, on=["car_id", "t"], how="left", validate="one_to_one")
    if m["x"].isna().any():
        raise SystemExit(f"{tag} seed {seed}: {m['x'].isna().sum()} reported rows without truth")
    return pd.DataFrame({"seed": seed, "dx": m["x_rep"] - m["x"], "dy": m["y_rep"] - m["y"]})


if __name__ == "__main__":
    import sys

    rnd = sys.argv[1] if len(sys.argv) > 1 else "round3"
    tags = {"round3": TAGS, "round4": TAGS4}[rnd]
    fm = world_flowmonitor_csvs()
    truth = {}
    for s in SEEDS:
        t = load_flowmonitor(fm[s - 1])[["car_id", "t", "x", "y"]]
        if t.duplicated(["car_id", "t"]).any():
            raise SystemExit(f"seed {s}: duplicate (car, t) in the FlowMonitor CSV")
        truth[s] = t
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        cwd=OUT.parent.parent,
    ).stdout.strip()
    for tag, (kind, sigma) in tags.items():
        if not all((DATA / tag / f"q-seed{s}_attack.parquet").exists() for s in SEEDS):
            print(f"{tag}: data not complete, skipped")
            continue
        e = pd.concat([seed_errors(tag, s, truth[s]) for s in SEEDS], ignore_index=True)
        payload = {
            "script": "scripts/audit/a17_round3_position_error.py",
            "made_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "code_commit": commit,
            "error_kind": kind,
            "map_matched": rnd == "round4",
            "sigma_p_m": sigma,
            "seeds": list(SEEDS),
            "reported": f"datasets-jtit/{tag}/q-seed<s>_attack.parquet x_rep, y_rep",
            "truth": "FlowMonitor CSV x, y of the same run (scripts/audit/_common.py)",
            "all_seeds": error_stats(e["dx"].to_numpy(), e["dy"].to_numpy()),
            "per_seed": {
                str(s): error_stats(g["dx"].to_numpy(), g["dy"].to_numpy())
                for s, g in e.groupby("seed")
            },
        }
        out = OUT.parent / rnd / tag / "position_error.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n")
        a = payload["all_seeds"]
        print(
            f"{tag:15s} n={a['n']} median {a['median_2d_m']:.2f} mean {a['mean_2d_m']:.2f} "
            f"p95 {a['p95_2d_m']:.2f} rms x/y {a['rms_x_m']:.2f}/{a['rms_y_m']:.2f}"
        )
