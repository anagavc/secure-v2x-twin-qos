"""Item 10: does a rerun of the twin reproduce the stored reference twin log, and how much lower
are the sector-pattern gains? Compares the 15 s reruns made by a10_antenna_rerun.sh with the
stored logs (seed 1): isotropic rerun vs the E2 sigma 0 reference log, TR 38.901 rerun vs the
mismatch-antenna log, and TR 38.901 vs isotropic on links with a path in the isotropic rerun.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from _common import WORLD, write

D = Path.home() / "Documents/phd/runs-jtit/audit-a10"
NOPATH = -299.0
KEYS = ["car_id", "t", "h", "sample", "bs_id"]
iso = pd.read_parquet(D / "iso-seed1.parquet")
tr = pd.read_parquet(D / "tr38901-seed1.parquet")
ref = pd.read_parquet(WORLD / "twin/seed1/twinlog_kalman_s0.parquet")
mis = pd.read_parquet(WORLD / "datasets-jtit/mismatch-antenna/log-seed1.parquet")


def agree(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    j = a.merge(b, on=KEYS, suffixes=("_a", "_b"))
    both = (j.gain_rt_db_a > NOPATH) & (j.gain_rt_db_b > NOPATH)
    d = (j.gain_rt_db_a - j.gain_rt_db_b).abs()[both]
    return {
        "rows": int(len(j)),
        "links_with_path_in_both": int(both.sum()),
        "share_exactly_equal": float((d == 0).mean()),
        "share_within_0p01_db": float((d <= 0.01).mean()),
        "max_abs_diff_db": float(d.max()),
        "path_flag_agreement": float(
            ((j.gain_rt_db_a > NOPATH) == (j.gain_rt_db_b > NOPATH)).mean()
        ),
        "los_flag_agreement": float((j.los_a == j.los_b).mean()),
    }


j = iso.merge(tr, on=KEYS, suffixes=("_i", "_t"))
m = j.gain_rt_db_i > NOPATH
dd = (j.gain_rt_db_t - j.gain_rt_db_i)[m]
write(
    "a10_antenna_rerun.json",
    {
        "item": "Antenna sanity check rerun (first 15 s of seed 1)",
        "inputs": [
            str(D / "iso-seed1.parquet"),
            str(D / "tr38901-seed1.parquet"),
            str(WORLD / "twin/seed1/twinlog_kalman_s0.parquet"),
            str(WORLD / "datasets-jtit/mismatch-antenna/log-seed1.parquet"),
        ],
        "rerun_isotropic_vs_reference_log": agree(iso, ref),
        "rerun_tr38901_vs_mismatch_log": agree(tr, mis),
        "tr38901_minus_isotropic_db_links_with_iso_path": {
            "n": int(m.sum()),
            "mean": float(dd.mean()),
            "p5": float(np.percentile(dd, 5)),
            "p95": float(np.percentile(dd, 95)),
        },
        "note": "the 15 s subset only; the full-data differences are in a3_antenna_mismatch.json",
    },
)
