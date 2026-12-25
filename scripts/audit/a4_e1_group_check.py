"""Item 4: E1 twin gain (M1 vs B2) separately on runs 1-5 (per-vehicle scene updates) and 6-10
(batched updates), on the run behind the E1 tables (runs-v3/e1-rescored 20261029-231237_0).

Main test rows, no calibration, as in the paper's significance marks: per target and horizon
the paired CRPS difference M1 - B2 with qostwin.eval.figures.paired_crps_difference (rows
matched on run, car, second and horizon; per-second means; moving-block bootstrap with 10 s
blocks, 1000 resamples, seed 0, stratified by run). A cell is significant when the 95%
interval lies below zero.
"""

import pandas as pd
from _common import HOME, write

from qostwin.eval.figures import load_run, paired_crps_difference

RUN = HOME / "runs-v3/e1-rescored/e1/20261029-231237_0"
_, p = load_run(str(RUN))
seed = p["run_id"].str.extract(r"seed(\d+)")[0].astype(int)
p = p.assign(
    group=seed.map(lambda s: "seeds 1-5 (per-vehicle)" if s <= 5 else "seeds 6-10 (batched)")
)
rows = []
for grp, gp in p.groupby("group"):
    for target in ("pdr", "delay_ms", "lat95_ms"):
        d = paired_crps_difference(gp, target, "M1", "B2", block_len=10, n_boot=1000, seed=0)
        d.insert(0, "target", target)
        d.insert(0, "group", grp)
        rows.append(d)
t = pd.concat(rows, ignore_index=True)
t["significant_gain"] = t["rel_hi"] < 0
t["significant_loss"] = t["rel_lo"] > 0
write(
    "a4_e1_group_check.json",
    {
        "item": "E1 M1 vs B2 CRPS change per run group, target and horizon",
        "run": str(RUN),
        "settings": {
            "subset": "main",
            "calibration": "none",
            "block_len_s": 10,
            "n_boot": 1000,
            "seed": 0,
        },
        "significant_gain_cells": t.groupby("group")["significant_gain"]
        .sum()
        .astype(int)
        .to_dict(),
        "significant_loss_cells": t.groupby("group")["significant_loss"]
        .sum()
        .astype(int)
        .to_dict(),
        "cells_per_group": t.groupby("group").size().astype(int).to_dict(),
        "rel_change_range_pct": {
            g: [round(100 * x.rel.min(), 2), round(100 * x.rel.max(), 2)]
            for g, x in t.groupby("group")
        },
        "cells": t[
            [
                "group",
                "target",
                "h",
                "crps_a",
                "crps_b",
                "rel",
                "rel_lo",
                "rel_hi",
                "n",
                "significant_gain",
            ]
        ].to_dict(orient="records"),
    },
)
