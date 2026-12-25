"""Item 9: remaining numbers of the results section, from stored outputs (data sets, twin logs,
predictions and metrics of saved runs). Each entry has its definition, inputs and value.
"""

import json
import sys

import numpy as np
import pandas as pd
from _common import HOME, OUT, WORLD, write

sys.path.insert(0, str(HOME / "paper1-jtit-wt/src"))
from qostwin.eval.figures import load_run  # noqa: E402

NOPATH = -299.0
R = OUT.parent
out = {"item": "Remaining results-section numbers", "facts": {}}
F = out["facts"]

# 1. twin vs oracle channel features (E2 data sets, all ten seeds)
SETS = {"0": WORLD / "datasets-v3/twin/sigma0", "1": WORLD / "datasets-jtit/e2fix-sigma1"}
COLS = [
    "h",
    "oracle_rt_best_gain_db",
    "oracle_rt_los_any",
    "oracle_rt_n_bs_with_path",
    "twin_rt_best_gain_db",
    "twin_rt_los_any",
    "twin_rt_n_bs_with_path",
]
res1 = {}
for sig, base in SETS.items():
    d = pd.concat(
        [pd.read_parquet(base / f"scenA-seed{s}.parquet", columns=COLS) for s in range(1, 11)]
    )
    per_h = {}
    for h, g in d.groupby("h"):
        po, pt = g.oracle_rt_n_bs_with_path > 0, g.twin_rt_n_bs_with_path > 0
        both = g[po & pt]
        e = (both.oracle_rt_best_gain_db - both.twin_rt_best_gain_db).abs()
        per_h[int(h)] = {
            "n": int(len(g)),
            "path_agreement": float((po == pt).mean()),
            "short_path_agreement": float((g.oracle_rt_los_any == g.twin_rt_los_any).mean()),
            "median_abs_gain_err_db": float(e.median()),
            "p90_abs_gain_err_db": float(e.quantile(0.9)),
        }
    res1[f"sigma_{sig}"] = {"data": str(base / "scenA-seed{1..10}.parquet"), "per_h": per_h}
F["1_twin_vs_oracle"] = {
    "definition": "one row per vehicle-second and horizon of the E2 data sets (not per base-station "  # noqa: E501
    "link): oracle_rt_* are features traced at the true position at t + h, twin_rt_* at "
    "the forecast position; path = n_bs_with_path > 0; short path = los_any; gain error = "
    "|oracle - twin| of the best-server gain where both have a path",
    **res1,
    "paper": "sigma 0: path 99% / 89%, short path 99% / 81%, median 0.002 / 1.7 dB at h = 1 / 5; "
    "sigma 1: median 0.5 / 4.4 dB, one link-second in ten off by 9 to 16 dB",
}

# 2. E4 path shares and gain errors at h = 1 (seeds 1, 4, 7), per base-station link
KEYS = ["car_id", "t", "h", "sample", "bs_id"]
res2 = {}
for lvl, pat in (
    ("reference", "twin/seed{s}/twinlog_kalman_s0.parquet"),
    ("low-A", "twin-e4/low-A/seed{s}/twinlog.parquet"),
    ("low-B", "twin-e4/low-B/seed{s}/twinlog.parquet"),
):
    lv, ref = [], []
    for s in (1, 4, 7):
        a = pd.read_parquet(WORLD / pat.format(s=s), columns=KEYS + ["gain_rt_db"])
        r = pd.read_parquet(
            WORLD / f"twin/seed{s}/twinlog_kalman_s0.parquet", columns=KEYS + ["gain_rt_db"]
        )
        j = a.merge(r, on=KEYS, suffixes=("", "_ref"), validate="one_to_one")
        lv.append(j[j.h == 1])
    j = pd.concat(lv)
    both = j[(j.gain_rt_db > NOPATH) & (j.gain_rt_db_ref > NOPATH)]
    anyp = j.assign(p=j.gain_rt_db > NOPATH).groupby(["car_id", "t", "sample"]).p.any()
    res2[lvl] = {
        "links_h1": int(len(j)),
        "share_with_path": float((j.gain_rt_db > NOPATH).mean()),
        "share_vehicle_seconds_with_any_path": float(anyp.mean()),
        "median_abs_err_vs_reference_db": float(
            (both.gain_rt_db - both.gain_rt_db_ref).abs().median()
        ),
        "inputs": str(WORLD / pat),
    }
DS = {
    "reference": WORLD / "datasets-v3/twin/sigma0",
    "low-A": WORLD / "datasets-e4-v3/low-A",
    "low-B": WORLD / "datasets-e4-v3/low-B",
}
C2 = [
    "car_id",
    "t",
    "h",
    "twin_rt_n_bs_with_path",
    "twin_rt_best_gain_db",
    "oracle_rt_n_bs_with_path",
    "oracle_rt_best_gain_db",
]
dsv = {
    k: pd.concat(
        [
            pd.read_parquet(b / f"scenA-seed{s}.parquet", columns=C2).assign(seed=s)
            for s in (1, 4, 7)
        ]
    ).query("h == 1")
    for k, b in DS.items()
}
for lvl, d in dsv.items():
    j = d.merge(dsv["reference"], on=["seed", "car_id", "t", "h"], suffixes=("", "_ref"))
    both = j[(j.twin_rt_n_bs_with_path > 0) & (j.twin_rt_n_bs_with_path_ref > 0)]
    res2[lvl]["windows_h1"] = int(len(d))
    res2[lvl]["share_windows_with_path_dataset"] = float((d.twin_rt_n_bs_with_path > 0).mean())
    res2[lvl]["median_abs_best_gain_err_vs_reference_db_dataset"] = float(
        (both.twin_rt_best_gain_db - both.twin_rt_best_gain_db_ref).abs().median()
    )
    bo = d[(d.twin_rt_n_bs_with_path > 0) & (d.oracle_rt_n_bs_with_path > 0)]
    res2[lvl]["median_abs_best_gain_err_vs_oracle_db_dataset"] = float(
        (bo.twin_rt_best_gain_db - bo.oracle_rt_best_gain_db).abs().median()
    )
    res2[lvl]["dataset"] = str(DS[lvl] / "scenA-seed{1,4,7}.parquet")
F["2_e4_h1"] = {
    "definition": "twin logs at h = 1, seeds 1, 4, 7, one row per (car, t, sample, base station); "
    "path = gain > -299 dB, per link and per vehicle-second (any base station); error vs the reference twin log where both have a path. Also from the E4 data sets the learner used (one row per vehicle-second, h = 1): share with twin_rt_n_bs_with_path > 0 and the median |best-server gain - reference| and vs the oracle (true position); the paper's 95/80/84% and 0.0/2.0/1.0 dB match this window-level definition with the error taken against the oracle; error vs the reference twin log where both have a path",  # noqa: E501
    **res2,
    "paper": "paths 95% / 80% / 84%; median error 0.0 / 2.0 / 1.0 dB",
}

# 3. latency grid and conformal shift, E2 sigma 0 at h = 1
E2S0 = HOME / "runs-v3/sigma0/e2/20261029-163940_0-rescored"
_, p = load_run(str(E2S0))
lat = p[(p.target == "lat95_ms") & (p.subset == "main") & (p.h == 1)]
y = lat.drop_duplicates(["run_id", "car_id", "t"]).y
qc = [c for c in p.columns if c.startswith("q0")]
none = lat[(lat.model == "M1") & (lat.calibration == "none")].set_index(["run_id", "car_id", "t"])[
    qc
]
cqr = lat[(lat.model == "M1") & (lat.calibration == "split_cqr")].set_index(
    ["run_id", "car_id", "t"]
)[qc]
shift = (cqr - none.loc[cqr.index]).abs()
allh = p[(p.target == "lat95_ms") & (p.subset == "main") & (p.model == "M1")]
kk = ["run_id", "car_id", "t", "h"]
an = allh[allh.calibration == "none"].set_index(kk)[["q0.050", "q0.950"]]
ac = allh[allh.calibration == "split_cqr"].set_index(kk)[["q0.050", "q0.950"]].loc[an.index]
shift_all = (ac - an).abs()
F["3_latency_grid_and_cqr_shift"] = {
    "definition": "E2 sigma 0 run, main test windows at h = 1: share with 95th-percentile latency "
    "of 5, 6 or 7 ms (rounded to whole ms); mean absolute difference between the split "
    "CQR and the uncalibrated quantiles of M1 for the latency (q0.050 and q0.950, the 90% bounds; also over all levels)",  # noqa: E501
    "inputs": [str(E2S0 / "predictions.parquet")],
    "n_windows": int(len(y)),
    "share_5_6_7_ms": float(y.round().isin([5, 6, 7]).mean()),
    "share_by_ms": {
        int(k): float(v)
        for k, v in y.round().value_counts(normalize=True).sort_index().head(10).items()
    },
    "mean_abs_shift_ms_q005": float(shift["q0.050"].mean()) if "q0.050" in shift else None,
    "mean_abs_shift_ms_q095": float(shift["q0.950"].mean()) if "q0.950" in shift else None,
    "mean_abs_shift_ms_all_levels": float(shift.to_numpy().mean()),
    "all_horizons_max_abs_shift_ms": float(shift_all.to_numpy().max()),
    "all_horizons_mean_abs_shift_ms": float(shift_all.to_numpy().mean()),
    "paper": "more than half of the windows; shift about 0.01 ms",
}


# 4. first (uncorrected) vs corrected sigma 1 m runs
def crps_table(run: str) -> pd.Series:
    m = pd.DataFrame(json.load(open(f"{run}/metrics.json")))
    m = m[(m.calibration == "none")]
    return m.set_index(["subset", "target", "model", "h"]).crps


res4 = {}
for exp, old, new in (
    (
        "e2",
        HOME / "runs-v3/sigma1/e2/20261029-172843_0-rescored",
        HOME / "runs-jtit/03-e2-sigma1/e2/20261130-191432_0",
    ),
    (
        "e5",
        HOME / "runs-v3/sigma1/e5/20261029-193752_0-rescored",
        HOME / "runs-jtit/04-e5-sigma1/e5/20261130-204819_0",
    ),
):
    a, b = crps_table(str(old)), crps_table(str(new))
    j = pd.concat([a.rename("old"), b.rename("new")], axis=1, join="inner").dropna()
    j["change"] = j.new / j.old - 1
    by_sub = {
        s: [float(g.change.min()), float(g.change.max())] for s, g in j.groupby(level="subset")
    }
    main = j.xs("main", level="subset")
    avg = main.groupby(level=["target", "model"])[["old", "new"]].mean()
    avg_change = avg.new / avg.old - 1
    res4[exp] = {
        "old_run": str(old),
        "new_run": str(new),
        "cells": int(len(j)),
        "range_main": [float(main.change.min()), float(main.change.max())],
        "range_main_horizon_averaged": [float(avg_change.min()), float(avg_change.max())],
        "horizon_averaged": {f"{t}/{mo}": float(v) for (t, mo), v in avg_change.items()},
        "range_by_subset": by_sub,
        "b2_range_main": [
            float(main.xs("B2", level="model").change.min()),
            float(main.xs("B2", level="model").change.max()),
        ],
    }
F["4_sigma1_old_vs_corrected"] = {
    "definition": "relative CRPS change new/old - 1 per subset, target, model and horizon, no "
    "calibration (per horizon, and of the CRPS averaged over the horizons per target and model), from metrics.json of the first sigma 1 m runs (runs-v3, before the "  # noqa: E501
    "fix) and the corrected runs",
    **res4,
    "paper": "-0.8 to +2.3%",
}

# 5. tails and deadlines
OUTAGE = R / "05-e2-outage/metrics.json"
m = pd.DataFrame(json.load(open(OUTAGE)))
mm = m[(m.subset == "main")]
tails = {
    f"{mod}/{cal}": {
        "exceed_q0.95": float(g.exceed_950.mean()),
        "exceed_q0.975": float(g.exceed_975.mean()),
    }
    for (mod, cal), g in mm[(mm.target == "delay_ms") & mm.model.isin(["M1", "M2"])].groupby(
        ["model", "calibration"]
    )
}
dl = {
    f"{mod}/{cal}": {
        "brier": float(g.miss50_brier.mean()),
        "ece": float(g.miss50_ece.mean()),
        "base_rate": float(g.miss50_base_rate.mean()),
    }
    for (mod, cal), g in mm[
        (mm.target == "delay_ms") & mm.model.isin(["M1", "M2", "M4", "B2"])
    ].groupby(["model", "calibration"])
}
run05 = (R / "05-e2-outage/run.txt").read_text().splitlines()[0]
has_miss = "miss50_brier" in pd.DataFrame(json.load(open(E2S0 / "metrics.json"))).columns
F["5_tails_and_deadlines"] = {
    "definition": "05-e2-outage metrics.json, main test subset, averaged over h = 1..5: share of "
    "windows whose mean delay exceeds the forecast q0.95 / q0.975 (exceed_950/975), "
    "and for the event 'mean delay > 50 ms' (the miss50 fields of the delay_ms rows; base rate 0.10) the Brier score, expected calibration error "  # noqa: E501
    "and base rate (miss50_*), per model and calibration",
    "inputs": [str(OUTAGE), run05],
    "which_run": "results-jtit/05-e2-outage (" + run05 + "). results-jtit/14-analyses was made on "
    "runs-v3/sigma0/e2/20261029-163940_0-rescored, whose metrics.json has "
    + ("" if has_miss else "no ")
    + "miss50 fields, so the deadline numbers come from 05-e2-outage",
    "tails": tails,
    "deadline_50ms_mean_delay": dl,
    "deadline_50ms_on_lat95_for_reference": {
        f"{mod}/{cal}": {
            "brier": float(g.miss50_brier.mean()),
            "ece": float(g.miss50_ece.mean()),
            "base_rate": float(g.miss50_base_rate.mean()),
        }
        for (mod, cal), g in mm[
            (mm.target == "lat95_ms")
            & mm.model.isin(["M1", "M2", "M4", "B2"])
            & (mm.calibration == "none")
        ].groupby(["model", "calibration"])
    },
    "paper": "M1 6.1% / 2.9%, M2 5.4% / 3.0%; Brier 0.049 (M1, M2) vs 0.051 (B2); base rate 0.10; "
    "ECE M2 0.013, M1 0.032",
}

# 6. tracks in the fast2 virtual fleet
q = pd.concat(
    [pd.read_parquet(WORLD / f"datasets-jtit/clean/q-seed{s}.parquet") for s in (1, 4, 7)]
)
q = q[q["sample"] == 0] if "sample" in q else q
wide = q.pivot_table(
    index=["run_id", "car_id", "t"], columns="h", values=["x_hat", "y_hat"]
).dropna()
n_cycles = 30 + 30
lengths = []
for _, g in wide.groupby(level=[0, 1]):
    t = g.index.get_level_values("t").to_numpy()
    breaks = np.flatnonzero(np.diff(t) != 1) + 1
    lengths.append(max(len(x) for x in np.split(np.arange(len(t)), breaks)))
eligible = [L for L in lengths if L >= n_cycles]
used = {}
for n in (10, 25, 50, 100, 200):
    rng = np.random.default_rng(0 + n)
    picks = []
    for _ in range(n):
        k = int(rng.integers(len(eligible)))
        picks.append(k)
        rng.integers(0, eligible[k] - n_cycles + 1)
    used[n] = len(set(picks))
F["6_fast2_tracks"] = {
    "definition": "qostwin.sim.rtcache.virtual_fleet as called by scalability_fast.py in round2.sh "
    "fast2: real (run, car) tracks of the clean queries of seeds 1, 4, 7 with at least "
    "warmup + cycles = 60 consecutive seconds; distinct tracks drawn per fleet size with "
    "the script's seed (0 + n)",
    "inputs": [
        str(WORLD / "datasets-jtit/clean/q-seed{1,4,7}.parquet"),
        "scripts/sweeps/round2.sh",
    ],
    "tracks_total": len(lengths),
    "tracks_eligible": len(eligible),
    "distinct_tracks_used_per_fleet_size": used,
    "paper": "about 30",
}
write("a9_remaining.json", out)
