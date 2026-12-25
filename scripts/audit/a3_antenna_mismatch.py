"""Item 3: twin path gains with the wrong (3GPP TR 38.901 sector) antenna pattern vs the matched
(isotropic) reference twin, from the stored twin logs; seeds 1, 4, 7, sigma_p = 0.

Logs: one row per (car, t, h, sample, base station) with the traced gain in dB; -300 marks a
link with no traced path. Reference = runs-scenario-a/twin/seed{s}/twinlog_kalman_s0.parquet,
mismatch = runs-scenario-a/datasets-jtit/mismatch-antenna/log-seed{s}.parquet (same queries).
Windows: the learner's data sets datasets-jtit/{clean,mismatch-antenna}/scenA-seed{s}.parquet.

(a) best server per vehicle-second: max gain over the base stations per (car, t, h, sample),
    mismatch minus reference, over keys where both twins trace a path;
(b) all links: per (car, t, h, sample, bs) with a path in both twins; also the Dec 2 definition
    (links with a path in the reference, whatever the mismatch twin gives) on the first 15 s of
    seed 1, which is the subset the 10.4 dB came from;
(c) share of windows whose strongest base station (twin_rt_best_bs) changes, and the same per
    vehicle-second from the logs.
"""

import pandas as pd
from _common import WORLD, write

NOPATH = -299.0
KEYS = ["car_id", "t", "h", "sample"]
res = {
    "item": "Antenna-mismatch twin vs matched reference twin, seeds 1, 4, 7",
    "inputs": [],
    "per_seed": {},
}
all_best, all_link, all_bs_log, all_bs_win = [], [], [], []
for s in (1, 4, 7):
    rf = WORLD / f"twin/seed{s}/twinlog_kalman_s0.parquet"
    mf = WORLD / f"datasets-jtit/mismatch-antenna/log-seed{s}.parquet"
    cw = WORLD / f"datasets-jtit/clean/scenA-seed{s}.parquet"
    mw = WORLD / f"datasets-jtit/mismatch-antenna/scenA-seed{s}.parquet"
    res["inputs"] += [str(rf), str(mf), str(cw), str(mw)]
    ref, mis = pd.read_parquet(rf), pd.read_parquet(mf)
    j = ref.merge(mis, on=KEYS + ["bs_id"], suffixes=("_r", "_m"), validate="one_to_one")
    assert len(j) == len(ref) == len(mis)
    link = j[(j.gain_rt_db_r > NOPATH) & (j.gain_rt_db_m > NOPATH)]
    ld = link.gain_rt_db_m - link.gain_rt_db_r
    br = j.loc[j.groupby(KEYS).gain_rt_db_r.idxmax(), KEYS + ["bs_id", "gain_rt_db_r"]]
    bm = j.loc[j.groupby(KEYS).gain_rt_db_m.idxmax(), KEYS + ["bs_id", "gain_rt_db_m"]]
    b = br.merge(bm, on=KEYS, suffixes=("_r", "_m"))
    bb = b[(b.gain_rt_db_r > NOPATH) & (b.gain_rt_db_m > NOPATH)]
    bd = bb.gain_rt_db_m - bb.gain_rt_db_r
    bs_change_log = bb.bs_id_r != bb.bs_id_m
    cwd = pd.read_parquet(
        cw, columns=["car_id", "t", "h", "twin_rt_best_bs", "twin_rt_best_gain_db"]
    )
    mwd = pd.read_parquet(
        mw, columns=["car_id", "t", "h", "twin_rt_best_bs", "twin_rt_best_gain_db"]
    )
    w = cwd.merge(mwd, on=["car_id", "t", "h"], suffixes=("_r", "_m"), validate="one_to_one")
    ww = w[w.twin_rt_best_bs_r.notna() & w.twin_rt_best_bs_m.notna()]
    bs_change_win = ww.twin_rt_best_bs_r != ww.twin_rt_best_bs_m
    wd = ww.twin_rt_best_gain_db_m - ww.twin_rt_best_gain_db_r
    res["per_seed"][f"seed{s}"] = {
        "links_with_path_in_both": int(len(link)),
        "mean_link_diff_db": float(ld.mean()),
        "best_server_mean_diff_db": float(bd.mean()),
        "window_best_gain_mean_diff_db": float(wd.mean()),
        "best_bs_change_share_windows": float(bs_change_win.mean()),
    }
    all_best.append(bd)
    all_link.append(ld)
    all_bs_log.append(bs_change_log)
    all_bs_win.append(bs_change_win)
    if s == 1:
        first = sorted(j.t.unique())[:15]
        f = j[j.t.isin(first) & (j.gain_rt_db_r > NOPATH)]
        fd = f.gain_rt_db_m - f.gain_rt_db_r
        res["dec2_subset_seed1_first15s"] = {
            "definition": "mismatch minus reference per link, links with a path in the "
            "reference (as computed on 2 Dec 2026 from fresh 15 s reruns)",
            "n_links": int(len(f)),
            "mean_diff_db": float(fd.mean()),
            "mean_diff_db_both_with_path": float(fd[f.gain_rt_db_m > NOPATH].mean()),
        }
cat = pd.concat
res["a_best_server_mean_diff_db"] = float(cat(all_best).mean())
res["a_window_best_gain_mean_diff_db_note"] = (
    "twin_rt_best_gain_db of the learner's windows (averaged over samples), per seed above"
)
res["b_all_links_mean_diff_db"] = float(cat(all_link).mean())
res["c_best_bs_change_share_windows"] = float(cat(all_bs_win).mean())
res["c_best_bs_change_share_vehicle_seconds_logs"] = float(cat(all_bs_log).mean())
res["paper_states"] = {"gain": "10.4 dB lower on average", "best_bs_change": "11% of windows"}
res["rerun_check_0p01db_99p8pct"] = {
    "stored_output": None,
    "finding": "No stored output on this Mac. The check was run on 2 Dec 2026 by the Mac "
    "session (Claude Code transcript 928514d2): twin_raytrace.py rerun with the "
    "isotropic and with the tr38901 pattern on the first 15 s of seed 1 (75 solves, "
    "1875 link rows, 656 with a path in both). Results then: 96.3% of gains exactly "
    "equal to the reference log, 0.2% differ by more than 0.01 dB (so 99.8% within "
    "0.01 dB), every LoS and no-path flag equal; tr38901 minus isotropic mean -10.37 "
    "dB. The rerun parquet files were written to a temporary scratch folder that no "
    "longer exists; only the transcript records them.",
}
write("a3_antenna_mismatch.json", res)
