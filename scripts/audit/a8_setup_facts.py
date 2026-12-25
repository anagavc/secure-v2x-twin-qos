"""Item 8: setup facts of the paper (04-setup.tex, 03-methodology.tex, 05-results.tex) from the
stored outputs. Every entry gives its value, definition and inputs, or null with a reason.

World runs: runs-scenario-a/seed1..5 (per-vehicle scene updates) and seed6..10-batched. One
FlowMonitor row exists per vehicle-second in which the vehicle is attached to a cell (the logger
skips seconds without one: README 'Missing car-seconds'); Gain = -300 dB marks a serving link
without a ray-traced path; LOS is the framework's short-path flag.
"""

import glob
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from _common import HOME, WORLD, load_world, world_flowmonitor_csvs, write

NOPATH = -299.0
N_CARS, SIM_S = 10, 600
out = {"item": "Setup facts a-k", "facts": {}}
F = out["facts"]

fm = load_world()
fm["seed"] = fm["run"].str.extract(r"seed(\d+)")[0].astype(int)

# a, b: serving links without a path, vehicle-seconds per run, samples
per = fm.groupby("seed").agg(
    vehicle_seconds=("Time", "size"), no_path=("Gain", lambda g: float((g <= NOPATH).mean()))
)
ds = {
    s: pd.read_parquet(
        WORLD / f"datasets-v3/scenA-seed{s}.parquet", columns=["h", "target_no_path"]
    )
    for s in range(1, 11)
}
F["a_no_path_share_serving_links"] = {
    "definition": "share of FlowMonitor rows (vehicle-seconds with a serving cell) with Gain = "
    "-300 dB (no ray-traced path on the serving link); also target_no_path of the "
    "E1 data sets (datasets-v3, all horizons), which is what the learner sees",
    "inputs": world_flowmonitor_csvs() + [str(WORLD / "datasets-v3/scenA-seed{1..10}.parquet")],
    "flowmonitor_per_seed": {int(s): round(v, 4) for s, v in per["no_path"].items()},
    "flowmonitor_range": [round(per["no_path"].min(), 4), round(per["no_path"].max(), 4)],
    "datasets_target_no_path_per_seed": {
        s: round(float(d.target_no_path.mean()), 4) for s, d in ds.items()
    },
    "paper": "11 to 13%",
}
e1_log = HOME / "runs-v3/e1-rescored/e1/20261029-231237_0/log.txt"
first = e1_log.read_text().splitlines()[0]
F["b_vehicle_seconds_and_samples"] = {
    "definition": "FlowMonitor rows per run (out of 10 cars x 600 s = 6000); samples = rows "
    "loaded by the E1 run behind the tables (all five horizons, ten seeds)",
    "inputs": world_flowmonitor_csvs() + [str(e1_log)],
    "vehicle_seconds_per_seed": {int(s): int(v) for s, v in per["vehicle_seconds"].items()},
    "vehicle_seconds_mean": float(per["vehicle_seconds"].mean()),
    "samples_total": int(re.search(r"loaded (\d+) rows", first).group(1)),
    "samples_per_seed_datasets_v3": {s: int(len(d)) for s, d in ds.items()},
    "paper": "about 5,200 vehicle-seconds; about 247,000 samples",
}

# c: PDR exactly 1
from qostwin.eval.figures import load_run  # noqa: E402

_, pr = load_run(str(e1_log.parent))
test = pr[
    (pr.target == "pdr") & (pr.subset == "main") & (pr.model == "B2") & (pr.calibration == "none")
]
w = fm[fm.DeltaTxPackets > 0]
pdr_all = (w.DeltaRxPackets / w.DeltaTxPackets).clip(upper=1)
F["c_pdr_exactly_1"] = {
    "definition": "E1: share of main test rows (target pdr, one model, all horizons) with y = 1; "
    "all windows: share of FlowMonitor windows with tx > 0 whose PDR clipped at 1 "
    "equals 1",
    "inputs": [str(e1_log.parent / "predictions.parquet")] + world_flowmonitor_csvs(),
    "e1_test_share": float((test.y >= 1).mean()),
    "e1_test_share_per_h": {
        int(h): round(float((g.y >= 1).mean()), 4) for h, g in test.groupby("h")
    },
    "all_windows_share": float((pdr_all >= 1).mean()),
    "paper": "over 81% of test windows; over 80% of all windows",
}

# d: handover
w = w.sort_values(["run", "FlowId", "Time"]).assign(pdr=pdr_all)
prev = w.groupby(["run", "FlowId"]).CellId.shift(1)
ho = prev.notna() & (prev != w.CellId)
F["d_handover_pdr"] = {
    "definition": "mean clipped PDR of windows whose serving cell differs from the vehicle's "
    "previous logged window, vs all other windows (tx > 0)",
    "inputs": world_flowmonitor_csvs(),
    "handover_windows": int(ho.sum()),
    "mean_pdr_handover": float(w.pdr[ho].mean()),
    "mean_pdr_other": float(w.pdr[~ho].mean()),
    "paper": "0.60 vs 0.81",
}

# e: validation of the two scene-update modes
vr, vb = WORLD / "validation-batched/ref", WORLD / "validation-batched/batched"
s = {k: pd.read_csv(glob.glob(str(d / "*sionna_log.csv"))[0]) for k, d in (("r", vr), ("b", vb))}
for k in s:
    s[k]["t"] = s[k]["time"].round().astype(int)
m = s["r"].merge(s["b"], on=["tx_id", "rx_id", "t"], suffixes=("_r", "_b"))
both = (m.rxPower_sionna_r > NOPATH) & (m.rxPower_sionna_b > NOPATH)
diff = (m.rxPower_sionna_r - m.rxPower_sionna_b).abs()[both]
f = {k: pd.read_csv(glob.glob(str(d / "*flowmonitor*.csv"))[0]) for k, d in (("r", vr), ("b", vb))}
fj = f["r"].merge(f["b"], on=["Time", "FlowId"], suffixes=("_r", "_b"))
same = {
    c: bool((fj[c + "_r"] == fj[c + "_b"]).all())
    for c in ("DeltaTxPackets", "DeltaRxPackets", "ThroughputKbps", "IntervalLossRate")
}
F["e_validation_60s"] = {
    "definition": "seed 1, 60 s, per-vehicle (ref) vs batched scene updates: Sionna log "
    "link-seconds with a path in both runs and a different path gain (> 1e-6 dB); "
    "FlowMonitor columns equal in every common row",
    "inputs": [str(vr), str(vb), "runs-scenario-a/analysis/compare_batched.py (same method)"],
    "link_seconds_with_path_in_both": int(both.sum()),
    "differing": int((diff > 1e-6).sum()),
    "share": float((diff > 1e-6).mean()),
    "flowmonitor_rows_common": int(len(fj)),
    "flowmonitor_rows": [len(f["r"]), len(f["b"])],
    "identical_per_column": same,
    "paper": "41 of 607 (7%); identical packet counts, throughput and loss",
}


# f: run times
def timing(d: Path) -> dict:
    t = {}
    for line in (d / "timing.txt").read_text().splitlines():
        k, ts = line.split()[:2]
        t[k] = datetime.fromisoformat(ts)
    return {
        "ns3_s": (t["NS3_DONE"] - t["SERVER_READY"]).total_seconds(),
        "start_to_ns3_done_s": (t["NS3_DONE"] - t["START"]).total_seconds(),
    }


runs = {s: timing(WORLD / (f"seed{s}" if s <= 5 else f"seed{s}-batched")) for s in range(1, 11)}
val = {"ref": timing(vr), "batched": timing(vb)}
lines = e1_log.read_text().splitlines()
t0 = datetime.strptime(lines[0][:19], "%Y-%m-%d %H:%M:%S")
t1 = datetime.strptime(lines[-1][:19], "%Y-%m-%d %H:%M:%S")
unb = [runs[s]["start_to_ns3_done_s"] for s in (1, 2, 3, 4)]
bat = [runs[s]["start_to_ns3_done_s"] for s in range(6, 11)]
F["f_run_times"] = {
    "definition": "wall time from START to NS3_DONE in each run's timing.txt; E1 from the first "
    "to the last line of the E1 log",
    "inputs": [
        str(WORLD / "seed*/timing.txt"),
        str(vr / "timing.txt"),
        str(vb / "timing.txt"),
        str(e1_log),
    ],
    "per_seed_s": {s: v["start_to_ns3_done_s"] for s, v in runs.items()},
    "notes": "seed 2 includes about 6 min and seed 5 about 3 h 39 min of the Mac hibernating "
    "(runs-scenario-a/README.md); seed 5 is left out of the mean, seed 6 shared the "
    "CPU with an E1 run",
    "unbatched_mean_h_seeds_1_to_4": float(np.mean(unb) / 3600),
    "batched_mean_min_seeds_6_to_10": float(np.mean(bat) / 60),
    "batched_range_min": [float(min(bat) / 60), float(max(bat) / 60)],
    "speedup_full_runs": float(np.mean(unb) / np.mean(bat)),
    "validation_60s_s": {k: v["start_to_ns3_done_s"] for k, v in val.items()},
    "speedup_validation": float(
        val["ref"]["start_to_ns3_done_s"] / val["batched"]["start_to_ns3_done_s"]
    ),
    "e1_minutes": (t1 - t0).total_seconds() / 60,
    "paper": "about six times faster; 2.4 h and 25 min per run; E1 47 min",
}

# g: E5 new sites 60 s check vs Scenario A
nf = glob.glob(str(HOME / "data/raw/scenario_a_newsites/check60-seed101/*flowmonitor*.csv"))[0]
n = pd.read_csv(nf)


def first60(d: pd.DataFrame) -> dict:
    d = d[d.Time <= 60]
    path = d[d.Gain > NOPATH]
    return {
        "serving_share": len(d) / (N_CARS * 60),
        "no_path_share": float((d.Gain <= NOPATH).mean()),
        "short_path_share_of_links_with_path": float(path.LOS.mean()),
        "short_path_share_of_serving_links": float(((d.Gain > NOPATH) & (d.LOS == 1)).mean()),
        "median_serving_gain_db": float(path.Gain.median()),
    }


scen_a = {int(sd): first60(g) for sd, g in fm.groupby("seed")}
orig = np.array([(75, -3), (-75, -110), (230, -190)], float)
newp = np.array([(50, 200), (-200, -200), (0, -250)], float)
runlog = (HOME / "data/raw/scenario_a_newsites/seed101-batched/run.log").read_text().splitlines()[0]
F["g_e5_new_sites"] = {
    "definition": "first 60 s (Time <= 60) of the new-site check run and of each Scenario A run: "
    "serving share = FlowMonitor rows / (10 x 60); no-path share among them; short "
    "path (LOS flag) share among rows with a path and among all serving rows; "
    "median serving Gain over rows "
    "with a path. Distances in scene x-y.",
    "inputs": [nf] + world_flowmonitor_csvs() + ["seed101-batched/run.log"],
    "new_sites": first60(n),
    "scenario_a_per_seed": scen_a,
    "scenario_a_ranges": {
        k: [min(v[k] for v in scen_a.values()), max(v[k] for v in scen_a.values())]
        for k in next(iter(scen_a.values()))
    },
    "new_site_positions_and_heights": runlog.split("enb=")[1],
    "min_distance_new_to_original_m": float(
        np.min(np.linalg.norm(newp[:, None, :] - orig[None, :, :], axis=2))
    ),
    "rooftops_at_least_12_m": None,
    "rooftops_reason": "no stored output of the site selection (no list of candidate rooftops "
    "or their heights) was found; only the chosen sites are recorded",
    "paper": "90% serving, 15% without path, vs 80-97% and 11-13%; short path 67% vs 79-84%; "
    "median gain about 6 dB lower; >= 150 m; rooftops >= 12 m",
}

# h: D1 NIS on clean calibration data
cal = []
for s_ in range(1, 11):
    d = pd.read_parquet(
        WORLD / f"datasets-jtit/clean/scenA-seed{s_}.parquet",
        columns=["car_id", "t", "h", "split", "atk_nis"],
    )
    cal.append(d[(d.split == "cal") & (d.h == 1)].drop_duplicates(["car_id", "t"]))
cal = pd.concat(cal)
F["h_d1_nis_clean_cal"] = {
    "definition": "mean atk_nis over the clean calibration block (split == 'cal'), one row per "
    "car-second (h = 1), seeds 1-10, as E6 fits D1 on",
    "inputs": [str(WORLD / "datasets-jtit/clean/scenA-seed{1..10}.parquet")],
    "n": int(cal.atk_nis.notna().sum()),
    "mean": float(cal.atk_nis.mean()),
    "median": float(cal.atk_nis.median()),
    "splits_seen": sorted(map(str, d.split.unique())),
    "paper": "about 18 (chi-square(2) mean is 2)",
}

# i: CRPS weighting (a numerical property of the code, not of a run)
from scipy.stats import norm  # noqa: E402

from qostwin.eval.metrics import DEFAULT_TAUS, crps_from_quantiles  # noqa: E402

rng = np.random.default_rng(0)
mu = rng.normal(size=20000)
y = mu + rng.normal(size=20000)
exact = (lambda z: z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))(y - mu).mean()
q = mu[:, None] + norm.ppf(DEFAULT_TAUS)[None, :]
weighted = crps_from_quantiles(y, q, DEFAULT_TAUS).mean()
u = y[:, None] - q
pin = np.maximum(DEFAULT_TAUS * u, (DEFAULT_TAUS - 1) * u)
equal = (2 * pin.mean(axis=1)).mean()
F["i_crps_weighting"] = {
    "definition": "Gaussian forecasts N(mu, 1), outcomes y = mu + N(0, 1), 20000 draws, seed 0; "
    "closed-form CRPS vs the 13-level quantile CRPS with equal weights (2 x mean "
    "pinball loss) and with the spacing weights of crps_from_quantiles",
    "inputs": ["src/qostwin/eval/metrics.py"],
    "exact": float(exact),
    "equal_weights": float(equal),
    "spacing_weights": float(weighted),
    "equal_understates_by": float(1 - equal / exact),
    "spacing_error": float(weighted / exact - 1),
    "paper": "equal weights understate by about 15%; spacing weights within 1%",
}

# j: ray-tracing time per forecast in E2
rows = {}
for s_ in range(1, 11):
    lg = (WORLD / f"twin/seed{s_}/twin_raytrace_s0.log").read_text()
    tot = float(re.findall(r"total ([\d.]+) s", lg)[-1])
    tl = pd.read_parquet(
        WORLD / f"twin/seed{s_}/twinlog_kalman_s0.parquet",
        columns=["car_id", "t", "h", "sample", "bs_id", "rt_time_ms"],
    )
    per_f = tl.groupby(["car_id", "t", "h", "sample"]).rt_time_ms.sum()
    rows[s_] = {
        "solve_total_s": tot,
        "forecasts": int(len(per_f)),
        "ms_per_forecast_total": 1000 * tot / len(per_f),
        "ms_per_forecast_median": float(per_f.median()),
    }
F["j_rt_ms_per_forecast_e2"] = {
    "definition": "E2 reference twin (sigma_p = 0): total solve time from twin_raytrace_s0.log "
    "divided by forecasts (car, t, h); also the median per forecast of rt_time_ms "
    "summed over the 3 base stations (as in E4)",
    "inputs": [
        str(WORLD / "twin/seed{1..10}/twin_raytrace_s0.log"),
        str(WORLD / "twin/seed{1..10}/twinlog_kalman_s0.parquet"),
    ],
    "per_seed": rows,
    "mean_ms_per_forecast_total": float(
        np.mean([r["ms_per_forecast_total"] for r in rows.values()])
    ),
    "median_of_seed_medians": float(
        np.median([r["ms_per_forecast_median"] for r in rows.values()])
    ),
    "paper": "about 41 ms",
}

# k: scenario settings
src = (HOME / "ns3-rt-mobility/src/sionna/examples/pilot-sionna-example.cc").read_text()
med = fm.groupby(["seed", "FlowId"]).Speed.median().round().astype(int)
speeds = {
    int(sd): {int(k): int(v) for k, v in g.value_counts().sort_index().items()}
    for sd, g in med.groupby(level="seed")
}
F["k_scenario"] = {
    "inputs": [
        "ns3-rt-mobility/src/sionna/examples/pilot-sionna-example.cc",
        "runs-scenario-a/run_scenario_a.sh",
    ]
    + world_flowmonitor_csvs(),
    "enb_positions_in_code": re.findall(
        r"Vector\((-?\d+), (-?\d+), (\d+)\)", src.split("std::vector<Vector> enbPositions")[1][:200]
    ),
    "remote_host_link": re.search(r'datarate_p2pRH = "(\d+)"', src).group(1) + " Mb/s",
    "base_speed_kmh": re.search(r"double ueVelocity = ([\d.]+)", src).group(1),
    "group_speed_factors": "uw, ue x0.5; mw, me x0.9; lw, le x1.2 (simulateUEPaths calls)",
    "group_shares_10_cars": "uw 2, ue 4, mw 1, me 1, lw 1, le 1 (0.2/rest/0.15/0.15/0.1/0.1, "
    "truncated)",
    "cars_per_median_speed_per_seed": speeds,
    "paper": "6 at 30, 2 at 54, 2 at 72 km/h; 60 Mb/s; eNBs (75,-3), (-75,-110), (230,-190) at "
    "29-30 m",
}
write("a8_setup_facts.json", out)
