"""Item 12: why D2 detects fewer S1/S2 episodes at 25 and 50 cars than at 10 (r2_fleet table).

For each fleet (10 cars: datasets-jtit seeds 1, 4, 7; 25 and 50 cars: datasets-fleet25/50, same
seeds) we refit the E6 detectors at 0.5% per check on the clean calibration block, as e6r2 does,
check the D2 detection rate against the stored detection.json, and measure:

- D2 threshold (CUSUM h) and the spread of the honest residual (measured gain - twin gain) on the
  clean calibration and test rows;
- the attack's shift of the residual on attacked rows (same car-second, attacked minus clean),
  raw (dB) and in the detector's normal score;
- share of attacked rows where the measured gain is missing (D2 has no input) or the twin finds
  no path at the falsified position;
- how often the oracle's strongest BS changes per car-minute and the share of rows where the twin
  and the oracle pick different BS (honest data);
- cell load (mean RB use per cell) and PDR / mean delay from the stored network summaries.

Writes a12_d2_fleet50.json and a12_d2_fleet50.md (the .md is generated from the JSON numbers).
"""

import json
import sys

import numpy as np
import pandas as pd
from _common import HOME, OUT, WORLD, write
from scipy.stats import fisher_exact, mannwhitneyu

sys.path.insert(0, str(HOME / "paper1-jtit-wt/src"))
from qostwin.experiments.e6 import (  # noqa: E402
    KEYS,
    MEASURED_GAIN,
    TWIN_GAIN,
    Detectors,
    _load,
    _stream,
    d2_residual,
)
from qostwin.security.detect import detection_metrics, episodes  # noqa: E402

R = OUT.parent
NOPATH = -299.0
SEEDS = (1, 4, 7)
FLEETS = {10: ("datasets-jtit", "fleet10-s147"), 25: ("datasets-fleet25", "fleet25"),
          50: ("datasets-fleet50", "fleet50")}  # fmt: skip
ATTACKS = ("S1-offset25", "S2-drag1")
CFG = {"detectors": {"false_alarm_rate": 0.005, "d1_drift": 1.5, "d2_drift": 1.0}}


def q(x, p) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else float("nan")


def paths(folder: str, kind: str) -> list[str]:
    return [str(WORLD / folder / kind / f"scenA-seed{s}.parquet") for s in SEEDS]


res = {}
for n, (folder, block) in FLEETS.items():
    rd = sorted((R / "round2" / block).glob("e6r2/*/detection.json"))[-1]
    stored = json.loads(rd.read_text())
    ds = _load(paths(folder, "clean"))
    h1 = ds[ds["h"] == 1]
    cal, te = h1[h1["split"] == "cal"], h1[h1["split"] == "test"]
    det = Detectors(CFG).fit(cal, h1)
    r_cal, r_te = d2_residual(cal, h1), d2_residual(te, h1)
    z_te = det.res.normal_score(r_te)
    oracle_bs = h1.sort_values(KEYS)
    switches = oracle_bs.groupby(["run_id", "car_id"])["oracle_rt_best_bs"].apply(
        lambda s: (s != s.shift()).iloc[1:].sum() / max(len(s) - 1, 1) * 60
    )
    out = {
        "source": str(rd.relative_to(R.parent)),
        "cars": n,
        "d2_threshold": det.th2,
        "d2_threshold_stored": stored["thresholds"]["0.005"][1],
        "honest_residual_db": {
            "cal_sd": float(np.nanstd(r_cal)),
            "cal_iqr": q(r_cal, 75) - q(r_cal, 25),
            "cal_p5_p95": [q(r_cal, 5), q(r_cal, 95)],
            "test_sd": float(np.nanstd(r_te)),
            "test_mean": float(np.nanmean(r_te)),
            "test_mean_abs_z": float(np.nanmean(np.abs(z_te))),
        },
        "honest_measured_gain_missing_share": float(te[MEASURED_GAIN].isna().mean()),
        "honest_twin_no_path_share": float((te[TWIN_GAIN] <= NOPATH).mean()),
        "honest_twin_vs_oracle_bs_differs": float(
            (te["twin_rt_best_bs"] != te["oracle_rt_best_bs"]).mean()
        ),
        "oracle_bs_changes_per_car_minute": float(switches.mean()),
        "attacks": {},
    }
    clean_key = te[KEYS].assign(r_clean=r_te, z_clean=z_te)
    for sc in ATTACKS:
        a = _load(paths(folder, sc))
        a1 = a[a["h"] == 1]
        rows = a1[a1["split"] == "test"].reset_index(drop=True)
        al = det.alarms(rows, a1)["D2"]
        truth = rows["atk_attacked"].to_numpy(bool)
        stream, t = _stream(rows), rows["t"].to_numpy()
        m = detection_metrics(al, truth, stream, t)
        ref = stored[sc]["D2@0.005"]
        r = d2_residual(rows, a1)
        z = det.res.normal_score(r)
        x = rows[KEYS].assign(r=r, z=z, att=truth).merge(clean_key, on=KEYS, how="left")
        xa = x[x["att"]]
        shift = (xa["r"] - xa["r_clean"]).abs()
        zshift = (xa["z"] - xa["z_clean"]).abs()
        ep = []
        for idx in episodes(truth, stream, t):
            ep.append(
                {
                    "detected": bool(al[idx].any()),
                    "median_abs_shift_db": float(np.nanmedian(shift.reindex(idx))),
                    "max_abs_z": float(np.nanmax(np.abs(x["z"].to_numpy()[idx])))
                    if np.isfinite(x["z"].to_numpy()[idx]).any()
                    else float("nan"),
                    "seconds": len(idx),
                    "measured_missing_share": float(rows[MEASURED_GAIN].iloc[idx].isna().mean()),
                }
            )
        ep = pd.DataFrame(ep)
        d, u = ep[ep["detected"]], ep[~ep["detected"]]
        p = (
            float(
                mannwhitneyu(
                    d["median_abs_shift_db"].dropna(), u["median_abs_shift_db"].dropna()
                ).pvalue
            )
            if len(d) and len(u)
            else None
        )
        out["attacks"][sc] = {
            "d2_detection_rate": m["detection_rate"],
            "d2_detection_rate_stored": ref["detection_rate"],
            "n_episodes": m["n_episodes"],
            "attacked_rows": int(truth.sum()),
            "residual_shift_abs_db_median": float(np.nanmedian(shift)),
            "residual_shift_abs_z_median": float(np.nanmedian(zshift)),
            "attacked_measured_missing_share": float(rows.loc[truth, MEASURED_GAIN].isna().mean()),
            "attacked_twin_no_path_share": float((rows.loc[truth, TWIN_GAIN] <= NOPATH).mean()),
            "episode_seconds_median": float(ep["seconds"].median()),
            "episode_shift_db_median_detected": float(d["median_abs_shift_db"].median())
            if len(d)
            else None,
            "episode_shift_db_median_missed": float(u["median_abs_shift_db"].median())
            if len(u)
            else None,
            "episode_shift_mann_whitney_p": p,
        }
    net = json.loads((R / "round2" / block / "network.json").read_text())
    rb = json.loads((R / "round2" / block / "rbstats.json").read_text())
    out["network"] = {
        "pdr": float(np.mean([v["pdr"] for v in net.values()])),
        "delay_mean_ms": float(np.mean([v["delay_mean_ms"] for v in net.values()])),
        "rb_use_mean_per_cell": {
            c: float(np.mean([rb[s][c]["mean"] for s in rb])) for c in ("cell1", "cell2", "cell3")
        },
    }
    res[n] = out
    print(n, {sc: out["attacks"][sc]["d2_detection_rate"] for sc in ATTACKS}, file=sys.stderr)

for n, o in res.items():
    assert abs(o["d2_threshold"] - o["d2_threshold_stored"]) < 1e-9, n
    for sc in ATTACKS:
        a = o["attacks"][sc]
        assert abs(a["d2_detection_rate"] - a["d2_detection_rate_stored"]) < 1e-9, (n, sc)

for o in res.values():
    for sc in ATTACKS:
        a, b = o["attacks"][sc], res[10]["attacks"][sc]
        k_a, k_b = (
            round(a["d2_detection_rate"] * a["n_episodes"]),
            round(b["d2_detection_rate"] * b["n_episodes"]),
        )
        table = [[k_b, b["n_episodes"] - k_b], [k_a, a["n_episodes"] - k_a]]
        a["fisher_p_vs_10_cars"] = float(fisher_exact(table).pvalue)

write("a12_d2_fleet50.json", {"item": "Cause of the lower D2 detection rate at 25/50 cars",
                              "seeds": SEEDS, "fleets": res})  # fmt: skip

# Markdown, generated from the numbers above.
L = ["# a12: D2 detection versus fleet size (seeds 1, 4, 7; D2 at 0.5% per check)", ""]
L.append("Generated by scripts/audit/a12_d2_fleet50.py from a12_d2_fleet50.json.")
L += ["", "| | " + " | ".join(f"{n} cars" for n in res) + " |", "|---" * (len(res) + 1) + "|"]


def row(label, f):
    L.append(f"| {label} | " + " | ".join(f(o) for o in res.values()) + " |")


row("D2 threshold h", lambda o: f"{o['d2_threshold']:.2f}")
row("Honest residual sd, cal (dB)", lambda o: f"{o['honest_residual_db']['cal_sd']:.2f}")
row("Honest residual IQR, cal (dB)", lambda o: f"{o['honest_residual_db']['cal_iqr']:.2f}")
row("Honest residual sd, test (dB)", lambda o: f"{o['honest_residual_db']['test_sd']:.2f}")
row("Measured gain missing, honest", lambda o: f"{o['honest_measured_gain_missing_share']:.1%}")
row("Twin vs oracle BS differ", lambda o: f"{o['honest_twin_vs_oracle_bs_differs']:.1%}")
row("Oracle BS changes / car-min", lambda o: f"{o['oracle_bs_changes_per_car_minute']:.2f}")
row("PDR", lambda o: f"{o['network']['pdr']:.3f}")
row("Mean delay (ms)", lambda o: f"{o['network']['delay_mean_ms']:.0f}")
row(
    "RB use cell 1/2/3",
    lambda o: "/".join(f"{v:.2f}" for v in o["network"]["rb_use_mean_per_cell"].values()),
)
for sc in ATTACKS:
    row(f"{sc}: D2 detected", lambda o, sc=sc: f"{o['attacks'][sc]['d2_detection_rate']:.0%} "
        f"(n={o['attacks'][sc]['n_episodes']:.0f})")  # fmt: skip
    row(f"{sc}: Fisher p vs 10 cars",
        lambda o, sc=sc: f"{o['attacks'][sc]['fisher_p_vs_10_cars']:.2f}")  # fmt: skip
    row(f"{sc}: median shift (dB)",
        lambda o, sc=sc: f"{o['attacks'][sc]['residual_shift_abs_db_median']:.2f}")  # fmt: skip
    row(f"{sc}: median shift (z)",
        lambda o, sc=sc: f"{o['attacks'][sc]['residual_shift_abs_z_median']:.2f}")  # fmt: skip
    row(f"{sc}: measured missing, attacked",
        lambda o, sc=sc: f"{o['attacks'][sc]['attacked_measured_missing_share']:.1%}")  # fmt: skip
    row(f"{sc}: shift detected / missed (dB)",
        lambda o, sc=sc: f"{o['attacks'][sc]['episode_shift_db_median_detected']:.2f} / "
        f"{o['attacks'][sc]['episode_shift_db_median_missed']:.2f}")  # fmt: skip
(OUT / "a12_d2_fleet50.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
