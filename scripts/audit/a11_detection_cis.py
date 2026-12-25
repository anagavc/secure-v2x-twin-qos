"""Item 11: 95% Wilson intervals for every detection rate and false-alarm rate in the paper's
detection tables (e6_detection, r2_far, r2_scale, r2_s3, r2_s4, r2_fleet), keyed by table and row
as the table scripts (scripts/figures/tab_jtit.py, tab_round2.py) build them.

Episode counts: detection rate x n_episodes gives the number detected (checked to be whole).
False alarms are counted per second of clean data (n_clean); seconds of one car are correlated,
so their Wilson interval is too narrow and is given only as a lower bound on the uncertainty.

Averaged cells (S3 over targets and horizons, S4 over attack settings) reuse the same episodes or
pool different settings; for them we give the pooled count and the range of the per-cell
intervals. The gated-vs-fallback CRPS change cannot be bootstrapped over episodes from what is
stored: records.json holds only means per (target, h, scenario, gate, subset).
"""

import json

import numpy as np
import pandas as pd
from _common import OUT, write
from scipy.stats import norm

R = OUT.parent
Z = norm.ppf(0.975)
GATE = "D1+D2@0.005"
ATTACKS = ("S1-offset25", "S1-offset10", "S2-drag1")


def wilson(k: float, n: float) -> dict:
    if not n or not np.isfinite(n):
        return {"k": None, "n": n, "rate": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + Z**2 / n
    c = (p + Z**2 / (2 * n)) / d
    h = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / d
    return {"k": round(k, 3), "n": n, "rate": p, "lo": max(0.0, c - h), "hi": min(1.0, c + h)}


def pool(cells: list) -> dict:
    return wilson(sum(c["k"] for c in cells), sum(c["n"] for c in cells))


def span(cells: list) -> list:
    return [min(c["lo"] for c in cells), max(c["hi"] for c in cells)]


def det_ci(m: dict) -> dict:
    k = m["detection_rate"] * m["n_episodes"]
    if abs(k - round(k)) > 1e-6:
        raise SystemExit(f"non-integer detected count {k}")
    return wilson(round(k), m["n_episodes"])


def far_ci(m: dict) -> dict:
    return wilson(round(m["false_alarm_rate"] * m["n_clean"]), m["n_clean"])


def run_dir(block: str):
    return sorted((R / "round2" / block).glob("e6r2/*/records.json"))[-1].parent


def load(block: str):
    rd = run_dir(block)
    return json.loads((rd / "detection.json").read_text()), str(rd.relative_to(R.parent))


T = {}

# e6_detection (07-e6-v2)
det = json.loads((R / "07-e6-v2/detection.json").read_text())
rows = {}
for d in ("D1", "D2", "D1+D2"):
    rows[f"clean/{d}"] = {"false_alarm": far_ci(det["clean"][d])}
for sc in ATTACKS:
    for d in ("D1", "D2", "D1+D2"):
        m = det[sc][d]
        rows[f"{sc}/{d}"] = {"detected": det_ci(m), "false_alarm": far_ci(m)}
for mode in ("optimistic", "pessimistic"):
    by_t = {}
    for key, m in det[f"S3-{mode}"].items():
        target = key.split("/")[0]
        by_t.setdefault(target, []).append(m)
    for t, ms in by_t.items():
        cells = [det_ci(m) for m in ms]
        k = sum(c["k"] for c in cells)
        n = sum(c["n"] for c in cells)
        rows[f"S3-{mode}/{t}/D3"] = {
            "table_value_mean_rate": float(np.mean([m["detection_rate"] for m in ms])),
            "pooled_over_horizons": wilson(k, n),
            "per_horizon_interval_range": [
                min(c["lo"] for c in cells),
                max(c["hi"] for c in cells),
            ],
            "per_horizon_n": [c["n"] for c in cells],
            "note": "the five horizons reuse the same attacks; the pooled interval is too narrow, "
            "the per-horizon range is the honest bound",
        }
T["e6_detection"] = {"source": "results-jtit/07-e6-v2/detection.json", "rows": rows}

# r2_far (gate-v2)
det, src = load("gate-v2")
rows = {}
for f in ("0.001", "0.0025", "0.005", "0.01", "0.02", "0.05"):
    key = f"D1+D2@{f}"
    rows[key] = {"false_alarm": far_ci(det["clean"][key])}
    for sc in ATTACKS:
        rows[key][f"detected/{sc}"] = det_ci(det[sc][key])
T["r2_far"] = {"source": src, "rows": rows}

# r2_scale (scale + consistent rows from gate-v2)
det_s, src_s = load("scale")
rows = {}
for prefix, ns in (
    ("S1-offset25-n", (1, 3, 5, 7)),
    ("S2-drag1-n", (1, 3, 5, 7)),
    ("S2-drag1-coord-n", (3, 7)),
):
    for n in ns:
        m = det_s[f"{prefix}{n}"][GATE]
        rows[f"{prefix}{n}"] = {"detected": det_ci(m), "false_alarm": far_ci(m)}
m = det_s["S2-drag025"][GATE]
rows["S2-drag025"] = {"detected": det_ci(m), "false_alarm": far_ci(m)}
for sc in ATTACKS:
    rows[f"consistent/{sc}"] = {
        "reported_gain": det_ci(det[sc][f"{GATE}/consistent"]),
        "network_gain": det_ci(det[sc][f"{GATE}/consistent/network"]),
    }
T["r2_scale"] = {"source": [src_s, src + " (consistent rows)"], "rows": rows}

# r2_s3 and r2_s4 (gate-v2 records)
r = pd.DataFrame(json.loads((run_dir("gate-v2") / "records.json").read_text()))
s3 = r[(r["analysis"] == "s3_scale") & (r["pair"] == "M1")].drop_duplicates(
    ["n_attackers", "target", "h"]
)
rows = {}
for n, g in s3.groupby("n_attackers"):
    cells = [
        wilson(round(a * b), b)
        for a, b in zip(g["d3_detection_rate"], g["d3_n_episodes"], strict=True)
    ]
    rows[f"n={int(n)}"] = {
        "table_value_mean_rate": float(g["d3_detection_rate"].mean()),
        "pooled_over_targets_and_horizons": wilson(
            sum(c["k"] for c in cells), sum(c["n"] for c in cells)
        ),
        "per_cell_interval_range": span(cells),
        "per_cell_n_range": [min(c["n"] for c in cells), max(c["n"] for c in cells)],
        "note": "15 cells (3 targets x 5 horizons) reuse the same attacks; "
        "pooled interval too narrow",
    }
T["r2_s3"] = {"source": src + "/records.json (analysis s3_scale, M1)", "rows": rows}

s4 = r[(r["analysis"] == "s4") & (r["pair"] == "M1")]
rows = {}
for gate, g in s4.groupby("gate"):
    g = g.drop_duplicates(["n_attackers", "delta_db"])
    cells = [
        wilson(round(a * b), b)
        for a, b in zip(g["det_detection_rate"], g["det_n_episodes"], strict=True)
    ]
    fa = [
        wilson(round(a * b), b)
        for a, b in zip(g["det_false_alarm_rate"], g["det_n_clean"], strict=True)
    ]
    rows[gate] = {
        "table_value_mean_rate": float(g["det_detection_rate"].mean()),
        "settings": len(g),
        "pooled_over_settings": wilson(sum(c["k"] for c in cells), sum(c["n"] for c in cells)),
        "per_setting": [
            {"n_attackers": int(a), "delta_db": float(b), **c}
            for a, b, c in zip(g["n_attackers"], g["delta_db"], cells, strict=True)
        ],
        "false_alarm_pooled": wilson(sum(c["k"] for c in fa), sum(c["n"] for c in fa)),
    }
T["r2_s4"] = {
    "source": src + "/records.json (analysis s4, M1)",
    "note": "the table shows the unweighted mean over settings; "
    "the pooled rate weights by episodes",
    "rows": rows,
}

# r2_fleet
rows = {}
for block, n in (("fleet10-s147", 10), ("fleet25", 25), ("fleet50", 50)):
    try:
        d, s = load(block)
    except IndexError:
        continue
    rows[f"{n} cars"] = {"source": s, "false_alarm": far_ci(d["clean"][GATE])}
    for sc in ("S1-offset25", "S2-drag1"):
        rows[f"{n} cars"][f"detected/{sc}"] = det_ci(d[sc][GATE])
T["r2_fleet"] = {"rows": rows}

write(
    "a11_detection_cis.json",
    {
        "item": "95% Wilson intervals for detection and false-alarm rates in the paper's tables",
        "z": Z,
        "tables": T,
        "crps_bootstrap_over_episodes": {
            "status": "not computable from stored outputs",
            "why": "records.json holds only mean CRPS per (target, h, scenario, gate, subset); "
            "per-row CRPS with episode ids is not saved, and the run folders keep no predictions",
            "needed": "re-run the e6r2 step (no ns-3, no ray tracing) with a dump of per-row CRPS "
            "for twin, gated and fallback plus (run, car, episode id); then block-bootstrap over "
            "episodes",
            "run_time_from_logs_min": {"gate-v2": 47, "scale": 25, "fleet25": 17, "fleet50": 22},
        },
    },
)
