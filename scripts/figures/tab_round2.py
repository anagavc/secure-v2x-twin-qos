"""Tables for the second JTIT review round, from the small result files in results-jtit/round2/.

    python scripts/figures/tab_round2.py --results results-jtit/round2 --out <paper-jtit>/tables

Writes
- ``r2_berlin_cal.tex``: real data (Berlin V2X), 90% coverage per calibration, all and weak-signal
  windows, and CRPS of the learner against persistence per horizon;
- ``r2_berlin_det.tex``: real data, D1 on real GPS tracks and D3 with the ACI guard;
- ``r2_mondrian.tex``: 90% coverage per calibration in forecast regimes (known at decision time)
  and realised regimes, E2 with outage windows kept;
- ``r2_far.tex``: false-alarm trade-off of the gate (D1+D2), with always-fallback;
- ``r2_s4.tex``: tampered twin features (S4) with D2, the feature audit D4 and both;
- ``r2_s3.tex``: false QoS reports from 1 to 7 of 10 vehicles, guarded and escalating ACI;
- ``r2_scale.tex``: number of attackers, coordination, slow drag and the consistent attacker;
- ``r2_fast.tex``: cycle time with one solve for all horizons and the position cache, and their
  accuracy against exact tracing;
- ``r2_fleet.tex``: 10, 25 and 50 vehicles on the same seeds (1, 4, 7): network load, twin
  gain, ACI coverage and the gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ("pdr", "delay_ms", "lat95_ms")
HEAD = {"pdr": "PDR", "delay_ms": "Delay", "lat95_ms": "Lat.\\,95"}
ATTACKS = {"S1-offset25": "S1, 25~m", "S1-offset10": "S1, 10~m", "S2-drag1": "S2, 1~m/s"}
END = ["\\bottomrule", "\\end{tabular}", ""]


def run_dir(results: Path, block: str) -> Path:
    """The (single, latest) run folder of a block, e.g. gate-v2/e6r2/<stamp>."""
    runs = sorted((results / block).glob("*/*/records.json")) or sorted(
        (results / block).glob("*/*/metrics.json")
    )
    if not runs:
        raise FileNotFoundError(f"no run under {results / block}")
    return runs[-1].parent


def pct(x: float, digits: int = 1) -> str:
    if not np.isfinite(x):
        return "--"
    out = f"{x:+.{digits}f}"
    return out[1:] if float(out) == 0 else out


def share(x: float) -> str:
    return "--" if not np.isfinite(x) else f"{100 * x:.0f}\\%"


def change(new: pd.Series, ref: pd.Series) -> float:
    """Mean over rows (target x horizon) of the relative change of new against ref, in %."""
    return float((100 * (new - ref) / ref).mean())


# --------------------------------------------------------------------------- real data


def berlin_cal_table(results: Path) -> str:
    c = pd.DataFrame(json.loads((results / "berlin" / "calibration.json").read_text()))
    b2 = c[c["model"] == "B2"]
    cov = b2.groupby(["target", "subset", "calibration"])["coverage_90"].mean()
    crps = c[c["subset"] == "has_last"].pivot_table(
        index=["target", "h"], columns="model", values="crps", aggfunc="first"
    )
    cals = ("none", "split_cqr", "aci", "mondrian_aci")
    tnames = {"delay_ms": "Ping delay", "datarate_mbps": "Data rate"}
    lines = [
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Target & Windows & None & Split & ACI & Mondr. \\\\",
        "\\midrule",
    ]
    for t, name in tnames.items():
        for sub, sname in (("all", "all"), ("weak", "weak signal")):
            cells = " & ".join(f"{cov[(t, sub, k)]:.3f}" for k in cals)
            lines.append(f"{name} & {sname} & {cells} \\\\")
    lines += [
        "\\midrule",
        "\\multicolumn{6}{l}{CRPS of the learner / persistence, horizon $h$ (s)} \\\\",
        "\\midrule",
        "Target & & $h=1$ & 2 & 3 & 5 \\\\",
        "\\midrule",
    ]
    for t, name in tnames.items():
        cells = []
        for h in (1, 2, 3, 5):
            r = crps.loc[(t, h)]
            cells.append(f"{r['B2'] / r['persistence']:.2f}")
        lines.append(f"{name} & & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines + END)


def berlin_det_table(results: Path, far: str = "0.005") -> str:
    s = json.loads((results / "berlin" / "summary.json").read_text())
    d1 = s["d1"]["far"][far]
    lines = [
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Check & Detected & Delay (s) & False al. \\\\",
        "\\midrule",
        f"D1, clean tracks & -- & -- & {100 * d1['clean_false_alarm_rate']:.1f}\\% \\\\",
    ]
    for sc, label in ATTACKS.items():
        m = d1[sc]
        lines.append(
            f"D1, {label} & {share(m['detection_rate'])} & {m['delay_s']:.0f} & "
            f"{100 * m['false_alarm_rate']:.1f}\\% \\\\"
        )
    lines += [
        "\\midrule",
        " & Coverage & \\multicolumn{2}{r}{Width} \\\\",
        "\\midrule",
    ]
    for t, name, unit, fmt in (
        ("delay_ms", "Ping delay", "ms", "{:.0f}"),
        ("datarate_mbps", "Data rate", "Mb/s", "{:.0f}"),
    ):
        d3 = s[t]["d3"]
        lines.append(
            f"\\multicolumn{{4}}{{l}}{{\\textit{{{name}: D3 detects "
            f"{share(d3['lies']['detection_rate'])}, false al. "
            f"{100 * d3['lies']['false_alarm_rate']:.1f}\\%}}}} \\\\"
        )
        for k, label in (
            ("aci_clean", "ACI, no lies"),
            ("aci_poisoned", "ACI, with lies"),
            ("aci_guarded", "ACI, guarded"),
        ):
            r = d3[k]
            lines.append(
                f"{label} & {r['honest_coverage90']:.3f} & \\multicolumn{{2}}{{r}}"
                f"{{{fmt.format(r['honest_width90'])}~{unit}}} \\\\"
            )
    return "\n".join(lines + END)


# --------------------------------------------------------------------------- calibration


def mondrian_table(results: Path) -> str:
    m = pd.DataFrame(json.loads((run_dir(results, "mondrian") / "metrics.json").read_text()))
    m = m[m["model"] == "M1"]
    cov = m.groupby(["target", "subset", "calibration"])["coverage_90"].mean()
    n = m[m["calibration"] == "aci"].groupby(["target", "subset"])["n"].mean()
    cals = ("none", "split_cqr", "aci", "mondrian_cqr", "mondrian_aci")
    groups = [
        ("All windows", "main"),
        ("\\textit{Forecast regime}", None),
        ("\\quad normal", "forecast_normal@main"),
        ("\\quad weak", "forecast_weak@main"),
        ("\\quad outage", "forecast_outage@main"),
        ("\\textit{Realised regime}", None),
        ("\\quad normal", "regime_normal@main"),
        ("\\quad degraded", "regime_degraded@main"),
        ("\\quad outage", "regime_outage@main"),
    ]
    lines = [
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        " & Windows & Share & None & Split & ACI & M-CQR & M-ACI \\\\",
        "\\midrule",
    ]
    for i, t in enumerate(("delay_ms", "lat95_ms")):
        if i:
            lines.append("\\midrule")
        for label, sub in groups:
            if sub is None:
                lines.append(f" & {label} & & & & & & \\\\")
                continue
            cells = " & ".join(f"{cov[(t, sub, k)]:.3f}" for k in cals)
            sh = n[(t, sub)] / n[(t, "main")]
            name = HEAD[t] if sub == "main" else ""
            lines.append(f"{name} & {label} & {100 * sh:.0f}\\% & {cells} \\\\")
    return "\n".join(lines + END)


# --------------------------------------------------------------------------- gate


def gate_frame(rundir: Path) -> pd.DataFrame:
    r = pd.DataFrame(json.loads((rundir / "records.json").read_text()))
    return r[(r["analysis"] == "gate") & (r["pair"] == "M1")]


def gate_cost(g: pd.DataFrame, scenario: str, gate: str, subset: str, ref: str) -> float:
    """Mean CRPS change (%) of the gated forecasts against ``ref`` ('twin' or 'fallback')."""
    x = g[(g["scenario"] == scenario) & (g["gate"] == gate) & (g["subset"] == subset)]
    return change(x["crps_gated"], x[f"crps_{ref}"])


def far_table(results: Path) -> str:
    rd = run_dir(results, "gate-v2")
    det = json.loads((rd / "detection.json").read_text())
    g = gate_frame(rd)
    rates = ("0.001", "0.0025", "0.005", "0.01", "0.02", "0.05")
    lines = [
        "\\begin{tabular}{rrrrrrrr}",
        "\\toprule",
        "\\multicolumn{2}{c}{False alarms} & \\multicolumn{3}{c}{Detected} & & "
        "\\multicolumn{2}{c}{CRPS (\\%)} \\\\",
        "\\cmidrule(lr){1-2}\\cmidrule(lr){3-5}\\cmidrule(lr){7-8}",
        "Per check & Measured & S1, 25~m & S1, 10~m & S2 & Delay (s) & Honest & Attacked \\\\",
        "\\midrule",
    ]
    for f in rates:
        key = f"D1+D2@{f}"
        far = det["clean"][key]["false_alarm_rate"]
        dets = [det[sc][key]["detection_rate"] for sc in ATTACKS]
        delay = np.nanmean([det[sc][key]["delay_s"] for sc in ATTACKS])
        honest = gate_cost(g, "clean", key, "all", "twin")
        attacked = np.mean([gate_cost(g, sc, key, "under_attack", "fallback") for sc in ATTACKS])
        lines.append(
            f"{100 * float(f):.2g}\\% & {100 * far:.1f}\\% & "
            + " & ".join(share(d) for d in dets)
            + f" & {delay:.1f} & {pct(honest, 2)} & {pct(attacked)} \\\\"
        )
    x = g[(g["scenario"] == "clean") & (g["gate"] == "D1+D2@0.005") & (g["subset"] == "all")]
    fb = change(x["crps_fallback"], x["crps_twin"])
    lines += [
        "\\midrule",
        f"\\multicolumn{{2}}{{l}}{{Always fall back}} & 100\\% & 100\\% & 100\\% & 0 & "
        f"{pct(fb, 2)} & 0.0 \\\\",
    ]
    return "\n".join(lines + END)


def s4_table(results: Path) -> str:
    r = pd.DataFrame(json.loads((run_dir(results, "gate-v2") / "records.json").read_text()))
    r = r[r["analysis"] == "s4"]
    cols = [("M1", t) for t in TARGETS] + [("M1-2P", "pdr")]

    def removed(x: pd.DataFrame, variant: str) -> list[str]:
        out = []
        for pair, t in cols:
            y = x[(x["pair"] == pair) & (x["target"] == t)]
            dmg = (y["crps_tampered_twin"] - y["crps_clean_twin"]).sum()
            out.append(share((y["crps_tampered_twin"] - y[variant]).sum() / dmg))
        return out

    gates = [
        ("D2", "D2"),
        ("D4, 1\\%", "D4@0.01"),
        ("D4, 5\\%", "D4@0.05"),
        ("D2 + D4, 1\\%", "D2+D4@0.01"),
        ("D2 + D4, 5\\%", "D2+D4@0.05"),
        ("D2 + D4, 5\\%, esc.", "D2+D4@0.05/esc"),
    ]
    lines = [
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        " & & & & & \\multicolumn{4}{c}{Damage removed} \\\\",
        "\\cmidrule(lr){6-9}",
        "Check & Det. & Delay & False al. & Held & PDR & Delay & Lat.\\,95 & PDR-2P \\\\",
        "\\midrule",
    ]
    for label, key in gates:
        x = r[r["gate"] == key]
        cells = removed(x, "crps_gated")
        x = x[x["pair"] == "M1"]
        lines.append(
            f"{label} & {share(x['det_detection_rate'].mean())} & "
            f"{x['det_delay_s'].median():.0f} & {100 * x['det_false_alarm_rate'].mean():.1f}\\% & "
            f"{100 * x['flagged_share_honest'].mean():.1f}\\% & " + " & ".join(cells) + " \\\\"
        )
    cells = removed(r[r["gate"] == "D2"], "crps_fallback")
    lines += [
        "\\midrule",
        "Always fall back & -- & -- & -- & 100\\% & " + " & ".join(cells) + " \\\\",
    ]
    return "\n".join(lines + END)


def s3_table(results: Path) -> str:
    r = pd.DataFrame(json.loads((run_dir(results, "gate-v2") / "records.json").read_text()))
    s3 = r[(r["analysis"] == "s3_scale") & (r["pair"] == "M1")]
    g = s3.groupby(["target", "n_attackers", "variant"])[["coverage90", "width90"]].mean()
    d3 = s3.groupby("n_attackers")[["d3_detection_rate", "d3_false_alarm_rate"]].mean()
    wfmt = {"pdr": "{:.2f}", "delay_ms": "{:.0f}", "lat95_ms": "{:.0f}"}
    ns = sorted(int(n) for n in s3["n_attackers"].unique())
    lines = [
        f"\\begin{{tabular}}{{ll{'r' * len(ns)}}}",
        "\\toprule",
        "Target & ACI & " + " & ".join(str(n) for n in ns) + " \\\\",
        "\\midrule",
    ]
    for t in TARGETS:
        for v, label in (
            ("aci_poisoned", "poisoned"),
            ("aci_guarded", "guarded"),
            ("aci_guarded_escalating", "escalating"),
        ):
            cells = []
            for n in ns:
                row = g.loc[(t, n, v)]
                cells.append(f"{wfmt[t].format(row['width90'])} ({row['coverage90']:.2f})")
            name = HEAD[t] if v == "aci_poisoned" else ""
            lines.append(f"{name} & {label} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines.append(
        "D3 & detected & " + " & ".join(share(d3.loc[n, "d3_detection_rate"]) for n in ns) + " \\\\"
    )
    return "\n".join(lines + END)


SCALE_ROWS = [
    ("S1, 25~m", "S1-offset25-n", (1, 3, 5, 7)),
    ("S2, 1~m/s", "S2-drag1-n", (1, 3, 5, 7)),
    ("S2, coordinated", "S2-drag1-coord-n", (3, 7)),
]


def scale_table(results: Path) -> str:
    rd = run_dir(results, "scale")
    det = json.loads((rd / "detection.json").read_text())
    g = gate_frame(rd)
    gate = "D1+D2@0.005"
    lines = [
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        " & & & & & \\multicolumn{3}{c}{Attacked, vs fallback (\\%)} & Honest \\\\",
        "\\cmidrule(lr){6-8}",
        "Attack & $n$ & Det. & Delay & False al. & Twin & Gated & Esc. & (\\%) \\\\",
        "\\midrule",
    ]

    def row(label: str, n: str, sc: str) -> str:
        m = det[sc][gate]
        x = g[(g["scenario"] == sc) & (g["gate"] == gate) & (g["subset"] == "under_attack")]
        twin = change(x["crps_twin"], x["crps_fallback"])
        gated = change(x["crps_gated"], x["crps_fallback"])
        esc = gate_cost(g, sc, f"{gate}/esc", "under_attack", "fallback")
        honest = gate_cost(g, sc, gate, "honest_cars", "twin")
        return (
            f"{label} & {n} & {share(m['detection_rate'])} & {m['delay_s']:.1f} & "
            f"{100 * m['false_alarm_rate']:.1f}\\% & {pct(twin)} & {pct(gated)} & {pct(esc)} & "
            f"{pct(honest, 2)} \\\\"
        )

    for i, (label, prefix, ns) in enumerate(SCALE_ROWS):
        if i:
            lines.append("\\midrule")
        for j, n in enumerate(ns):
            lines.append(row(label if j == 0 else "", str(n), f"{prefix}{n}"))
    lines += ["\\midrule", row("S2, 0.25~m/s", "2", "S2-drag025")]
    # consistent attacker (10 runs, 2 attackers): reported vs network-measured signal for D2
    rd2 = run_dir(results, "gate-v2")
    det2 = json.loads((rd2 / "detection.json").read_text())
    lines += [
        "\\midrule",
        "\\multicolumn{9}{l}{\\textit{Consistent attacker (also fakes the measured gain), "
        "detected with D2 on the reported / network-measured gain}} \\\\",
    ]
    for sc, label in ATTACKS.items():
        a = det2[sc][f"{gate}/consistent"]["detection_rate"]
        b = det2[sc][f"{gate}/consistent/network"]["detection_rate"]
        lines.append(f"{label} & 2 & {share(a)} / {share(b)} & & & & & & \\\\")
    return "\n".join(lines + END)


def _results(f: Path) -> dict:
    return {(r["n_cars"], r["mode"]): r for r in json.loads(f.read_text())["results"]}


def fast_table(results: Path) -> str:
    """Cycle time (95th percentile, s) per fleet size, and accuracy of the fast tracing at 200 cars.

    Per-horizon solves from the first benchmark (fast/); one solve for all horizons (batched,
    at most 50 receivers per solve) and the position cache from the rerun with the exact check
    (fast2/, rx50).
    """
    sizes = (10, 25, 50, 100, 200)
    lines = [
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{5}{c}{Cycle time, 95th pct. (s), cars} & "
        "\\multicolumn{2}{c}{At 200 cars} \\\\",
        "\\cmidrule(lr){3-7}\\cmidrule(lr){8-9}",
        "Rays & Tracing & " + " & ".join(str(n) for n in sizes) + " & Agree & $>$3~dB \\\\",
        "\\midrule",
    ]
    for i, (tag, rays) in enumerate((("full", "$10^5$"), ("lowB", "$10^4$"))):
        if i:
            lines.append("\\midrule")
        old = _results(results / "fast" / f"fast-{tag}.json")
        new = _results(results / "fast2" / f"fast2-{tag}-rx50.json")
        rows = [
            ("per horizon", old, "per-horizon"),
            ("batched", new, "batched"),
            ("batched + cache", new, "batched+cache"),
        ]
        for j, (label, res, mode) in enumerate(rows):
            cells = []
            for n in sizes:
                r = res.get((n, mode))
                cells.append("--" if r is None else f"{r['total_p95_ms'] / 1000:.2f}")
            r = res.get((200, mode), {})
            cmp = r.get("cache_vs_exact") or r.get("batched_vs_exact")
            acc = (
                f"{cmp['path_agreement']:.3f} & {100 * cmp.get('share_err_gt_3db', 0):.1f}\\%"
                if cmp
                else "-- & --"
            )
            lines.append(
                f"{rays if j == 0 else ''} & {label} & " + " & ".join(cells) + f" & {acc} \\\\"
            )
    return "\n".join(lines + END)


# --------------------------------------------------------------------------- fleet size

FLEETS = (("fleet10-s147", 10), ("fleet25", 25), ("fleet50", 50))


def fleet_network(results: Path, block: str) -> dict:
    """Seed means of PDR, mean delay, 95th-pct delay and the busiest cell's mean RB use."""
    net = json.loads((results / block / "network.json").read_text())
    rb = json.loads((results / block / "rbstats.json").read_text())
    seeds = sorted(net)
    return {
        "pdr": np.mean([net[s]["pdr"] for s in seeds]),
        "delay": np.mean([net[s]["delay_mean_ms"] for s in seeds]),
        "p95": np.mean([net[s]["delay_p95_of_p95_ms"] for s in seeds]),
        "rb": np.mean([max(c["mean"] for c in rb[s].values()) for s in seeds]),
    }


def fleet_table(results: Path, gate: bool = True) -> str:
    """One column per fleet size; E2 (M1 vs B2, ACI) and, with ``gate``, the gate D1+D2 at 0.5%
    per check (``gate=False`` gives the version of the paper without the security part)."""
    cols = {}
    for block, n in FLEETS:
        e2 = sorted((results / block).glob("e2-outage-mondrian/*/metrics.json"))[-1]
        m = pd.DataFrame(json.loads(e2.read_text()))
        none = (
            m[m["calibration"] == "none"]
            .set_index(["model", "target", "subset", "h"])["crps"]
            .sort_index()
        )
        aci = m[(m["model"] == "M1") & (m["calibration"] == "aci")]
        cov = aci.groupby(["target", "subset"])["coverage_90"].mean()
        rd = sorted((results / block).glob("e6r2/*/records.json"))[-1].parent
        det = json.loads((rd / "detection.json").read_text())
        g = gate_frame(rd)
        key = "D1+D2@0.005"
        c = {"net": fleet_network(results, block), "cov": cov, "det": det, "n": n}
        c["gain"] = {
            (t, sub): change(none.loc[("M1", t, sub)], none.loc[("B2", t, sub)])
            for t in TARGETS
            for sub in ("main", "regime_outage@main")
        }
        c["honest"] = gate_cost(g, "clean", key, "all", "twin")
        for sc in ("S1-offset25", "S2-drag1"):
            x = g[(g["scenario"] == sc) & (g["gate"] == key) & (g["subset"] == "under_attack")]
            c[("twin", sc)] = change(x["crps_twin"], x["crps_fallback"])
            c[("gated", sc)] = gate_cost(g, sc, key, "under_attack", "fallback")
        cols[n] = c
    ns = [n for _, n in FLEETS]

    def row(label: str, f) -> str:
        return f"{label} & " + " & ".join(f(cols[n]) for n in ns) + " \\\\"

    def head(label: str) -> str:
        return f"\\multicolumn{{4}}{{l}}{{\\textit{{{label}}}}} \\\\"

    key = "D1+D2@0.005"
    lines = [
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Vehicles & " + " & ".join(str(n) for n in ns) + " \\\\",
        "\\midrule",
        head("Network"),
        row("\\quad PDR", lambda c: f"{c['net']['pdr']:.3f}"),
        row("\\quad Mean delay (ms)", lambda c: f"{c['net']['delay']:.0f}"),
        row("\\quad Delay, 95th pct. (ms)", lambda c: f"{c['net']['p95']:.0f}"),
        row("\\quad Busiest cell, RB use", lambda c: f"{c['net']['rb']:.2f}"),
        head("Twin vs.\\ no twin, CRPS (\\%)"),
    ]
    for t in TARGETS:
        lines.append(row(f"\\quad {HEAD[t]}", lambda c, t=t: pct(c["gain"][(t, "main")])))
    for t in ("delay_ms", "lat95_ms"):
        lines.append(
            row(
                f"\\quad {HEAD[t]}, outage",
                lambda c, t=t: pct(c["gain"][(t, "regime_outage@main")]),
            )
        )
    lines.append(head("ACI, 90\\% coverage"))
    for t in TARGETS:
        lines.append(row(f"\\quad {HEAD[t]}", lambda c, t=t: f"{c['cov'][(t, 'main')]:.3f}"))
    lines += [
        row(
            "\\quad Delay, degraded",
            lambda c: f"{c['cov'][('delay_ms', 'regime_degraded@main')]:.3f}",
        ),
        row("\\quad PDR, outage", lambda c: f"{c['cov'][('pdr', 'regime_outage@main')]:.3f}"),
    ]
    if not gate:
        return "\n".join(lines + END)
    lines += [
        head("Gate (D1+D2, 0.5\\% per check)"),
        row(
            "\\quad Episodes per attack",
            lambda c: f"{c['det']['S1-offset25'][key]['n_episodes']:.0f}",
        ),
    ]
    for sc, name in (("S1-offset25", "S1, 25~m"), ("S2-drag1", "S2, 1~m/s")):
        lines += [
            row(
                f"\\quad {name}: detected",
                lambda c, sc=sc: share(c["det"][sc][key]["detection_rate"]),
            ),
            row(
                f"\\quad {name}: delay (s)", lambda c, sc=sc: f"{c['det'][sc][key]['delay_s']:.1f}"
            ),
            row(
                f"\\quad {name}: twin / gated (\\%)",
                lambda c, sc=sc: f"{pct(c[('twin', sc)])} / {pct(c[('gated', sc)])}",
            ),
        ]
    lines += [
        row(
            "\\quad False alarms",
            lambda c: f"{100 * c['det']['clean'][key]['false_alarm_rate']:.1f}\\%",
        ),
        row("\\quad Cost to honest vehicles (\\%)", lambda c: pct(c["honest"], 2)),
    ]
    return "\n".join(lines + END)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tables = {
        "r2_berlin_cal.tex": berlin_cal_table,
        "r2_berlin_det.tex": berlin_det_table,
        "r2_mondrian.tex": mondrian_table,
        "r2_far.tex": far_table,
        "r2_s4.tex": s4_table,
        "r2_s3.tex": s3_table,
        "r2_scale.tex": scale_table,
        "r2_fast.tex": fast_table,
        "r2_fleet.tex": fleet_table,
        "r2_fleet_core.tex": lambda r: fleet_table(r, gate=False),
    }
    for name, fn in tables.items():
        (args.out / name).write_text(fn(args.results))
        print("wrote", args.out / name)


if __name__ == "__main__":
    main()
