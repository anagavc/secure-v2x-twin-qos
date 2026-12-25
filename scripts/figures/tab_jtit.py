"""Tables for the JTIT revision (LaTeX, booktabs) from the small result files in results-jtit/.

Reads only ``metrics.json`` and ``detection.json`` (no predictions), so it runs anywhere the
branch is checked out:

    python scripts/figures/tab_jtit.py --results results-jtit --out <paper-jtit>/tables

Writes
- ``e6_detection.tex``: detection rate, median delay and false-alarm rate of D1, D2, D1+D2 per
  position attack, and of D3 per false-report mode;
- ``e6_gate.tex``: CRPS of the twin, the gated twin and the fallback on the attacked cars, and
  the cost of the gate on clean data;
- ``e6_reports.tex``: 90% coverage and width of ACI under false reports, and the worst-case
  CRPS change under tampered twin features;
- ``rev_robustness.tex``: the twin's CRPS change against position error, error kind and a
  mismatched twin (seeds 1, 4, 7);
- ``rev_outage.tex``: CRPS change and ACI coverage per regime with the outage windows kept;
- ``rev_stability.tex``: the twin's CRPS change under refits, smaller training sets and other
  quantile grids, and ACI coverage and width for other step sizes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ("pdr", "delay_ms", "lat95_ms")
HEAD = {"pdr": "PDR", "delay_ms": "Delay", "lat95_ms": "Lat.\\,95"}
PAIRS = (("M1", "B2"), ("M1-2P", "B2-2P"))


def load_metrics(run: Path) -> pd.DataFrame:
    return pd.DataFrame(json.loads((run / "metrics.json").read_text()))


def mean_crps(metrics: pd.DataFrame, subset: str = "main", calibration: str = "none") -> pd.Series:
    """Mean CRPS over the horizons per (target, model) for one subset and calibration."""
    m = metrics[(metrics["subset"] == subset) & (metrics["calibration"] == calibration)]
    return m.groupby(["target", "model"])["crps"].mean()


def change_pct(new: float, ref: float) -> float:
    """Relative change of ``new`` against ``ref`` in percent (negative = new is better)."""
    return float(100.0 * (new - ref) / ref)


def twin_gain(metrics: pd.DataFrame, subset: str = "main") -> dict[str, float]:
    """CRPS change of each twin model against its baseline: keys 'M1/pdr', 'M1-2P/pdr', ..."""
    c = mean_crps(metrics, subset)
    out = {}
    for twin, base in PAIRS:
        for t in TARGETS:
            if (t, twin) in c.index and (t, base) in c.index:
                out[f"{twin}/{t}"] = change_pct(c[(t, twin)], c[(t, base)])
    return out


def fmt_pct(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    x = round(float(x), 1) + 0.0  # no "-0.0"
    return f"{x:+.1f}" if x != 0 else "0.0"


def holm_wins(tests: pd.DataFrame, target: str, pair: str, alpha: float = 0.05) -> int:
    """Number of horizons where the twin model is significantly better after Holm."""
    t = tests[(tests["target"] == target) & (tests["pair"] == pair)]
    return int(((t["change_pct"] < 0) & (t["p_holm"] < alpha)).sum())


def _gain_row(label: str, g: dict[str, float], tests: pd.DataFrame | None = None) -> str:
    keys = [("M1", t, "M1 vs B2") for t in TARGETS] + [("M1-2P", "pdr", "M1-2P vs B2-2P")]
    cells = []
    for model, t, pair in keys:
        cell = fmt_pct(g.get(f"{model}/{t}", np.nan))
        if tests is not None:
            cell += f"$^{{{holm_wins(tests, t, pair)}}}$"
        cells.append(cell)
    return f"{label} & " + " & ".join(cells) + " \\\\"


GAIN_HEAD = [
    " & \\multicolumn{3}{c}{M1 vs B2} & M1-2P vs \\\\",
    "\\cmidrule(lr){2-4}",
    "Setting & PDR & Delay & Lat.\\,95 & B2-2P \\\\",
    "\\midrule",
]


def robustness_table(results: Path) -> str:
    rows = [
        ("$\\sigma_p = 0$", "08-sigma0-s147"),
        ("$\\sigma_p = 0.25$~m", "08-sigma0.25"),
        ("$\\sigma_p = 0.5$~m", "08-sigma0.5"),
        ("$\\sigma_p = 1$~m", "08-sigma1-s147"),
        ("$\\sigma_p = 2$~m", "08-sigma2"),
        ("$\\sigma_p = 3$~m", "08-sigma3"),
        ("$\\sigma_p = 5$~m", "08-sigma5"),
        ("1~m, constant bias", "09-err-bias-1m"),
        ("1~m, correlated (AR(1))", "09-err-ar1-1m"),
        ("1~m, heavy-tailed ($t_3$)", "09-err-student-1m"),
        ("2~m, constant bias", "round3/err-bias-2m"),
        ("2~m, correlated (AR(1))", "round3/err-ar1-2m"),
        ("2~m, heavy-tailed ($t_3$)", "round3/err-student-2m"),
        ("Urban GNSS, 3~m", "round3/gnss-3m"),
        ("Urban GNSS, 5~m", "round3/gnss-5m"),
        ("GNSS + odometry, 3~m", "round3/gnssodo-3m"),
        ("GNSS + odometry, 5~m", "round3/gnssodo-5m"),
        ("GNSS, map-matched, 3~m", "round4/mm-gnss-3m"),
        ("GNSS, map-matched, 5~m", "round4/mm-gnss-5m"),
        ("GNSS + odo., map-matched, 3~m", "round4/mm-gnssodo-3m"),
        ("GNSS + odo., map-matched, 5~m", "round4/mm-gnssodo-5m"),
        ("Twin materials wrong", "10-mismatch-materials"),
        ("Twin antenna wrong", "10-mismatch-antenna"),
    ]
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", *GAIN_HEAD]
    for i, (label, d) in enumerate(rows):
        if i in (7, 13, 17, 21):
            lines.append("\\midrule")
        if (results / d / "metrics.json").exists():
            mt = results / "15-analyses" / d.replace("/", "-") / "multiple_testing.csv"
            tests = pd.read_csv(mt) if mt.exists() else None
            lines.append(_gain_row(label, twin_gain(load_metrics(results / d)), tests))
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def outage_table(results: Path) -> str:
    m = load_metrics(results / "05-e2-outage")
    regimes = [
        ("All windows", "main"),
        ("Normal", "regime_normal"),
        ("Degraded", "regime_degraded"),
        ("Outage", "regime_outage"),
    ]
    aci = m[(m["calibration"] == "aci") & (m["model"] == "M1")]
    cov = aci.groupby(["subset", "target"])["coverage_90"].mean()
    n = m[m["model"] == "M1"].groupby(["subset", "target"])["n"].mean()
    lines = [
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{CRPS change (\\%)} & \\multicolumn{2}{c}{M1+ACI cov.} \\\\",
        "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}",
        "Regime & $n$ & PDR & Delay & Lat.\\,95 & PDR 2P & PDR & Delay \\\\",
        "\\midrule",
    ]
    for label, sub in regimes:
        g = twin_gain(m, sub)
        cells = [f"{int(round(n[(sub, 'pdr')]))}"]
        cells += [fmt_pct(g.get(f"M1/{t}", np.nan)) for t in TARGETS]
        cells.append(fmt_pct(g.get("M1-2P/pdr", np.nan)))
        cells += [f"{cov[(sub, 'pdr')]:.3f}", f"{cov[(sub, 'delay_ms')]:.3f}"]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def stability_table(results: Path) -> str:
    rows = [
        ("Refit, model seed 1", "12-refit-seed1"),
        ("Refit, model seed 2", "12-refit-seed2"),
        ("Refit, model seed 3", "12-refit-seed3"),
        ("Refit, model seed 4", "12-refit-seed4"),
        ("25\\% of training data", "12-trainfrac-0.25"),
        ("50\\% of training data", "12-trainfrac-0.5"),
        ("7 quantile levels", "13-taus7"),
        ("17 quantile levels", "13-taus17"),
    ]
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", *GAIN_HEAD]
    for label, d in rows:
        if (results / d / "metrics.json").exists():
            mt = results / "15-analyses" / d / "multiple_testing.csv"
            tests = pd.read_csv(mt) if mt.exists() else None
            lines.append(_gain_row(label, twin_gain(load_metrics(results / d)), tests))
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def aci_sensitivity_table(results: Path) -> str:
    m = load_metrics(results / "13-sens")
    m = m[(m["subset"] == "main") & (m["model"] == "M1") & (m["target"] != "pdr")]
    g = m.groupby(["calibration", "target"])[["coverage_90", "width_90"]].mean()
    order = [
        ("No calibration", "none"),
        ("Split CQR", "split_cqr"),
        ("Split CQR, last 25\\% of cal.", "split_cqr:0.25"),
        ("Split CQR, last 50\\% of cal.", "split_cqr:0.5"),
        ("ACI, $\\gamma = 0.001$", "aci:0.001"),
        ("ACI, $\\gamma = 0.005$", "aci"),
        ("ACI, $\\gamma = 0.01$", "aci:0.01"),
        ("ACI, $\\gamma = 0.05$", "aci:0.05"),
    ]
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Delay (ms)} & \\multicolumn{2}{c}{Lat.\\,95 (ms)} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Calibration & Cov. & Width & Cov. & Width \\\\",
        "\\midrule",
    ]
    for label, cal in order:
        if (cal, "delay_ms") not in g.index:
            continue
        d, lat = g.loc[(cal, "delay_ms")], g.loc[(cal, "lat95_ms")]
        lines.append(
            f"{label} & {d['coverage_90']:.3f} & {d['width_90']:.1f} & "
            f"{lat['coverage_90']:.3f} & {lat['width_90']:.1f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


ATTACK_LABEL = {
    "S1-offset25": "S1, jump 25~m",
    "S1-offset10": "S1, jump 10~m",
    "S2-drag1": "S2, drag 1~m/s",
}


def d3_summary(detection: dict, scenario: str) -> pd.DataFrame:
    """D3 detection metrics averaged over the horizons, per target."""
    rows = []
    for key, m in detection[scenario].items():
        target, _h, _det = key.split("/")
        rows.append({"target": target, **m})
    return (
        pd.DataFrame(rows)
        .groupby("target")[["detection_rate", "delay_s", "false_alarm_rate"]]
        .mean()
    )


def detection_table(results: Path) -> str:
    det = json.loads((results / "07-e6-v2" / "detection.json").read_text())
    lines = [
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Attack & Detector & Detected & Delay (s) & False al. \\\\",
        "\\midrule",
    ]
    for d in ("D1", "D2", "D1+D2"):
        far = det["clean"][d]["false_alarm_rate"]
        lines.append(f"None (clean) & {d} & -- & -- & {100 * far:.1f}\\% \\\\")
    for sc, label in ATTACK_LABEL.items():
        lines.append("\\midrule")
        for d in ("D1", "D2", "D1+D2"):
            m = det[sc][d]
            delay = "--" if not np.isfinite(m["delay_s"]) else f"{m['delay_s']:.1f}"
            lines.append(
                f"{label} & {d} & {100 * m['detection_rate']:.0f}\\% & {delay} & "
                f"{100 * m['false_alarm_rate']:.1f}\\% \\\\"
            )
    for mode in ("optimistic", "pessimistic"):
        lines.append("\\midrule")
        s = d3_summary(det, f"S3-{mode}")
        for t in TARGETS:
            r = s.loc[t]
            lines.append(
                f"S3, {mode} ({HEAD[t]}) & D3 & {100 * r['detection_rate']:.0f}\\% & "
                f"{r['delay_s']:.1f} & {100 * r['false_alarm_rate']:.1f}\\% \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def gate_table(results: Path) -> str:
    m = load_metrics(results / "07-e6-v2")
    m = m[(m["calibration"] == "none") & (m["variant"].isin(["twin", "gated", "fallback"]))]
    c = m.groupby(["pair", "scenario", "subset", "target", "variant"])["crps"].mean()
    lines = [
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{CRPS change vs twin (\\%)} \\\\",
        "\\cmidrule(lr){3-5}",
        "Cars & Variant & PDR & Delay & Lat.\\,95 \\\\",
        "\\midrule",
    ]

    def row(label: str, variant: str, scenario: str, subset: str) -> str:
        cells = []
        for t in TARGETS:
            k = ("M1", scenario, subset, t)
            cells.append(fmt_pct(change_pct(c[(*k, variant)], c[(*k, "twin")])))
        return f"{label} & {variant} & " + " & ".join(cells) + " \\\\"

    lines.append(row("Clean data, all", "gated", "clean", "all"))
    lines.append(row("Clean data, all", "fallback", "clean", "all"))
    for sc, label in ATTACK_LABEL.items():
        lines.append("\\midrule")
        lines.append(row(f"{label}, attacked", "gated", sc, "under_attack"))
        lines.append(row(f"{label}, attacked", "fallback", sc, "under_attack"))
        lines.append(row(f"{label}, honest", "gated", sc, "honest_cars"))
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def reports_table(results: Path) -> str:
    m = load_metrics(results / "07-e6-v2")
    s3 = m[m["scenario"].str.startswith("S3") & (m["subset"] == "honest_cars")]
    g = s3.groupby(["scenario", "target", "variant"])[["coverage_90", "width_90"]].mean()
    lines = [
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{ACI, clean} & \\multicolumn{2}{c}{ACI, poisoned}"
        " & \\multicolumn{2}{c}{ACI, guarded} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
        "Lie & Target & Cov. & Width & Cov. & Width & Cov. & Width \\\\",
        "\\midrule",
    ]
    wfmt = {"pdr": "{:.3f}", "delay_ms": "{:.0f}", "lat95_ms": "{:.0f}"}
    for mode in ("optimistic", "pessimistic"):
        for t in TARGETS:
            cells = []
            for v in ("aci_clean", "aci_poisoned", "aci_guarded"):
                r = g.loc[(f"S3-{mode}", t, v)]
                cells += [f"{r['coverage_90']:.3f}", wfmt[t].format(r["width_90"])]
            lines.append(f"{mode.capitalize()} & {HEAD[t]} & " + " & ".join(cells) + " \\\\")
    s4 = m[m["scenario"].str.startswith("S4")]
    s4 = s4.groupby(["pair", "scenario", "target"])[
        ["crps_change_pct", "crps_change_ci_lo_pct", "crps_change_ci_hi_pct"]
    ].mean()
    lines += [
        "\\midrule",
        "\\multicolumn{8}{l}{S4: worst-case CRPS change (\\%) on the tampered cars, "
        "95\\% interval} \\\\",
        "\\midrule",
    ]
    for (pair, sc, t), r in s4.iterrows():
        lines.append(
            f"{sc.replace('S4-', '')} & {pair}, {HEAD[t]} & \\multicolumn{{6}}{{l}}"
            f"{{{r['crps_change_pct']:+.1f} [{r['crps_change_ci_lo_pct']:+.1f}, "
            f"{r['crps_change_ci_hi_pct']:+.1f}]}} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


HIGHLOAD_ROWS = [
    ("Normal load", "main", "normal", "15-analyses/08-sigma0-s147"),
    ("High load, retrained", "main", "highload", "17-highload/e2-analyses"),
    ("High load, not retrained", "shift", "e5", "17-highload/e5-shift-analyses-shift"),
]


def highload_table(results: Path) -> str:
    """Twin gain (%) with Holm counts and M1's 90% ACI coverage, normal vs higher traffic load."""
    base = results / "17-highload" / "compare"
    pairs = pd.read_csv(base / "crps_pairs.csv")
    cov = pd.read_csv(base / "coverage.csv")
    keys = [
        ("pdr", "M1 vs B2"),
        ("delay_ms", "M1 vs B2"),
        ("lat95_ms", "M1 vs B2"),
        ("pdr", "M1-2P vs B2-2P"),
    ]
    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{M1 vs B2} & M1-2P vs & \\multicolumn{2}{c}{Coverage (ACI)} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){6-7}",
        "Setting & PDR & Delay & Lat.\\,95 & B2-2P & Delay & Lat.\\,95 \\\\",
        "\\midrule",
    ]
    for label, subset, run, tests_dir in HIGHLOAD_ROWS:
        tests = pd.read_csv(results / tests_dir / "multiple_testing.csv")
        cells = []
        for target, pair in keys:
            r = pairs[
                (pairs.subset == subset)
                & (pairs.run == run)
                & (pairs.target == target)
                & (pairs.pair == pair)
            ]
            cells.append(
                fmt_pct(float(r.change_pct.iloc[0])) + f"$^{{{holm_wins(tests, target, pair)}}}$"
            )
        for target in ("delay_ms", "lat95_ms"):
            c = cov[
                (cov.subset == subset)
                & (cov.run == run)
                & (cov.target == target)
                & (cov.model == "M1")
                & (cov.calibration == "aci")
            ]
            cells.append(f"{float(c.coverage_90.iloc[0]):.3f}")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


# 11-scalability-lowB is left out: a later, longer benchmark of the same per-horizon low-B setting
# (round2/fast/fast-lowB.json, 30 cycles on real tracks, table r2_fast) disagrees with its short
# 10-cycle run at 25-200 cars, and the paper cites the longer run (audit item 7,
# results-jtit/audit/a7_scalability_tables.json).
SCALABILITY_RUNS = [
    ("11-scalability", "Full ray tracing (depth 3, $10^5$ rays)"),
    ("11-scalability-lowA", "Shallow (depth 1, $10^5$ rays)"),
]


def scalability_table(results: Path) -> str:
    """Per-cycle compute time (ms) by fleet size, from bench.json of each benchmark run."""
    lines = [
        "\\begin{tabular}{rrrrrrr}",
        "\\toprule",
        " & \\multicolumn{4}{c}{Median per stage} & \\multicolumn{2}{c}{Whole cycle} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}",
        "Cars & Ray tr. & Feat. & Learner & Calib. & Median & p95 \\\\",
        "\\midrule",
    ]
    for run, title in SCALABILITY_RUNS:
        f = results / run / "bench.json"
        if not f.exists():
            continue
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for r in json.loads(f.read_text())["results"]:
            cells = [
                r[k]
                for k in (
                    "raytrace_median_ms",
                    "features_median_ms",
                    "learner_median_ms",
                    "calibration_median_ms",
                    "total_median_ms",
                    "total_p95_ms",
                )
            ]
            nums = " & ".join(f"{c:,.0f}".replace(",", "\\,") for c in cells)
            lines.append(f"{r['n_cars']} & {nums} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tables = {
        "e6_detection.tex": detection_table,
        "e6_gate.tex": gate_table,
        "e6_reports.tex": reports_table,
        "rev_robustness.tex": robustness_table,
        "rev_scalability.tex": scalability_table,
        "rev_highload.tex": highload_table,
        "rev_outage.tex": outage_table,
        "rev_stability.tex": stability_table,
        "rev_aci.tex": aci_sensitivity_table,
    }
    for name, fn in tables.items():
        (args.out / name).write_text(fn(args.results))
        print("wrote", args.out / name)


if __name__ == "__main__":
    main()
