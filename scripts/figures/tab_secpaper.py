"""Tables and the figure of the security paper, from the result files in results-jtit/secpaper/.

    python scripts/figures/tab_secpaper.py --results results-jtit/secpaper --out <paper-sec>

Writes, under ``<out>/tables/``:
- ``sec_detection.tex``: detection rate and delay at exact positions (n23-exact), for S1, S2 and
  the twin-aware attacker N2, with the false-alarm rate of each check on clean data;
- ``sec_damage.tex``: CRPS of the attacked vehicles against the fallback, without a gate and
  with each gate, and the honest vehicles' CRPS against the fallback (n23-exact);
- ``sec_urban.tex``: the same checks with every position at 3 m and 5 m GNSS error, map matched
  (n1-gnss-3m-s10, n1-gnss-5m-s10);
- ``sec_decisions.tex``: unsafe and missed go decisions on attacked forecasts (n23-exact);
and under ``<out>/figures/``:
- ``sec_detection_gps.pdf`` with the plotted values in ``sec_detection_gps.csv``.

All rates are the stored values; CRPS changes and decision rates are averaged over the targets
and horizons as stated in each caption (decision rates weighted by the number of forecasts).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ATTACKS = {
    "S1-offset25": "S1, 25~m jump",
    "S1-offset10": "S1, 10~m jump",
    "S2-drag1": "S2, 1~m/s drag",
}
N2 = {
    "N2-serving-offset25": "N2, 25~m, serving cell",
    "N2-serving-drag1": "N2, drag, serving cell",
    "N2-all-offset25": "N2, 25~m, all cells",
    "N2-all-drag1": "N2, drag, all cells",
}
CHECKS = ["D1", "D2", "D2m", "D1+D2", "D1+D2m", "D1+D2+D2m"]
GATES = ["twin", "D1+D2", "D1+D2m", "D1+D2+D2m"]
HEAD = {
    "D1": "D1",
    "D2": "D2",
    "D2m": "D2m",
    "D1+D2": "D1+D2",
    "D1+D2m": "D1+D2m",
    "D1+D2+D2m": "All",
    "twin": "No gate",
}
DECISIONS = {
    "pdr95": "PDR $\\geq 0.95$",
    "delay-q75": "Delay, 75th pct.",
    "delay-q90": "Delay, 90th pct.",
    "lat95-q90": "Lat.\\,95, 90th pct.",
}
URBAN = {"3": "n1-gnss-3m-s10", "5": "n1-gnss-5m-s10"}
END = ["\\bottomrule", "\\end{tabular}", ""]


def load(results: Path, block: str, name: str):
    return json.loads((results / block / name).read_text())


def pct0(x: float) -> str:
    return "--" if not np.isfinite(x) else f"{100 * x:.0f}"


def signed(x: float, digits: int = 1) -> str:
    out = f"{x:+.{digits}f}"
    return out[1:] if float(out) == 0 else out


def crps_change(records: list, scenario: str, subset: str) -> dict[str, float]:
    """Mean over targets and horizons of 100 (CRPS_variant / CRPS_fallback - 1)."""
    r = pd.DataFrame([x for x in records if x["analysis"] == "crps"])
    r = r[(r["scenario"] == scenario) & (r["subset"] == subset)]
    if r.empty:
        raise KeyError(f"no CRPS records for {scenario}/{subset}")
    return {g: float((100 * (r[f"crps|{g}"] / r["crps|fallback"] - 1)).mean()) for g in GATES}


def decision_rates(records: list, scenarios, subset: str) -> pd.DataFrame:
    """Rates per (decision, forecast), weighted by forecasts over horizons and scenarios."""
    r = pd.DataFrame([x for x in records if x["analysis"] == "decision"])
    r = r[r["scenario"].isin(list(scenarios)) & (r["subset"] == subset)]
    out = {}
    for (dec, fc), g in r.groupby(["decision", "forecast"]):
        w = g["n"].to_numpy(float)
        out[(dec, fc)] = {
            k: float(np.average(g[k], weights=w)) for k in ("unsafe_go_rate", "missed_go_rate")
        }
    return pd.DataFrame(out).T


def detection_table(results: Path) -> str:
    det = load(results, "n23-exact", "detection.json")
    lines = [
        "\\begin{tabular}{l" + "r" * len(CHECKS) + "rr}",
        "\\toprule",
        " & \\multicolumn{6}{c}{Detected (\\%)} & \\multicolumn{2}{c}{Delay (s)} \\\\",
        "\\cmidrule(lr){2-7}\\cmidrule(lr){8-9}",
        "Attack & " + " & ".join(HEAD[c] for c in CHECKS) + " & D1+D2 & D1+D2m \\\\",
        "\\midrule",
    ]
    for tag, label in {**ATTACKS, **N2}.items():
        d = det[tag]
        rates = [pct0(d[c]["detection_rate"]) for c in CHECKS]
        delays = [f"{d[c]['delay_s']:g}" for c in ("D1+D2", "D1+D2m")]
        lines.append(f"{label} & " + " & ".join(rates + delays) + " \\\\")
        if tag == "S2-drag1":
            lines.append("\\addlinespace")
    far = [f"{100 * det['clean'][c]['false_alarm_rate']:.2f}" for c in CHECKS]
    lines += ["\\midrule", "False alarms, clean (\\%) & " + " & ".join(far) + " & & \\\\"]
    return "\n".join(lines + END)


def damage_table(results: Path) -> str:
    rec = load(results, "n23-exact", "records.json")
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        " & \\multicolumn{4}{c}{CRPS against the fallback (\\%)} \\\\",
        "\\cmidrule(lr){2-5}",
        "Vehicles & " + " & ".join(HEAD[g] for g in GATES) + " \\\\",
        "\\midrule",
    ]
    for tag, label in {**ATTACKS, **N2}.items():
        c = crps_change(rec, tag, "under_attack")
        lines.append(f"{label} & " + " & ".join(signed(c[g]) for g in GATES) + " \\\\")
        if tag == "S2-drag1":
            lines.append("\\addlinespace")
    c = crps_change(rec, "clean", "honest_cars")
    lines += [
        "\\midrule",
        "Honest, clean runs & " + " & ".join(signed(c[g]) for g in GATES) + " \\\\",
    ]
    return "\n".join(lines + END)


def urban_table(results: Path) -> str:
    cols = ["D1", "D2", "D2m", "D1+D2", "D1+D2m", "D1+D2+D2m"]
    lines = [
        "\\begin{tabular}{llrrrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{6}{c}{Detected (\\%)} & "
        "\\multicolumn{2}{c}{CRPS vs fallback (\\%)} \\\\",
        "\\cmidrule(lr){3-8}\\cmidrule(lr){9-10}",
        "GNSS & Attack & " + " & ".join(HEAD[c] for c in cols) + " & No gate & D1+D2m \\\\",
        "\\midrule",
    ]
    for sig, block in URBAN.items():
        det = load(results, block, "detection.json")
        rec = load(results, block, "records.json")
        for k, (tag, label) in enumerate(ATTACKS.items()):
            name = f"mm{sig}-{tag}"
            rates = [pct0(det[name][c]["detection_rate"]) for c in cols]
            c = crps_change(rec, name, "under_attack")
            first = f"{sig}~m" if k == 0 else ""
            lines.append(
                f"{first} & {label} & "
                + " & ".join(rates)
                + f" & {signed(c['twin'])} & {signed(c['D1+D2m'])} \\\\"
            )
        far = [f"{100 * det['clean'][c]['false_alarm_rate']:.2f}" for c in cols]
        hon = crps_change(rec, "clean", "honest_cars")
        lines.append(
            " & False al., honest & "
            + " & ".join(far)
            + f" & {signed(hon['twin'])} & {signed(hon['D1+D2m'])} \\\\"
        )
        if sig == "3":
            lines.append("\\midrule")
    return "\n".join(lines + END)


def decisions_table(results: Path) -> str:
    rec = load(results, "n23-exact", "records.json")
    att = decision_rates(rec, ATTACKS, "under_attack")
    fcs = ["twin", "D1+D2", "D1+D2m", "fallback"]
    head = {**HEAD, "fallback": "Fallback"}
    lines = [
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{4}{c}{Unsafe go (\\%)} & \\multicolumn{4}{c}{Missed go (\\%)} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        "Rule & "
        + " & ".join(head[f] for f in fcs) * 1
        + " & "
        + " & ".join(head[f] for f in fcs)
        + " \\\\",
        "\\midrule",
    ]
    for dec, label in DECISIONS.items():
        u = [f"{100 * att.loc[(dec, f), 'unsafe_go_rate']:.1f}" for f in fcs]
        m = [f"{100 * att.loc[(dec, f), 'missed_go_rate']:.1f}" for f in fcs]
        lines.append(f"{label} & " + " & ".join(u + m) + " \\\\")
    return "\n".join(lines + END)


def figure(results: Path, out: Path) -> pd.DataFrame:
    """Detection of D1+D2 and D1+D2m at exact, 3 m and 5 m positions, per attack."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    blocks = {"exact": ("n23-exact", ""), "3 m": (URBAN["3"], "mm3-"), "5 m": (URBAN["5"], "mm5-")}
    for err, (block, prefix) in blocks.items():
        det = load(results, block, "detection.json")
        for tag in ATTACKS:
            for c in ("D1+D2", "D1+D2m", "D1+D2+D2m"):
                d = det[prefix + tag][c]
                rows.append(
                    {
                        "position": err,
                        "attack": tag,
                        "check": c,
                        "detected_pct": 100 * d["detection_rate"],
                        "false_alarm_pct": 100 * det["clean"][c]["false_alarm_rate"],
                    }
                )
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    colours = {"D1+D2": "#9aa5b1", "D1+D2m": "#1f5fa8", "D1+D2+D2m": "#0b2d55"}
    labels = {"D1+D2": "D1+D2", "D1+D2m": "D1+D2m", "D1+D2+D2m": "all three"}
    x = np.arange(3)
    for ax, (tag, name) in zip(axes, ATTACKS.items(), strict=True):
        for j, c in enumerate(colours):
            v = [
                df[(df.position == p) & (df.attack == tag) & (df.check == c)].detected_pct.item()
                for p in blocks
            ]
            ax.bar(x + (j - 1) * 0.26, v, 0.26, color=colours[c], label=labels[c])
        ax.set_xticks(x, list(blocks))
        ax.set_title(name.replace("~", " "), fontsize=8)
        ax.set_ylim(0, 100)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Detected (%)", fontsize=8)
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.supxlabel("Position error of every vehicle (map matched at 3 and 5 m)", fontsize=8)
    fig.tight_layout()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures" / "sec_detection_gps.pdf")
    plt.close(fig)
    df.round(4).to_csv(out / "figures" / "sec_detection_gps.csv", index=False)
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-figure", action="store_true")
    a = p.parse_args()
    (a.out / "tables").mkdir(parents=True, exist_ok=True)
    for name, fn in {
        "sec_detection": detection_table,
        "sec_damage": damage_table,
        "sec_urban": urban_table,
        "sec_decisions": decisions_table,
    }.items():
        (a.out / "tables" / f"{name}.tex").write_text(fn(a.results))
        print(f"wrote {a.out}/tables/{name}.tex")
    if not a.no_figure:
        figure(a.results, a.out)
        print(f"wrote {a.out}/figures/sec_detection_gps.pdf")


if __name__ == "__main__":
    main()
