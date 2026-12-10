"""E4 figure and table: ray-tracing fidelity of the twin against its cost.

Reads one E2-style run per fidelity level, all on the same seeds, and the measured ray-tracing
time per forecast of each level. For each target the table gives the paired CRPS change of the
twin model over the same model without ray tracing (B2 or B2-2P), averaged over the horizons,
and the 90% coverage after ACI; the figure plots the CRPS change against the ray-tracing time.

Usage: python scripts/figures/fig_e4_fidelity.py --run reference=runs/e4/reference/e2/<run> \
           --run low-A=... --run low-B=... --rt-ms reference=34.5 --rt-ms low-A=24.0 ...
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from qostwin.eval.figures import (  # noqa: E402
    INK,
    legend_below,
    load_run,
    paired_crps_difference,
    paper_rc,
    style_axes,
)

# (target, label, twin model, baseline without ray tracing)
PAIRS = (
    ("pdr", "PDR, two-part", "M1-2P", "B2-2P"),
    ("delay_ms", "Mean delay", "M1", "B2"),
    ("lat95_ms", "95th-pct.\\ lat.", "M1", "B2"),
)
PAIR_COLORS = ("#008300", "#2a78d6", "#eb6834")


def fidelity_table(runs: dict[str, str], rt_ms: dict[str, float], n_boot: int = 1000):
    """One row per fidelity level and pair: mean CRPS change over the horizons (relative to the
    baseline), the number of horizons where the twin is significantly better or worse, and the
    90% coverage of the twin model after ACI averaged over the horizons."""
    rows = []
    for level, run in runs.items():
        metrics, preds = load_run(run)
        for target, label, twin, base in PAIRS:
            if not {twin, base} <= set(preds.loc[preds["target"] == target, "model"]):
                continue
            diff = paired_crps_difference(preds, target, twin, base, n_boot=n_boot)
            aci = metrics[
                (metrics["target"] == target)
                & (metrics["model"] == twin)
                & (metrics["calibration"] == "aci")
                & (metrics["subset"] == "main")
            ]
            rows.append(
                {
                    "level": level,
                    "rt_ms": rt_ms.get(level, float("nan")),
                    "pair": label,
                    "rel_mean": float(diff["rel"].mean()),
                    "n_better": int((diff["rel_hi"] < 0).sum()),
                    "n_worse": int((diff["rel_lo"] > 0).sum()),
                    "n_h": len(diff),
                    "aci_coverage_90": float(aci["coverage_90"].mean()) if len(aci) else None,
                }
            )
    return pd.DataFrame(rows)


def latex_fidelity_table(table: pd.DataFrame) -> str:
    """Booktabs table of ``fidelity_table``: one row per level, three columns per pair."""
    pairs = [p[1] for p in PAIRS if p[1] in set(table["pair"])]
    lines = [
        "\\begin{tabular}{lr" + "rr" * len(pairs) + "}",
        "\\toprule",
        " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{p}}}" for p in pairs) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(pairs))),
        "Level & RT (ms)" + " & $\\Delta$CRPS & Sig." * len(pairs) + " \\\\",
        "\\midrule",
    ]
    for level in dict.fromkeys(table["level"]):
        part = table[table["level"] == level].set_index("pair")
        rt = part["rt_ms"].iloc[0]
        cells = [f"{rt:.1f}" if pd.notna(rt) else "--"]
        for p in pairs:
            if p not in part.index:
                cells += ["--", "--"]
                continue
            row = part.loc[p]
            cells.append(f"{100 * row['rel_mean']:+.1f}\\%")
            cells.append(f"{int(row['n_better'])}/{int(row['n_worse'])}")
        lines.append(f"{level} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main(runs: dict[str, str], rt_ms: dict[str, float], out: str, tables: str) -> Path:
    table = fidelity_table(runs, rt_ms)
    Path(tables).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(tables) / "e4_fidelity.csv", index=False)
    (Path(tables) / "e4_fidelity.tex").write_text(latex_fidelity_table(table))
    with plt.rc_context(paper_rc()):
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        ax.axhline(0, color=INK, linewidth=0.8)
        for (_, label, *_rest), color in zip(PAIRS, PAIR_COLORS, strict=True):
            part = table[table["pair"] == label].sort_values("rt_ms")
            if part.empty:
                continue
            ax.plot(part["rt_ms"], 100 * part["rel_mean"], color=color, marker="o", label=label)
            for _, row in part.iterrows():
                ax.annotate(
                    row["level"],
                    (row["rt_ms"], 100 * row["rel_mean"]),
                    textcoords="offset points",
                    xytext=(3, 3),
                    fontsize=7,
                )
        ax.set_xlabel("Ray-tracing time per forecast (ms)")
        ax.set_ylabel("CRPS change over\nno ray tracing (%)")
        style_axes(ax)
        legend_below(fig, ax, ncol=3)
        path = Path(out) / "e4_fidelity.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


def parse_pairs(items: list[str]) -> dict[str, str]:
    """``["low-A=runs/x"]`` -> ``{"low-A": "runs/x"}``."""
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"expected KEY=VALUE, got {item!r}")
        out[key] = value
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="LEVEL=run directory")
    parser.add_argument("--rt-ms", action="append", default=[], help="LEVEL=ms per forecast")
    parser.add_argument("--out", default="paper/figures")
    parser.add_argument("--tables", default="paper/tables")
    args = parser.parse_args()
    rt = {k: float(v) for k, v in parse_pairs(args.rt_ms).items()}
    print(main(parse_pairs(args.run), rt, args.out, args.tables))
