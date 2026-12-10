"""E5 figure and tables: forecasts on a held-out scenario (Scenario A with the base stations moved).

Reads one E5 run, whose test rows come in two subsets: ``main`` (the test block of the training
scenario) and ``shift`` (every row of the held-out runs). The figure shows the 90% coverage per
horizon of the delay targets, raw, split CQR and ACI, before (solid) and after (dashed) the
shift. The tables give the CRPS on both subsets, averaged over the horizons, and the paired CRPS
change of the twin over the same model without ray tracing on both subsets.

Usage: python scripts/figures/fig_e5_shift.py --run runs/e5/<timestamp>_<seed>
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from qostwin.eval.figures import (  # noqa: E402
    INK,
    MODEL_STYLE,
    TARGET_LABEL,
    by_horizon,
    format_change,
    legend_below,
    load_run,
    paired_crps_difference,
    paper_rc,
    style_axes,
)

TARGETS = ("pdr", "delay_ms", "lat95_ms")
TARGET_HEAD = {"pdr": "PDR", "delay_ms": "Mean delay (ms)", "lat95_ms": "95th-pct.\\ lat.\\ (ms)"}
FMT = {"pdr": "{:.4f}", "delay_ms": "{:.2f}", "lat95_ms": "{:.1f}"}
MODELS = ("B1", "B2", "M1", "M1o", "M2", "M4", "B3", "B5", "B2-2P", "M1-2P", "M1-2Po")
FIG_TARGETS = ("delay_ms", "lat95_ms")
FIG_MODELS = ("B2", "M1", "M2", "M4")
CALIBRATIONS = {"none": "Raw", "split_cqr": "Split CQR", "aci": "ACI"}
# (target, label, twin model, baseline without ray tracing)
PAIRS = (
    ("pdr", "PDR, two-part", "M1-2P", "B2-2P"),
    ("pdr", "PDR, LightGBM", "M1", "B2"),
    ("delay_ms", "Mean delay", "M1", "B2"),
    ("lat95_ms", "95th-pct.\\ lat.", "M1", "B2"),
)
SUBSETS = {"main": "before", "shift": "after"}


def crps_table(metrics: pd.DataFrame) -> str:
    """Booktabs table of the raw CRPS before and after the shift, averaged over the horizons."""
    raw = metrics[(metrics["calibration"] == "none") & metrics["subset"].isin(SUBSETS)]
    means = raw.groupby(["target", "model", "subset"])["crps"].mean()
    targets = [t for t in TARGETS if t in set(raw["target"])]
    lines = [
        "\\begin{tabular}{l" + "rr" * len(targets) + "}",
        "\\toprule",
        " & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{{TARGET_HEAD[t]}}}" for t in targets)
        + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(targets))),
        "Model" + " & before & after" * len(targets) + " \\\\",
        "\\midrule",
    ]
    present = set(raw["model"])
    for model in (m for m in MODELS if m in present):
        cells = []
        for t in targets:
            for subset in SUBSETS:
                key = (t, model, subset)
                cells.append(FMT[t].format(means.loc[key]) if key in means.index else "--")
        lines.append(f"{model} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def gain_table(preds: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """Paired CRPS change of each twin model over its baseline, per subset and horizon."""
    frames = []
    for target, label, twin, base in PAIRS:
        for subset in SUBSETS:
            sel = preds[(preds["target"] == target) & (preds["subset"] == subset)]
            if not {twin, base} <= set(sel["model"]):
                continue
            diff = paired_crps_difference(preds, target, twin, base, subset=subset, n_boot=n_boot)
            frames.append(diff.assign(target=target, pair=label, subset=subset))
    return pd.concat(frames, ignore_index=True)


def latex_gain_table(table: pd.DataFrame) -> str:
    """Booktabs table of ``gain_table``: one row per pair and subset, one column per horizon."""
    hs = sorted(table["h"].unique())
    lines = [
        "\\begin{tabular}{ll" + "r" * len(hs) + "}",
        "\\toprule",
        "Target & Test & " + " & ".join(f"$h={h}$" for h in hs) + " \\\\",
        "\\midrule",
    ]
    for i, (_, label, *_rest) in enumerate(p for p in PAIRS if p[1] in set(table["pair"])):
        if i:
            lines.append("\\addlinespace")
        part = table[table["pair"] == label]
        for j, (subset, name) in enumerate(SUBSETS.items()):
            by_h = part[part["subset"] == subset].set_index("h")
            if by_h.empty:
                continue
            cols = ["rel", "rel_lo", "rel_hi"]
            cells = [format_change(*by_h.loc[h, cols]) if h in by_h.index else "--" for h in hs]
            lines.append(f"{label if j == 0 else ''} & {name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main(run: str, out: str, tables: str) -> Path:
    metrics, preds = load_run(run)
    Path(tables).mkdir(parents=True, exist_ok=True)
    (Path(tables) / "e5_crps.tex").write_text(crps_table(metrics))
    gains = gain_table(preds)
    gains.to_csv(Path(tables) / "e5_twin_gain.csv", index=False)
    (Path(tables) / "e5_twin_gain.tex").write_text(latex_gain_table(gains))
    targets = [t for t in FIG_TARGETS if t in set(metrics["target"])]
    calibs = [c for c in CALIBRATIONS if c in set(metrics["calibration"])]
    with plt.rc_context(paper_rc()):
        fig, axes = plt.subplots(
            len(targets),
            len(calibs),
            figsize=(7.16, 1.7 * len(targets)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for i, target in enumerate(targets):
            for j, calib in enumerate(calibs):
                ax = axes[i, j]
                ax.axhline(0.9, color=INK, linestyle="--", linewidth=0.8)
                for subset, linestyle in (("main", "-"), ("shift", "--")):
                    cov = by_horizon(metrics, target, "coverage_90", calib, subset)
                    for model in (m for m in FIG_MODELS if m in cov.columns):
                        style = MODEL_STYLE[model]
                        ax.plot(
                            cov.index,
                            cov[model],
                            color=style["color"],
                            marker=style["marker"],
                            markersize=4,
                            linestyle=linestyle,
                            label=f"{style['label']}, {SUBSETS[subset]} shift",
                        )
                ax.set_xticks(sorted(metrics["h"].unique()))
                style_axes(ax)
                if i == 0:
                    ax.set_title(CALIBRATIONS[calib])
                if j == 0:
                    ax.set_ylabel(f"{TARGET_LABEL[target]}\n90% coverage")
                if i == len(targets) - 1:
                    ax.set_xlabel("Horizon $h$ (s)")
        legend_below(fig, axes[0, 0], ncol=4)
        path = Path(out) / "e5_coverage_shift.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="E5 run directory")
    parser.add_argument("--out", default="paper/figures")
    parser.add_argument("--tables", default="paper/tables")
    args = parser.parse_args()
    print(main(args.run, args.out, args.tables))
