"""E1 figure: relative CRPS change from adding the twin features, with paired bootstrap CIs.

Each line compares a model with the same model trained without the ray-tracing features (M1 vs
B2; M1-2P vs B2-2P), on identical test rows. Below zero means the twin features help.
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

# (target, model with twin features, the same model without them, label)
PAIRS = (
    ("pdr", "M1", "B2", "PDR, LightGBM"),
    ("pdr", "M1-2P", "B2-2P", "PDR, two-part"),
    ("delay_ms", "M1", "B2", "Mean delay"),
    ("lat95_ms", "M1", "B2", "95th-pct. latency"),
)
COLORS = ("#2a78d6", "#008300", "#eb6834", "#6250d6")
MARKERS = ("o", "P", "s", "^")


def twin_gain_table(preds: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """Paired CRPS differences for every pair in ``PAIRS`` present in the predictions."""
    frames = []
    for target, twin, base, label in PAIRS:
        have = set(preds.loc[preds["target"] == target, "model"])
        if not {twin, base} <= have:
            continue
        diff = paired_crps_difference(preds, target, twin, base, n_boot=n_boot)
        frames.append(diff.assign(target=target, model_a=twin, model_b=base, label=label))
    return pd.concat(frames, ignore_index=True)


def main(run: str, out: str, tables: str) -> Path:
    _, preds = load_run(run)
    table = twin_gain_table(preds)
    Path(tables).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(tables) / "e1_twin_gain.csv", index=False)
    with plt.rc_context(paper_rc()):
        fig, ax = plt.subplots(figsize=(3.5, 2.3))
        ax.axhline(0, color=INK, linewidth=0.8)
        labels = [p[3] for p in PAIRS]
        for i, (label, part) in enumerate(table.groupby("label", sort=False)):
            j = labels.index(label)
            x = part["h"] + (i - 1.5) * 0.08  # small offset so the error bars do not overlap
            ax.errorbar(
                x,
                100 * part["rel"],
                yerr=[100 * (part["rel"] - part["rel_lo"]), 100 * (part["rel_hi"] - part["rel"])],
                color=COLORS[j],
                marker=MARKERS[j],
                capsize=2,
                label=label,
            )
        ax.set_xlabel("Horizon $h$ (s)")
        ax.set_ylabel("CRPS change from twin features (%)")
        ax.set_xticks(sorted(table["h"].unique()))
        style_axes(ax)
        legend_below(fig, ax, ncol=2)
        path = Path(out) / "e1_twin_gain.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="E1 run directory")
    parser.add_argument("--out", default="paper/figures")
    parser.add_argument("--tables", default="paper/tables")
    args = parser.parse_args()
    print(main(args.run, args.out, args.tables))
