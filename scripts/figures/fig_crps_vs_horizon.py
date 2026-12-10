"""E1 figure: CRPS against horizon for the learned models (uncalibrated), with 95% block-bootstrap
CIs. Persistence (B1) is 2 to 3 times worse and would flatten the other lines, so it is left
out here; its numbers are in the E1 table."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qostwin.eval.figures import (  # noqa: E402
    MODEL_STYLE,
    TARGET_LABEL,
    by_horizon,
    legend_below,
    load_run,
    paper_rc,
    style_axes,
)

TARGETS = ("pdr", "delay_ms", "lat95_ms")
# Persistence and the twin-only PDR baselines (B3, B5) score 2-4x worse and would squeeze the
# learned models together; their numbers are in the E1 table.
LEFT_OUT = ("B1", "B3", "B5")


def main(run: str, out: str) -> Path:
    metrics, _ = load_run(run)
    targets = [t for t in TARGETS if t in set(metrics["target"])]
    with plt.rc_context(paper_rc()):
        fig, axes = plt.subplots(1, len(targets), figsize=(7.16, 2.2))
        for ax, target in zip(axes, targets, strict=True):
            crps = by_horizon(metrics, target, "crps")
            lo = by_horizon(metrics, target, "crps_ci_lo")
            hi = by_horizon(metrics, target, "crps_ci_hi")
            for model, style in MODEL_STYLE.items():
                if model not in crps.columns or model in LEFT_OUT:
                    continue
                ax.plot(
                    crps.index,
                    crps[model],
                    color=style["color"],
                    marker=style["marker"],
                    linestyle=style.get("linestyle", "-"),
                    label=style["label"],
                )
                ax.fill_between(
                    crps.index, lo[model], hi[model], color=style["color"], alpha=0.12, linewidth=0
                )
            ax.set_title(TARGET_LABEL[target])
            ax.set_xlabel("Horizon $h$ (s)")
            ax.set_xticks(crps.index)
            style_axes(ax)
        axes[0].set_ylabel("CRPS (lower is better)")
        legend_below(fig, axes[0], ncol=4)
        path = Path(out) / "e1_crps_vs_horizon.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="E1 run directory")
    parser.add_argument("--out", default="paper/figures")
    args = parser.parse_args()
    print(main(args.run, args.out))
