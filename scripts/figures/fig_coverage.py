"""E1 figure: 90% interval coverage per horizon for the delay targets, before and after
calibration (none, split CQR, ACI). The dashed line is the nominal 0.90."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qostwin.eval.figures import (  # noqa: E402
    INK,
    MODEL_STYLE,
    TARGET_LABEL,
    by_horizon,
    legend_below,
    load_run,
    paper_rc,
    style_axes,
)

TARGETS = ("delay_ms", "lat95_ms")
CALIBRATIONS = {"none": "Raw", "split_cqr": "Split CQR", "aci": "ACI"}
MODELS = ("B1", "B2", "M1", "M2", "B4", "M3", "M4")


def main(run: str, out: str) -> Path:
    metrics, _ = load_run(run)
    targets = [t for t in TARGETS if t in set(metrics["target"])]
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
                cov = by_horizon(metrics, target, "coverage_90", calibration=calib)
                ax.axhline(0.9, color=INK, linestyle="--", linewidth=0.8)
                for model in MODELS:
                    if model in cov.columns:
                        style = MODEL_STYLE[model]
                        ax.plot(
                            cov.index,
                            cov[model],
                            color=style["color"],
                            marker=style["marker"],
                            linestyle=style.get("linestyle", "-"),
                            label=style["label"],
                        )
                ax.set_xticks(cov.index)
                style_axes(ax)
                if i == 0:
                    ax.set_title(CALIBRATIONS[calib])
                if j == 0:
                    ax.set_ylabel(f"{TARGET_LABEL[target]}\n90% coverage")
                if i == len(targets) - 1:
                    ax.set_xlabel("Horizon $h$ (s)")
        legend_below(fig, axes[0, 0], ncol=5)
        path = Path(out) / "e1_coverage.pdf"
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
