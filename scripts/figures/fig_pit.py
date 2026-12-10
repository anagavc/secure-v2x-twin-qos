"""E1 figure: histograms of the PIT on the test rows at horizon 1. A calibrated forecast has a
flat histogram (dashed line). PDR uses the randomised PIT because of its point mass at 1."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qostwin.eval.figures import (  # noqa: E402
    INK,
    MODEL_STYLE,
    load_run,
    paper_rc,
    quantile_columns,
    style_axes,
)
from qostwin.eval.metrics import pit_randomized_from_quantiles  # noqa: E402

# (target, model, calibration, panel title)
PANELS = (
    ("delay_ms", "M1", "none", "Mean delay, M1 raw"),
    ("delay_ms", "M1", "split_cqr", "Mean delay, M1 + split CQR"),
    ("pdr", "M1", "none", "PDR, M1 raw"),
    ("pdr", "M1-2P", "parts", "PDR, M1-2P calibrated"),
)
BINS = 10
# Range of each target (as experiments.e1.TARGETS), for the randomised PIT at the bounds.
BOUNDS = {"pdr": (0.0, 1.0), "delay_ms": (0.0, None), "lat95_ms": (0.0, None)}


def main(run: str, out: str, h: int = 1) -> Path:
    _, preds = load_run(run)
    cols, taus = quantile_columns(preds)
    with plt.rc_context(paper_rc()):
        fig, axes = plt.subplots(1, len(PANELS), figsize=(7.16, 1.6), sharey=True)
        for ax, (target, model, calib, title) in zip(axes, PANELS, strict=True):
            sel = preds[
                (preds["target"] == target)
                & (preds["model"] == model)
                & (preds["calibration"] == calib)
                & (preds["subset"] == "main")
                & (preds["h"] == h)
            ]
            ax.set_title(title)
            style_axes(ax)
            if sel.empty:
                ax.text(0.5, 0.5, "not in run", ha="center", transform=ax.transAxes)
                continue
            lower, upper = BOUNDS[target]
            pit = pit_randomized_from_quantiles(
                sel["y"].to_numpy(), sel[cols].to_numpy(), taus, lower=lower, upper=upper
            )
            ax.hist(
                pit,
                bins=np.linspace(0, 1, BINS + 1),
                density=True,
                color=MODEL_STYLE[model]["color"],
                edgecolor="white",
                linewidth=0.8,
            )
            ax.axhline(1.0, color=INK, linestyle="--", linewidth=0.8)
            ax.set_xlabel("PIT")
        axes[0].set_ylabel("Density")
        path = Path(out) / "e1_pit.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="E1 run directory")
    parser.add_argument("--out", default="paper/figures")
    parser.add_argument("--h", type=int, default=1)
    args = parser.parse_args()
    print(main(args.run, args.out, args.h))
