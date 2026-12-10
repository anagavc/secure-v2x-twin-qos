"""E1 figure: reliability diagram of the forecast probability of full delivery, P(PDR = 1), of
the two-part models after calibration, at the shortest and longest horizon. Points on the
diagonal are calibrated; marker area grows with the number of test rows in the bin."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qostwin.eval.figures import (  # noqa: E402
    INK,
    MODEL_STYLE,
    legend_below,
    load_run,
    paper_rc,
    style_axes,
)
from qostwin.eval.metrics import reliability_bins  # noqa: E402
from qostwin.models.two_part import FULL_DELIVERY  # noqa: E402

MODELS = ("M1-2P", "B2-2P")


def main(run: str, out: str, calibration: str = "parts") -> Path:
    _, preds = load_run(run)
    if "p1" not in preds.columns:
        raise SystemExit("this run has no p1 column; rerun E1 with the current code")
    sel = preds[
        (preds["target"] == "pdr")
        & (preds["subset"] == "main")
        & (preds["calibration"] == calibration)
        & preds["p1"].notna()
    ]
    hs = sorted(sel["h"].unique())
    hs = [hs[0], hs[-1]] if len(hs) > 1 else hs
    with plt.rc_context(paper_rc()):
        fig, axes = plt.subplots(1, len(hs), figsize=(3.5, 1.9), sharey=True, squeeze=False)
        for ax, h in zip(axes[0], hs, strict=True):
            ax.plot([0, 1], [0, 1], color=INK, linestyle="--", linewidth=0.8)
            for model in MODELS:
                part = sel[(sel["model"] == model) & (sel["h"] == h)]
                if part.empty:
                    continue
                p, freq, count = reliability_bins(
                    part["p1"].to_numpy(), part["y"].to_numpy() >= FULL_DELIVERY
                )
                style = MODEL_STYLE[model]
                ax.plot(
                    p,
                    freq,
                    color=style["color"],
                    linestyle=style.get("linestyle", "-"),
                    linewidth=1.0,
                    label=style["label"],
                )
                ax.scatter(
                    p,
                    freq,
                    s=8 + 60 * np.sqrt(count / count.max()),
                    color=style["color"],
                    marker=style["marker"],
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=3,
                )
            ax.set_title(f"$h = {h}$ s")
            ax.set_xlabel("Forecast P(PDR = 1)")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            style_axes(ax)
        axes[0, 0].set_ylabel("Observed frequency")
        legend_below(fig, axes[0, 0], ncol=1)
        path = Path(out) / "e1_p1_reliability.pdf"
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
