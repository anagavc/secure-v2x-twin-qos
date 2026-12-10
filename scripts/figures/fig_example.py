"""E1 figure: forecasts against outcomes over time for one car of one run, horizon 1.

Top: PDR from the calibrated two-part model; bottom: mean delay from M1 with split CQR.
Shaded: central 90% and 60% intervals; line: median; dots: outcomes. The car shown is the one
with the most windows with packet loss in the test block of the first run (chosen by rule, not
by eye)."""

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
    central_band,
    legend_below,
    load_run,
    paper_rc,
    style_axes,
)
from qostwin.models.two_part import FULL_DELIVERY  # noqa: E402

PANELS = (("pdr", "M1-2P", "parts"), ("delay_ms", "M1", "split_cqr"))


def pick_car(preds: pd.DataFrame, h: int = 1) -> tuple[str, int]:
    """(run, car) with the most PDR < 1 windows among main test rows of the first run."""
    sel = preds[(preds["target"] == "pdr") & (preds["subset"] == "main") & (preds["h"] == h)]
    run = sorted(sel["run_id"].unique())[0]
    sel = sel[sel["run_id"] == run].drop_duplicates(["car_id", "t"])
    losses = (sel["y"] < FULL_DELIVERY).groupby(sel["car_id"]).sum()
    return run, losses.idxmax()


def main(run: str, out: str, h: int = 1) -> Path:
    _, preds = load_run(run)
    run_id, car = pick_car(preds, h)
    with plt.rc_context(paper_rc()):
        fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.0), sharex=True)
        for ax, (target, model, calib) in zip(axes, PANELS, strict=True):
            sel = preds[
                (preds["target"] == target)
                & (preds["model"] == model)
                & (preds["calibration"] == calib)
                & (preds["subset"] == "main")
                & (preds["h"] == h)
                & (preds["run_id"] == run_id)
                & (preds["car_id"] == car)
            ].sort_values("t")
            style = MODEL_STYLE[model]
            if sel.empty:
                ax.text(0.5, 0.5, "not in run", ha="center", transform=ax.transAxes)
                continue
            # Forecast made at t for the window ending at t + h: plot against the target time.
            x = sel["t"] + h
            for level, alpha in ((0.9, 0.18), (0.6, 0.32)):
                lo, hi = central_band(sel, level)
                ax.fill_between(
                    x,
                    lo,
                    hi,
                    color=style["color"],
                    alpha=alpha,
                    linewidth=0,
                    step="mid",
                    label=f"{level:.0%} interval",
                )
            ax.step(
                x, sel["q0.500"], where="mid", color=style["color"], linewidth=1.0, label="median"
            )
            ax.scatter(x, sel["y"], s=6, color=INK, zorder=3, label="outcome")
            ax.set_ylabel(TARGET_LABEL[target])
            ax.set_title(f"{style['label']}, {calib.replace('_', ' ')}", loc="left")
            style_axes(ax)
        car_name = f"car {car}" if str(car).isdigit() else str(car)
        axes[-1].set_xlabel(f"Target time (s); {run_id}, {car_name}, $h = {h}$ s")
        legend_below(fig, axes[0], ncol=4)
        path = Path(out) / "e1_example.pdf"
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
