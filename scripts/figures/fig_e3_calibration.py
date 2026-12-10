"""E3 figure and tables: calibration of the twin forecasts across horizons and trajectory noise.

Reads the E2 runs (one per trajectory-noise level sigma_p) and shows, for the delay targets, the
90% interval coverage per horizon of the twin learners before and after calibration (raw, split
CQR, ACI), one line style per noise level. The tables give the coverage and width averaged over
the horizons, and the calibration error of P(PDR = 1) of the two-part forecast.

Usage: python scripts/figures/fig_e3_calibration.py --run 0=runs/e2/<sigma0 run> \
           --run 1=runs/e2/<sigma1 run>
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from qostwin.eval.figures import (  # noqa: E402
    INK,
    TARGET_LABEL,
    legend_below,
    load_run,
    paper_rc,
    style_axes,
)

TARGETS = ("delay_ms", "lat95_ms")
TARGET_HEAD = {"delay_ms": "Mean delay", "lat95_ms": "95th-pct.\\ lat."}
MODELS = ("M1", "M2", "M4")
CALIBRATIONS = {"none": "raw", "split_cqr": "split CQR", "aci": "ACI"}
CALIB_COLORS = {"none": "#eb6834", "split_cqr": "#2a78d6", "aci": "#1baf7a"}
NOISE_STYLES = ("-", "--", ":", "-.")
TWO_PART = "M1-2P"


def coverage_summary(runs: dict[str, str]) -> pd.DataFrame:
    """Coverage and width of the 90% interval per noise level, target, model, calibration and h.

    ``runs`` maps a noise label (sigma_p in metres) to an E2 run directory. Only the main test
    subset is used.
    """
    frames = []
    for sigma, run in runs.items():
        metrics, _ = load_run(run)
        part = metrics[
            (metrics["subset"] == "main")
            & metrics["target"].isin(TARGETS)
            & metrics["model"].isin(MODELS)
            & metrics["calibration"].isin(CALIBRATIONS)
        ]
        cols = ["target", "model", "calibration", "h", "coverage_90", "width_90"]
        frames.append(part[cols].assign(sigma_p=sigma))
    return pd.concat(frames, ignore_index=True)


def p1_summary(runs: dict[str, str]) -> pd.DataFrame:
    """Brier score and calibration error of P(PDR = 1) of the two-part twin forecast, averaged
    over the horizons, per noise level and calibration (raw and per part)."""
    rows = []
    for sigma, run in runs.items():
        metrics, _ = load_run(run)
        part = metrics[
            (metrics["subset"] == "main")
            & (metrics["model"] == TWO_PART)
            & metrics["calibration"].isin(["none", "parts"])
        ]
        if "ece_p1" not in part:
            continue
        means = part.groupby("calibration")[["brier_p1", "ece_p1"]].mean()
        for calib, row in means.iterrows():
            rows.append({"sigma_p": sigma, "calibration": calib, **row.to_dict()})
    return pd.DataFrame(rows, columns=["sigma_p", "calibration", "brier_p1", "ece_p1"])


def latex_coverage_table(summary: pd.DataFrame) -> str:
    """Booktabs table: per model and calibration, the 90% coverage of both delay targets and the
    width of the latency interval (ms), averaged over the horizons, for each noise level."""
    means = summary.groupby(["sigma_p", "target", "model", "calibration"])[
        ["coverage_90", "width_90"]
    ].mean()
    sigmas = sorted(summary["sigma_p"].unique(), key=float)
    lines = [
        "\\begin{tabular}{ll" + "rrr" * len(sigmas) + "}",
        "\\toprule",
        " & & "
        + " & ".join(f"\\multicolumn{{3}}{{c}}{{$\\sigma_p = {s}$~m}}" for s in sigmas)
        + " \\\\",
        " ".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(sigmas))),
        "Model & Calibration"
        + " & Cov.\\ delay & Cov.\\ lat. & Width lat." * len(sigmas)
        + " \\\\",
        "\\midrule",
    ]
    present_models = [m for m in MODELS if m in set(summary["model"])]
    present_calibs = [c for c in CALIBRATIONS if c in set(summary["calibration"])]
    for i, model in enumerate(present_models):
        if i:
            lines.append("\\addlinespace")
        for j, calib in enumerate(present_calibs):
            cells = []
            for s in sigmas:
                for target, metric, fmt in (
                    ("delay_ms", "coverage_90", "{:.3f}"),
                    ("lat95_ms", "coverage_90", "{:.3f}"),
                    ("lat95_ms", "width_90", "{:.1f}"),
                ):
                    key = (s, target, model, calib)
                    cells.append(fmt.format(means.loc[key, metric]) if key in means.index else "--")
            label = model if j == 0 else ""
            lines.append(f"{label} & {CALIBRATIONS[calib]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main(runs: dict[str, str], out: str, tables: str) -> Path:
    summary = coverage_summary(runs)
    p1 = p1_summary(runs)
    Path(tables).mkdir(parents=True, exist_ok=True)
    summary.to_csv(Path(tables) / "e3_coverage.csv", index=False)
    p1.to_csv(Path(tables) / "e3_p1.csv", index=False)
    (Path(tables) / "e3_coverage.tex").write_text(latex_coverage_table(summary))
    targets = [t for t in TARGETS if t in set(summary["target"])]
    models = [m for m in MODELS if m in set(summary["model"])]
    sigmas = sorted(summary["sigma_p"].unique(), key=float)
    with plt.rc_context(paper_rc()):
        fig, axes = plt.subplots(
            len(targets),
            len(models),
            figsize=(7.16, 1.7 * len(targets)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for i, target in enumerate(targets):
            for j, model in enumerate(models):
                ax = axes[i, j]
                ax.axhline(0.9, color=INK, linestyle="--", linewidth=0.8)
                part = summary[(summary["target"] == target) & (summary["model"] == model)]
                for k, sigma in enumerate(sigmas):
                    for calib, label in CALIBRATIONS.items():
                        line = part[
                            (part["sigma_p"] == sigma) & (part["calibration"] == calib)
                        ].sort_values("h")
                        if line.empty:
                            continue
                        ax.plot(
                            line["h"],
                            line["coverage_90"],
                            color=CALIB_COLORS[calib],
                            linestyle=NOISE_STYLES[k % len(NOISE_STYLES)],
                            marker="o",
                            markersize=3,
                            label=f"{label}, $\\sigma_p = {sigma}$ m",
                        )
                ax.set_xticks(sorted(part["h"].unique()))
                style_axes(ax)
                if i == 0:
                    ax.set_title(model)
                if j == 0:
                    ax.set_ylabel(f"{TARGET_LABEL[target]}\n90% coverage")
                if i == len(targets) - 1:
                    ax.set_xlabel("Horizon $h$ (s)")
        legend_below(fig, axes[0, 0], ncol=3)
        path = Path(out) / "e3_coverage.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


def parse_runs(items: list[str]) -> dict[str, str]:
    """``["0=runs/e2/a", "1=runs/e2/b"]`` -> ``{"0": "runs/e2/a", "1": "runs/e2/b"}``."""
    out = {}
    for item in items:
        sigma, sep, run = item.partition("=")
        if not sep:
            raise SystemExit(f"--run expects SIGMA=RUN_DIR, got {item!r}")
        out[sigma] = run
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="SIGMA=E2 run directory")
    parser.add_argument("--out", default="paper/figures")
    parser.add_argument("--tables", default="paper/tables")
    args = parser.parse_args()
    print(main(parse_runs(args.run), args.out, args.tables))
