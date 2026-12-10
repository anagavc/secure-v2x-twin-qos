"""E1 tables (LaTeX, booktabs): CRPS and 90% coverage per model and target, averaged over the
horizons; the per-part scores of the two-part PDR models; and PDR on the no-path windows."""

import argparse
from pathlib import Path

import pandas as pd

from qostwin.eval.figures import load_run

TARGETS = ("pdr", "delay_ms", "lat95_ms")
TARGET_HEAD = {"pdr": "PDR", "delay_ms": "Mean delay (ms)", "lat95_ms": "95th-pct.\\ lat.\\ (ms)"}
MODELS = ("B1", "B2", "B3", "B4", "B5", "M1", "M2", "M3", "M4", "B2-2P", "M1-2P")
# Calibration shown in the "calibrated" coverage column: split CQR, or the per-part layer for
# the two-part models.
CALIBRATED = {"B2-2P": "parts", "M1-2P": "parts"}
FMT = {"pdr": "{:.4f}", "delay_ms": "{:.2f}", "lat95_ms": "{:.1f}"}


def horizon_means(metrics: pd.DataFrame, subset: str = "main") -> pd.DataFrame:
    """Mean over horizons of every metric, per target, model and calibration, for one subset."""
    part = metrics[metrics["subset"] == subset]
    return part.groupby(["target", "model", "calibration"]).mean(numeric_only=True)


def main_table(metrics: pd.DataFrame) -> str:
    means = horizon_means(metrics)
    targets = [t for t in TARGETS if t in means.index.get_level_values("target")]
    best = {
        t: means.xs((t, "none"), level=("target", "calibration"))["crps"].idxmin() for t in targets
    }
    lines = [
        "\\begin{tabular}{l" + "rrr" * len(targets) + "}",
        "\\toprule",
        " & "
        + " & ".join(f"\\multicolumn{{3}}{{c}}{{{TARGET_HEAD[t]}}}" for t in targets)
        + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(targets))),
        "Model" + " & CRPS & Cov.\\ raw & Cov.\\ cal." * len(targets) + " \\\\",
        "\\midrule",
    ]
    present = set(means.index.get_level_values("model"))
    for model in (m for m in MODELS if m in present):
        cells = []
        for t in targets:
            raw = (t, model, "none")
            cal = (t, model, CALIBRATED.get(model, "split_cqr"))
            if raw not in means.index:
                cells += ["--"] * 3
                continue
            crps = FMT[t].format(means.loc[raw, "crps"])
            cells.append(f"\\textbf{{{crps}}}" if best[t] == model else crps)
            cells.append(f"{means.loc[raw, 'coverage_90']:.3f}")
            cells.append(f"{means.loc[cal, 'coverage_90']:.3f}" if cal in means.index else "--")
        lines.append(f"{model} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def two_part_table(metrics: pd.DataFrame) -> str:
    means = horizon_means(metrics)
    cols = (
        ("brier_p1", "Brier", "{:.4f}"),
        ("ece_p1", "ECE", "{:.4f}"),
        ("coverage_90_drop", "Cov.\\ drop", "{:.3f}"),
        ("width_90_drop", "Width drop", "{:.3f}"),
        ("crps_drop", "CRPS drop", "{:.4f}"),
    )
    lines = [
        "\\begin{tabular}{ll" + "r" * len(cols) + "}",
        "\\toprule",
        "Model & Calibration & " + " & ".join(c[1] for c in cols) + " \\\\",
        "\\midrule",
    ]
    for model in ("B2-2P", "M1-2P"):
        for calib, name in (("none", "raw"), ("parts", "per part")):
            key = ("pdr", model, calib)
            if key not in means.index or "brier_p1" not in means.columns:
                continue
            cells = [fmt.format(means.loc[key, c]) for c, _, fmt in cols]
            lines.append(f"{model} & {name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def no_path_table(metrics: pd.DataFrame) -> str:
    """PDR on the excluded windows without a ray-traced path: CRPS and 90% coverage and width,
    raw and with ACI, averaged over the horizons."""
    means = horizon_means(metrics, "no_path")
    if means.empty or "pdr" not in means.index.get_level_values("target"):
        return "% no no-path rows in this run\n"
    present = set(means.xs("pdr", level="target").index.get_level_values("model"))
    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Raw} & \\multicolumn{3}{c}{ACI} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
        "Model & CRPS & Cov. & Width & CRPS & Cov. & Width \\\\",
        "\\midrule",
    ]
    for model in (m for m in MODELS if m in present):
        cells = []
        for calib in ("none", "aci"):
            key = ("pdr", model, calib)
            if key in means.index:
                row = means.loc[key]
                cells += [
                    f"{row['crps']:.3f}",
                    f"{row['coverage_90']:.3f}",
                    f"{row['width_90']:.3f}",
                ]
            else:
                cells += ["--"] * 3
        lines.append(f"{model} & " + " & ".join(cells) + " \\\\")
    n = int(
        metrics.loc[(metrics["subset"] == "no_path") & (metrics["target"] == "pdr"), "n"].mean()
    )
    lines += ["\\bottomrule", "\\end{tabular}", f"% mean rows per horizon: {n}", ""]
    return "\n".join(lines)


def main(run: str, out: str) -> list[Path]:
    metrics, _ = load_run(run)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "e1_main.tex", out_dir / "e1_two_part.tex", out_dir / "e1_no_path.tex"]
    paths[0].write_text(main_table(metrics))
    paths[1].write_text(two_part_table(metrics))
    paths[2].write_text(no_path_table(metrics))
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="E1 run directory")
    parser.add_argument("--out", default="paper/tables")
    args = parser.parse_args()
    for p in main(args.run, args.out):
        print(p)
