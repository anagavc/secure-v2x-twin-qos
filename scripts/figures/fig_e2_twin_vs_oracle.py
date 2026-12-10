"""E2 figure: how much of the oracle twin gain survives forecast positions.

For each target and horizon, the relative CRPS change of a model over the same model without ray
tracing (B2 or B2-2P), with paired bootstrap CIs: once with the oracle features (true positions,
the E1 upper bound) and once with the twin features at forecast positions, for each
trajectory-noise level. Below zero means the ray-traced features help.

Usage: python scripts/figures/fig_e2_twin_vs_oracle.py --run 0=runs/e2/<sigma0 run> \
           --run 1=runs/e2/<sigma1 run>
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qostwin.eval.figures import (  # noqa: E402
    INK,
    TARGET_LABEL,
    format_change,
    legend_below,
    load_run,
    paired_crps_difference,
    paper_rc,
    style_axes,
)

# (target, panel title, oracle model, twin model, baseline without ray tracing)
PANELS = (
    ("pdr", "PDR, two-part", "M1-2Po", "M1-2P", "B2-2P"),
    ("pdr", "PDR, LightGBM", "M1o", "M1", "B2"),
    ("delay_ms", TARGET_LABEL["delay_ms"], "M1o", "M1", "B2"),
    ("lat95_ms", TARGET_LABEL["lat95_ms"], "M1o", "M1", "B2"),
)
TWIN_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#6250d6")


def retained_share(gain_twin: np.ndarray, gain_oracle: np.ndarray) -> np.ndarray:
    """Share of the oracle CRPS reduction that the twin keeps: twin change / oracle change.

    Both arguments are CRPS changes over the same baseline (negative = better). 1 means the twin
    is as good as the oracle, 0 that it adds nothing over the baseline; NaN where the oracle
    does not help (change >= 0), since the share is then undefined.
    """
    gain_twin, gain_oracle = np.asarray(gain_twin, float), np.asarray(gain_oracle, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(gain_oracle < 0, gain_twin / gain_oracle, np.nan)


def gain_table(runs: dict[str, str], n_boot: int = 1000) -> pd.DataFrame:
    """Paired CRPS changes of the oracle and twin models over their baseline, per noise level.

    ``runs`` maps a noise label (sigma_p in metres) to an E2 run directory. The oracle rows are
    taken from every run (they should agree, since the oracle does not depend on sigma_p).
    """
    frames = []
    for sigma, run in runs.items():
        _, preds = load_run(run)
        for target, title, oracle, twin, base in PANELS:
            have = set(preds.loc[preds["target"] == target, "model"])
            for kind, model in (("oracle", oracle), ("twin", twin)):
                if not {model, base} <= have:
                    continue
                diff = paired_crps_difference(preds, target, model, base, n_boot=n_boot)
                frames.append(
                    diff.assign(sigma_p=sigma, kind=kind, target=target, panel=title, model=model)
                )
    table = pd.concat(frames, ignore_index=True)
    oracle = table[table["kind"] == "oracle"].set_index(["sigma_p", "panel", "h"])["diff"]
    key = pd.MultiIndex.from_frame(table[["sigma_p", "panel", "h"]])
    table["retained"] = retained_share(table["diff"], oracle.reindex(key).to_numpy())
    return table


def latex_gain_table(table: pd.DataFrame) -> str:
    """Booktabs table of ``gain_table``: one row per panel and feature source, one column per h."""
    hs = sorted(table["h"].unique())
    lines = [
        "\\begin{tabular}{ll" + "r" * len(hs) + "}",
        "\\toprule",
        "Target & Features & " + " & ".join(f"$h={h}$" for h in hs) + " \\\\",
        "\\midrule",
    ]
    panels = [p[1] for p in PANELS if p[1] in set(table["panel"])]
    for i, panel in enumerate(panels):
        part = table[table["panel"] == panel]
        oracle = part[part["kind"] == "oracle"].drop_duplicates("h")
        rows = [("oracle", oracle)]
        rows += [
            (f"twin, $\\sigma_p = {sigma}$~m", twin)
            for sigma, twin in part[part["kind"] == "twin"].groupby("sigma_p", sort=True)
        ]
        if i:
            lines.append("\\addlinespace")
        for j, (label, rows_h) in enumerate(rows):
            by_h = rows_h.set_index("h")
            cols = ["rel", "rel_lo", "rel_hi"]
            cells = [format_change(*by_h.loc[h, cols]) if h in by_h.index else "--" for h in hs]
            lines.append(f"{panel if j == 0 else ''} & {label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main(runs: dict[str, str], out: str, tables: str) -> Path:
    table = gain_table(runs)
    Path(tables).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(tables) / "e2_twin_vs_oracle.csv", index=False)
    (Path(tables) / "e2_twin_gain.tex").write_text(latex_gain_table(table))
    panels = [p for p in PANELS if p[1] in set(table["panel"])]
    with plt.rc_context(paper_rc()):
        fig, axes = plt.subplots(1, len(panels), figsize=(7.16, 2.2), sharex=True)
        axes = np.atleast_1d(axes)
        for ax, (_, title, *_rest) in zip(axes, panels, strict=True):
            part = table[table["panel"] == title]
            ax.axhline(0, color=INK, linewidth=0.8)
            oracle = part[part["kind"] == "oracle"].drop_duplicates("h")
            ax.plot(
                oracle["h"],
                100 * oracle["rel"],
                color=INK,
                linestyle=":",
                marker="o",
                label="oracle (true positions)",
            )
            for i, (sigma, twin) in enumerate(part[part["kind"] == "twin"].groupby("sigma_p")):
                x = twin["h"] + (i - 0.5) * 0.1
                ax.errorbar(
                    x,
                    100 * twin["rel"],
                    yerr=[
                        100 * (twin["rel"] - twin["rel_lo"]),
                        100 * (twin["rel_hi"] - twin["rel"]),
                    ],
                    color=TWIN_COLORS[i % len(TWIN_COLORS)],
                    marker="s",
                    capsize=2,
                    label=f"twin, $\\sigma_p = {sigma}$ m",
                )
            ax.set_title(title)
            ax.set_xlabel("Horizon $h$ (s)")
            ax.set_xticks(sorted(part["h"].unique()))
            style_axes(ax)
        axes[0].set_ylabel("CRPS change over no ray tracing (%)")
        legend_below(fig, axes[0], ncol=1 + table["sigma_p"].nunique())
        path = Path(out) / "e2_twin_vs_oracle.pdf"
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
