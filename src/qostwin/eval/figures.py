"""Shared helpers for the paper's figure and table scripts (``scripts/figures/``).

The figure scripts only read a saved run directory (``metrics.json`` and
``predictions.parquet`` written by ``qostwin.run``); every number they draw is computed by a
function here, so it can be unit tested.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from qostwin.eval.metrics import (
    crps_from_quantiles,
    stratified_block_bootstrap_ci,
)

# Fixed colour, marker, line style and label per model, so a model looks the same in every
# figure. Colours are the first slots of a colour-vision-deficiency-checked categorical palette;
# markers and line styles keep the series apart in greyscale print: models without the twin are
# dashed (B2, B2-2P) or dotted (B1), models with it are solid or dash-dotted.
MODEL_STYLE = {
    "M1": {"color": "#2a78d6", "marker": "o", "label": "M1 LightGBM + twin"},
    "B2": {"color": "#eb6834", "marker": "s", "linestyle": "--", "label": "B2 LightGBM, no twin"},
    "M3": {"color": "#1baf7a", "marker": "^", "label": "M3 MDN + twin"},
    "B4": {"color": "#eda100", "marker": "v", "linestyle": "-.", "label": "B4 Gaussian MLP + twin"},
    "B1": {"color": "#e87ba4", "marker": "D", "linestyle": ":", "label": "B1 persistence"},
    "M1-2P": {"color": "#008300", "marker": "P", "label": "M1-2P two-part + twin"},
    "B2-2P": {
        "color": "#6250d6",
        "marker": "X",
        "linestyle": "--",
        "label": "B2-2P two-part, no twin",
    },
    "M2": {"color": "#e34948", "marker": "h", "label": "M2 quantile MLP + twin"},
    # Beyond eight hues: M4 shares the hue of M3 (it is an ensemble of M3) and the twin-only
    # baselines are grey; dashed lines and their own markers keep them apart.
    "M4": {"color": "#1baf7a", "marker": "*", "linestyle": "-.", "label": "M4 MDN ensemble + twin"},
    "B3": {"color": "#6b6a63", "marker": "1", "linestyle": "-.", "label": "B3 twin point"},
    "B5": {"color": "#6b6a63", "marker": "x", "linestyle": "--", "label": "B5 GP channel"},
    # E2: the same learners with oracle features (true positions) keep their hue, dotted.
    "M1o": {"color": "#2a78d6", "marker": "o", "linestyle": ":", "label": "M1 oracle"},
    "M1-2Po": {"color": "#008300", "marker": "P", "linestyle": ":", "label": "M1-2P oracle"},
}
TARGET_LABEL = {
    "pdr": "PDR",
    "delay_ms": "Mean delay (ms)",
    "lat95_ms": "95th-pct. latency (ms)",
}
INK = "#1f1f1d"
MUTED = "#6b6a63"
GRID = "#e1e0d9"


def load_run(run_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(metrics, predictions)`` of one E1 run directory."""
    run_dir = Path(run_dir).expanduser()
    metrics = pd.DataFrame(json.loads((run_dir / "metrics.json").read_text()))
    if "calibration" not in metrics.columns:
        metrics["calibration"] = "none"
    preds = pd.read_parquet(run_dir / "predictions.parquet")
    return metrics, preds


def quantile_columns(preds: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """The quantile columns of a predictions table (``q0.025`` ...) and their levels."""
    cols = [c for c in preds.columns if c.startswith("q") and c[1:].replace(".", "").isdigit()]
    return cols, np.array([float(c[1:]) for c in cols])


def by_horizon(
    metrics: pd.DataFrame,
    target: str,
    metric: str,
    calibration: str = "none",
    subset: str = "main",
) -> pd.DataFrame:
    """``metric`` with horizons as rows and models as columns, for one target and calibration."""
    part = metrics[
        (metrics["target"] == target)
        & (metrics["subset"] == subset)
        & (metrics["calibration"] == calibration)
    ]
    return part.pivot(index="h", columns="model", values=metric).sort_index()


def row_crps(preds: pd.DataFrame) -> pd.Series:
    """CRPS of every prediction row, from its quantile columns."""
    cols, taus = quantile_columns(preds)
    return pd.Series(
        crps_from_quantiles(preds["y"].to_numpy(), preds[cols].to_numpy(), taus), preds.index
    )


def paired_crps_difference(
    preds: pd.DataFrame,
    target: str,
    model_a: str,
    model_b: str,
    calibration: str = "none",
    subset: str = "main",
    block_len: int = 10,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """CRPS of ``model_a`` minus ``model_b`` per horizon, with a paired bootstrap interval.

    Rows are matched on (run, car, second, horizon). Differences are averaged per (run,
    second); each run's series is resampled by a moving-block bootstrap
    (``stratified_block_bootstrap_ci``), so both models share every draw. Negative values mean
    ``model_a`` is better. ``rel`` is the difference relative to ``model_b``'s mean CRPS.
    """
    keys = ["run_id", "car_id", "t", "h"]
    sel = preds[
        (preds["target"] == target)
        & (preds["subset"] == subset)
        & (preds["calibration"] == calibration)
    ]
    parts = {}
    for name in (model_a, model_b):
        one = sel[sel["model"] == name]
        if one.empty:
            raise ValueError(f"no rows for model {name!r}, target {target!r}")
        parts[name] = one[keys].assign(crps=row_crps(one).to_numpy())
    both = parts[model_a].merge(parts[model_b], on=keys, suffixes=("_a", "_b"))
    both["diff"] = both["crps_a"] - both["crps_b"]
    rows = []
    for h, part in both.groupby("h"):
        per_second = part.groupby(["run_id", "t"])["diff"].mean()
        series = [s.sort_index().to_numpy() for _, s in per_second.groupby(level="run_id")]
        mean, lo, hi = stratified_block_bootstrap_ci(series, block_len, n_boot, seed=seed)
        base = part["crps_b"].mean()
        rows.append(
            {
                "h": int(h),
                "crps_a": part["crps_a"].mean(),
                "crps_b": base,
                "diff": mean,
                "lo": lo,
                "hi": hi,
                "rel": mean / base,
                "rel_lo": lo / base,
                "rel_hi": hi / base,
                "n": len(part),
            }
        )
    return pd.DataFrame(rows)


def format_change(rel: float, rel_lo: float, rel_hi: float) -> str:
    """One table cell: the relative CRPS change in percent, bold when the 95% interval lies below
    zero (significant gain) and starred when it lies above zero (significantly worse)."""
    pct = round(100 * rel, 1)
    cell = "0.0" if pct == 0 else f"{pct:+.1f}"  # no "-0.0"
    if rel_hi < 0:
        return f"\\textbf{{{cell}}}"
    if rel_lo > 0:
        return f"{cell}$^{{*}}$"
    return cell


def central_band(preds: pd.DataFrame, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds of the central ``level`` interval of each prediction row."""
    cols, taus = quantile_columns(preds)
    lo_tau, hi_tau = (1 - level) / 2, (1 + level) / 2
    lo = [c for c, t in zip(cols, taus, strict=True) if np.isclose(t, lo_tau)]
    hi = [c for c, t in zip(cols, taus, strict=True) if np.isclose(t, hi_tau)]
    if not lo or not hi:
        raise ValueError(f"the quantile grid has no central {level:.0%} interval")
    return preds[lo[0]].to_numpy(), preds[hi[0]].to_numpy()


def style_axes(ax) -> None:
    """Recessive axes: no top or right spine, light grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def legend_below(fig, ax, ncol: int) -> None:
    """One legend for the whole figure, centred below the panels (after laying them out)."""
    fig.tight_layout()
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.0))


def paper_rc() -> dict:
    """Matplotlib settings for journal figures (9 pt text, 8 pt ticks and legends, vector fonts)."""
    return {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 1.4,
        "lines.markersize": 5,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "legend.frameon": False,
    }
