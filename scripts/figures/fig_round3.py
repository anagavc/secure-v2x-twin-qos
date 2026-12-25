"""Two summary figures from results already on disk (no new runs).

1. position_gain.pdf: CRPS change of the twin (M1 vs B2, mean over the five horizons, per target)
   against the median 2-D position error. Gaussian per-axis error sigma_p has a Rayleigh-distributed
   2-D error with median sigma_p * sqrt(2 ln 2); the simulated urban GNSS and GNSS + odometry runs
   use the measured median from round3/<tag>/position_error.json.
   Source: results-jtit/<run>/metrics.json via tab_jtit.twin_gain
   (same numbers as Tab. rev-robustness).
2. gate_tradeoff.pdf: for each per-check false-alarm target, the honest cost of the gate (gated vs
   twin on clean rows) against the attack penalty (gated vs fallback on attacked rows), with the
   bootstrap 95% intervals of audit/a14_crps_episode_cis.json (table r2_far).

Usage: python scripts/figures/fig_round3.py --results results-jtit --out <paper>/figures
"""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qostwin.eval.figures import INK, legend_below, paper_rc, style_axes  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tab_jtit import load_metrics, twin_gain  # noqa: E402

RAYLEIGH_MEDIAN = math.sqrt(2 * math.log(2))
GAUSS = (
    (0.0, "08-sigma0-s147"),
    (0.25, "08-sigma0.25"),
    (0.5, "08-sigma0.5"),
    (1.0, "08-sigma1-s147"),
    (2.0, "08-sigma2"),
    (3.0, "08-sigma3"),
    (5.0, "08-sigma5"),
)
GNSS = (("gnss-3m", "gnss"), ("gnss-5m", "gnss"), ("gnssodo-3m", "odo"), ("gnssodo-5m", "odo"))
TARGETS = (("pdr", "PDR"), ("delay_ms", "Mean delay"), ("lat95_ms", "95th-pct. latency"))
COLORS = ("#008300", "#2a78d6", "#eb6834")
ATTACKS = (("S1-offset25", "S1, 25 m"), ("S1-offset10", "S1, 10 m"), ("S2-drag1", "S2 drag"))
MARKERS = ("o", "s", "^")


def mean_change(results: Path, run: str) -> dict[str, float]:
    """CRPS change (%) of M1 vs B2 per target, exactly as in Tab. rev-robustness (tab_jtit)."""
    g = twin_gain(load_metrics(results / run))
    return {t: g[f"M1/{t}"] for t, _ in TARGETS}


def position_points(results: Path) -> dict[str, list[tuple[float, dict[str, float]]]]:
    pts: dict[str, list] = {"gauss": [], "gnss": [], "odo": [], "mm": []}
    for sigma, run in GAUSS:
        pts["gauss"].append((sigma * RAYLEIGH_MEDIAN, mean_change(results, run)))
    for tag, kind in GNSS:
        pe = json.loads((results / "round3" / tag / "position_error.json").read_text())
        pts[kind].append((pe["all_seeds"]["median_2d_m"], mean_change(results, f"round3/{tag}")))
    for tag, _ in GNSS:
        pe = json.loads((results / "round4" / f"mm-{tag}" / "position_error.json").read_text())
        pts["mm"].append((pe["all_seeds"]["median_2d_m"], mean_change(results, f"round4/mm-{tag}")))
    return pts


def fig_position(results: Path, out: Path) -> Path:
    pts = position_points(results)
    with plt.rc_context(paper_rc()):
        fig, ax = plt.subplots(figsize=(3.5, 2.7))
        ax.axhline(0, color=INK, linewidth=0.8)
        for (target, label), color in zip(TARGETS, COLORS, strict=True):
            x = [p[0] for p in pts["gauss"]]
            y = [p[1][target] for p in pts["gauss"]]
            ax.plot(x, y, color=color, marker="o", markersize=3, label=label)
            ax.scatter(
                [p[0] for p in pts["gnss"]],
                [p[1][target] for p in pts["gnss"]],
                facecolors="none",
                edgecolors=color,
                marker="D",
                s=22,
                zorder=3,
            )
            ax.scatter(
                [p[0] for p in pts["odo"]],
                [p[1][target] for p in pts["odo"]],
                color=color,
                marker="x",
                s=22,
                zorder=3,
            )
            ax.scatter(
                [p[0] for p in pts["mm"]],
                [p[1][target] for p in pts["mm"]],
                facecolors="none",
                edgecolors=color,
                marker="s",
                s=22,
                zorder=3,
            )
        ax.scatter([], [], facecolors="none", edgecolors=INK, marker="D", s=22, label="Urban GNSS")
        ax.scatter([], [], color=INK, marker="x", s=22, label="GNSS + odometry")
        ax.scatter([], [], facecolors="none", edgecolors=INK, marker="s", s=22, label="Map-matched")
        ax.set_xlabel("Median 2-D position error (m)")
        ax.set_ylabel("CRPS change with\nthe twin (%)")
        style_axes(ax)
        legend_below(fig, ax, ncol=3)
        path = out / "position_gain.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def fig_gate(results: Path, out: Path) -> Path:
    a14 = json.loads((results / "audit" / "a14_crps_episode_cis.json").read_text())
    rows = a14["tables"]["r2_far"]["rows"]
    levels = sorted(
        (k for k in rows if k.startswith("D1+D2@")), key=lambda k: float(k.split("@")[1])
    )
    with plt.rc_context(paper_rc()):
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        ax.axhline(0, color=INK, linewidth=0.8)
        for (att, label), m in zip(ATTACKS, MARKERS, strict=True):
            xs, ys = [], []
            for k in levels:
                h, a = rows[k]["honest_gated_vs_twin"], rows[k]["attacked_gated_vs_fallback"][att]
                xs.append(h["value"])
                ys.append(a["value"])
                ax.errorbar(
                    h["value"],
                    a["value"],
                    xerr=[[h["value"] - h["lo"]], [h["hi"] - h["value"]]],
                    yerr=[[a["value"] - a["lo"]], [a["hi"] - a["value"]]],
                    color="#8a8a8a",
                    linewidth=0.5,
                    capsize=0,
                    zorder=1,
                )
            ax.plot(
                xs, ys, marker=m, markersize=3.5, color=INK, linewidth=0.8, label=label, zorder=2
            )
        # label each target once, to the right of the rightmost attack point at that level
        for k in levels:
            h = rows[k]["honest_gated_vs_twin"]["value"]
            ys = [rows[k]["attacked_gated_vs_fallback"][a]["value"] for a, _ in ATTACKS]
            pct = 100 * float(k.split("@")[1])
            ax.annotate(
                f"{pct:g}%",
                (h, max(ys)),
                textcoords="offset points",
                xytext=(8, 1) if pct >= 0.5 else ((-24, 0) if pct < 0.2 else (8, 1)),
                fontsize=6.5,
            )
        fb = rows["always_fall_back"]
        ax.errorbar(
            fb["value"],
            0,
            xerr=[[fb["value"] - fb["lo"]], [fb["hi"] - fb["value"]]],
            color="#c0392b",
            marker="*",
            markersize=7,
            linewidth=0.8,
            label="Always fall back",
        )
        ax.set_xlim(left=-0.45)
        ax.set_xlabel("Cost on honest vehicles (CRPS %, vs twin)")
        ax.set_ylabel("Penalty under attack\n(CRPS %, vs fallback)")
        style_axes(ax)
        legend_below(fig, ax, ncol=2)
        path = out / "gate_tradeoff.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results-jtit")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(fig_position(Path(args.results), out))
    print(fig_gate(Path(args.results), out))


if __name__ == "__main__":
    main()
