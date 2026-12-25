"""Item 7: why rev_scalability and r2_fast give different times for per-horizon low-B tracing
(10^4 rays, depth 3): 25 cars 1.62 vs 0.99 s, 200 cars 7.27 vs 2.91 s (p95 of the cycle).

Reads the two stored benchmark outputs and their run records and lists how the runs differ.
"""

import json

from _common import OUT, write

R = OUT.parent
a = json.loads((R / "11-scalability-lowB/bench.json").read_text())
b = json.loads((R / "round2/fast/fast-lowB.json").read_text())
fa = json.loads((R / "11-scalability/bench.json").read_text())
fb = json.loads((R / "round2/fast/fast-full.json").read_text())


def pick(res, mode=None):
    return {
        r["n_cars"]: {
            "median_s": round(r["total_median_ms"] / 1000, 3),
            "p95_s": round(r["total_p95_ms"] / 1000, 3),
            "raytrace_median_s": round(r["raytrace_median_ms"] / 1000, 3),
        }
        for r in res["results"]
        if mode is None or r.get("mode") == mode
    }


write(
    "a7_scalability_tables.json",
    {
        "item": "rev_scalability vs r2_fast, per-horizon low-B",
        "rev_scalability_source": {
            "file": "results-jtit/11-scalability-lowB/bench.json",
            "script": "scripts/bench/scalability.py (commit f0702dd, 2 Dec 2026)",
            "run": "runs-jtit/11-scalability-lowB, finished 2 Dec 2026 10:00 (+01:00), wall 267 s",
            "positions": "random draws from the pooled forecast positions of all ten seeds, drawn "
            "independently for every horizon and cycle (sample_positions)",
            "cycles": "10 timed cycles after 1 untimed warm-up cycle",
            "extra_work": "also extracts the short-path flags per solve ('features', 50-70 ms)",
            "times": pick(a),
        },
        "r2_fast_source": {
            "file": "results-jtit/round2/fast/fast-lowB.json, mode per-horizon",
            "script": "scripts/bench/scalability_fast.py (commits 04bc5e5 / f4e8518, 5 Dec 2026)",
            "run": "scripts/sweeps/round2.sh fast, 5 Dec 2026 14:50-16:31 (+01:00)",
            "positions": "virtual fleet of real consecutive forecast tracks from seeds 1, 4 and 7, "
            "reused at different start seconds for large fleets (virtual_fleet)",
            "cycles": "30 timed cycles after 30 untimed warm-up cycles",
            "extra_work": "none besides the best server",
            "times": pick(b, "per-horizon"),
        },
        "full_fidelity_for_comparison": {
            "scalability.py": pick(fa),
            "scalability_fast.py per-horizon": pick(fb, "per-horizon"),
        },
        "finding": "The two tables come from different runs of different scripts, "
        "three days apart, "
        "with different position sets (random pooled positions vs real tracks of three "
        "seeds) and different numbers of timed and warm-up cycles. At full fidelity the "
        "two scripts agree; at low-B they do not, and the 11-scalability-lowB run is not "
        "even monotone in the fleet size (25 cars slower than 50). That points to run "
        "noise or position-dependent solve cost in the 10-cycle run, but the stored "
        "outputs do not isolate the cause. The r2_fast run has three times as many timed "
        "cycles after a 30-cycle warm-up.",
    },
)
