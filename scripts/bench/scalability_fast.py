"""Faster update cycles without a GPU (reviewer round 2, comment 2).

Times the same update cycle as ``scalability.py`` (ray tracing of three base stations at the
forecast positions h = 1..5 of every car, features, M1 for three targets, ACI), with three ways
of tracing:

- ``per-horizon``: one Sionna solve per horizon, as in ``scalability.py`` (the reference);
- ``batched``: all N x 5 forecast positions as receivers of a single solve;
- ``batched+cache``: as ``batched``, but positions whose grid cell (``--cell-m``) was traced
  before reuse the cached gains, and positions of one cycle sharing a cell are traced once.

Unlike ``scalability.py``, the cycles follow real consecutive forecasts (``virtual_fleet``:
real tracks from the twin queries, reused at different start seconds for large fleets), so the
cache sees real motion. The first ``--warmup`` cycles fill the cache and warm up the JIT and are
not timed. With ``--check`` the script also traces every position exactly (not timed), in
solves of ``--check-chunk`` receivers, and compares the best-server gain of the batched and
cached modes with it (``compare_best``): positions where only one trace found a path are counted
as flips, and the gain error is reported where both found one. Sionna caps the paths kept per
base station over all receivers of a solve (``max_num_paths_per_src``), so a solve with many
receivers can lose paths; ``path_cap_use_max`` near 1 shows this, and ``--max-rx-per-solve``
splits the batched solve.

    python scripts/bench/scalability_fast.py --scene <munich.xml> --queries q-seed*.parquet \\
        --dataset <horizon dataset with twin features>.parquet --out fast.json --check
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

TARGETS = ("pdr", "delay_ms", "lat95_ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--queries", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--n-cars", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    parser.add_argument("--modes", nargs="+", default=["per-horizon", "batched", "batched+cache"])
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--cell-m", type=float, default=1.0)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--samples-per-src", type=int, default=100_000)
    parser.add_argument(
        "--max-rx-per-solve",
        type=int,
        default=0,
        help="split the batched solve into solves of at most this many receivers (0: one solve)",
    )
    parser.add_argument(
        "--check-chunk",
        type=int,
        default=10,
        help="receivers per solve of the --check reference (small, so the per-source path cap "
        "cannot truncate it)",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    os.environ.setdefault("DRJIT_LIBLLVM_PATH", "/opt/homebrew/opt/llvm/lib/libLLVM.dylib")
    from scalability import peak_memory_mb, summarize
    from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene
    from twin_raytrace import ANTENNA_DZ, BASE_STATIONS, CAR_Z

    from qostwin.calib.conformal import AdaptiveCQR
    from qostwin.eval.metrics import DEFAULT_TAUS
    from qostwin.experiments.e1 import TARGETS as TARGET_SPECS
    from qostwin.experiments.e1 import feature_columns
    from qostwin.models.lgbm_quantile import LGBMQuantile
    from qostwin.sim.raytrace import path_gain_db
    from qostwin.sim.rtcache import (
        PositionCache,
        compare_best,
        largest_passing_fleet,
        unique_cells,
        virtual_fleet,
    )

    queries = pd.concat([pd.read_parquet(p) for p in args.queries], ignore_index=True)
    ds = pd.read_parquet(args.dataset)
    taus = DEFAULT_TAUS
    learners, acis, cols = {}, {}, feature_columns(ds, False, True)
    for target in TARGETS:
        col = TARGET_SPECS[target]["column"]
        d = ds[(ds["h"] == 1) & ds[col].notna() & (ds["split"] == "train")]
        m = LGBMQuantile(taus=taus, seed=args.seed)
        m.fit(d[cols].astype(float), d[col].to_numpy())
        learners[target] = m
        cal = ds[(ds["h"] == 1) & ds[col].notna() & (ds["split"] == "cal")]
        acis[target] = AdaptiveCQR(taus).fit(
            m.predict_quantiles(cal[cols].astype(float), taus), cal[col].to_numpy()
        )
    template = ds[cols].astype(float).dropna(how="all")

    scene = load_scene(str(args.scene), merge_shapes_exclude_regex="car")
    scene.frequency, scene.bandwidth = 3.5e9, 20e6
    array = PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=2.5,
        horizontal_spacing=2.5,
        pattern="iso",
        polarization="V",
    )
    scene.tx_array = scene.rx_array = array
    for bs, pos in BASE_STATIONS.items():
        scene.add(Transmitter(f"{bs}_tx", position=list(pos), orientation=[0, 0, 0]))
    solver = PathSolver()

    saturation: list[float] = []

    def trace(xy: np.ndarray, chunk: int = 0) -> np.ndarray:
        """Path gain (dB) of each position to each base station, shape (len(xy), n_bs).

        With ``chunk`` > 0 the positions are traced in solves of at most ``chunk`` receivers.
        """
        if chunk and len(xy) > chunk:
            return np.concatenate([trace(xy[i : i + chunk]) for i in range(0, len(xy), chunk)])
        names = []
        for i, (x, y) in enumerate(xy):
            name = f"fast_rx{i}"
            scene.add(Receiver(name, position=[float(x), float(y), float(CAR_Z + ANTENNA_DZ)]))
            names.append(name)
        paths = solver(
            scene=scene,
            max_depth=args.max_depth,
            max_num_paths_per_src=args.samples_per_src,
            samples_per_src=args.samples_per_src,
            los=True,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=True,
            synthetic_array=True,
            seed=42,
        )
        a_real, a_imag = paths.a
        try:
            # paths kept per source, as a share of the cap: near 1 means paths were dropped
            valid = np.asarray(paths.valid.numpy()).reshape(len(xy), len(BASE_STATIONS), -1)
            saturation.append(float(valid.sum(axis=(0, 2)).max() / args.samples_per_src))
        except Exception:  # noqa: BLE001 - diagnostic only
            pass
        gain = path_gain_db(a_real.numpy()[:, 0, :, 0, :], a_imag.numpy()[:, 0, :, 0, :])
        for name in names:
            scene.remove(name)
        return gain

    def best(g: np.ndarray) -> np.ndarray:
        g = np.where(np.isfinite(g), g, -300.0)
        return g.max(axis=1)

    results = []
    for n in args.n_cars:
        fleet = virtual_fleet(queries, n, args.warmup + args.cycles, seed=args.seed + n)
        for mode in args.modes:
            cache = PositionCache(args.cell_m) if mode == "batched+cache" else None
            times = {s: [] for s in ("raytrace", "learner", "calibration", "total")}
            n_traced, cache_cmp, batch_cmp = [], ([], []), ([], [])
            saturation.clear()
            for c in range(args.warmup + args.cycles):
                xy = fleet[c].reshape(-1, 2)  # (n * 5, 2), car-major, h = 1..5
                t0 = time.perf_counter()
                if mode == "per-horizon":
                    gains = np.concatenate([trace(fleet[c][:, h]) for h in range(5)])
                    traced = len(xy)
                elif mode == "batched":
                    gains = trace(xy, args.max_rx_per_solve)
                    traced = len(xy)
                else:
                    hit, vals = cache.lookup(xy)
                    gains = np.full((len(xy), len(BASE_STATIONS)), np.nan)
                    if hit.any():
                        gains[hit] = np.stack([v for v in vals if v is not None])
                    traced = 0
                    if (~hit).any():
                        reps, inv = unique_cells(xy[~hit], args.cell_m)
                        g = trace(reps, args.max_rx_per_solve)
                        cache.put(reps, g)
                        gains[~hit] = g[inv]
                        traced = len(reps)
                t_rt = time.perf_counter() - t0
                _ = best(gains)
                rows = template.sample(n * 5, replace=True, random_state=c)
                t1 = time.perf_counter()
                qs = {k: m.predict_quantiles(rows, taus) for k, m in learners.items()}
                t2 = time.perf_counter()
                tt = np.zeros(len(rows), dtype=int)
                for k, aci in acis.items():
                    aci.transform_stream(qs[k], np.zeros(len(rows)), tt, h=1)
                t3 = time.perf_counter()
                if c < args.warmup:
                    continue
                times["raytrace"].append(1000 * t_rt)
                times["learner"].append(1000 * (t2 - t1))
                times["calibration"].append(1000 * (t3 - t2))
                times["total"].append(1000 * (t_rt + t3 - t1))
                n_traced.append(traced)
                if args.check and c < args.warmup + 5:
                    n_sat = len(saturation)
                    # reference: every position traced exactly, in small solves
                    exact = best(trace(xy, args.check_chunk))
                    del saturation[n_sat:]  # keep the timed solves' saturation only
                    if mode == "batched+cache":
                        cache_cmp[0].append(best(gains))
                        cache_cmp[1].append(exact)
                    if mode == "batched":
                        batch_cmp[0].append(best(gains))
                        batch_cmp[1].append(exact)
            res = {
                "n_cars": n,
                "mode": mode,
                **summarize(times),
                "positions_traced_median": float(np.median(n_traced)),
                "positions_needed": n * 5,
                "peak_memory_mb": peak_memory_mb(),
            }
            if cache is not None:
                res["cache_hit_rate"] = cache.hit_rate
                res["cell_m"] = args.cell_m
            if saturation:
                res["path_cap_use_max"] = float(np.max(saturation))
            res["max_rx_per_solve"] = args.max_rx_per_solve
            for key, (test, ref) in (
                ("cache_vs_exact", cache_cmp),
                ("batched_vs_exact", batch_cmp),
            ):
                if test:
                    res[key] = compare_best(np.concatenate(test), np.concatenate(ref))
            print(json.dumps(res), flush=True)
            results.append(res)
    best_n = {m: largest_passing_fleet(results, m) for m in args.modes}
    summary = {
        "results": results,
        "max_cars_within_1s": best_n,
        "machine": os.uname().machine,
        "cpu_count": os.cpu_count(),
        "max_depth": args.max_depth,
        "samples_per_src": args.samples_per_src,
        "check_chunk": args.check_chunk,
    }
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"largest fleet within the 1 s cycle per mode: {best_n}")


if __name__ == "__main__":
    main()
