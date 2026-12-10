"""Real-time scalability of the twin pipeline (reviewer comment 4).

The deadline: the twin must finish one update cycle per second. One cycle forecasts every car
for every horizon h = 1..5 s against every base station. It consists of

1. ray tracing: one Sionna solve per horizon, with all N cars as receivers at their forecast
   positions (as in ``twin_raytrace.py``: one scene per decision second and horizon);
2. features: the per-car twin features from the solve (``twin_features``);
3. learner: quantile forecasts of gradient boosting (M1) for the N x 5 rows and three targets;
4. calibration: the ACI update and interval for the N x 5 rows of each target.

For N in ``--n-cars`` the script times ``--cycles`` cycles at positions sampled from the cars'
real forecast positions (``--queries``, the E2 twin queries), and reports per stage and in
total the median and 95th percentile time per cycle, the process CPU time over the wall time
(above 1 means several cores were used), and the peak resident memory. The largest N whose
95th-percentile cycle stays under 1 s is the supported fleet size on this machine.

The car meshes stay where the scene puts them (only receivers are added), so the cost of
moving N car meshes is not included; ``twin_raytrace.py`` moves them once per solve, which is a
single scene update.

    python scripts/bench/scalability.py --scene <munich.xml> --queries q-seed*.parquet \\
        --dataset <horizon dataset with twin features>.parquet --out bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

HORIZONS = (1, 2, 3, 4, 5)
TARGETS = ("pdr", "delay_ms", "lat95_ms")


def sample_positions(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` forecast positions drawn without replacement from the pool (columns x_hat, y_hat)."""
    if n > len(pool):
        raise ValueError(f"only {len(pool)} positions to sample {n} from")
    idx = rng.choice(len(pool), size=n, replace=False)
    return pool[["x_hat", "y_hat"]].to_numpy(float)[idx]


def summarize(times: dict[str, list[float]], deadline_ms: float = 1000.0) -> dict[str, float]:
    """Median and 95th percentile per stage, and whether the total meets the deadline."""
    out = {}
    for stage, t in times.items():
        t = np.asarray(t, float)
        out[f"{stage}_median_ms"] = float(np.median(t))
        out[f"{stage}_p95_ms"] = float(np.percentile(t, 95))
    out["meets_deadline"] = bool(out["total_p95_ms"] <= deadline_ms)
    return out


def peak_memory_mb() -> float:
    """Peak resident memory of this process (ru_maxrss is bytes on macOS, KiB on Linux)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--queries", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--n-cars", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--samples-per-src", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    os.environ.setdefault("DRJIT_LIBLLVM_PATH", "/opt/homebrew/opt/llvm/lib/libLLVM.dylib")
    from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene
    from twin_raytrace import ANTENNA_DZ, BASE_STATIONS, CAR_Z

    from qostwin.calib.conformal import AdaptiveCQR
    from qostwin.eval.metrics import DEFAULT_TAUS
    from qostwin.experiments.e1 import TARGETS as TARGET_SPECS
    from qostwin.experiments.e1 import feature_columns
    from qostwin.models.lgbm_quantile import LGBMQuantile
    from qostwin.sim.raytrace import los_flags, path_gain_db

    rng = np.random.default_rng(args.seed)
    pool = pd.concat([pd.read_parquet(p) for p in args.queries], ignore_index=True)
    pool = pool.drop_duplicates(["x_hat", "y_hat"])

    # Learner and calibration: fitted once on the dataset (fitting is not part of the cycle).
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

    results = []
    for n in args.n_cars:
        times = {s: [] for s in ("raytrace", "features", "learner", "calibration", "total")}
        cpu_ratio = []
        for cycle in range(args.cycles + 1):  # cycle 0 warms up the JIT and is not counted
            wall0, cpu0 = time.perf_counter(), time.process_time()
            t_rt = t_feat = 0.0
            for _h in HORIZONS:
                xy = sample_positions(pool, n, rng)
                names = []
                for i, (x, y) in enumerate(xy):
                    name = f"bench_rx{i}"
                    pos = [float(x), float(y), float(CAR_Z + ANTENNA_DZ)]  # Sionna wants floats
                    scene.add(Receiver(name, position=pos))
                    names.append(name)
                t0 = time.perf_counter()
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
                gain = path_gain_db(a_real.numpy()[:, 0, :, 0, :], a_imag.numpy()[:, 0, :, 0, :])
                t1 = time.perf_counter()
                los = los_flags(paths.interactions.numpy(), paths.valid.numpy())
                _ = gain.max(axis=1), los.any(axis=1)  # best server and short-path flag per car
                t_feat += time.perf_counter() - t1
                t_rt += t1 - t0
                for name in names:
                    scene.remove(name)
            rows = template.sample(n * len(HORIZONS), replace=True, random_state=cycle)
            t0 = time.perf_counter()
            qs = {k: m.predict_quantiles(rows, taus) for k, m in learners.items()}
            t1 = time.perf_counter()
            tt = np.zeros(len(rows), dtype=int)
            for k, aci in acis.items():
                aci.transform_stream(qs[k], np.zeros(len(rows)), tt, h=1)
            t2 = time.perf_counter()
            wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
            if cycle == 0:
                continue
            times["raytrace"].append(1000 * t_rt)
            times["features"].append(1000 * t_feat)
            times["learner"].append(1000 * (t1 - t0))
            times["calibration"].append(1000 * (t2 - t1))
            times["total"].append(1000 * (t_rt + t_feat + (t2 - t0)))
            cpu_ratio.append(cpu / wall)
        res = {
            "n_cars": n,
            **summarize(times),
            "cpu_over_wall": float(np.median(cpu_ratio)),
            "peak_memory_mb": peak_memory_mb(),
        }
        print(json.dumps(res))
        results.append(res)
    ok = [r["n_cars"] for r in results if r["meets_deadline"]]
    summary = {
        "results": results,
        "max_cars_within_1s": max(ok) if ok else 0,
        "machine": os.uname().machine,
        "cpu_count": os.cpu_count(),
    }
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"largest fleet within the 1 s cycle: {summary['max_cars_within_1s']} cars")


if __name__ == "__main__":
    main()
