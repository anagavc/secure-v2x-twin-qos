"""Ray-trace twin queries offline with Sionna RT and write the twin log (PRD milestone M4).

Reads a queries Parquet from ``make_twin_queries.py`` (columns ``QUERY_COLUMNS``). For every
(run, t, h, sample) it places all queried cars at their forecast positions in one Sionna scene,
solves the paths once (as ns3-rt-mobility does in batched mode) and writes, for every car and
base station, the path gain and line of sight (columns ``TWIN_LOG_COLUMNS``).

The radio settings default to those of the Source A runs. They are the server options passed by
``runs-scenario-a/run_scenario_a.sh`` (``--frequency=3.5e9 --bw=20e6 --max-depth=3
--samples-per-src=100000 --max-num-paths-per-src=100000``), and the fixed choices inside
``sionna_server_script.py``:
- 1x1 isotropic V-polarised arrays;
- the receiver 1.5 m above the car position, with cars at z = 1.5 m as in the ns-3 waypoints;
- the car meshes ``car_<n>`` moved to the car position and turned to its heading;
- LoS, specular reflection and refraction on, diffuse reflection off, synthetic array, seed 42;
- no diffraction (Sionna 1.2 default).
The base stations are the pilot's three sites (``pilot-sionna-example.cc``) unless ``--bs`` gives
others, in the format of the pilot's ``--enbPositions`` option.

A twin whose model of the city is wrong (reviewer comment 1: a gap between twin and world):
``--permittivity-scale`` and ``--conductivity-scale`` multiply the relative permittivity and the
conductivity of every radio material in the twin's scene, and ``--tx-pattern tr38901`` gives the
twin's base stations a directional 3GPP antenna pattern instead of the world's isotropic one.
The reference world is untouched; only the twin's channel changes.

Cars are moved only if they have a query; other car meshes stay where the scene puts them.
Headings come from a ``heading_deg`` column if the queries have one, else 0.

    python scripts/data/twin_raytrace.py --queries q.parquet --scene <munich.xml> --out log.parquet
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qostwin.sim.raytrace import (
    iter_solves,
    los_flags,
    moved_vertices,
    parse_base_stations,
    path_gain_db,
    solve_rows,
)
from qostwin.sim.twin_log import QUERY_COLUMNS, TWIN_LOG_COLUMNS, validate_twin_log

CAR_Z = 1.5
ANTENNA_DZ = 1.5
BASE_STATIONS = {
    "enb1": (75.0, -3.0, 29.0),
    "enb2": (-75.0, -110.0, 29.0),
    "enb3": (230.0, -190.0, 30.0),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True, help="Sionna scene XML (munich.xml)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-seconds",
        type=int,
        default=None,
        help="only decision seconds t < min(t) + this (for testing)",
    )
    parser.add_argument("--frequency", type=float, default=3.5e9)
    parser.add_argument("--bandwidth", type=float, default=20e6)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--samples-per-src", type=int, default=100_000)
    parser.add_argument("--max-num-paths-per-src", type=int, default=100_000)
    parser.add_argument(
        "--bs", default=None, help='base stations "x,y,z;x,y,z;..." (default: the pilot sites)'
    )
    parser.add_argument("--fidelity", default=None, help="overrides the queries' fidelity label")
    parser.add_argument("--permittivity-scale", type=float, default=1.0)
    parser.add_argument("--conductivity-scale", type=float, default=1.0)
    parser.add_argument("--tx-pattern", choices=("iso", "tr38901"), default="iso")
    parser.add_argument(
        "--only-t-from", type=int, default=None, help="only decision seconds t >= this"
    )
    args = parser.parse_args()

    os.environ.setdefault("DRJIT_LIBLLVM_PATH", "/opt/homebrew/opt/llvm/lib/libLLVM.dylib")
    from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene

    queries = pd.read_parquet(args.queries)
    missing = set(QUERY_COLUMNS) - set(queries.columns)
    if missing:
        raise SystemExit(f"{args.queries}: missing query columns {sorted(missing)}")
    if args.max_seconds is not None:
        queries = queries[queries["t"] < queries["t"].min() + args.max_seconds]
    if args.only_t_from is not None:
        queries = queries[queries["t"] >= args.only_t_from]
    if args.fidelity is not None:
        queries = queries.assign(fidelity=args.fidelity)

    scene = load_scene(str(args.scene), merge_shapes_exclude_regex="car")
    scene.frequency = args.frequency
    scene.bandwidth = args.bandwidth
    array = PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=2.5,
        horizontal_spacing=2.5,
        pattern="iso",
        polarization="V",
    )
    scene.rx_array = array
    scene.tx_array = PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=2.5,
        horizontal_spacing=2.5,
        pattern=args.tx_pattern,
        polarization="V",
    )
    scale_materials(scene, args.permittivity_scale, args.conductivity_scale)
    base_stations = parse_base_stations(args.bs) if args.bs else BASE_STATIONS
    bs_ids = list(base_stations)
    for bs, pos in base_stations.items():
        scene.add(Transmitter(f"{bs}_tx", position=list(pos), orientation=[0, 0, 0]))
    solver = PathSolver()

    rows, times = [], []
    receivers: list[str] = []
    for _key, group in iter_solves(queries):
        for name in receivers:
            scene.remove(name)
        receivers = []
        heading = group["heading_deg"] if "heading_deg" in group else pd.Series(0.0, group.index)
        moves = []
        for (_, q), yaw in zip(group.iterrows(), heading, strict=True):
            n = int(str(q["car_id"]).removeprefix("car"))
            car = scene.get(f"car_{n}")
            if car is not None:
                moves.append((car, [float(q["x_hat"]), float(q["y_hat"]), CAR_Z], float(yaw)))
            name = f"{q['car_id']}_rx"
            rx_pos = [float(q["x_hat"]), float(q["y_hat"]), CAR_Z + ANTENNA_DZ]
            scene.add(Receiver(name, position=rx_pos, orientation=[0, 0, 0]))
            receivers.append(name)
        move_cars(scene, moves)
        t0 = time.perf_counter()
        paths = solver(
            scene=scene,
            max_depth=args.max_depth,
            max_num_paths_per_src=args.max_num_paths_per_src,
            samples_per_src=args.samples_per_src,
            los=True,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=True,
            synthetic_array=True,
            seed=42,
        )
        a_real, a_imag = paths.a  # (rx, rx_ant, tx, tx_ant, paths)
        gain = path_gain_db(a_real.numpy()[:, 0, :, 0, :], a_imag.numpy()[:, 0, :, 0, :])
        los = los_flags(paths.interactions.numpy(), paths.valid.numpy())
        solve_ms = (time.perf_counter() - t0) * 1000
        times.append(solve_ms)
        rows.append(solve_rows(group, bs_ids, gain, los, solve_ms))

    log = validate_twin_log(pd.concat(rows, ignore_index=True)[list(TWIN_LOG_COLUMNS)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log.to_parquet(args.out, index=False)
    t = np.array(times)
    print(f"{len(t)} solves, {len(log)} rows -> {args.out}")
    print(
        f"ray tracing per solve: mean {t.mean():.0f} ms, median {np.median(t):.0f} ms, "
        f"first {t[0]:.0f} ms (includes JIT), total {t.sum() / 1000:.1f} s"
    )


def scale_materials(scene, permittivity: float, conductivity: float) -> None:
    """Multiply the permittivity and conductivity of every radio material of the scene.

    Used to give the twin a deliberately wrong model of the building materials. Sionna's ITU
    materials compute both from the frequency, so the scaled values are set explicitly.
    """
    if permittivity == 1.0 and conductivity == 1.0:
        return
    for name, mat in scene.radio_materials.items():
        # Sionna 1.x returns Dr.Jit arrays of width 1, which float() does not accept.
        eps = float(np.asarray(mat.relative_permittivity).ravel()[0])
        sigma = float(np.asarray(mat.conductivity).ravel()[0])
        try:
            mat.relative_permittivity = eps * permittivity
            mat.conductivity = sigma * conductivity
        except AttributeError as err:  # read-only on some material classes
            raise SystemExit(f"cannot change radio material {name!r}: {err}") from err
        print(f"material {name}: eps {eps:.2f} -> {eps * permittivity:.2f}, ", end="")
        print(f"sigma {sigma:.3f} -> {sigma * conductivity:.3f} S/m")


def move_cars(scene, moves) -> None:
    """Move and turn car meshes, then update the Mitsuba scene once.

    ``moves`` holds (scene object, position [x, y, z], heading in degrees). Equivalent to setting
    each object's ``position`` and ``orientation`` (see ``moved_vertices``), which would rebuild
    the scene twice per car.
    """
    if not moves:
        return
    import drjit as dr
    import mitsuba as mi

    params = scene.mi_scene_params
    for obj, pos, yaw_deg in moves:
        key = obj._mi_mesh.id() + ".vertex_positions"
        verts = np.array(params[key], dtype=np.float64)
        cur_yaw = float(obj.orientation.x[0]) if dr.width(obj.orientation.x) else 0.0
        new = moved_vertices(verts, cur_yaw, np.array(pos), np.deg2rad(yaw_deg))
        params[key] = mi.Float(new.astype(np.float32).ravel())
        obj._orientation = mi.Point3f(float(np.deg2rad(yaw_deg)), 0.0, 0.0)
    params.update()
    scene.scene_geometry_updated()


if __name__ == "__main__":
    main()
