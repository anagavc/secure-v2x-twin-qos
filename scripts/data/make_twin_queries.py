"""Write the twin's ray-tracing queries for one Source A run (PRD milestone M4).

Reads the car trajectories from a FlowMonitor CSV, optionally adds position noise of standard
deviation ``--sigma-p`` metres (what the twin observes), forecasts each car's position at
t + h - ``--lag-s`` with ``--forecaster`` (the scene ns3-rt-mobility uses for the target window
(t + h - 1, t + h]; h = 1 with lag 1 is the filtered position at t), and writes one query
row per (car, t, h[, sample]) for the offline ray tracer. With ``--samples N`` (Kalman only)
it draws N positions per forecast from the forecast covariance, for trajectory-uncertainty
propagation; use ``--every`` to thin seconds.

    python scripts/data/make_twin_queries.py --flowmonitor <run>.csv --run-id scenA-seed1 \\
        --forecaster kalman --sigma-p 1.0 --out data/twin/scenA-seed1_kalman_s1.0.parquet

Error models other than independent Gaussian noise: ``--error-kind bias|ar1|student|gnss|gnss_odo``.
With ``--map-match`` the reported track (after error and attacks) is snapped to the scenario's
road segments (qostwin.sim.mapmatch) before the forecaster, the D1 NIS and ``x_rep, y_rep``.

With ``--attack-angles`` the episodes keep their schedule but take the directions chosen by
``mimic_angles.py`` (the twin-aware attacker of experiment N2).

Position attacks (security experiments): ``--attack offset|drag`` falsifies the reported track
of ``--attack-cars`` cars in episodes of ``--attack-duration`` seconds from the start of the test
block (``--test-from-frac``, the last 20% of the run by default), shifted by
``--attack-magnitude`` metres (offset) or pulled away at ``--attack-speed`` m/s (drag). Only
decision seconds from the test block on are queried (``--only-test``), since the models are
trained on clean data. Next to ``--out`` the script writes ``<out>_attack.parquet`` with, per
(car, t), the ground truth ``attacked``, the Kalman NIS of the reported position (detector D1)
and the reported position ``x_rep, y_rep``; ``attach_twin.py --attack-log`` adds the first two
to the horizon dataset as ``atk_*`` columns, which are never model inputs, and with
``--reported-positions`` replaces the learner's current-position features ``now_x, now_y`` by
the reported position, so that position error and attacks reach every input that depends on
the reported position, not only the twin.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qostwin.data.horizon import HORIZONS
from qostwin.data.source_a import load_flowmonitor
from qostwin.security.detect import kalman_nis
from qostwin.sim.attacks import apply_position_attacks, schedule_attacks
from qostwin.sim.forecaster import ConstantVelocity, KalmanCV, forecast_lagged
from qostwin.sim.mapmatch import map_match
from qostwin.sim.mimic import apply_angles
from qostwin.sim.noise import ERROR_KINDS, add_position_error, sample_positions
from qostwin.sim.raytrace import forecast_heading
from qostwin.sim.twin_log import make_queries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flowmonitor", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--forecaster", choices=("cv", "kalman"), default="kalman")
    parser.add_argument("--sigma-p", type=float, default=0.0)
    parser.add_argument("--fidelity", default="medium", help="label only; set by the ray tracer")
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--every", type=int, default=1, help="keep every n-th decision second")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--lag-s",
        type=int,
        default=1,
        help="channel lag of the simulator: the window ending at t+h uses the scene at t+h-lag",
    )
    parser.add_argument("--error-kind", choices=ERROR_KINDS, default="gaussian")
    parser.add_argument("--attack", choices=("none", "offset", "drag"), default="none")
    parser.add_argument("--attack-cars", type=int, default=2)
    parser.add_argument("--attack-duration", type=int, default=30)
    parser.add_argument("--attack-gap", type=int, default=20)
    parser.add_argument("--attack-magnitude", type=float, default=25.0)
    parser.add_argument("--attack-speed", type=float, default=1.0)
    parser.add_argument(
        "--attack-coordinated",
        action="store_true",
        help="attack all chosen cars at the same times and in the same direction",
    )
    parser.add_argument(
        "--attack-angles",
        type=Path,
        default=None,
        help="per-episode directions (car_id, start, angle_deg) from mimic_angles.py",
    )
    parser.add_argument(
        "--map-match", action="store_true", help="snap reported positions to the road segments"
    )
    parser.add_argument("--test-from-frac", type=float, default=0.8)
    parser.add_argument(
        "--only-test", action="store_true", help="query only decision seconds of the test block"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    fm = load_flowmonitor(args.flowmonitor.expanduser())
    tracks = add_position_error(
        fm[["car_id", "t", "x", "y"]], args.error_kind, args.sigma_p, seed=args.seed
    )
    t_min, t_max = int(tracks["t"].min()), int(tracks["t"].max())
    t_test = t_min + int(np.floor(args.test_from_frac * (t_max - t_min + 1)))
    if args.attack != "none":
        episodes = schedule_attacks(
            sorted(tracks["car_id"].unique()),
            t_test,
            t_max,
            args.attack,
            n_cars=args.attack_cars,
            duration_s=args.attack_duration,
            magnitude_m=args.attack_magnitude,
            speed_mps=args.attack_speed,
            gap_s=args.attack_gap,
            seed=args.seed,
            coordinated=args.attack_coordinated,
        )
        if args.attack_angles is not None:  # twin-aware attacker (N2): chosen directions
            episodes = apply_angles(episodes, pd.read_parquet(args.attack_angles.expanduser()))
        tracks = apply_position_attacks(tracks, episodes)
        print(f"{len(episodes)} attack episodes on {len({e.car_id for e in episodes})} cars")
    else:
        tracks = tracks.assign(attacked=False)
    if args.map_match:
        tracks = map_match(tracks)
    nis = kalman_nis(tracks, KalmanCV(pos_std=max(args.sigma_p, 0.5)))
    # The reported positions (with error and attack) are also what the learner sees as its
    # current-position features: attach_twin.py --reported-positions puts them in now_x, now_y.
    side = tracks[["car_id", "t", "attacked", "x", "y"]].rename(
        columns={"x": "x_rep", "y": "y_rep"}
    )
    side = side.merge(nis, on=["car_id", "t"], how="left")
    side = side.assign(run_id=args.run_id)
    tracks = tracks.drop(columns="attacked")
    if args.forecaster == "cv":
        if args.samples:
            raise SystemExit("--samples needs --forecaster kalman (it has a covariance)")
        fc = forecast_lagged(tracks, ConstantVelocity(), HORIZONS, args.lag_s)
    else:
        kalman = KalmanCV(pos_std=max(args.sigma_p, 0.5))
        fc = forecast_lagged(tracks, _WithCov(kalman), HORIZONS, args.lag_s)
    fc = fc[fc["t"] % args.every == 0]
    if args.only_test:
        fc = fc[fc["t"] >= t_test - 1]  # from one second before, for the D2 residual at t_test
    if args.samples:
        fc = sample_positions(fc, args.samples, seed=args.seed)
    if "sample" not in fc.columns:
        fc = fc.assign(sample=0)
    fc = fc.assign(heading_deg=forecast_heading(fc, tracks))
    queries = make_queries(fc, args.run_id, args.forecaster, args.sigma_p, args.fidelity)
    # heading_deg is an extra column (not in QUERY_COLUMNS): the ray tracer turns the car mesh.
    queries = queries.merge(
        fc[["car_id", "t", "h", "sample", "heading_deg"]], on=["car_id", "t", "h", "sample"]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    queries.to_parquet(args.out, index=False)
    print(f"wrote {len(queries)} queries to {args.out}")
    side_path = args.out.with_name(args.out.stem + "_attack.parquet")
    side.to_parquet(side_path, index=False)
    print(f"wrote attack ground truth and NIS to {side_path}")


class _WithCov:
    """Adapter so ``forecast_all`` keeps the Kalman forecast covariance."""

    def __init__(self, kalman: KalmanCV):
        self.kalman = kalman

    def forecast(self, track, horizons):
        return self.kalman.forecast(track, horizons, with_cov=True)


if __name__ == "__main__":
    main()
