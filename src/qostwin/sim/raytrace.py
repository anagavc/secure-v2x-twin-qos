"""Pure helpers for the offline twin ray tracer (``scripts/data/twin_raytrace.py``).

They mirror how ns3-rt-mobility's Sionna server (``src/sionna/sionna_server_script.py``) turns
a Sionna ``Paths`` object into the quantities it logs, so the twin log and the Source A Sionna
log are comparable:

- path gain: ``10 log10 |sum of the complex path coefficients|^2`` per (transmitter, receiver);
  the server logs ``-300`` dB when no path is found (``get_path_loss``);
- line of sight: true if any valid path of the pair has interaction type 0 (``match_rays_to_devs``).

No Sionna import here, so the tests run without it.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from qostwin.data.source_a import NO_PATH_DB

SOLVE_KEYS = ["run_id", "t", "h", "sample"]
MIN_MOVE_M = 0.5


def path_gain_db(a_real: np.ndarray, a_imag: np.ndarray) -> np.ndarray:
    """Path gain in dB per (rx, tx) from coefficients of shape (rx, tx, paths).

    Coherent sum over paths, as in the server; ``NO_PATH_DB`` where the sum is zero.
    """
    total = np.abs((np.asarray(a_real) + 1j * np.asarray(a_imag)).sum(axis=-1)) ** 2
    with np.errstate(divide="ignore"):
        gain = 10.0 * np.log10(total)
    return np.where(total > 0, gain, NO_PATH_DB)


def los_flags(interactions: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Line of sight per (rx, tx).

    ``interactions`` has shape (depth, rx, tx, paths) with type codes (0 = none, i.e. the
    direct path); ``valid`` has shape (rx, tx, paths).
    """
    inter = np.moveaxis(np.asarray(interactions), 0, -1)  # (rx, tx, paths, depth)
    direct = (inter == 0).any(axis=-1)
    return (direct & np.asarray(valid, bool)).any(axis=-1)


def iter_solves(queries: pd.DataFrame) -> Iterator[tuple[tuple, pd.DataFrame]]:
    """One group of queries per ray-tracing solve: all cars of one (run, t, h, sample).

    Groups come in (run, t, h, sample) order, cars sorted by id within a group.
    """
    for key, group in queries.groupby(SOLVE_KEYS, sort=True):
        yield key, group.sort_values("car_id")


def solve_rows(
    group: pd.DataFrame,
    bs_ids: list[str],
    gain_db: np.ndarray,
    los: np.ndarray,
    solve_ms: float,
) -> pd.DataFrame:
    """Twin-log rows for one solve: every query of ``group`` times every base station.

    ``gain_db`` and ``los`` have shape (cars, base stations) in the order of ``group`` and
    ``bs_ids``. The solve time is split evenly over the rows, so summing ``rt_time_ms`` over a
    query gives its share of the cost and summing over all rows gives the total.
    """
    n_car, n_bs = len(group), len(bs_ids)
    if gain_db.shape != (n_car, n_bs) or los.shape != (n_car, n_bs):
        raise ValueError("gain_db and los must have shape (cars, base stations)")
    rep = group.loc[group.index.repeat(n_bs)].reset_index(drop=True)
    rep["bs_id"] = np.tile(bs_ids, n_car)
    rep["gain_rt_db"] = gain_db.reshape(-1)
    rep["los"] = los.reshape(-1).astype(bool)
    rep["rt_time_ms"] = solve_ms / (n_car * n_bs)
    return rep


def forecast_heading(forecasts: pd.DataFrame, tracks: pd.DataFrame) -> pd.Series:
    """Heading (degrees, atan2 convention as in ns-3) for each forecast row.

    The direction from the car's observed position at t to its forecast position at t + h. If
    the forecast moves less than ``MIN_MOVE_M``, the direction of the last observed move (from
    the previous observed second to t) is used instead, and 0 if there is none. Only what the
    twin knows at t is used. ``tracks`` has columns ``car_id, t, x, y`` (the observed, possibly
    noisy positions).
    """
    obs = tracks[["car_id", "t", "x", "y"]].sort_values(["car_id", "t"])
    prev = obs.groupby("car_id")[["x", "y"]].shift(1)
    obs = obs.assign(
        prev_heading=np.degrees(np.arctan2(obs["y"] - prev["y"], obs["x"] - prev["x"]))
    )
    moved = np.hypot(obs["x"] - prev["x"], obs["y"] - prev["y"]) >= MIN_MOVE_M
    obs.loc[~moved, "prev_heading"] = np.nan
    obs["prev_heading"] = obs.groupby("car_id")["prev_heading"].ffill()
    m = forecasts[["car_id", "t", "x_hat", "y_hat"]].merge(
        obs.rename(columns={"x": "x_t", "y": "y_t"}), on=["car_id", "t"], how="left"
    )
    dx, dy = m["x_hat"] - m["x_t"], m["y_hat"] - m["y_t"]
    heading = np.degrees(np.arctan2(dy, dx))
    heading = heading.where(np.hypot(dx, dy) >= MIN_MOVE_M, m["prev_heading"])
    return pd.Series(heading.fillna(0.0).to_numpy(), index=forecasts.index, name="heading_deg")


def parse_base_stations(spec: str) -> dict[str, tuple[float, float, float]]:
    """Base stations from ``"x,y,z;x,y,z;..."`` (metres), named ``enb1, enb2, ...`` in order.

    Same format and naming as the pilot's ``--enbPositions`` option, so the twin's ``bs_id``
    match the Sionna log of the run.
    """
    sites = {}
    for i, site in enumerate(s for s in spec.split(";") if s.strip()):
        parts = site.split(",")
        if len(parts) != 3:
            raise ValueError(f"base station {i + 1}: expected x,y,z, got {site!r}")
        x, y, z = (float(p) for p in parts)
        sites[f"enb{i + 1}"] = (x, y, z)
    if not sites:
        raise ValueError("no base stations given")
    return sites


def moved_vertices(
    vertices: np.ndarray, cur_yaw: float, new_position: np.ndarray, new_yaw: float
) -> np.ndarray:
    """Vertices of a mesh moved to ``new_position`` and turned to ``new_yaw`` (radians, about z).

    Same result as Sionna's ``SceneObject.position`` then ``.orientation`` setters for
    orientations (yaw, 0, 0): translate so the axis-aligned bounding-box centre is at
    ``new_position``, then rotate about that centre by ``new_yaw - cur_yaw``. Doing it in one
    step lets the ray tracer update the scene once per solve instead of twice per car.
    """
    v = np.asarray(vertices, float).reshape(-1, 3)
    centre = 0.5 * (v.min(axis=0) + v.max(axis=0))
    d = new_yaw - cur_yaw
    rot = np.array([[np.cos(d), -np.sin(d), 0.0], [np.sin(d), np.cos(d), 0.0], [0.0, 0.0, 1.0]])
    new_position = np.asarray(new_position, float)
    return (v - centre) @ rot.T + new_position
