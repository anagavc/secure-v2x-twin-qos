"""A twin-aware position attacker (security paper, experiment N2).

The attacks S1 and S2 shift a car's reported position in a random direction. An attacker who
knows that the twin compares the gain it predicts at the reported position with the gain the
car measures (check D2) can instead choose the direction of the shift so that the two agree,
while the reported position is still 25 m (S1) or up to 30 m (S2) away from the true one.

Unlike the "consistent" attacker of the round-2 analysis, this attacker does not forge its
measured gain: the measurement is the true one, so feeding D2 with the network's own uplink
measurement does not help. The attacker needs a map of gains, for which we give it a
*wardriving database*: the true positions and the gains measured there by the cars of other
simulator runs (the reference world's Sionna log joined with the FlowMonitor positions). It
does not see the twin's own ray tracing or the run it attacks.

For every attack episode (same schedule as S1 and S2, so the same cars, times and duration)
``choose_angles`` tries ``n_angles`` directions and keeps the one whose shifted track, looked up
in the database, best matches what the car really measures:

- ``mode="serving"``: the strongest gain in the database at the shifted position against the
  car's measured serving-cell gain, which is what D2 compares;
- ``mode="all"``: the gain of every base station at the shifted position against the car's
  measured gain of the same base station, which is what the multi-cell check D2m compares.

A direction is only eligible if the database covers at least ``min_coverage`` of the episode's
seconds within ``radius_m`` of the shifted position; if none is, the episode keeps its random
direction and is marked ``fallback`` in the output.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from qostwin.sim.attacks import AttackEpisode

MODES = ("serving", "all")


@dataclass
class GainDatabase:
    """Positions (n, 2) and gains per base station (n, n_bs, NaN where no path)."""

    xy: np.ndarray
    gains: np.ndarray
    bs_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        self.xy = np.asarray(self.xy, float)
        self.gains = np.asarray(self.gains, float)
        if self.gains.shape != (len(self.xy), len(self.bs_ids)):
            raise ValueError("gains must have shape (n positions, n base stations)")
        self._tree = cKDTree(self.xy)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> GainDatabase:
        """From long rows ``x, y, bs_id, gain_db`` (one row per position and base station)."""
        # groupby, not pivot_table(dropna=False): that builds every (x, y) combination, about
        # 2e9 rows for a real wardriving database.
        wide = frame.groupby(["x", "y", "bs_id"])["gain_db"].mean().unstack("bs_id")
        wide = wide.reset_index()
        bs = tuple(sorted(c for c in wide.columns if c not in ("x", "y")))
        return cls(wide[["x", "y"]].to_numpy(float), wide[list(bs)].to_numpy(float), bs)

    def lookup(self, xy: np.ndarray, radius_m: float) -> np.ndarray:
        """Mean gain per base station of the database points within ``radius_m`` of each
        position; shape (len(xy), n_bs), all NaN where no point is that close."""
        xy = np.atleast_2d(np.asarray(xy, float))
        out = np.full((len(xy), len(self.bs_ids)), np.nan)
        for i, idx in enumerate(self._tree.query_ball_point(xy, r=radius_m)):
            if idx:
                g = self.gains[idx]
                with np.errstate(all="ignore"):
                    # a base station counts as "no path" only if no nearby point has one
                    ok = np.isfinite(g).any(axis=0)
                    out[i, ok] = np.nanmean(g[:, ok], axis=0)
        return out


def mismatch(
    looked_up: np.ndarray, measured: np.ndarray, mode: str, no_path_db: float
) -> tuple[float, float]:
    """Mean squared gain mismatch (dB^2) over seconds, and the share of covered seconds.

    ``looked_up`` and ``measured``: (seconds, n_bs) gains, NaN = no path. A second counts as
    covered when the database has any point near the shifted position (some finite gain). No
    path is compared as the gain ``no_path_db``, so that a path where the car measures none
    (or the reverse) is a large mismatch, as it is for the twin's checks.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    covered = np.isfinite(looked_up).any(axis=1)
    if not covered.any():
        return np.inf, 0.0
    a = np.where(np.isfinite(looked_up), looked_up, no_path_db)[covered]
    b = np.where(np.isfinite(measured), measured, no_path_db)[covered]
    if mode == "serving":
        err = a.max(axis=1) - b[:, 0]  # measured: column 0 holds the serving-cell gain
    else:
        err = (a - b).ravel()
    return float(np.mean(err**2)), float(covered.mean())


def choose_angles(
    episodes: Sequence[AttackEpisode],
    true_track: pd.DataFrame,
    measured: pd.DataFrame,
    db: GainDatabase,
    mode: str,
    n_angles: int = 72,
    radius_m: float = 3.0,
    min_coverage: float = 0.5,
    no_path_db: float = -160.0,
) -> tuple[list[AttackEpisode], pd.DataFrame]:
    """Episodes with the direction that best hides the shift from the gain checks.

    ``true_track``: ``car_id, t, x, y`` (true positions). ``measured``: per ``car_id, t`` the
    gains the car really measures: column ``serving`` (mode "serving") or one column per base
    station id of ``db`` (mode "all"), NaN = no path. Returns the new episodes and one row per
    episode with the chosen angle, its mismatch, coverage and whether it fell back.
    """
    cols = ["serving"] if mode == "serving" else list(db.bs_ids)
    track = true_track.set_index(["car_id", "t"])[["x", "y"]]
    meas = measured.set_index(["car_id", "t"])[cols]
    angles = np.arange(n_angles) * 360.0 / n_angles
    new, rows = [], []
    for ep in episodes:
        t = np.arange(ep.start, ep.start + ep.duration_s)
        keys = pd.MultiIndex.from_arrays([[ep.car_id] * len(t), t])
        have = keys.isin(track.index)
        t, keys = t[have], keys[have]
        best = (np.inf, 0.0, ep.angle_deg)
        if len(t):
            xy = track.loc[keys].to_numpy(float)
            m = meas.reindex(keys).to_numpy(float)
            for ang in angles:
                shifted = xy + replace(ep, angle_deg=float(ang)).shift(t)
                err, cov = mismatch(db.lookup(shifted, radius_m), m, mode, no_path_db)
                if cov >= min_coverage and err < best[0]:
                    best = (err, cov, float(ang))
        fell_back = not np.isfinite(best[0])
        new.append(replace(ep, angle_deg=best[2]))
        rows.append(
            {
                "car_id": ep.car_id,
                "start": ep.start,
                "angle_deg": best[2],
                "random_angle_deg": ep.angle_deg,
                "mismatch_db2": best[0],
                "coverage": best[1],
                "fallback": fell_back,
            }
        )
    return new, pd.DataFrame(rows)


def apply_angles(episodes: Sequence[AttackEpisode], angles: pd.DataFrame) -> list[AttackEpisode]:
    """Episodes with the angles of ``angles`` (``car_id, start, angle_deg``) where it has one."""
    lut = {(str(r.car_id), int(r.start)): float(r.angle_deg) for r in angles.itertuples()}
    missing = [(e.car_id, e.start) for e in episodes if (e.car_id, e.start) not in lut]
    if missing:
        raise ValueError(f"no angle for episodes {missing[:3]} (schedules differ?)")
    return [replace(e, angle_deg=lut[(e.car_id, e.start)]) for e in episodes]
