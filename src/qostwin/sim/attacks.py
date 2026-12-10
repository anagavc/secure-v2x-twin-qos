"""Position attacks on the twin's input (paper: threat model, attacks S1 and S2).

The twin places each car where the car says it is (its periodic position reports, for example
cooperative awareness messages). An attacker who controls a car's GNSS receiver or its on-board
unit can falsify these reports. Two attacks are modelled, both acting on the reported track
only; the reference world (the true positions and the true QoS) is unchanged:

- ``offset`` (S1, sudden spoofing): from ``start`` the reported position jumps by
  ``magnitude_m`` metres in direction ``angle_deg`` and stays shifted for ``duration_s``;
- ``drag`` (S2, slow pull-off): the shift grows by ``speed_mps`` metres per second from zero,
  so that the reported speed stays plausible, as in GNSS spoofing attacks that capture the
  receiver and then pull it away.

``schedule_attacks`` draws a reproducible set of attack episodes in a time range (the test
block), and ``apply_position_attacks`` returns the attacked track with a boolean ``attacked``
column, the ground truth for detection metrics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

KINDS = ("offset", "drag")


@dataclass(frozen=True)
class AttackEpisode:
    """One attack on one car's reported positions."""

    car_id: str
    kind: str
    start: int  # first attacked second
    duration_s: int
    angle_deg: float
    magnitude_m: float = 0.0  # offset size (offset)
    speed_mps: float = 0.0  # growth of the shift per second (drag)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}")
        if self.duration_s < 1:
            raise ValueError("duration_s must be >= 1")

    def shift(self, t: np.ndarray) -> np.ndarray:
        """Shift (metres, shape (len(t), 2)) added to the reported position at seconds ``t``."""
        t = np.asarray(t, float)
        on = (t >= self.start) & (t < self.start + self.duration_s)
        if self.kind == "offset":
            size = np.where(on, self.magnitude_m, 0.0)
        else:  # drag: 1 x speed in the first attacked second, growing linearly
            size = np.where(on, self.speed_mps * (t - self.start + 1), 0.0)
        a = np.deg2rad(self.angle_deg)
        return np.stack([size * np.cos(a), size * np.sin(a)], axis=1)

    def active(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t)
        return (t >= self.start) & (t < self.start + self.duration_s)


def apply_position_attacks(
    tracks: pd.DataFrame, episodes: Sequence[AttackEpisode], columns: tuple[str, str] = ("x", "y")
) -> pd.DataFrame:
    """Copy of ``tracks`` (``car_id, t, x, y``) with the episodes' shifts added.

    Adds a boolean column ``attacked``: True where an episode is active for that car.
    """
    out = tracks.copy()
    out["attacked"] = False
    xy = out[list(columns)].to_numpy(float, copy=True)
    for ep in episodes:
        rows = np.flatnonzero(out["car_id"].to_numpy() == ep.car_id)
        t = out["t"].to_numpy()[rows]
        xy[rows] += ep.shift(t)
        out.loc[out.index[rows[ep.active(t)]], "attacked"] = True
    out[columns[0]], out[columns[1]] = xy[:, 0], xy[:, 1]
    return out


def schedule_attacks(
    car_ids: Sequence[str],
    t_first: int,
    t_last: int,
    kind: str,
    n_cars: int = 2,
    duration_s: int = 30,
    magnitude_m: float = 25.0,
    speed_mps: float = 1.0,
    gap_s: int = 20,
    seed: int = 0,
    coordinated: bool = False,
) -> list[AttackEpisode]:
    """Attack episodes for ``n_cars`` cars chosen at random, between ``t_first`` and ``t_last``.

    Each chosen car gets back-to-back episodes of ``duration_s`` seconds separated by clean
    gaps of ``gap_s`` seconds, starting at a random offset, each in a random direction. The
    clean gaps keep the false-alarm rate measurable on the attacked cars as well.

    With ``coordinated`` all chosen cars are attacked at the same times and in the same
    direction, as by one spoofer that captures several receivers at once.
    """
    if t_last - t_first < duration_s:
        raise ValueError("the time range is shorter than one episode")
    rng = np.random.default_rng(seed)
    cars = rng.choice(np.asarray(sorted(car_ids)), size=min(n_cars, len(car_ids)), replace=False)
    episodes = []
    if coordinated:  # drawn only here, so that uncoordinated schedules stay as they were
        shared_start = t_first + int(rng.integers(0, gap_s + 1))
        shared_angles = rng.uniform(0, 360, size=(t_last - t_first) // (duration_s + gap_s) + 2)
    for car in cars:
        start = shared_start if coordinated else t_first + int(rng.integers(0, gap_s + 1))
        k = 0
        while start + duration_s <= t_last + 1:
            angle = shared_angles[k] if coordinated else float(rng.uniform(0, 360))
            k += 1
            episodes.append(
                AttackEpisode(
                    car_id=str(car),
                    kind=kind,
                    start=start,
                    duration_s=duration_s,
                    angle_deg=float(angle),
                    magnitude_m=magnitude_m,
                    speed_mps=speed_mps,
                )
            )
            start += duration_s + gap_s
    return episodes
