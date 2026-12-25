"""Map matching of reported positions to the scenario's road segments.

The cars of Scenario A drive on straight road segments (``pilot_roads.json``, taken from
ns3-rt-mobility's ue-trajectory.cc). Map matching replaces each reported position by its
projection on a road segment, so the error across the road disappears and only the error along
the road remains, provided the right segment is chosen.

Segment choice: every segment within ``MARGIN_M`` of the nearest one is a candidate; among the
candidates, the one best aligned with the car's reported direction of travel (the displacement
of the reported track over the last ``HEADING_WINDOW_S`` seconds) wins. At a junction this
keeps a car on the road it is driving along instead of the closest cross street. When the car
has not moved enough to give a direction (less than ``MIN_MOVE_M``), the nearest segment wins.

All three constants are fixed in advance (not tuned on any data split).

Note: in the simulator the true positions lie exactly on the segment centre lines (one line per
road, no lanes), so map matching here is an upper bound on what it achieves on real roads,
where cars drive in lanes a few metres from the centre line.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROADS = Path(__file__).with_name("pilot_roads.json")
MARGIN_M = 5.0
HEADING_WINDOW_S = 3
MIN_MOVE_M = 2.0


def load_segments(path: Path = ROADS) -> np.ndarray:
    """Road segments as an (n, 4) array of x0, y0, x1, y1 (m)."""
    return np.asarray(json.loads(Path(path).read_text())["segments_x0_y0_x1_y1"], float)


def project(points: np.ndarray, segments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance of each point to each segment, shape (n_points, n_segments), and the
    projected points, shape (n_points, n_segments, 2)."""
    a, d = segments[:, :2], segments[:, 2:] - segments[:, :2]
    t = ((points[:, None, :] - a) * d).sum(-1) / (d * d).sum(-1)
    proj = a + np.clip(t, 0.0, 1.0)[..., None] * d
    return np.linalg.norm(points[:, None, :] - proj, axis=-1), proj


def match_points(points: np.ndarray, motion: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Snap ``points`` (n, 2) to the road; ``motion`` (n, 2) is each point's direction of travel
    (any length; rows shorter than ``MIN_MOVE_M`` give no direction)."""
    dist, proj = project(points, segments)
    d = segments[:, 2:] - segments[:, :2]
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    m = np.linalg.norm(motion, axis=1)
    align = np.abs(motion @ u.T) / np.maximum(m, 1e-9)[:, None]  # |cos| of the angle
    cand = dist <= dist.min(1, keepdims=True) + MARGIN_M
    score = np.where(cand, align, -1.0)
    best = np.where(m >= MIN_MOVE_M, score.argmax(1), dist.argmin(1))
    return proj[np.arange(len(points)), best]


def map_match(tracks: pd.DataFrame, segments: np.ndarray | None = None) -> pd.DataFrame:
    """Copy of ``tracks`` (car_id, t, x, y, ...) with x, y snapped to the road segments.

    Uses only each car's reported positions up to the current second (causal)."""
    seg = load_segments() if segments is None else segments
    out = tracks.sort_values(["car_id", "t"]).copy()
    xy = out[["x", "y"]].to_numpy(float)
    prev = out.groupby("car_id")[["x", "y"]].shift(HEADING_WINDOW_S)
    prev = prev.fillna(out.groupby("car_id")[["x", "y"]].transform("first"))
    snapped = match_points(xy, xy - prev.to_numpy(float), seg)
    out[["x", "y"]] = snapped
    return out.loc[tracks.index]
