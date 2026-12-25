"""qostwin.sim.mapmatch: snapping reported positions to road segments."""

import numpy as np
import pandas as pd

from qostwin.sim.mapmatch import load_segments, map_match, match_points

CROSS = np.array([[-100.0, 0.0, 100.0, 0.0], [0.0, -100.0, 0.0, 100.0]])  # x road and y road


def test_snaps_to_nearest_road_away_from_junction():
    p = np.array([[50.0, 3.0], [-2.5, -60.0]])
    out = match_points(p, np.zeros_like(p), CROSS)
    np.testing.assert_allclose(out, [[50.0, 0.0], [0.0, -60.0]])


def test_heading_breaks_ties_at_a_junction():
    # 3 m from both roads near the crossing: driving along y keeps the car on the y road
    p = np.array([[3.0, 2.0]])
    out = match_points(p, np.array([[0.0, 10.0]]), CROSS)
    np.testing.assert_allclose(out, [[0.0, 2.0]])
    out = match_points(p, np.array([[10.0, 0.0]]), CROSS)
    np.testing.assert_allclose(out, [[3.0, 0.0]])


def test_map_match_is_causal_and_keeps_rows():
    tr = pd.DataFrame(
        {
            "car_id": ["a"] * 5,
            "t": range(5),
            "x": [3.0] * 5,
            "y": [-8.0, -4.0, 0.0, 4.0, 8.0],
            "attacked": False,
        }  # fmt: skip
    )
    out = map_match(tr, CROSS)
    assert list(out.columns) == list(tr.columns) and len(out) == 5
    np.testing.assert_allclose(out["x"], 0.0)  # driving along y: stays on the y road
    np.testing.assert_allclose(out["y"], tr["y"])


def test_pilot_roads_file():
    seg = load_segments()
    assert seg.shape == (16, 4)
    assert np.all(np.abs(seg) <= 300)
