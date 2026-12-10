"""Tests for the pure helpers of the offline twin ray tracer."""

import numpy as np
import pandas as pd
import pytest

from qostwin.data.source_a import NO_PATH_DB
from qostwin.sim.raytrace import iter_solves, los_flags, path_gain_db, solve_rows
from qostwin.sim.twin_log import QUERY_COLUMNS, TWIN_LOG_COLUMNS, validate_twin_log


def test_path_gain_is_coherent_sum_and_no_path_is_minus_300():
    # rx=1, tx=2, paths=2: pair 0 has two paths 0.1 and 0.1j; pair 1 has none.
    a_real = np.array([[[0.1, 0.0], [0.0, 0.0]]])
    a_imag = np.array([[[0.0, 0.1], [0.0, 0.0]]])
    g = path_gain_db(a_real, a_imag)
    assert g.shape == (1, 2)
    assert g[0, 0] == pytest.approx(10 * np.log10(abs(0.1 + 0.1j) ** 2))
    assert g[0, 1] == NO_PATH_DB


def test_los_needs_a_valid_path_without_interactions():
    # depth=2, rx=1, tx=3, paths=2
    inter = np.ones((2, 1, 3, 2), int)
    inter[:, 0, 0, 1] = 0  # tx0 path1 is direct and valid
    inter[:, 0, 1, 0] = 0  # tx1 path0 is direct but invalid
    valid = np.array([[[True, True], [False, True], [True, True]]])
    assert los_flags(inter, valid).tolist() == [[True, False, False]]


def _queries():
    rows = []
    for t in (1, 2):
        for car in ("car5", "car4"):
            rows.append(
                dict(
                    run_id="r",
                    car_id=car,
                    t=t,
                    h=1,
                    sample=0,
                    x_hat=1.0,
                    y_hat=2.0,
                    forecaster="kalman",
                    sigma_p=0.0,
                    fidelity="medium",
                )
            )
    return pd.DataFrame(rows)[list(QUERY_COLUMNS)]


def test_iter_solves_groups_by_second_and_sorts_cars():
    groups = list(iter_solves(_queries()))
    assert [k[1] for k, _ in groups] == [1, 2]
    assert groups[0][1]["car_id"].tolist() == ["car4", "car5"]


def test_solve_rows_shape_time_split_and_valid_log():
    parts = []
    for _, g in iter_solves(_queries()):
        gain = np.array([[-80.0, NO_PATH_DB], [-90.0, -95.0]])
        los = np.array([[True, False], [False, False]])
        parts.append(solve_rows(g, ["enb1", "enb2"], gain, los, solve_ms=400.0))
    log = validate_twin_log(pd.concat(parts, ignore_index=True)[list(TWIN_LOG_COLUMNS)])
    assert len(log) == 8
    assert log["rt_time_ms"].sum() == pytest.approx(800.0)
    first = log[(log.t == 1) & (log.car_id == "car4")]
    assert first["bs_id"].tolist() == ["enb1", "enb2"]
    assert first["gain_rt_db"].tolist() == [-80.0, NO_PATH_DB]


def test_solve_rows_rejects_wrong_shapes():
    _, g = next(iter_solves(_queries()))
    with pytest.raises(ValueError):
        solve_rows(g, ["enb1"], np.zeros((2, 2)), np.zeros((2, 2), bool), 1.0)


def test_forecast_heading_uses_forecast_direction_then_last_move():
    from qostwin.sim.raytrace import forecast_heading

    tracks = pd.DataFrame(
        {"car_id": ["c"] * 3, "t": [1, 2, 3], "x": [0.0, 10.0, 10.0], "y": [0.0, 0.0, 0.1]}
    )
    fc = pd.DataFrame(
        {
            "car_id": ["c"] * 3,
            "t": [2, 3, 1],
            "h": [1, 1, 1],
            "x_hat": [10.0, 10.2, 0.0],  # north-east of (10,0); barely moves; no move, no history
            "y_hat": [10.0, 0.1, 0.0],
        }
    )
    hd = forecast_heading(fc, tracks)
    assert hd.iloc[0] == pytest.approx(90.0)  # from (10, 0) to (10, 10)
    assert hd.iloc[1] == pytest.approx(0.0)  # < 0.5 m: last move was (0,0) -> (10,0), east
    assert hd.iloc[2] == 0.0  # nothing known yet


def test_moved_vertices_translates_centre_and_rotates_about_it():
    from qostwin.sim.raytrace import moved_vertices

    # a 4 x 2 box centred at (1, 1, 0.5)
    v = np.array([[-1, 0, 0], [3, 0, 0], [3, 2, 0], [-1, 2, 1]], float)
    out = moved_vertices(
        v, cur_yaw=0.0, new_position=np.array([10.0, 20.0, 1.5]), new_yaw=np.pi / 2
    )
    centre = 0.5 * (out.min(axis=0) + out.max(axis=0))
    np.testing.assert_allclose(centre, [10.0, 20.0, 1.5], atol=1e-12)
    # 90 degrees: the long side (x extent 4) now lies along y
    ext = out.max(axis=0) - out.min(axis=0)
    np.testing.assert_allclose(ext[:2], [2.0, 4.0], atol=1e-12)


def test_parse_base_stations_names_sites_in_order():
    from qostwin.sim.raytrace import parse_base_stations

    bs = parse_base_stations("50,200,27.65;-200,-200,20.48;0,-250,23.05")
    assert list(bs) == ["enb1", "enb2", "enb3"]
    assert bs["enb2"] == (-200.0, -200.0, 20.48)
    with pytest.raises(ValueError):
        parse_base_stations("1,2;3,4,5")
    with pytest.raises(ValueError):
        parse_base_stations("")
