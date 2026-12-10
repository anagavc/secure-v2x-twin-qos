"""Position cache and benchmark fleet for faster ray tracing (round-2 comment 2)."""

import numpy as np
import pandas as pd

from qostwin.sim.rtcache import PositionCache, unique_cells, virtual_fleet


def test_cache_reuses_values_within_a_cell():
    c = PositionCache(cell_m=1.0)
    hit, _ = c.lookup(np.array([[0.2, 0.3]]))
    assert not hit.any()
    c.put(np.array([[0.2, 0.3]]), np.array([[-90.0, -100.0]]))
    hit, vals = c.lookup(np.array([[0.9, 0.9], [1.1, 0.5]]))
    assert list(hit) == [True, False]
    np.testing.assert_array_equal(vals[0], [-90.0, -100.0])
    assert c.hit_rate == 1 / 3


def test_cache_keeps_the_first_value_of_a_cell():
    c = PositionCache(cell_m=2.0)
    c.put(np.array([[0.0, 0.0]]), np.array([[1.0]]))
    c.put(np.array([[1.0, 1.0]]), np.array([[2.0]]))
    assert c.lookup(np.array([[1.5, 0.5]]))[1][0][0] == 1.0


def test_unique_cells_traces_each_cell_once():
    xy = np.array([[0.1, 0.1], [0.4, 0.2], [3.0, 0.0], [0.2, 0.9]])
    reps, inv = unique_cells(xy, 1.0)
    assert len(reps) == 2
    assert inv[0] == inv[1] == inv[3] != inv[2]


def test_virtual_fleet_follows_consecutive_seconds():
    rows = []
    for car in ("a", "b"):
        for t in range(20):
            for h in range(1, 6):
                rows.append(
                    {"run_id": "r", "car_id": car, "t": t, "h": h, "x_hat": t + h, "y_hat": 0.0}
                )
    q = pd.DataFrame(rows)
    f = virtual_fleet(q, n_cars=5, n_cycles=10, seed=0)
    assert f.shape == (10, 5, 5, 2)
    # next cycle's h = 1 forecast equals this cycle's h = 2 forecast on this toy track
    np.testing.assert_allclose(f[1:, :, 0, 0], f[:-1, :, 1, 0])


def test_compare_best_separates_flips_from_gain_error():
    from qostwin.sim.rtcache import compare_best

    test = np.array([-80.0, -90.0, -300.0, -100.0, -np.inf])
    ref = np.array([-81.0, -300.0, -95.0, -106.0, -300.0])
    out = compare_best(test, ref)
    assert out["path_agreement"] == 3 / 5
    assert out["n_path_only_in_test"] == 1 and out["n_path_only_in_ref"] == 1
    assert out["n_no_path_both"] == 1 and out["n_both"] == 2
    assert out["err_db_max"] == 6.0 and out["share_err_gt_3db"] == 0.5


def test_largest_passing_fleet_needs_all_smaller_sizes_to_pass():
    from qostwin.sim.rtcache import largest_passing_fleet

    rs = [
        {"mode": "m", "n_cars": 10, "meets_deadline": True},
        {"mode": "m", "n_cars": 25, "meets_deadline": False},
        {"mode": "m", "n_cars": 50, "meets_deadline": True},
        {"mode": "o", "n_cars": 10, "meets_deadline": False},
    ]
    assert largest_passing_fleet(rs, "m") == 10
    assert largest_passing_fleet(rs, "o") == 0
