"""Tests for the Source A loaders and the horizon dataset builder (PRD milestone M2).

The CSVs written here are SYNTHETIC: they copy the column layout of the real pilot output
(docs/PRD.md 6.1, pilot of 2026-10-26) but every value is made up for the test.
"""

import numpy as np
import pandas as pd
import pytest

from qostwin.data.horizon import build_horizon_dataset, split_time_blocks
from qostwin.data.source_a import (
    best_server_features,
    gain_or_nan,
    load_flowmonitor,
    load_sionna_log,
)

FM_HEADER = (
    "Time,FlowId,CellId,CellLoad,UE_X,UE_Y,Speed,Direction,PacketSize,DeltaTxPackets,"
    "DeltaRxPackets,AvgDelay,ThroughputKbps,IntervalLossRate,IntervalJitter,SINR,Rsrp,Gain,LOS"
)


def fm_row(t, flow, tx, rx, avg_delay, gain=-80.0, los=1):
    return (
        f"{t},{flow},1,4,{float(t)},0.0,30,90.0,400,{tx},{rx},{avg_delay},"
        f"{rx * 400 * 8 / 1000},{1 - rx / tx if tx else 0},0,20.0,-80.0,{gain},{los}"
    )


@pytest.fixture
def flowmonitor_csv(tmp_path):
    """Car 4 (flow 1) attached for t = 1..20 except a gap at t = 8..9; car 5 (flow 2) t = 1..20.

    Car 4 receives 100 packets per second with a constant 10 ms delay, except t = 5 where only
    50 of 100 arrive with 30 ms delay. AvgDelay is written cumulatively, as in the real file.
    """
    rows = [FM_HEADER]
    cum_rx, cum_delay = 0, 0.0
    for t in range(1, 21):
        if t in (8, 9):
            continue
        # Row after the gap covers 3 seconds of traffic, as in the real file.
        tx = 300 if t == 10 else 100
        rx, delay = (50, 0.030) if t == 5 else (tx, 0.010)
        cum_rx += rx
        cum_delay += rx * delay
        gain = -300.0 if t == 15 else -80.0
        rows.append(fm_row(t, 1, tx, rx, cum_delay / cum_rx, gain=gain))
    for t in range(1, 21):
        rows.append(fm_row(t, 2, 100, 90, 0.020))
    path = tmp_path / "flowmonitor.csv"
    path.write_text("\n".join(rows) + "\n")
    return path


@pytest.fixture
def sionna_csv(tmp_path):
    rows = ["tx_id,rx_id,rxPower_ns3,rxPower_sionna,LOS,time"]
    for t in range(0, 21):
        for bs, gain in (("enb1", -85.0), ("enb2", -300.0)):
            los = "[True]" if bs == "enb1" else "[False]"
            rows.append(f"{bs},car4,-82.0,{gain:.6f},{los},{float(t):.6f}")
    path = tmp_path / "sionna_log.csv"
    path.write_text("\n".join(rows) + "\n")
    return path


def test_flowmonitor_ids_targets_and_flags(flowmonitor_csv):
    fm = load_flowmonitor(flowmonitor_csv)
    assert set(fm["car_id"]) == {"car4", "car5"}
    car4 = fm[fm["car_id"] == "car4"].set_index("t")
    assert car4.loc[5, "pdr"] == pytest.approx(0.5)
    assert car4.loc[4, "pdr"] == pytest.approx(1.0)
    # Per-interval delay is recovered from the cumulative AvgDelay.
    assert car4.loc[5, "mean_delay_s"] == pytest.approx(0.030)
    assert car4.loc[6, "mean_delay_s"] == pytest.approx(0.010)
    assert car4.loc[1, "mean_delay_s"] == pytest.approx(0.010)
    assert bool(car4.loc[10, "gap_before"]) and not bool(car4.loc[11, "gap_before"])
    assert bool(car4.loc[15, "no_path"]) and not bool(car4.loc[14, "no_path"])


def test_flowmonitor_rejects_wrong_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("Time,FlowId\n1,1\n")
    with pytest.raises(ValueError, match="missing FlowMonitor columns"):
        load_flowmonitor(bad)


def test_sionna_log_and_best_server(sionna_csv):
    log = load_sionna_log(sionna_csv)
    assert log["los"].dtype == bool
    assert log.loc[log["bs_id"] == "enb2", "no_path"].all()
    best = best_server_features(log).set_index(["car_id", "t"])
    assert best.loc[("car4", 3), "rt_best_bs"] == "enb1"
    assert best.loc[("car4", 3), "rt_best_gain_db"] == pytest.approx(-85.0)
    assert best.loc[("car4", 3), "rt_n_bs_with_path"] == 1
    assert bool(best.loc[("car4", 3), "rt_los_any"])


def test_horizon_rows_skip_gaps_and_align_targets(flowmonitor_csv):
    ds = build_horizon_dataset(load_flowmonitor(flowmonitor_csv), horizons=(1, 2), window=3)
    car4 = ds[ds["car_id"] == "car4"].set_index(["h", "t"])
    # Target at t + h = 5 is the PDR measured at second 5.
    assert car4.loc[(1, 4), "y_pdr"] == pytest.approx(0.5)
    assert car4.loc[(2, 3), "y_pdr"] == pytest.approx(0.5)
    # No row with a decision time inside the gap (car detached at t = 8, 9).
    assert (8 not in car4.loc[1].index) and (9 not in car4.loc[1].index)
    # No row whose target is the post-gap row t = 10 (its deltas span 3 seconds).
    assert (car4.reset_index().eval("t + h") != 10).all()
    # The history window sees the missing seconds.
    assert car4.loc[(1, 10), "hist_attached_frac"] == pytest.approx(1 / 3)
    assert bool(car4.loc[(1, 14), "target_no_path"])


def test_gain_or_nan_replaces_only_the_no_path_value():
    gains = pd.Series([-80.0, -300.0, -120.5])
    out = gain_or_nan(gains)
    assert out[0] == -80.0 and np.isnan(out[1]) and out[2] == -120.5
    assert np.isnan(gain_or_nan(np.array([-300.0]))[0])


def test_no_path_gain_never_enters_the_features(flowmonitor_csv, sionna_csv, tmp_path):
    ds = build_horizon_dataset(load_flowmonitor(flowmonitor_csv), horizons=(1,), window=3)
    car4 = ds[ds["car_id"] == "car4"].set_index("t")
    # Second 15 has no ray path: the history skips it instead of averaging in -300 dB.
    assert np.isnan(car4.loc[15, "hist_path_gain_db_last"])
    assert car4.loc[15, "hist_path_gain_db_mean"] == pytest.approx(-80.0)
    assert car4.loc[15, "hist_path_gain_db_min"] == pytest.approx(-80.0)
    assert car4.loc[15, "hist_no_path_frac"] == pytest.approx(1 / 3)
    assert np.isnan(car4.loc[14, "y_path_gain_db"])
    gain_cols = [c for c in ds.columns if "gain" in c]
    assert not ds[gain_cols].le(-299).any().any()
    # Seconds where no base station has a path give a NaN oracle gain.
    lines = ["tx_id,rx_id,rxPower_ns3,rxPower_sionna,LOS,time"]
    lines += [f"enb{b},car4,-82.0,-300.0,[False],3.0" for b in (1, 2)]
    path = tmp_path / "all_no_path.csv"
    path.write_text("\n".join(lines) + "\n")
    best = best_server_features(load_sionna_log(path)).set_index(["car_id", "t"])
    assert np.isnan(best.loc[("car4", 3), "rt_best_gain_db"])
    assert best.loc[("car4", 3), "rt_n_bs_with_path"] == 0


def test_horizon_history_uses_only_the_past(flowmonitor_csv):
    ds = build_horizon_dataset(load_flowmonitor(flowmonitor_csv), horizons=(1,), window=3)
    car4 = ds[ds["car_id"] == "car4"].set_index("t")
    # At t = 4 the window (2, 3, 4) has not yet seen the drop at t = 5.
    assert car4.loc[4, "hist_pdr_min"] == pytest.approx(1.0)
    assert car4.loc[5, "hist_pdr_min"] == pytest.approx(0.5)


def test_oracle_rt_features_are_taken_at_target_time(flowmonitor_csv, sionna_csv):
    fm = load_flowmonitor(flowmonitor_csv)
    rt = best_server_features(load_sionna_log(sionna_csv))
    ds = build_horizon_dataset(fm, horizons=(3,), window=2, oracle_rt=rt)
    assert "oracle_rt_best_gain_db" in ds.columns
    car4 = ds[ds["car_id"] == "car4"]
    assert car4["oracle_rt_best_gain_db"].eq(-85.0).all()
    # car5 has no Sionna rows in this fixture, so its oracle features stay missing.
    assert ds.loc[ds["car_id"] == "car5", "oracle_rt_best_gain_db"].isna().all()


def test_time_block_split_has_no_label_leakage(flowmonitor_csv):
    ds = build_horizon_dataset(load_flowmonitor(flowmonitor_csv), horizons=(1, 2, 3), window=3)
    split = split_time_blocks(ds)
    assert set(split.unique()) <= {"train", "cal", "test", "embargo"}
    target = ds["t"] + ds["h"]
    for name in ("train", "cal", "test"):
        assert (split == name).any()
    # Every train target comes before every cal decision time, and so on.
    assert target[split == "train"].max() < ds.loc[split == "cal", "t"].min()
    assert target[split == "cal"].max() < ds.loc[split == "test", "t"].min()
    # Each (car, t, h) appears exactly once.
    assert not ds.duplicated(["car_id", "t", "h"]).any()


def test_split_rejects_bad_fractions(flowmonitor_csv):
    ds = build_horizon_dataset(load_flowmonitor(flowmonitor_csv), horizons=(1,), window=2)
    with pytest.raises(ValueError):
        split_time_blocks(ds, fractions=(0.5, 0.2, 0.2))


def test_values_are_finite_where_expected(flowmonitor_csv):
    ds = build_horizon_dataset(load_flowmonitor(flowmonitor_csv), horizons=(1,), window=3)
    assert np.isfinite(ds["y_pdr"]).all()
    assert ds["y_pdr"].between(0, 1).all()
    assert isinstance(ds, pd.DataFrame)


def test_late_first_row_and_rx_carryover_are_flagged(tmp_path):
    """Car 6 (flow 3) first appears at t = 5 while the run starts at t = 1, as car8 did in the
    pilot; its first row spans the unseen seconds. At t = 7 it receives more than it sent."""
    rows = [FM_HEADER]
    rows += [fm_row(t, 1, 100, 100, 0.010) for t in range(1, 11)]
    rows += [fm_row(5, 3, 450, 450, 0.010), fm_row(6, 3, 100, 90, 0.010)]
    rows += [fm_row(7, 3, 100, 110, 0.010)]
    rows += [fm_row(t, 3, 100, 100, 0.010) for t in range(8, 11)]
    path = tmp_path / "fm.csv"
    path.write_text("\n".join(rows) + "\n")
    fm = load_flowmonitor(path)
    car6 = fm[fm["car_id"] == "car6"].set_index("t")
    assert bool(car6.loc[5, "gap_before"]) and not bool(car6.loc[6, "gap_before"])
    # A car present from the first second is not flagged.
    assert not fm.loc[(fm["car_id"] == "car4") & (fm["t"] == 1), "gap_before"].item()
    assert car6.loc[7, "pdr_raw"] == pytest.approx(1.1)
    assert car6.loc[7, "pdr"] == pytest.approx(1.0)
    assert bool(car6.loc[7, "rx_carryover"]) and not bool(car6.loc[6, "rx_carryover"])
    ds = build_horizon_dataset(fm, horizons=(1,), window=2)
    targets = ds.loc[ds["car_id"] == "car6"].eval("t + h")
    assert (targets != 5).all()


def test_oracle_rt_features_lag_one_second(flowmonitor_csv, tmp_path):
    """The channel during (t + h - 1, t + h] comes from the ray trace logged at t + h - 1."""
    rows = ["tx_id,rx_id,rxPower_ns3,rxPower_sionna,LOS,time"]
    rows += [f"enb1,car4,-82.0,{-float(t):.6f},[True],{float(t):.6f}" for t in range(0, 21)]
    path = tmp_path / "sionna_log.csv"
    path.write_text("\n".join(rows) + "\n")
    rt = best_server_features(load_sionna_log(path))
    ds = build_horizon_dataset(
        load_flowmonitor(flowmonitor_csv), horizons=(2,), window=2, oracle_rt=rt
    )
    car4 = ds[ds["car_id"] == "car4"].set_index("t")
    # Decision time 3, horizon 2: target second 5, ray trace from second 4 (gain = -4).
    assert car4.loc[3, "oracle_rt_best_gain_db"] == pytest.approx(-4.0)
    lag0 = build_horizon_dataset(
        load_flowmonitor(flowmonitor_csv), horizons=(2,), window=2, oracle_rt=rt, oracle_lag_s=0
    )
    assert lag0.set_index(["car_id", "t"]).loc[("car4", 3), "oracle_rt_best_gain_db"] == -5.0


def test_lag_columns_hold_the_raw_past_values(flowmonitor_csv):
    ds = build_horizon_dataset(load_flowmonitor(flowmonitor_csv), horizons=(1,), window=3)
    car4 = ds[ds["car_id"] == "car4"].set_index("t")
    # At t = 6 the lags are seconds 6, 5, 4; second 5 had PDR 0.5 and 30 ms delay.
    assert [car4.loc[6, f"lag_pdr_{k}"] for k in range(3)] == pytest.approx([1.0, 0.5, 1.0])
    assert car4.loc[6, "lag_mean_delay_s_1"] == pytest.approx(0.030)
    # Seconds the car was detached stay missing rather than being filled.
    assert np.isnan(car4.loc[10, "lag_pdr_1"])


def test_delay_patch_columns_give_exact_mean_and_tail_targets(tmp_path):
    """Files from the delay-logging patch append DelaySumInterval, DelayP95Interval and
    DelayMaxInterval. The mean delay then comes from the exact sum, and p95 becomes a target."""
    rows = [FM_HEADER + ",DelaySumInterval,DelayP95Interval,DelayMaxInterval"]
    for t in range(1, 9):
        rx = 0 if t == 6 else 100
        p95 = "nan" if rx == 0 else f"{0.005 + 0.001 * t}"
        # AvgDelay is deliberately wrong here: the exact sum must win.
        rows.append(fm_row(t, 1, 100, rx, 0.999) + f",{0.006 * rx},{p95},{0.05}")
    path = tmp_path / "fm_patched.csv"
    path.write_text("\n".join(rows) + "\n")
    fm = load_flowmonitor(path).set_index("t")
    assert fm.loc[2, "mean_delay_s"] == pytest.approx(0.006)
    assert np.isnan(fm.loc[6, "mean_delay_s"]) and np.isnan(fm.loc[6, "delay_p95_s"])
    ds = build_horizon_dataset(fm.reset_index(), horizons=(2,), window=2).set_index("t")
    assert ds.loc[3, "y_lat95_s"] == pytest.approx(0.010)
    assert ds.loc[3, "lag_delay_p95_s_1"] == pytest.approx(0.007)


def test_pilot_files_without_delay_patch_have_no_tail_target(flowmonitor_csv):
    ds = build_horizon_dataset(load_flowmonitor(flowmonitor_csv), horizons=(1,), window=2)
    assert "y_lat95_s" not in ds.columns
    assert not any(c.startswith("lag_delay_p95_s") for c in ds.columns)
