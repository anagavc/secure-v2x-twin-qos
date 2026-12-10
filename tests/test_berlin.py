"""Real-data check on Berlin V2X, run here on a small synthetic frame with its columns."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from qostwin.realdata.berlin import (  # noqa: E402
    calibration_check,
    d1_check,
    d3_check,
    horizon_dataset,
    local_xy,
    prepare,
    signal_regime,
)


def fake_berlin(n_s=600, seed=0):
    """Two cars, two measurements, delay and data rate; the RSRP drives the delay."""
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2021-06-01 10:00:00")
    for meas in (1, 2):
        for dev in ("pc1", "pc2"):
            for qos in ("delay", "datarate"):
                t = np.arange(n_s)
                rsrp = -95 + 12 * np.sin(2 * np.pi * (t + 50 * meas + 7 * len(dev)) / 150)
                lat = 52.51 + 1e-5 * t + rng.normal(0, 2e-6, n_s)
                lon = 13.32 + 1.5e-5 * t + rng.normal(0, 2e-6, n_s)
                rows.append(
                    pd.DataFrame(
                        {
                            "timestamp": t0 + pd.to_timedelta(t + 10_000 * meas, unit="s"),
                            "device": dev,
                            "measurement": meas,
                            "operator": 1,
                            "measured_qos": qos,
                            "direction": "downlink",
                            "ping_ms": 30 + np.exp(-(rsrp + 95) / 6) * 20 + rng.exponential(5, n_s),
                            "datarate": 1e6 * (20 + (rsrp + 95)) + rng.normal(0, 1e6, n_s),
                            "Latitude": lat,
                            "Longitude": lon,
                            "speed_kmh": 30 + rng.normal(0, 3, n_s),
                            "PCell_RSRP_max": rsrp + rng.normal(0, 1, n_s),
                            "PCell_RSRQ_max": -10 + rng.normal(0, 1, n_s),
                            "PCell_SNR_1": 10 + (rsrp + 95) / 2,
                            "PCell_Downlink_Num_RBs": 50.0,
                            "PCell_Downlink_Average_MCS": 15.0,
                            "PCell_Cell_ID": 1.0,
                        }
                    )
                )
    return pd.concat(rows, ignore_index=True)


def test_local_xy_is_metres():
    xy = local_xy(np.array([52.0, 52.001]), np.array([13.0, 13.0]), 52.0, 13.0)
    assert xy[1, 1] == pytest.approx(111.2, rel=1e-2) and abs(xy[1, 0]) < 1e-6


def test_prepare_and_horizon_dataset_respect_blocks():
    d = prepare(fake_berlin(n_s=100), "delay")
    assert d["stream"].nunique() == 4 and d["t"].min() == 0
    ds = horizon_dataset(d, "delay_ms", horizons=(1, 3))
    # the target of a row is the value h seconds later in the same stream
    one = ds[(ds["h"] == 3) & (ds["run_id"] == ds["run_id"].iloc[0])].set_index("t")
    raw = d[d["stream"] == ds["run_id"].iloc[0]].set_index("t")["ping_ms"]
    assert one.loc[10, "y"] == pytest.approx(raw.loc[13])
    assert set(ds["split"]) == {"train", "cal", "test"}
    assert signal_regime(
        ds.head(3).assign(hist_PCell_RSRP_max_last=[-120, -90, np.nan]), -100.0
    ).tolist() == ["weak", "normal", "weak"]


def test_checks_run_end_to_end():
    raw = fake_berlin()
    d = prepare(raw, "delay")
    ds = horizon_dataset(d, "delay_ms", horizons=(1,))
    rec = calibration_check(ds, "delay_ms", horizons=(1,), lgbm_params={"n_estimators": 30})
    cals = {r["calibration"] for r in rec}
    assert cals >= {"none", "split_cqr", "aci", "mondrian_cqr", "mondrian_aci"}
    aci = next(r for r in rec if r["calibration"] == "aci" and r["subset"] == "all")
    assert any(r["model"] == "persistence" and r["subset"] == "has_last" for r in rec)
    assert 0.75 < aci["coverage_90"] <= 1.0
    d1 = d1_check(d, fars=(0.01,))
    res = d1["far"]["0.01"]
    assert res["clean_false_alarm_rate"] <= 0.05
    assert res["S1-offset25"]["detection_rate"] > 0.5  # 25 m jumps on smooth fake tracks
    d3 = d3_check(ds, "delay_ms", lgbm_params={"n_estimators": 30})
    assert d3["lies"]["detection_rate"] > 0.5
    assert d3["aci_guarded"]["honest_width90"] < d3["aci_poisoned"]["honest_width90"]


def test_anchored_learner_follows_levels_beyond_training_range():
    from qostwin.realdata.berlin import AnchoredLogQuantile, anchor

    rng = np.random.default_rng(0)
    n = 3000
    last = rng.uniform(20, 200, n)
    y = last * np.exp(rng.normal(0, 0.1, n))
    X = pd.DataFrame({"hist_y_last": last, "noise": rng.normal(size=n)})
    taus = np.array([0.1, 0.5, 0.9])
    m = AnchoredLogQuantile(taus, {"n_estimators": 50}).fit(X, y, last)
    Xt = pd.DataFrame({"hist_y_last": [30_000.0], "noise": [0.0]})
    q = m.predict_quantiles(Xt, np.array([30_000.0]))
    assert 20_000 < q[0, 1] < 45_000 and np.all(np.diff(q[0]) >= 0)
    f = pd.DataFrame(
        {"hist_y_last": [np.nan, 5.0], "hist_y_mean": [7.0, 1.0], "hist_y_max": [9, 9]}
    )
    assert list(anchor(f, 50.0)) == [7.0, 5.0]


def test_fit_learner_auto_picks_on_training_tail_only():
    from qostwin.realdata.berlin import fit_learner, time_tail

    d = prepare(fake_berlin(n_s=300), "delay")
    ds = horizon_dataset(d, "delay_ms", horizons=(1,))
    tr = ds[(ds["split"] == "train") & ds["y"].notna()]
    assert 0.15 < time_tail(tr).mean() < 0.25
    from qostwin.eval.metrics import DEFAULT_TAUS
    from qostwin.realdata.berlin import feature_list

    predict, used = fit_learner(
        tr, feature_list(ds), DEFAULT_TAUS, "auto", params={"n_estimators": 30}
    )
    assert used in ("raw", "log_ratio") and predict(tr.head(5)).shape == (5, len(DEFAULT_TAUS))
