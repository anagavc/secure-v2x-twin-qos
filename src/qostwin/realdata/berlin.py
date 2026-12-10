"""A check on real measurements: the Berlin V2X dataset (reviewer round 2, comment 1).

Berlin V2X (Hernangomez et al., 2023, arXiv:2212.10343; IEEE DataPort, open access) holds
GPS-located LTE measurements of up to four cars driving through Berlin, merged and resampled to
one second in ``cellular_dataframe.parquet``: ping delay or iperf data rate, RSRP, RSRQ, SNR,
scheduled resource blocks and MCS, serving cell, GPS position and speed.

There is no ray-traced twin of Berlin in this work, so the twin features and detector D2 cannot
be tested here. What can be tested on real data is everything that does not need the twin:

- **Calibration**: a measurement-only learner (the fallback B2) forecasts the ping delay and the
  downlink data rate 1 to 5 s ahead; split CQR, ACI and group-conditional calibration by signal
  regime are applied as in the simulation, and coverage is reported overall and per regime.
- **D1 on real GPS tracks**: the false-alarm rate of the Kalman motion check on honest, real
  tracks (thresholds set on the calibration block), and its detection of S1 and S2 injected
  into the real tracks.
- **D3 on real outcomes**: the false-alarm rate of the outcome monitor on honest, real reports,
  its detection of S3 lies, and the effect of the lies on ACI with and without the guard.

Streams: one per (device, measurement, operator). Each stream's seconds are split in time into
60% training, 20% calibration and 20% test, as in the simulation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COLUMNS = {"delay_ms": "ping_ms", "datarate_mbps": "datarate"}
RADIO = (
    "PCell_RSRP_max",
    "PCell_RSRQ_max",
    "PCell_SNR_1",
    "PCell_Downlink_Num_RBs",
    "PCell_Downlink_Average_MCS",
)
EARTH_R = 6_371_000.0


def local_xy(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """Equirectangular projection to metres around (lat0, lon0); fine over a city."""
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    x = EARTH_R * (lon - np.radians(lon0)) * np.cos(np.radians(lat0))
    y = EARTH_R * (lat - np.radians(lat0))
    return np.stack([x, y], axis=1)


def prepare(df: pd.DataFrame, measured_qos: str) -> pd.DataFrame:
    """One row per stream-second for one kind of measurement (``delay`` or ``datarate``).

    Adds ``stream``, ``t`` (seconds since the stream's start, integer), local ``x, y`` in metres
    and keeps the downlink only for data rate. Rows without a GPS fix are dropped.
    """
    d = df.copy()
    if "timestamp" not in d.columns:
        d = d.reset_index().rename(columns={"index": "timestamp"})
    d = d[d["measured_qos"] == measured_qos]
    if measured_qos == "datarate" and "direction" in d.columns:
        d = d[d["direction"].astype(str).str.lower().str.startswith("down")]
    d = d.dropna(subset=["Latitude", "Longitude"])
    d["stream"] = (
        d["device"].astype(str)
        + "/"
        + d["measurement"].astype(str)
        + "/"
        + d["operator"].astype(str)
    )
    ts = pd.to_datetime(d["timestamp"])
    d["t"] = ((ts - ts.groupby(d["stream"]).transform("min")).dt.total_seconds()).round()
    d["t"] = d["t"].astype(int)
    d = d.drop_duplicates(["stream", "t"]).sort_values(["stream", "t"])
    xy = local_xy(d["Latitude"], d["Longitude"], d["Latitude"].mean(), d["Longitude"].mean())
    d["x"], d["y"] = xy[:, 0], xy[:, 1]
    if "datarate" in d.columns:
        d["datarate"] = d["datarate"] / 1e6  # Mb/s
    return d.reset_index(drop=True)


def horizon_dataset(
    d: pd.DataFrame, target: str, horizons=(1, 2, 3, 4, 5), window: int = 5
) -> pd.DataFrame:
    """Features at decision second t and the target at t + h, per stream, on a 1 s grid.

    Features: the target's last value, mean, minimum, maximum and slope over the last
    ``window`` seconds; the radio measurements' last value and mean; speed; whether the serving
    cell changed within the window. Seconds missing in the raw data are NaN, not filled.
    """
    col = TARGET_COLUMNS[target]
    parts = []
    for s, g in d.groupby("stream", sort=True):
        g = g.set_index("t").reindex(range(int(g["t"].min()), int(g["t"].max()) + 1))
        f = pd.DataFrame(index=g.index)
        y = g[col].astype(float)
        roll = y.rolling(window, min_periods=1)
        f["hist_y_last"] = y
        f["hist_y_mean"] = roll.mean()
        f["hist_y_min"] = roll.min()
        f["hist_y_max"] = roll.max()
        f["hist_y_slope"] = (y - y.shift(window - 1)) / (window - 1)
        for r in RADIO:
            if r in g.columns:
                v = g[r].astype(float)
                f[f"hist_{r}_last"] = v
                f[f"hist_{r}_mean"] = v.rolling(window, min_periods=1).mean()
        f["now_speed_kmh"] = g["speed_kmh"].astype(float)
        if "PCell_Cell_ID" in g.columns:
            cell = g["PCell_Cell_ID"].ffill()
            f["hist_cell_change"] = (
                (cell != cell.shift(1)).astype(float).rolling(window, min_periods=1).max()
            )
        f["x"], f["y"] = g["x"], g["y"]
        n = len(f)
        cut1, cut2 = int(0.6 * n), int(0.8 * n)
        split = np.array(["train"] * cut1 + ["cal"] * (cut2 - cut1) + ["test"] * (n - cut2))
        for h in horizons:
            fh = f.copy()
            fh["y"] = y.shift(-h)
            # a sample belongs to a block only if its target second is in the same block
            fh["split"] = np.where(split == pd.Series(split).shift(-h).to_numpy(), split, "gap")
            fh["h"] = h
            fh["run_id"] = s
            fh["car_id"] = s
            parts.append(fh.reset_index().rename(columns={"index": "t"}))
    out = pd.concat(parts, ignore_index=True)
    return out[out["split"] != "gap"].reset_index(drop=True)


def signal_regime(frame: pd.DataFrame, rsrp_low: float) -> np.ndarray:
    """Regime known at decision time: ``weak`` if the last RSRP is below ``rsrp_low`` or
    missing (no measurement: often a coverage gap), else ``normal``."""
    r = np.asarray(frame["hist_PCell_RSRP_max_last"], float)
    return np.where(~np.isfinite(r) | (r < rsrp_low), "weak", "normal")


def feature_list(ds: pd.DataFrame) -> list[str]:
    return [c for c in ds.columns if c.startswith(("hist_", "now_"))]


def anchor(frame: pd.DataFrame, fallback: float) -> np.ndarray:
    """The level a forecast is anchored to: the last value of the target, else the window
    mean, else ``fallback`` (the training median). Never negative."""
    a = np.asarray(frame["hist_y_last"], float).copy()
    for c in ("hist_y_mean", "hist_y_max"):
        m = ~np.isfinite(a)
        a[m] = np.asarray(frame[c], float)[m]
    a[~np.isfinite(a)] = fallback
    return np.maximum(a, 0.0)


class AnchoredLogQuantile:
    """Quantile learner on z = log(1 + y) - log(1 + a), with ``a`` the anchor (last value).

    The learner forecasts the change relative to the current level rather than the level
    itself, so a forecast follows the level even where it is outside the range seen in
    training (a 30 s ping timeout, when training saw at most a few seconds). The quantiles are
    mapped back with the monotone y = (1 + a) exp(z) - 1, so they stay ordered.
    """

    def __init__(self, taus, params=None, seed=0):
        from qostwin.models.lgbm_quantile import LGBMQuantile

        self.taus = np.asarray(taus, float)
        self.inner = LGBMQuantile(taus=self.taus, params=params, seed=seed)

    def fit(self, X, y, a, X_val=None, y_val=None, a_val=None):
        z = np.log1p(np.maximum(np.asarray(y, float), 0)) - np.log1p(a)
        z_val = None
        if X_val is not None:
            z_val = np.log1p(np.maximum(np.asarray(y_val, float), 0)) - np.log1p(a_val)
        self.inner.fit(X, z, X_val, z_val)
        return self

    def predict_quantiles(self, X, a):
        qz = self.inner.predict_quantiles(X, self.taus)
        return np.expm1(np.log1p(np.asarray(a, float))[:, None] + qz)


def time_tail(frame: pd.DataFrame, fraction: float = 0.2) -> np.ndarray:
    """Rows in the last ``fraction`` of each stream's seconds (the validation tail)."""
    t = frame["t"].to_numpy(float)
    lo = frame.groupby("run_id")["t"].transform("min").to_numpy(float)
    hi = frame.groupby("run_id")["t"].transform("max").to_numpy(float)
    return t >= hi - fraction * (hi - lo)


def fit_learner(tr: pd.DataFrame, cols, taus, mode: str, seed=0, params=None):
    """Fit B2 on raw values (``raw``) or on the change from the last value (``log_ratio``).

    ``auto`` fits both on the first 80% of each training stream, keeps the one with the lower
    CRPS on the last 20% (training data only), and refits it on all training rows. Returns a
    function frame -> quantiles, and the mode used.
    """
    from qostwin.eval.metrics import crps_from_quantiles
    from qostwin.models.lgbm_quantile import LGBMQuantile

    med = float(np.nanmedian(tr["y"]))

    def build(rows, m):
        if m == "raw":
            model = LGBMQuantile(taus=taus, params=params, seed=seed)
            model.fit(rows[cols], rows["y"])
            return lambda f: model.predict_quantiles(f[cols], taus)
        model = AnchoredLogQuantile(taus, params, seed)
        model.fit(rows[cols], rows["y"], anchor(rows, med))
        return lambda f: model.predict_quantiles(f[cols], anchor(f, med))

    if mode != "auto":
        return build(tr, mode), mode
    val = time_tail(tr)
    scores = {}
    for m in ("raw", "log_ratio"):
        f = build(tr[~val], m)
        q = np.sort(np.maximum(f(tr[val]), 0.0), axis=1)
        scores[m] = float(crps_from_quantiles(tr["y"].to_numpy(float)[val], q, taus).mean())
    best = min(scores, key=scores.get)
    return build(tr, best), best


# --- the check -----------------------------------------------------------------------------


def calibration_check(
    ds: pd.DataFrame,
    target: str,
    horizons=(1, 2, 3, 4, 5),
    seed: int = 0,
    gamma: float = 0.005,
    lgbm_params: dict | None = None,
    mode: str = "auto",
) -> list[dict]:
    """Measurement-only forecasts of ``target`` with each calibration layer, on real data.

    ``mode`` chooses the learner's target (see ``fit_learner``); records carry the mode used.

    Returns one record per (h, model, calibration, subset) with CRPS, 90% coverage and width.
    Subsets: all test rows, and the decision-time regimes ``weak`` and ``normal`` (last RSRP
    below the 20th percentile of the calibration rows, or missing).
    """
    from qostwin.eval.metrics import DEFAULT_TAUS, evaluate_quantile_forecast
    from qostwin.experiments.e1 import calibrate
    from qostwin.models.base import finalize_quantiles

    taus = DEFAULT_TAUS
    lower = 0.0
    cols = feature_list(ds)
    records = []
    for h in horizons:
        d = ds[(ds["h"] == h) & ds["y"].notna()]
        tr, cal, te = (d[d["split"] == s] for s in ("train", "cal", "test"))
        te = te.sort_values(["run_id", "t"])
        predict, used = fit_learner(tr, cols, taus, mode, seed, lgbm_params)
        q_cal = finalize_quantiles(predict(cal), lower, None)
        q_raw = finalize_quantiles(predict(te), lower, None)
        rsrp_low = float(np.nanquantile(cal["hist_PCell_RSRP_max_last"], 0.2))
        g_cal, g_te = signal_regime(cal, rsrp_low), signal_regime(te, rsrp_low)
        y, y_cal = te["y"].to_numpy(float), cal["y"].to_numpy(float)
        # persistence: the last value as a point forecast (CRPS = absolute error)
        last = te["hist_y_last"].to_numpy(float)
        ok = np.isfinite(last)
        records.append(
            {
                "target": target,
                "h": int(h),
                "model": "persistence",
                "calibration": "none",
                "subset": "has_last",
                "n": int(ok.sum()),
                "crps": float(np.mean(np.abs(y[ok] - last[ok]))),
            }
        )
        for method in ("none", "split_cqr", "aci", "mondrian_cqr", "mondrian_aci"):
            q = calibrate(method, q_cal, y_cal, q_raw, y, te, taus, int(h), gamma, g_cal, g_te)
            q = finalize_quantiles(q, lower, None)
            for sub, mask in {
                "all": np.ones(len(y), bool),
                "has_last": ok,  # the rows persistence can forecast, for a fair comparison
                "weak": g_te == "weak",
                "normal": g_te == "normal",
            }.items():
                if mask.sum() < 20:
                    continue
                s = evaluate_quantile_forecast(y[mask], q[mask], taus, lower=lower)
                records.append(
                    {
                        "target": target,
                        "h": int(h),
                        "model": "B2",
                        "mode": used,
                        "calibration": method,
                        "subset": sub,
                        "n": int(mask.sum()),
                        **s,
                    }
                )
    return records


def d1_check(
    d: pd.DataFrame,
    fars=(0.001, 0.0025, 0.005, 0.01, 0.02),
    attacks=(
        ("S1-offset25", "offset", 25.0, 0.0),
        ("S1-offset10", "offset", 10.0, 0.0),
        ("S2-drag1", "drag", 0.0, 1.0),
    ),
    seed: int = 0,
) -> dict:
    """D1 on real GPS tracks: thresholds on each stream's calibration block (60-80% of its
    seconds), false alarms on the honest test block, detection of attacks injected into it."""
    from qostwin.experiments.e6 import threshold_for_far
    from qostwin.security.detect import EmpiricalScore, cusum, detection_metrics, kalman_nis
    from qostwin.sim.attacks import apply_position_attacks, schedule_attacks
    from qostwin.sim.forecaster import KalmanCV

    tracks = d[["stream", "t", "x", "y"]].rename(columns={"stream": "car_id"})
    span = tracks.groupby("car_id")["t"].agg(["min", "max"])
    f1 = span["min"] + 0.6 * (span["max"] - span["min"])
    f2 = span["min"] + 0.8 * (span["max"] - span["min"])
    kal = KalmanCV(pos_std=3.0)  # standard GNSS: metres, not centimetres
    clean = kalman_nis(tracks, kal)
    block = np.where(
        clean["t"] < clean["car_id"].map(f1),
        "train",
        np.where(clean["t"] < clean["car_id"].map(f2), "cal", "test"),
    )
    cal = clean[block == "cal"]
    emp = EmpiricalScore().fit(cal["nis"])
    u_cal = emp.exp_score(cal["nis"])
    out = {"n_streams": int(tracks["car_id"].nunique()), "far": {}}
    test_tracks = tracks[tracks["t"] >= tracks["car_id"].map(f2)]
    for far in fars:
        th = threshold_for_far(u_cal, cal["car_id"].to_numpy(), cal["t"].to_numpy(), 1.5, far)
        res = {"threshold": th}
        te = clean[block == "test"]
        _, al = cusum(
            emp.exp_score(te["nis"]), te["car_id"].to_numpy(), te["t"].to_numpy(), 1.5, th
        )
        res["clean_false_alarm_rate"] = float(al.mean())
        for name, kind, mag, speed in attacks:
            eps = []
            for k, (car, g) in enumerate(test_tracks.groupby("car_id")):
                if g["t"].max() - g["t"].min() < 30:
                    continue
                eps += schedule_attacks(
                    [car],
                    int(g["t"].min()),
                    int(g["t"].max()),
                    kind,
                    n_cars=1,
                    magnitude_m=mag,
                    speed_mps=speed,
                    seed=seed + k,
                )
            atk = apply_position_attacks(test_tracks, eps)
            nis = kalman_nis(atk[["car_id", "t", "x", "y"]], kal)
            nis = nis.merge(atk[["car_id", "t", "attacked"]], on=["car_id", "t"])
            _, a = cusum(
                emp.exp_score(nis["nis"]), nis["car_id"].to_numpy(), nis["t"].to_numpy(), 1.5, th
            )
            res[name] = detection_metrics(
                a, nis["attacked"].to_numpy(bool), nis["car_id"].to_numpy(), nis["t"].to_numpy()
            )
        out["far"][f"{far:g}"] = res
    return out


def d3_check(
    ds: pd.DataFrame,
    target: str,
    h: int = 1,
    far: float = 0.005,
    seed: int = 0,
    gamma: float = 0.005,
    lgbm_params: dict | None = None,
    mode: str = "auto",
) -> dict:
    """D3 and the ACI guard on real reports: false alarms on honest streams, and one stream in
    four (at least one) sending pessimistic lies over its whole test block."""
    from qostwin.eval.metrics import DEFAULT_TAUS, central_interval, pit_randomized_from_quantiles
    from qostwin.experiments.e1 import calibrate
    from qostwin.experiments.e6 import aci_with_trust, threshold_for_far
    from qostwin.models.base import finalize_quantiles
    from qostwin.security.detect import detection_metrics, hold, pit_z, two_sided_cusum

    taus = DEFAULT_TAUS
    cols = feature_list(ds)
    d = ds[(ds["h"] == h) & ds["y"].notna()]
    tr, cal, te = (
        d[d["split"] == s].sort_values(["run_id", "t"]) for s in ("train", "cal", "test")
    )
    predict, used = fit_learner(tr, cols, taus, mode, seed, lgbm_params)
    q_cal = finalize_quantiles(predict(cal), 0.0, None)
    q = finalize_quantiles(predict(te), 0.0, None)
    y_cal, y = cal["y"].to_numpy(float), te["y"].to_numpy(float)
    pit_cal = pit_randomized_from_quantiles(y_cal, q_cal, taus, seed=seed, lower=0.0)
    th = threshold_for_far(
        pit_z(pit_cal), cal["run_id"].to_numpy(), cal["t"].to_numpy(), 0.5, far, two_sided=True
    )
    stream, t = te["run_id"].to_numpy(), te["t"].to_numpy()
    streams = np.unique(stream)
    rng = np.random.default_rng(seed)
    liars = rng.choice(streams, size=max(1, len(streams) // 4), replace=False)
    liar = np.isin(stream, liars)
    y_rep = y.copy()
    y_rep[liar] = 10 * np.nanpercentile(y, 99)
    out = {
        "mode": used,
        "threshold": th,
        "n_streams": int(len(streams)),
        "n_liars": int(len(liars)),
    }
    for name, yy, truth in (("clean", y, np.zeros(len(y), bool)), ("lies", y_rep, liar)):
        pit = pit_randomized_from_quantiles(yy, q, taus, seed=seed, lower=0.0)
        _, a3 = two_sided_cusum(pit_z(pit), stream, t, 0.5, th)
        out[name] = detection_metrics(a3, truth, stream, t)
        if name == "lies":
            trust = ~hold(a3, stream, t, 10)
    # ACI runs over all streams of one session together, as one twin would
    session = te["run_id"].str.split("/").str[1].to_numpy()
    te_s = te.assign(run_id=session)
    for vname, qq in {
        "aci_clean": calibrate("aci", q_cal, y_cal, q, y, te_s, taus, h, gamma),
        "aci_poisoned": calibrate("aci", q_cal, y_cal, q, y_rep, te_s, taus, h, gamma),
        "aci_guarded": aci_with_trust(q_cal, y_cal, q, y_rep, te_s, taus, h, gamma, trust, session),
    }.items():
        lo, hi = central_interval(qq, taus, 0.9)
        hon = ~liar
        out[vname] = {
            "honest_coverage90": float(np.mean((y[hon] >= lo[hon]) & (y[hon] <= hi[hon]))),
            "honest_width90": float(np.mean(hi[hon] - lo[hon])),
        }
    return out
