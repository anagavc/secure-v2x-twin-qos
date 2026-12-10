"""Build (car, t, h) forecasting rows and leakage-free time-block splits (docs/PRD.md 6.3, 6.4).

One row answers: standing at decision time ``t`` with what the car has measured up to ``t``, what
is the QoS at ``t + h``? Rows are only built when the car is attached at ``t`` (otherwise there is
no measurement history) and when a clean 1-second target exists at ``t + h``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from qostwin.data.source_a import gain_or_nan

HORIZONS = (1, 2, 3, 4, 5)

# Per-second signals summarised over the history window.
HISTORY_SIGNALS = ("pdr", "sinr_db", "rsrp_dbm", "path_gain_db", "tput_kbps")
# Raw per-second values kept as lags 0..window-1 (lag 0 is second t). Persistence (B1) builds its
# empirical distribution from these; the learned models may use them as features too.
LAG_SIGNALS = ("pdr", "mean_delay_s", "delay_p95_s")
# Values at decision time t, used as they are.
CURRENT_SIGNALS = ("x", "y", "speed_kmh", "heading_deg", "cell_load", "los", "no_path")


def _slope(values: np.ndarray) -> float:
    """Least-squares slope per second over the window, ignoring NaNs."""
    mask = ~np.isnan(values)
    if mask.sum() < 2:
        return np.nan
    idx = np.arange(values.size)[mask]
    return float(np.polyfit(idx, values[mask], 1)[0])


def _per_car(car: pd.DataFrame, horizons: Sequence[int], window: int) -> pd.DataFrame:
    car = car.set_index("t")
    full = car.reindex(range(int(car.index.min()), int(car.index.max()) + 1))
    attached = full["car_id"].notna()

    feats = pd.DataFrame(index=full.index)
    for sig in HISTORY_SIGNALS:
        series = full[sig].astype(float)
        if sig == "path_gain_db":  # no-path seconds are counted by hist_no_path_frac instead
            series = gain_or_nan(series)
        roll = series.rolling(window, min_periods=1)
        feats[f"hist_{sig}_last"] = series
        feats[f"hist_{sig}_mean"] = roll.mean()
        feats[f"hist_{sig}_min"] = roll.min()
    feats["hist_sinr_db_slope"] = (
        full["sinr_db"].astype(float).rolling(window, min_periods=2).apply(_slope, raw=True)
    )
    feats["hist_attached_frac"] = attached.astype(float).rolling(window, min_periods=1).mean()
    feats["hist_no_path_frac"] = full["no_path"].astype(float).rolling(window, min_periods=1).mean()
    for sig in LAG_SIGNALS:
        if sig not in full.columns:  # tail delay exists only in files with the delay patch
            continue
        series = full[sig].astype(float)
        for k in range(window):
            feats[f"lag_{sig}_{k}"] = series.shift(k)
    for sig in CURRENT_SIGNALS:
        feats[f"now_{sig}"] = full[sig].astype(float)

    clean_target = attached & ~full["gap_before"].eq(True) & (full["tx"] > 0)
    rows = []
    for h in horizons:
        ok_t = attached & clean_target.shift(-h, fill_value=False)
        block = feats[ok_t].copy()
        block["h"] = h
        block["y_pdr"] = full["pdr"].shift(-h)[ok_t]
        block["y_delay_s"] = full["mean_delay_s"].shift(-h)[ok_t]
        if "delay_p95_s" in full.columns:
            block["y_lat95_s"] = full["delay_p95_s"].shift(-h)[ok_t]
        # Measured serving-link gain at the target time: a training target for B5 only.
        block["y_path_gain_db"] = gain_or_nan(full["path_gain_db"]).shift(-h)[ok_t]
        block["target_no_path"] = full["no_path"].eq(True).shift(-h, fill_value=False)[ok_t]
        rows.append(block)
    out = pd.concat(rows)
    out.index.name = "t"
    out = out.reset_index()
    out.insert(0, "car_id", car["car_id"].iloc[0])
    return out


def build_horizon_dataset(
    flowmonitor: pd.DataFrame,
    horizons: Sequence[int] = HORIZONS,
    window: int = 5,
    oracle_rt: pd.DataFrame | None = None,
    oracle_lag_s: int = 1,
) -> pd.DataFrame:
    """Turn a loaded FlowMonitor table into forecasting rows, one per (car, t, h).

    ``oracle_rt`` (from ``source_a.best_server_features``) adds ray-traced features at the car's
    *true* position, prefixed ``oracle_rt_``. They describe a twin with zero trajectory error and
    serve as an upper bound; they must never be mixed up with the forecast features of Source B.
    They are taken at Sionna log time ``t + h - oracle_lag_s``: in ns3-rt-mobility the channel
    used during the target interval ``(t + h - 1, t + h]`` comes from the ray trace logged at
    ``t + h - 1``.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    parts = [_per_car(g, horizons, window) for _, g in flowmonitor.groupby("car_id", sort=True)]
    ds = pd.concat(parts, ignore_index=True)
    if oracle_rt is not None:
        rt = oracle_rt.rename(
            columns={c: f"oracle_{c}" for c in oracle_rt.columns if c not in ("car_id", "t")}
        )
        ds["t_target"] = ds["t"] + ds["h"] - oracle_lag_s
        ds = ds.merge(
            rt.rename(columns={"t": "t_target"}), on=["car_id", "t_target"], how="left"
        ).drop(columns="t_target")
    return ds.sort_values(["car_id", "h", "t"]).reset_index(drop=True)


def split_time_blocks(
    ds: pd.DataFrame,
    fractions: Sequence[float] = (0.6, 0.2, 0.2),
    names: Sequence[str] = ("train", "cal", "test"),
) -> pd.Series:
    """Assign each row to a contiguous time block, without label leakage across blocks.

    Blocks are cut on decision time ``t``. A row belongs to block k only if both ``t`` and its
    target time ``t + h`` fall inside block k; rows whose target crosses into the next block are
    dropped (label ``"embargo"``). Random row splits are never used because consecutive seconds
    are nearly identical.
    """
    if len(fractions) != len(names) or not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must match names and sum to 1")
    t_min, t_max = ds["t"].min(), (ds["t"] + ds["h"]).max()
    edges = t_min + np.cumsum([0.0, *fractions]) * (t_max - t_min + 1)
    t, target = ds["t"].to_numpy(), (ds["t"] + ds["h"]).to_numpy()
    label = np.full(len(ds), "embargo", dtype=object)
    for name, lo, hi in zip(names, edges[:-1], edges[1:], strict=True):
        label[(t >= lo) & (target < hi)] = name
    return pd.Series(label, index=ds.index, name="split")
