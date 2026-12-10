"""Loaders for Source A: ns3-rt-mobility (ns-3 + Sionna RT) output (docs/PRD.md section 6.1).

Two files come out of each run:

- the FlowMonitor CSV, one row per attached car per second (``load_flowmonitor``);
- the Sionna log, one row per base station-car pair per second (``load_sionna_log``).

Column meanings were established from the 2026-10-26 pilot on the owner's Mac
(``<work>/pilot-report.md``). The facts the code relies on:

- ``FlowId`` i belongs to car ``i + 3`` (nodes 0 to 2 are the EPC, 3 to 5 the eNBs, and car names
  use node id - 2).
- ``AvgDelay`` is cumulative since the flow started, not per interval, and is written with only
  6 significant digits, so the recovered per-interval delay can be off by up to a few ms for rows
  with few received packets late in a run. The fix belongs in the ns-3 logging (more digits, or
  log the delay sum).
- Packets sent in one second can arrive in the next, so ``DeltaRxPackets`` can exceed
  ``DeltaTxPackets`` (about 6% of pilot rows). ``IntervalLossRate`` is then forced to 0 by the
  C++ code.
- ``DeltaTxPackets`` / ``DeltaRxPackets`` count packets since the previous logged row, so after a
  gap (car not attached to any cell) they span the whole gap. This includes a car's first row
  when the car only attaches after the start of the run.
- ``Gain`` is the Sionna path gain of the serving link in dB; -300 means "no ray path found",
  which is an artefact of the ray-tracing settings, not a measured outage. The loaders keep the
  -300 (it defines ``no_path``), but every model feature built from a gain replaces it with NaN
  (``gain_or_nan``): fed as a number, it dwarfs the real 60 dB range of the gains and squashes
  them after standardisation. The no-path flags carry the information instead.
- Cars with no serving cell have no row at all for that second.
- The radio columns (``Gain``, ``LOS``) at FlowMonitor row t equal the Sionna log at t - 1:
  the sample is taken before that second's ray-tracing update.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NO_PATH_DB = -300.0
FLOW_TO_CAR_OFFSET = 3

FLOWMONITOR_COLUMNS = {
    "Time": "t",
    "FlowId": "flow_id",
    "CellId": "cell_id",
    "CellLoad": "cell_load",
    "UE_X": "x",
    "UE_Y": "y",
    "Speed": "speed_kmh",
    "Direction": "heading_deg",
    "PacketSize": "pkt_size",
    "DeltaTxPackets": "tx",
    "DeltaRxPackets": "rx",
    "AvgDelay": "avg_delay_cum_s",
    "ThroughputKbps": "tput_kbps",
    "IntervalLossRate": "loss_rate",
    "IntervalJitter": "jitter_sum_s",
    "SINR": "sinr_db",
    "Rsrp": "rsrp_dbm",
    "Gain": "path_gain_db",
    "LOS": "los",
}

# Appended by the owner's delay-logging patch (2026-10-26); absent from the pilot file.
# All three are per interval ("since the previous logged row"), in seconds; p95 and max come from
# a 0.1 ms delay histogram and are NaN when nothing was received.
OPTIONAL_FLOWMONITOR_COLUMNS = {
    "DelaySumInterval": "delay_sum_s",
    "DelayP95Interval": "delay_p95_s",
    "DelayMaxInterval": "delay_max_s",
}

SIONNA_COLUMNS = {
    "tx_id": "bs_id",
    "rx_id": "car_id",
    "rxPower_ns3": "gain_ns3_db",
    "rxPower_sionna": "gain_rt_db",
    "LOS": "los",
    "time": "t",
}


def gain_or_nan(gain: pd.Series | np.ndarray) -> pd.Series | np.ndarray:
    """Path gain in dB with the "no ray path" value (-300) replaced by NaN."""
    no_path = gain <= NO_PATH_DB + 1e-6
    if isinstance(gain, pd.Series):
        return gain.astype(float).mask(no_path)
    return np.where(no_path, np.nan, np.asarray(gain, float))


def load_flowmonitor(path: str | Path) -> pd.DataFrame:
    """Load a FlowMonitor CSV into one row per (car, second), with derived per-interval targets.

    Added columns:

    - ``car_id``: ``"car{FlowId + 3}"``, matching the Sionna log.
    - ``pdr_raw``: ``rx / tx``, which can exceed 1 when packets carry over between seconds.
    - ``pdr``: ``pdr_raw`` clipped to [0, 1]; NaN when nothing was sent. Clipping hides the
      carry-over, so the previous second's PDR is slightly understated; ``rx_carryover`` marks
      these rows.
    - ``mean_delay_s``: mean delay of the packets received in this interval, recovered from the
      cumulative ``AvgDelay`` (delay sum = AvgDelay x cumulative rx). NaN when ``rx == 0``.
    - ``gap_before``: True when this row follows missing seconds (including a first row after
      the start of the run), so its deltas span the gap and it must not be used as a 1-second
      target.
    - ``no_path``: True when the serving link had no ray path (``Gain == -300``).
    - ``delay_p95_s``, ``delay_max_s``: per-interval tail delay, only when the file has the
      ``OPTIONAL_FLOWMONITOR_COLUMNS``; then ``mean_delay_s`` is computed exactly from
      ``DelaySumInterval`` instead of from the rounded cumulative ``AvgDelay``.
    """
    df = pd.read_csv(path)
    missing = set(FLOWMONITOR_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing FlowMonitor columns {sorted(missing)}")
    optional = {k: v for k, v in OPTIONAL_FLOWMONITOR_COLUMNS.items() if k in df.columns}
    columns = {**FLOWMONITOR_COLUMNS, **optional}
    df = df.rename(columns=columns)[list(columns.values())]
    df["t"] = df["t"].astype(int)
    df["car_id"] = "car" + (df["flow_id"] + FLOW_TO_CAR_OFFSET).astype(str)
    df["los"] = df["los"].astype(bool)
    df = df.sort_values(["car_id", "t"]).reset_index(drop=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        df["pdr_raw"] = np.where(df["tx"] > 0, df["rx"] / df["tx"], np.nan)
    df["pdr"] = df["pdr_raw"].clip(0.0, 1.0)
    df["rx_carryover"] = df["rx"] > df["tx"]

    by_car = df.groupby("car_id", sort=False)
    cum_rx = by_car["rx"].cumsum()
    delay_sum = df["avg_delay_cum_s"] * cum_rx
    delta_delay = delay_sum - delay_sum.groupby(df["car_id"]).shift(1).fillna(0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["mean_delay_s"] = np.where(df["rx"] > 0, delta_delay / df["rx"], np.nan)
        if "delay_sum_s" in df.columns:
            df["mean_delay_s"] = np.where(df["rx"] > 0, df["delay_sum_s"] / df["rx"], np.nan)

    # A car's first row counts as following a gap unless it is at the start of the run.
    prev_t = by_car["t"].shift(1).fillna(df["t"].min() - 1)
    df["gap_before"] = df["t"] - prev_t > 1
    df["no_path"] = df["path_gain_db"] <= NO_PATH_DB + 1e-6
    return df


def load_sionna_log(path: str | Path) -> pd.DataFrame:
    """Load the Sionna log: one row per (base station, car, second) with path gains and LoS."""
    df = pd.read_csv(path)
    missing = set(SIONNA_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing Sionna log columns {sorted(missing)}")
    df = df.rename(columns=SIONNA_COLUMNS)[list(SIONNA_COLUMNS.values())]
    df["los"] = df["los"].astype(str).str.contains("True")
    df["t"] = df["t"].round().astype(int)
    df["no_path"] = df["gain_rt_db"] <= NO_PATH_DB + 1e-6
    return df.sort_values(["car_id", "bs_id", "t"]).reset_index(drop=True)


def best_server_features(sionna: pd.DataFrame) -> pd.DataFrame:
    """Per (car, second): the strongest ray-traced link over all base stations.

    Returns ``car_id, t, rt_best_gain_db, rt_best_bs, rt_los_any, rt_n_bs_with_path``, where t
    is the Sionna log time. ``rt_best_gain_db`` is NaN when no base station has a ray path
    (``rt_n_bs_with_path == 0``). These are the ray-traced features at the car's *true* position; in
    the twin experiments (Source B) the same features are computed at *forecast* positions.
    """
    s = sionna.sort_values("gain_rt_db", ascending=False)
    best = s.groupby(["car_id", "t"], sort=False).head(1).set_index(["car_id", "t"])
    grouped = sionna.groupby(["car_id", "t"])
    out = pd.DataFrame(
        {
            "rt_best_gain_db": gain_or_nan(best["gain_rt_db"]),
            "rt_best_bs": best["bs_id"],
            "rt_los_any": grouped["los"].any(),
            "rt_n_bs_with_path": grouped["no_path"].apply(lambda x: int((~x).sum())),
        }
    )
    return out.reset_index()
