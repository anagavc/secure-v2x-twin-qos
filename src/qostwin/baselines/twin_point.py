"""B3: the twin as a point predictor. The ray-traced channel at the target time is mapped to PDR
through a fitted channel-to-PDR curve, with no uncertainty (every quantile is the same value).

In Scenario A the ns-3 LTE model does not expose the SINR the ray tracer implies, so the curve is
fitted on the ray-traced best-server path gain (``oracle_rt_best_gain_db``) instead of SINR: a
logistic curve PDR = 1 / (1 + exp(-(g - g0) / s)), fitted by least squares on the training rows.
TODO(owner): switch to SINR when the twin logs it (Source B).

A logistic curve never reaches 1, while most windows deliver every packet. PDR is a fraction of
a packet count, so predictions are snapped to the packet grid 1/n (``snap_to_packet_grid``),
with n inferred from the spacing of the training targets; values within half a packet of 1 then
become exactly 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

GAIN_COLUMN = "oracle_rt_best_gain_db"


def logistic_curve(g: np.ndarray, g0: float, s: float) -> np.ndarray:
    """PDR as a logistic function of channel gain ``g`` (dB): midpoint ``g0``, width ``s`` (dB)."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(g, float) - g0) / s))


def infer_packets_per_window(pdr: np.ndarray, max_packets: int = 1000) -> int:
    """Packets per window implied by the finest spacing of the observed PDR values."""
    values = np.unique(np.asarray(pdr, float)[np.isfinite(pdr)])
    gaps = np.diff(values)
    gaps = gaps[gaps > 1e-9]
    if gaps.size == 0:
        return max_packets
    return int(min(max(round(1.0 / gaps.min()), 1), max_packets))


def snap_to_packet_grid(pdr: np.ndarray, n_packets: int) -> np.ndarray:
    """Round PDR values to the nearest multiple of 1 / ``n_packets``."""
    return np.round(np.asarray(pdr, float) * n_packets) / n_packets


def fit_pdr_curve(gain: np.ndarray, pdr: np.ndarray) -> tuple[float, float]:
    """Least-squares fit of ``logistic_curve`` to (gain, PDR) pairs; NaN pairs are ignored."""
    gain, pdr = np.asarray(gain, float), np.asarray(pdr, float)
    ok = np.isfinite(gain) & np.isfinite(pdr)
    g, y = gain[ok], pdr[ok]
    p0 = (float(np.median(g)), max(float(np.std(g)) / 4, 1.0))
    (g0, s), _ = curve_fit(logistic_curve, g, y, p0=p0, bounds=([-400, 0.05], [100, 100]))
    return float(g0), float(s)


class TwinPoint:
    """Point forecast of PDR from the ray-traced gain at the target time."""

    def __init__(self, gain_column: str = GAIN_COLUMN):
        self.gain_column = gain_column

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        if self.gain_column not in X_train.columns:
            raise ValueError(f"B3 needs the feature {self.gain_column!r} (set use_oracle: true)")
        self.g0, self.s = fit_pdr_curve(X_train[self.gain_column], y_train)
        self.fallback = float(np.nanmean(y_train))
        self.n_packets = infer_packets_per_window(y_train)

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        gain = X[self.gain_column].to_numpy(float)
        pdr = np.where(np.isfinite(gain), logistic_curve(gain, self.g0, self.s), self.fallback)
        return snap_to_packet_grid(pdr, self.n_packets)

    def predict_quantiles(self, X: pd.DataFrame, qs: np.ndarray) -> np.ndarray:
        return np.repeat(self.predict_point(X)[:, None], len(qs), axis=1)
