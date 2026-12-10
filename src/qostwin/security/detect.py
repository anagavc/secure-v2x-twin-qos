"""Attack detectors for the twin (paper: defences D1 to D3) and their scores.

- D1, motion check: the normalised innovation squared (NIS) of the constant-velocity Kalman
  filter that the twin already runs on each car's reported positions. Under the filter's model
  the NIS of one report is chi-square with 2 degrees of freedom; a jump in the reported position
  gives a large NIS.
- D2, twin-measurement check: the twin predicts the path gain a car should measure at its
  reported position; the car reports what it measured. Their difference is standardised with a
  median and MAD fitted on clean data.
- D3, honesty monitor: under a calibrated forecast the probability integral transform (PIT) of
  each outcome is uniform. A car whose PIT values drift towards 0 or 1 (outcomes systematically
  below or above the forecast, for example because its reports are false) is flagged.

Each detector turns a per-row score into an alarm with a CUSUM per stream (one stream = one
car in one run), so that weak but persistent evidence adds up and single outliers do not
trigger. ``detection_metrics`` scores alarms against the ground truth of the attack schedule.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def kalman_nis(tracks: pd.DataFrame, kalman) -> pd.DataFrame:
    """NIS of every reported position after the first, per car (columns ``car_id, t, nis``).

    ``kalman`` is a ``qostwin.sim.forecaster.KalmanCV``.
    """
    parts = []
    for car, track in tracks.groupby("car_id", sort=True):
        t, nis = kalman.nis(track[["t", "x", "y"]].dropna())
        parts.append(pd.DataFrame({"car_id": car, "t": t, "nis": nis}))
    return pd.concat(parts, ignore_index=True)


class EmpiricalScore:
    """Map a raw detector statistic to a known null distribution with its clean-data ECDF.

    The NIS of a real vehicle track is far from chi-square (turns, stops and starts), and the
    twin-measurement residual is heavy-tailed. Fitted on clean calibration data, the empirical
    CDF F turns any statistic x into ``exp_score(x) = -log(1 - F(x))``, which is Exp(1) on clean
    data, or ``normal_score(x) = Phi^-1(F(x))``, which is N(0, 1). F is the mid-rank ECDF,
    clipped to [1/(2n), 1 - 1/(2n)] so that scores stay finite. NaN maps to NaN.
    """

    def fit(self, x: np.ndarray) -> EmpiricalScore:
        x = np.asarray(x, float)
        x = np.sort(x[np.isfinite(x)])
        if x.size == 0:
            raise ValueError("no finite values to fit")
        self.sorted = x
        return self

    def cdf(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        n = self.sorted.size
        lo = np.searchsorted(self.sorted, x, side="left")
        hi = np.searchsorted(self.sorted, x, side="right")
        f = (lo + hi) / (2.0 * n)
        f = np.clip(f, 0.5 / n, 1 - 0.5 / n)
        return np.where(np.isfinite(x), f, np.nan)

    def exp_score(self, x: np.ndarray) -> np.ndarray:
        return -np.log1p(-self.cdf(x))

    def normal_score(self, x: np.ndarray) -> np.ndarray:
        from scipy.stats import norm

        return norm.ppf(self.cdf(x))


class RobustResidual:
    """Standardise a residual with the median and MAD of clean (unattacked) data."""

    def fit(self, residual: np.ndarray) -> RobustResidual:
        r = np.asarray(residual, float)
        r = r[np.isfinite(r)]
        if r.size == 0:
            raise ValueError("no finite residuals to fit")
        self.center = float(np.median(r))
        mad = float(np.median(np.abs(r - self.center)))
        self.scale = max(1.4826 * mad, 1e-6)  # 1.4826 MAD = std for Gaussian data
        return self

    def zscore(self, residual: np.ndarray) -> np.ndarray:
        return (np.asarray(residual, float) - self.center) / self.scale


def cusum(
    score: np.ndarray,
    stream: np.ndarray,
    t: np.ndarray,
    drift: float,
    threshold: float,
    reset: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided CUSUM per stream in time order: S_t = max(0, S_{t-1} + score_t - drift).

    Returns the statistic and the alarm (S_t > threshold) for every row, in the input order.
    NaN scores leave the statistic unchanged. With ``reset`` the statistic restarts at 0 after
    an alarm, so that an alarm marks the start of evidence rather than staying on forever.
    """
    score = np.asarray(score, float)
    stream, t = np.asarray(stream), np.asarray(t)
    stat = np.zeros(len(score))
    alarm = np.zeros(len(score), dtype=bool)
    order = np.lexsort((t, stream))
    s, prev = 0.0, None
    for i in order:
        if stream[i] != prev:
            s, prev = 0.0, stream[i]
        if np.isfinite(score[i]):
            s = max(0.0, s + score[i] - drift)
        stat[i] = s
        if s > threshold:
            alarm[i] = True
            if reset:
                s = 0.0
    return stat, alarm


def two_sided_cusum(
    z: np.ndarray, stream: np.ndarray, t: np.ndarray, drift: float, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """CUSUM for a shift of a standardised score ``z`` in either direction."""
    up, a_up = cusum(z, stream, t, drift, threshold)
    down, a_down = cusum(-np.asarray(z, float), stream, t, drift, threshold)
    return np.maximum(up, down), a_up | a_down


def pit_z(pit: np.ndarray) -> np.ndarray:
    """PIT values standardised under uniformity: (PIT - 1/2) / sqrt(1/12)."""
    return (np.asarray(pit, float) - 0.5) * np.sqrt(12.0)


def episodes(attacked: np.ndarray, stream: np.ndarray, t: np.ndarray) -> list[np.ndarray]:
    """Row indices of each attack episode: runs of consecutive attacked seconds per stream."""
    attacked, stream, t = np.asarray(attacked, bool), np.asarray(stream), np.asarray(t)
    order = np.lexsort((t, stream))
    out, cur = [], []
    for k, i in enumerate(order):
        if attacked[i]:
            j = order[k - 1] if k else None
            contiguous = (
                cur
                and j is not None
                and stream[j] == stream[i]
                and t[i] - t[j] == 1
                and attacked[j]
            )
            if not contiguous and cur:
                out.append(np.array(cur))
                cur = []
            cur.append(i)
        elif cur:
            out.append(np.array(cur))
            cur = []
    if cur:
        out.append(np.array(cur))
    return out


def detection_metrics(
    alarm: np.ndarray, attacked: np.ndarray, stream: np.ndarray, t: np.ndarray
) -> dict[str, float]:
    """Episode detection rate, median detection delay and false-alarm rate.

    - ``detection_rate``: share of attack episodes with at least one alarm while active;
    - ``delay_s``: median seconds from the start of a detected episode to its first alarm
      (0 = alarm in the first attacked second);
    - ``false_alarm_rate``: share of clean rows (no attack) with an alarm;
    - ``n_episodes``, ``n_clean``: the counts behind the rates.
    """
    alarm, attacked, t = np.asarray(alarm, bool), np.asarray(attacked, bool), np.asarray(t)
    eps = episodes(attacked, stream, t)
    delays = []
    for rows in eps:
        rows = rows[np.argsort(t[rows])]
        hit = np.flatnonzero(alarm[rows])
        if hit.size:
            delays.append(float(t[rows[hit[0]]] - t[rows[0]]))
    clean = ~attacked
    return {
        "detection_rate": len(delays) / len(eps) if eps else float("nan"),
        "delay_s": float(np.median(delays)) if delays else float("nan"),
        "false_alarm_rate": float(alarm[clean].mean()) if clean.any() else float("nan"),
        "n_episodes": float(len(eps)),
        "n_clean": float(clean.sum()),
    }


def hold(alarm: np.ndarray, stream: np.ndarray, t: np.ndarray, hold_s: int) -> np.ndarray:
    """Keep a flag on for ``hold_s`` seconds after each alarm, per stream (the gate's memory)."""
    alarm, stream, t = np.asarray(alarm, bool), np.asarray(stream), np.asarray(t)
    out = np.zeros(len(alarm), dtype=bool)
    order = np.lexsort((t, stream))
    prev, until = None, -np.inf
    for i in order:
        if stream[i] != prev:
            prev, until = stream[i], -np.inf
        if alarm[i]:
            until = t[i] + hold_s
        out[i] = t[i] < until or alarm[i]
    return out


def combine(*flags: Sequence[bool]) -> np.ndarray:
    """A row is flagged if any detector flags it."""
    return np.logical_or.reduce([np.asarray(f, bool) for f in flags])


def hold_escalating(
    alarm: np.ndarray,
    stream: np.ndarray,
    t: np.ndarray,
    hold_s: int,
    factor: float = 2.0,
    max_hold_s: int = 3600,
    forgive_s: int = 300,
) -> np.ndarray:
    """Like ``hold``, but a stream that raises alarms again is distrusted for longer.

    The k-th alarm of a stream holds the flag for ``hold_s * factor**(k-1)`` seconds (at most
    ``max_hold_s``). A stream with no alarm for ``forgive_s`` seconds after its flag ends starts
    again at k = 1. An honest car with a rare false alarm is flagged for ``hold_s`` as before; a
    car that keeps lying is soon kept out for good, so its reports stop leaking into the
    calibration each time the plain hold runs out and the detector has to rebuild its evidence.
    """
    alarm, stream, t = np.asarray(alarm, bool), np.asarray(stream), np.asarray(t)
    out = np.zeros(len(alarm), dtype=bool)
    order = np.lexsort((t, stream))
    prev, until, k = None, -np.inf, 0
    for i in order:
        if stream[i] != prev:
            prev, until, k = stream[i], -np.inf, 0
        if alarm[i]:
            if t[i] >= until + forgive_s:
                k = 0
            k += 1
            until = max(until, t[i] + min(hold_s * factor ** (k - 1), max_hold_s))
        out[i] = t[i] < until or alarm[i]
    return out


def audit_alarms(
    tampered: np.ndarray, n_features: int, rate: float, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Spot audit of the twin's feature store (defence D4 against S4).

    Each car-second the twin re-traces each of its ``n_features`` stored feature rows (one per
    horizon) with probability ``rate`` and compares the result with the stored value. The ray
    tracer is deterministic (fixed seed), so an honest row always matches and a tampered row
    never does: the audit has no false alarms, and it catches a tampered car-second with
    probability 1 - (1 - rate) ** n_features. Returns (audited, alarm) per row.
    """
    rng = np.random.default_rng(seed)
    p = 1.0 - (1.0 - rate) ** n_features
    audited = rng.random(len(tampered)) < p
    return audited, audited & np.asarray(tampered, bool)
