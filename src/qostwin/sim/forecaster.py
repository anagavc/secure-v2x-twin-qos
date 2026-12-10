"""Trajectory forecasters for the twin loop (docs/PRD.md section 5, paper Sec. III-F).

At decision time t the twin knows each car's positions up to t and must place the car at t + h
for h = 1..5 s before ray-tracing the scene there. Two forecasters are provided:

- ``ConstantVelocity``: the velocity is the mean displacement per second over the last
  ``window`` seconds;
- ``KalmanCV``: a constant-velocity Kalman filter on (x, y, vx, vy), which smooths position
  noise; its forecast also comes with a position covariance, used to sample trajectories when
  propagating trajectory uncertainty.

Both work on one car's track: a DataFrame with integer seconds ``t`` and positions ``x``, ``y``
(metres). Missing seconds are allowed; forecasts are only made at seconds with a position.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


class ConstantVelocity:
    """Extrapolate the mean velocity of the last ``window`` seconds."""

    def __init__(self, window: int = 3):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window

    def forecast(self, track: pd.DataFrame, horizons: Sequence[int]) -> pd.DataFrame:
        """Rows ``t, h, x_hat, y_hat`` for every second of ``track`` and every horizon."""
        track = track.sort_values("t")
        t = track["t"].to_numpy()
        pos = track[["x", "y"]].to_numpy(float)
        rows = []
        for i in range(len(t)):
            j = np.searchsorted(t, t[i] - self.window)  # first second within the window
            dt = t[i] - t[j]
            vel = (pos[i] - pos[j]) / dt if dt > 0 else np.zeros(2)
            for h in horizons:
                x_hat, y_hat = pos[i] + vel * h
                rows.append((t[i], h, x_hat, y_hat))
        return pd.DataFrame(rows, columns=["t", "h", "x_hat", "y_hat"])


class KalmanCV:
    """Constant-velocity Kalman filter; forecasts are the filter's h-step predictions.

    ``accel_std`` (m/s^2) sets the process noise (white acceleration); ``pos_std`` (m) is the
    measurement noise of the observed positions.
    """

    def __init__(self, accel_std: float = 1.0, pos_std: float = 1.0):
        self.accel_std, self.pos_std = accel_std, pos_std

    @staticmethod
    def _transition(dt: float) -> np.ndarray:
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        return f

    def _process_noise(self, dt: float) -> np.ndarray:
        q1 = np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]) * self.accel_std**2
        q = np.zeros((4, 4))
        q[np.ix_([0, 2], [0, 2])] = q1
        q[np.ix_([1, 3], [1, 3])] = q1
        return q

    def filter(self, track: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Filtered states (n, 4) and covariances (n, 4, 4) at each second of the track."""
        track = track.sort_values("t")
        t = track["t"].to_numpy()
        z = track[["x", "y"]].to_numpy(float)
        h_mat = np.zeros((2, 4))
        h_mat[0, 0] = h_mat[1, 1] = 1.0
        r = np.eye(2) * self.pos_std**2
        state = np.array([z[0, 0], z[0, 1], 0.0, 0.0])
        cov = np.diag([self.pos_std**2, self.pos_std**2, 100.0, 100.0])
        states, covs = [], []
        for i in range(len(t)):
            if i > 0:
                dt = float(t[i] - t[i - 1])
                f = self._transition(dt)
                state = f @ state
                cov = f @ cov @ f.T + self._process_noise(dt)
                innov = z[i] - h_mat @ state
                s = h_mat @ cov @ h_mat.T + r
                gain = cov @ h_mat.T @ np.linalg.inv(s)
                state = state + gain @ innov
                cov = (np.eye(4) - gain @ h_mat) @ cov
            states.append(state.copy())
            covs.append(cov.copy())
        return t, np.array(states), np.array(covs)

    def nis(self, track: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Normalised innovation squared of each position report after the first.

        NIS_i = v_i^T S_i^{-1} v_i, with v_i the difference between the reported position and
        the filter's prediction, and S_i its predicted covariance. If the reports follow the
        filter's model, NIS_i is chi-square with 2 degrees of freedom; a falsified jump in the
        reported position makes it large (attack detector D1). Returns ``(t, nis)`` for seconds
        2..n of the track.
        """
        track = track.sort_values("t")
        t = track["t"].to_numpy()
        z = track[["x", "y"]].to_numpy(float)
        h_mat = np.zeros((2, 4))
        h_mat[0, 0] = h_mat[1, 1] = 1.0
        r = np.eye(2) * self.pos_std**2
        state = np.array([z[0, 0], z[0, 1], 0.0, 0.0])
        cov = np.diag([self.pos_std**2, self.pos_std**2, 100.0, 100.0])
        out = np.empty(max(len(t) - 1, 0))
        for i in range(1, len(t)):
            dt = float(t[i] - t[i - 1])
            f = self._transition(dt)
            state = f @ state
            cov = f @ cov @ f.T + self._process_noise(dt)
            innov = z[i] - h_mat @ state
            s = h_mat @ cov @ h_mat.T + r
            out[i - 1] = float(innov @ np.linalg.solve(s, innov))
            gain = cov @ h_mat.T @ np.linalg.inv(s)
            state = state + gain @ innov
            cov = (np.eye(4) - gain @ h_mat) @ cov
        return t[1:], out

    def forecast(
        self, track: pd.DataFrame, horizons: Sequence[int], with_cov: bool = False
    ) -> pd.DataFrame:
        """Rows ``t, h, x_hat, y_hat`` (plus ``var_x, var_y, cov_xy`` with ``with_cov``)."""
        t, states, covs = self.filter(track)
        rows = []
        for i in range(len(t)):
            for h in horizons:
                f = self._transition(float(h))
                mean = f @ states[i]
                row = [t[i], h, mean[0], mean[1]]
                if with_cov:
                    p = f @ covs[i] @ f.T + self._process_noise(float(h))
                    row += [p[0, 0], p[1, 1], p[0, 1]]
                rows.append(row)
        cols = ["t", "h", "x_hat", "y_hat"] + (["var_x", "var_y", "cov_xy"] if with_cov else [])
        return pd.DataFrame(rows, columns=cols)


def forecast_all(
    tracks: pd.DataFrame, forecaster, horizons: Sequence[int] = (1, 2, 3, 4, 5)
) -> pd.DataFrame:
    """Forecast every car of ``tracks`` (columns ``car_id, t, x, y``)."""
    parts = []
    for car, track in tracks.groupby("car_id", sort=True):
        out = forecaster.forecast(track[["t", "x", "y"]].dropna(), horizons)
        parts.append(out.assign(car_id=car))
    out = pd.concat(parts, ignore_index=True)
    return out[["car_id", *[c for c in out.columns if c != "car_id"]]]


def forecast_error(forecasts: pd.DataFrame, tracks: pd.DataFrame) -> pd.DataFrame:
    """Add the true position at t + h and the Euclidean forecast error ``err_m``.

    Rows whose target second has no true position get NaN. For evaluation only: the error is
    never a model input.
    """
    truth = tracks[["car_id", "t", "x", "y"]].rename(columns={"t": "t_target"})
    out = forecasts.assign(t_target=forecasts["t"] + forecasts["h"]).merge(
        truth, on=["car_id", "t_target"], how="left"
    )
    out["err_m"] = np.hypot(out["x_hat"] - out["x"], out["y_hat"] - out["y"])
    return out.drop(columns="t_target")


def forecast_lagged(
    tracks: pd.DataFrame, forecaster, horizons: Sequence[int] = (1, 2, 3, 4, 5), lag_s: int = 1
) -> pd.DataFrame:
    """Forecast positions for target windows ``(t + h - 1, t + h]`` of a lagged channel model.

    In ns3-rt-mobility the channel used during the window ending at t + h is ray-traced at
    t + h - ``lag_s``, so the twin must place the vehicles there: it forecasts k = h - lag_s
    steps ahead (k = 0 is the filtered position at t) and labels the result with h, so the keys
    (car, t, h) still name the target window. ``lag_s = 0`` is ``forecast_all``.
    """
    steps = [int(h) - int(lag_s) for h in horizons]
    if min(steps) < 0:
        raise ValueError("lag_s must not exceed the smallest horizon")
    out = forecast_all(tracks, forecaster, steps)
    out["h"] = out["h"] + int(lag_s)
    return out
