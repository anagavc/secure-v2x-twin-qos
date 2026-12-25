"""Noise injection for the twin experiments (docs/PRD.md section 5): the twin sees positions
with error of standard deviation ``sigma_p`` metres, so that the effect of trajectory error on
the forecast can be measured (E3)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_position_noise(
    tracks: pd.DataFrame, sigma_p: float, seed: int = 0, columns: tuple[str, str] = ("x", "y")
) -> pd.DataFrame:
    """Copy of ``tracks`` with independent N(0, sigma_p^2) noise added to each coordinate."""
    if sigma_p < 0:
        raise ValueError("sigma_p must be >= 0")
    out = tracks.copy()
    if sigma_p == 0:
        return out
    rng = np.random.default_rng(seed)
    for col in columns:
        out[col] = out[col].to_numpy(float) + rng.normal(0.0, sigma_p, len(out))
    return out


ERROR_KINDS = ("gaussian", "bias", "ar1", "student", "gnss", "gnss_odo")

# Realistic positioning (reviewer request for urban GNSS): a fast multipath component and a slow
# bias that wanders, both first-order Gauss-Markov per coordinate. Shares of the variance and
# correlation times; the total per-coordinate standard deviation is sigma_p.
GNSS_FAST_TAU_S, GNSS_SLOW_TAU_S, GNSS_SLOW_SHARE = 20.0, 300.0, 0.25
# GNSS + odometry fusion: wheel-speed scale noise, yaw-rate bias (per car) and noise.
ODO_SPEED_NOISE, YAW_BIAS_DEG_S, YAW_NOISE_DEG_S, HEADING0_DEG = 0.015, 0.2, 0.5, 5.0
# The fixes' errors are correlated in time, so the filter weights them as if their variance were
# GNSS_R_SCALE times larger; steps longer than ODO_MAX_STEP_M in one second (the mobility model
# moving a car to a new route) or gaps in the track restart the filter at the GNSS fix.
GNSS_R_SCALE, ODO_MAX_STEP_M = 1.0, 30.0


def add_position_error(
    tracks: pd.DataFrame,
    kind: str,
    sigma_p: float,
    seed: int = 0,
    rho: float = 0.9,
    df: float = 3.0,
    columns: tuple[str, str] = ("x", "y"),
) -> pd.DataFrame:
    """Copy of ``tracks`` with position errors of per-coordinate standard deviation ``sigma_p``.

    ``kind`` sets the error model, so that errors other than independent Gaussian noise can be
    tested (reviewer comment 3):

    - ``gaussian``: independent N(0, sigma_p^2) each second (as ``add_position_noise``);
    - ``bias``: one constant offset per car, N(0, sigma_p^2) per coordinate (a systematic bias,
      for example a receiver with a wrong correction);
    - ``ar1``: errors correlated over time, e_t = rho e_{t-1} + sqrt(1 - rho^2) w_t with
      w_t ~ N(0, sigma_p^2), so the marginal standard deviation is sigma_p (multipath in a
      street canyon gives errors that persist for seconds);
    - ``student``: independent Student-t errors with ``df`` degrees of freedom scaled to standard
      deviation sigma_p (heavy tails: occasional large errors). Needs df > 2;
    - ``gnss``: urban-GNSS-like error, the sum of a fast Gauss-Markov component (correlation
      time ``GNSS_FAST_TAU_S``, multipath) and a slow one (``GNSS_SLOW_TAU_S``, a wandering
      bias) holding ``GNSS_SLOW_SHARE`` of the variance; total standard deviation sigma_p;
    - ``gnss_odo``: the ``gnss`` fixes fused with odometry by an extended Kalman filter
      (``fuse_gnss_odometry``): wheel speed with ``ODO_SPEED_NOISE`` relative noise and yaw rate
      with a per-car bias and white noise, both derived from the true track. The reported
      position is the filter's estimate, so its error is whatever the fusion achieves.
    """
    if kind not in ERROR_KINDS:
        raise ValueError(f"kind must be one of {ERROR_KINDS}, not {kind!r}")
    if sigma_p < 0:
        raise ValueError("sigma_p must be >= 0")
    out = tracks.copy()
    if sigma_p == 0:
        return out
    if kind == "gaussian":  # same draws as add_position_noise, so earlier runs reproduce
        return add_position_noise(tracks, sigma_p, seed=seed, columns=columns)
    rng = np.random.default_rng(seed)
    n = len(out)
    if kind == "student":
        if df <= 2:
            raise ValueError("df must be > 2 for a finite standard deviation")
        err = rng.standard_t(df, (n, 2)) * sigma_p / np.sqrt(df / (df - 2))
    elif kind in ("gnss", "gnss_odo"):
        err = np.zeros((n, 2))
        t_all = out["t"].to_numpy(float)
        xy_all = out[list(columns)].to_numpy(float)
        for _, rows in out.groupby("car_id", sort=True).indices.items():
            rows = rows[np.argsort(t_all[rows], kind="stable")]
            t = t_all[rows]
            e = gauss_markov(t, sigma_p * np.sqrt(1 - GNSS_SLOW_SHARE), GNSS_FAST_TAU_S, rng)
            e += gauss_markov(t, sigma_p * np.sqrt(GNSS_SLOW_SHARE), GNSS_SLOW_TAU_S, rng)
            if kind == "gnss":
                err[rows] = e
            else:
                truth = xy_all[rows]
                err[rows] = fuse_gnss_odometry(t, truth, truth + e, sigma_p, rng) - truth
    else:
        err = np.zeros((n, 2))
        for _, rows in out.groupby("car_id", sort=True).indices.items():
            rows = rows[np.argsort(out["t"].to_numpy()[rows], kind="stable")]
            if kind == "bias":
                err[rows] = rng.normal(0.0, sigma_p, 2)
            else:  # ar1
                w = rng.normal(0.0, sigma_p, (len(rows), 2))
                e = np.empty_like(w)
                e[0] = w[0]
                for i in range(1, len(rows)):
                    e[i] = rho * e[i - 1] + np.sqrt(1 - rho**2) * w[i]
                err[rows] = e
    for j, col in enumerate(columns):
        out[col] = out[col].to_numpy(float) + err[:, j]
    return out


def gauss_markov(t: np.ndarray, sigma: float, tau: float, rng: np.random.Generator) -> np.ndarray:
    """First-order Gauss-Markov error in 2-D at times ``t`` (s): stationary standard deviation
    ``sigma`` per coordinate, correlation exp(-dt / tau) between samples ``dt`` apart."""
    e = np.empty((len(t), 2))
    e[0] = rng.normal(0.0, sigma, 2)
    for i in range(1, len(t)):
        rho = np.exp(-(t[i] - t[i - 1]) / tau)
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho**2) * rng.normal(0.0, sigma, 2)
    return e


def fuse_gnss_odometry(
    t: np.ndarray, truth: np.ndarray, gnss: np.ndarray, sigma_gnss: float, rng: np.random.Generator
) -> np.ndarray:
    """Extended Kalman filter with state (x, y, heading) for one car: predicts with odometry
    (wheel speed and yaw rate, simulated from the true track with noise and a yaw-rate bias)
    and corrects with the GNSS fixes (standard deviation ``sigma_gnss`` per coordinate).
    Returns the filtered positions, shape (len(t), 2)."""
    n = len(t)
    d = np.diff(truth, axis=0)
    dist = np.hypot(d[:, 0], d[:, 1])
    head = np.empty(n)
    head[0] = np.arctan2(d[0, 1], d[0, 0]) if n > 1 and dist[0] > 0.05 else 0.0
    for i in range(1, n):
        head[i] = np.arctan2(d[i - 1, 1], d[i - 1, 0]) if dist[i - 1] > 0.05 else head[i - 1]
    yaw_bias = np.deg2rad(rng.normal(0.0, YAW_BIAS_DEG_S))
    x = np.array([gnss[0, 0], gnss[0, 1], head[0] + np.deg2rad(rng.normal(0, HEADING0_DEG))])
    p_cov = np.diag([sigma_gnss**2, sigma_gnss**2, np.deg2rad(HEADING0_DEG) ** 2])
    r_cov = np.eye(2) * GNSS_R_SCALE * max(sigma_gnss, 1e-3) ** 2
    out = np.empty((n, 2))
    out[0] = x[:2]
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        if dt > 1.5 or dist[i - 1] > ODO_MAX_STEP_M * dt:  # restart at the fix
            x = np.array(
                [gnss[i, 0], gnss[i, 1], head[i] + np.deg2rad(rng.normal(0, HEADING0_DEG))]
            )
            p_cov = np.diag([sigma_gnss**2, sigma_gnss**2, np.deg2rad(HEADING0_DEG) ** 2])
            out[i] = x[:2]
            continue
        dpsi = np.angle(np.exp(1j * (head[i] - head[i - 1])))
        s_meas = dist[i - 1] * (1 + rng.normal(0.0, ODO_SPEED_NOISE))
        w_meas = dpsi + (yaw_bias + rng.normal(0.0, np.deg2rad(YAW_NOISE_DEG_S))) * dt
        mid = x[2] + w_meas  # heading of the step from t[i-1] to t[i]
        x = np.array([x[0] + s_meas * np.cos(mid), x[1] + s_meas * np.sin(mid), x[2] + w_meas])
        jac = np.array([[1, 0, -s_meas * np.sin(mid)], [0, 1, s_meas * np.cos(mid)], [0, 0, 1]])
        s_std = ODO_SPEED_NOISE * s_meas + 0.05
        b = np.array([[np.cos(mid), 0], [np.sin(mid), 0], [0, 1]])
        q_in = np.diag([s_std**2, (np.deg2rad(YAW_NOISE_DEG_S) ** 2 + yaw_bias**2) * dt**2])
        p_cov = jac @ p_cov @ jac.T + b @ q_in @ b.T + np.diag([1e-4, 1e-4, 1e-6])
        h = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        k = p_cov @ h.T @ np.linalg.inv(h @ p_cov @ h.T + r_cov)
        x = x + k @ (gnss[i] - x[:2])
        p_cov = (np.eye(3) - k @ h) @ p_cov
        out[i] = x[:2]
    return out


def sample_positions(forecasts: pd.DataFrame, n_samples: int, seed: int = 0) -> pd.DataFrame:
    """Draw ``n_samples`` positions per forecast row from N((x_hat, y_hat), Sigma).

    ``forecasts`` needs ``var_x, var_y, cov_xy`` (``KalmanCV.forecast(..., with_cov=True)``).
    Returns the rows repeated ``n_samples`` times with a ``sample`` index and sampled
    ``x_hat, y_hat``: the positions to ray-trace for trajectory-uncertainty propagation.
    """
    rng = np.random.default_rng(seed)
    n = len(forecasts)
    cov = np.empty((n, 2, 2))
    cov[:, 0, 0] = forecasts["var_x"].to_numpy(float)
    cov[:, 1, 1] = forecasts["var_y"].to_numpy(float)
    cov[:, 0, 1] = cov[:, 1, 0] = forecasts["cov_xy"].to_numpy(float)
    chol = np.linalg.cholesky(cov + 1e-9 * np.eye(2))
    z = rng.standard_normal((n, n_samples, 2))
    offsets = np.einsum("nij,nsj->nsi", chol, z)
    mean = forecasts[["x_hat", "y_hat"]].to_numpy(float)
    xy = mean[:, None, :] + offsets
    out = forecasts.loc[forecasts.index.repeat(n_samples)].reset_index(drop=True)
    out["sample"] = np.tile(np.arange(n_samples), n)
    out["x_hat"], out["y_hat"] = xy[:, :, 0].ravel(), xy[:, :, 1].ravel()
    return out
