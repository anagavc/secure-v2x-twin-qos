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


ERROR_KINDS = ("gaussian", "bias", "ar1", "student")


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
      deviation sigma_p (heavy tails: occasional large errors). Needs df > 2.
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
