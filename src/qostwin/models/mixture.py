"""Gaussian mixture helpers that need only NumPy and SciPy (used by the MDN, M3)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def mixture_quantiles(
    w: np.ndarray, mu: np.ndarray, sigma: np.ndarray, qs: np.ndarray, n_iter: int = 60
) -> np.ndarray:
    """Quantiles of per-row Gaussian mixtures by bisection on the mixture CDF.

    ``w``, ``mu``, ``sigma`` have shape ``(n, k)``; returns shape ``(n, len(qs))``.
    """
    qs = np.asarray(qs, float)
    lo = np.repeat((mu - 10 * sigma).min(axis=1, keepdims=True), qs.size, axis=1)
    hi = np.repeat((mu + 10 * sigma).max(axis=1, keepdims=True), qs.size, axis=1)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        cdf = w[:, None, :] * stats.norm.cdf((mid[:, :, None] - mu[:, None, :]) / sigma[:, None, :])
        below = cdf.sum(axis=2) < qs[None, :]
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)
