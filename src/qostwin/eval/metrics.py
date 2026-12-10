"""Evaluation metrics for probabilistic QoS forecasts (docs/PRD.md section 8, paper Sec. III-H).

Conventions used throughout:

- ``y`` has shape ``(n,)``: realised outcomes.
- ``q`` has shape ``(n, k)``: predicted quantiles, one column per level in ``taus``.
- ``taus`` has shape ``(k,)``: strictly increasing quantile levels in (0, 1).

Every metric here is reported per horizon by the caller; these functions do not know about
horizons.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats

DEFAULT_TAUS = np.array([0.025, 0.05, *np.round(np.arange(0.1, 0.91, 0.1), 2), 0.95, 0.975])
DEFAULT_LEVELS = (0.8, 0.9, 0.95)


def _check_quantiles(y: np.ndarray, q: np.ndarray, taus: np.ndarray) -> None:
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D, got shape {y.shape}")
    if q.shape != (y.shape[0], taus.shape[0]):
        raise ValueError(f"q must have shape {(y.shape[0], taus.shape[0])}, got {q.shape}")
    if np.any(np.diff(taus) <= 0) or taus[0] <= 0 or taus[-1] >= 1:
        raise ValueError("taus must be strictly increasing and inside (0, 1)")


def pinball_loss(y: np.ndarray, q: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Pinball loss rho_tau(y - q_tau) per sample and level, shape ``(n, k)``."""
    y, q, taus = np.asarray(y, float), np.asarray(q, float), np.asarray(taus, float)
    _check_quantiles(y, q, taus)
    u = y[:, None] - q
    return u * (taus[None, :] - (u < 0))


def quantile_weights(taus: np.ndarray) -> np.ndarray:
    """Share of (0, 1) that each level stands for: cells cut at the midpoints between levels.

    With the uneven default grid the outer levels stand for less of the distribution than the
    central ones (0.0375 for 0.025 against 0.1 for 0.5); the weights sum to 1.
    """
    taus = np.asarray(taus, float)
    edges = np.concatenate([[0.0], (taus[1:] + taus[:-1]) / 2, [1.0]])
    return np.diff(edges)


def crps_from_quantiles(y: np.ndarray, q: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """CRPS approximated from quantiles: 2 * sum_tau w_tau rho_tau(y - q_tau). Shape ``(n,)``.

    A Riemann approximation of CRPS = 2 * integral_0^1 rho_tau d tau, with each level weighted by
    the share of (0, 1) it stands for (``quantile_weights``). Equal weights would overweight the
    tails of an uneven grid: on the default grid they understate the CRPS of a Gaussian by about
    15%, while these weights match it to within 0.5%. For a point forecast (all quantiles equal)
    it is the absolute error.
    """
    w = quantile_weights(taus)
    return 2.0 * (pinball_loss(y, q, taus) * w[None, :]).sum(axis=1)


def crps_from_samples(y: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """CRPS from an ensemble of samples, shape ``(n, m)``: E|X - y| - 0.5 E|X - X'|.

    With a single sample (a point forecast) this equals the absolute error.
    """
    y = np.asarray(y, float)
    samples = np.asarray(samples, float)
    if samples.ndim != 2 or samples.shape[0] != y.shape[0]:
        raise ValueError(f"samples must have shape (n, m) with n={y.shape[0]}")
    term1 = np.abs(samples - y[:, None]).mean(axis=1)
    # E|X - X'| via sorted samples: O(m log m) instead of O(m^2).
    s = np.sort(samples, axis=1)
    m = s.shape[1]
    weights = 2.0 * np.arange(1, m + 1) - m - 1
    term2 = (s * weights[None, :]).sum(axis=1) / (m * m)
    return term1 - term2


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form CRPS of a Gaussian forecast N(mu, sigma^2) (Gneiting and Raftery, 2007)."""
    y, mu, sigma = np.asarray(y, float), np.asarray(mu, float), np.asarray(sigma, float)
    if np.any(sigma <= 0):
        raise ValueError("sigma must be positive")
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def central_interval(
    q: np.ndarray, taus: np.ndarray, level: float
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds of the central ``level`` interval from the quantile grid.

    The levels (1 - level) / 2 and (1 + level) / 2 must both be on the grid; no interpolation is
    done, so a missing level is an error rather than a silent approximation.
    """
    taus = np.asarray(taus, float)
    lo_tau, hi_tau = (1 - level) / 2, (1 + level) / 2
    lo_idx = np.flatnonzero(np.isclose(taus, lo_tau))
    hi_idx = np.flatnonzero(np.isclose(taus, hi_tau))
    if lo_idx.size != 1 or hi_idx.size != 1:
        raise ValueError(f"levels {lo_tau:.3f} and {hi_tau:.3f} must both be in taus")
    q = np.asarray(q, float)
    return q[:, lo_idx[0]], q[:, hi_idx[0]]


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Fraction of outcomes inside [lo, hi] (closed interval)."""
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_width(lo: np.ndarray, hi: np.ndarray) -> float:
    """Mean interval width, the sharpness measure used in the paper."""
    return float(np.mean(np.asarray(hi, float) - np.asarray(lo, float)))


def coverage_by_group(
    y: np.ndarray, lo: np.ndarray, hi: np.ndarray, groups: Sequence
) -> dict[object, float]:
    """Coverage within each group (for example LoS vs NLoS, speed band, load level)."""
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    groups = np.asarray(groups)
    return {
        g: coverage(y[groups == g], lo[groups == g], hi[groups == g]) for g in np.unique(groups)
    }


def pit_from_quantiles(y: np.ndarray, q: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Probability integral transform F_hat(y) by linear interpolation of the quantile function.

    Outcomes below the lowest (above the highest) predicted quantile get the lowest (highest)
    level in ``taus``; with the default grid that piles mass at 0.025 and 0.975 rather than at
    0 and 1, which is visible in the PIT histogram and is a known limitation of finite grids.
    """
    y, q, taus = np.asarray(y, float), np.asarray(q, float), np.asarray(taus, float)
    _check_quantiles(y, q, taus)
    q_sorted = np.sort(q, axis=1)
    return np.array([np.interp(yi, qi, taus) for yi, qi in zip(y, q_sorted, strict=True)])


def pit_randomized_from_quantiles(
    y: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray,
    seed: int = 0,
    lower: float | None = None,
    upper: float | None = None,
) -> np.ndarray:
    """Randomised PIT for targets with point masses (Czado et al., 2009).

    When several predicted quantiles equal y (for PDR, many forecasts put mass exactly at 1),
    the predictive CDF jumps at y and the plain PIT is not uniform even for a perfect forecast.
    The randomised PIT draws uniformly between F(y-) and F(y), here the lowest and highest grid
    levels whose quantile equals y. Where no quantile equals y it is the plain PIT.

    ``lower`` and ``upper`` are the bounds of the target's range (0 and 1 for PDR). When y sits
    on a bound and the outermost quantile on that side equals it, the forecast puts all the mass
    beyond the grid there too, so F(y) = 1 at the upper bound (F(y-) = 0 at the lower one).
    Without this the PIT of a perfect forecast never exceeds the top grid level (0.975), and the
    top bin of the histogram looks too light.
    """
    y, q, taus = np.asarray(y, float), np.asarray(q, float), np.asarray(taus, float)
    pit = pit_from_quantiles(y, q, taus)
    q_sorted = np.sort(q, axis=1)
    tied = np.isclose(q_sorted, y[:, None])
    has_tie = tied.any(axis=1)
    if has_tie.any():
        t = tied[has_tie]
        lo = np.where(t, taus[None, :], np.inf).min(axis=1)
        hi = np.where(t, taus[None, :], -np.inf).max(axis=1)
        y_t = y[has_tie]
        if upper is not None:
            hi = np.where(np.isclose(y_t, upper) & t[:, -1], 1.0, hi)
        if lower is not None:
            lo = np.where(np.isclose(y_t, lower) & t[:, 0], 0.0, lo)
        u = np.random.default_rng(seed).uniform(size=lo.size)
        pit[has_tie] = lo + u * (hi - lo)
    return pit


def pit_histogram(pit: np.ndarray, bins: int = 10) -> np.ndarray:
    """Normalised PIT histogram: bin frequency times ``bins`` (1.0 in every bin = calibrated)."""
    counts, _ = np.histogram(np.asarray(pit, float), bins=bins, range=(0.0, 1.0))
    return counts / counts.sum() * bins


def pit_calibration_error(pit: np.ndarray, n_points: int = 99) -> float:
    """Mean absolute gap between the empirical CDF of the PIT values and the uniform CDF.

    Zero for a perfectly calibrated forecast; used as a single-number companion to the PIT
    histogram and the reliability diagram.
    """
    pit = np.sort(np.asarray(pit, float))
    grid = np.linspace(0.0, 1.0, n_points + 2)[1:-1]
    ecdf = np.searchsorted(pit, grid, side="right") / pit.size
    return float(np.mean(np.abs(ecdf - grid)))


def reliability_curve(
    y: np.ndarray, q: np.ndarray, taus: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Nominal levels against the observed frequency of y <= q_tau (reliability diagram)."""
    y, q, taus = np.asarray(y, float), np.asarray(q, float), np.asarray(taus, float)
    _check_quantiles(y, q, taus)
    return taus, np.mean(y[:, None] <= q, axis=0)


def brier_score(p: np.ndarray, event: np.ndarray) -> float:
    """Mean squared difference between a forecast probability and the 0/1 outcome."""
    p, event = np.asarray(p, float), np.asarray(event, float)
    return float(np.mean((p - event) ** 2))


def expected_calibration_error(p: np.ndarray, event: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of probability forecasts, with ``bins`` equal-width bins.

    Sum over bins of (share of rows in the bin) x |mean forecast - observed frequency|.
    """
    p, event = np.asarray(p, float), np.asarray(event, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in np.unique(idx):
        sel = idx == b
        ece += sel.mean() * abs(p[sel].mean() - event[sel].mean())
    return float(ece)


def block_bootstrap_ci(
    values: np.ndarray,
    block_len: int,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean and a ``level`` confidence interval by a moving-block bootstrap over time.

    ``values`` must be in time order. Blocks keep the serial correlation between consecutive
    windows, which an ordinary bootstrap would ignore and so give intervals that are too narrow.
    """
    values = np.asarray(values, float)
    n = values.size
    if not 1 <= block_len <= n:
        raise ValueError(f"block_len must be in [1, {n}]")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n - block_len + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = values[idx].mean(axis=1)
    alpha = 1 - level
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(lo), float(hi)


def stratified_block_bootstrap_means(
    series: list[np.ndarray], block_len: int, n_boot: int = 1000, seed: int = 0
) -> tuple[float, np.ndarray]:
    """Pooled mean of several independent time series and ``n_boot`` bootstrap replicates of it.

    Each series (one simulator run, in time order) is resampled by its own moving-block
    bootstrap, so blocks never straddle two runs; the pooled mean weights every series by its
    length.
    """
    series = [np.asarray(x, float) for x in series if len(x)]
    if not series:
        raise ValueError("no data")
    rng = np.random.default_rng(seed)
    total = sum(x.size for x in series)
    sums = np.zeros(n_boot)
    for x in series:
        n = x.size
        b = min(block_len, n)
        n_blocks = int(np.ceil(n / b))
        starts = rng.integers(0, n - b + 1, size=(n_boot, n_blocks))
        idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(n_boot, -1)[:, :n]
        sums += x[idx].sum(axis=1)
    return float(np.concatenate(series).mean()), sums / total


def stratified_block_bootstrap_ci(
    series: list[np.ndarray],
    block_len: int,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean and ``level`` interval of the pooled mean of several independent time series.

    See ``stratified_block_bootstrap_means``. For a paired comparison of two models, pass the
    per-second differences of their scores: both models then share every resampling draw.
    """
    mean, boot = stratified_block_bootstrap_means(series, block_len, n_boot, seed)
    alpha = 1 - level
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return mean, float(lo), float(hi)


def bootstrap_pvalue(boot: np.ndarray) -> float:
    """Two-sided p-value for a zero mean from bootstrap replicates of the mean.

    p = 2 min(P*(mean <= 0), P*(mean >= 0)), at least 1 / n_boot. It agrees with the percentile
    interval: p < 0.05 exactly when the 95% interval excludes 0 (up to ties).
    """
    boot = np.asarray(boot, float)
    p = 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))
    return float(min(max(p, 1 / boot.size), 1.0))


def holm_adjust(pvalues: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error rate)."""
    p = np.asarray(pvalues, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def bh_adjust(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    p = np.asarray(pvalues, float)
    m = p.size
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running = 1.0
    for k, i in enumerate(order):
        rank = m - k
        running = min(running, p[i] * m / rank)
        adj[i] = running
    return adj


def reliability_bins(
    p: np.ndarray, event: np.ndarray, bins: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reliability diagram of probability forecasts with ``bins`` equal-width bins.

    Returns the mean forecast, the observed event frequency and the row count of each non-empty
    bin (the same bins as ``expected_calibration_error``).
    """
    p, event = np.asarray(p, float), np.asarray(event, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    used = np.unique(idx)
    mean_p = np.array([p[idx == b].mean() for b in used])
    freq = np.array([event[idx == b].mean() for b in used])
    count = np.array([(idx == b).sum() for b in used])
    return mean_p, freq, count


def evaluate_quantile_forecast(
    y: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray = DEFAULT_TAUS,
    levels: Sequence[float] = DEFAULT_LEVELS,
    lower: float | None = None,
    upper: float | None = None,
) -> dict[str, float]:
    """Headline metrics for one method at one horizon, as reported in the paper's tables.

    ``lower`` and ``upper`` are the bounds of the target's range, used by the randomised PIT.
    """
    y, q, taus = np.asarray(y, float), np.asarray(q, float), np.asarray(taus, float)
    _check_quantiles(y, q, taus)
    median = (
        q[:, np.flatnonzero(np.isclose(taus, 0.5))[0]] if np.any(np.isclose(taus, 0.5)) else None
    )
    # Randomised PIT: identical to the plain PIT for continuous targets, and still uniform
    # under calibration when the target has point masses (PDR = 1).
    pit = pit_randomized_from_quantiles(y, q, taus, lower=lower, upper=upper)
    out: dict[str, float] = {
        "crps": float(crps_from_quantiles(y, q, taus).mean()),
        "pinball": float(pinball_loss(y, q, taus).mean()),
        "pit_calibration_error": pit_calibration_error(pit),
    }
    for level in levels:
        lo, hi = central_interval(q, taus, level)
        pct = round(level * 100)
        out[f"coverage_{pct}"] = coverage(y, lo, hi)
        out[f"width_{pct}"] = mean_width(lo, hi)
    if median is not None:
        out["mae_median"] = float(np.mean(np.abs(y - median)))
        out["rmse_median"] = float(np.sqrt(np.mean((y - median) ** 2)))
    return out


def cdf_from_quantiles(
    q: np.ndarray,
    taus: np.ndarray,
    x: float | np.ndarray,
    lower: float | None = None,
    upper: float | None = None,
) -> np.ndarray:
    """Predictive CDF F_hat(x) reconstructed from the quantile grid (reviewer comment 6).

    Between two grid quantiles the CDF is linear (the quantile function is piecewise linear).
    Below the lowest quantile it falls linearly to 0 at ``lower`` (0 everywhere below q_1 when
    no lower bound is given). Above the highest quantile
    it rises linearly to 1 at ``upper`` if the target is bounded; otherwise it has an exponential
    tail 1 - (1 - tau_K) exp(-(x - q_K) / b), with b fitted through the two highest quantiles.
    Tied quantiles (a point mass) give a jump: the CDF is right-continuous.

    ``x`` is a scalar or one value per row. Returns one probability per row.
    """
    q, taus = np.asarray(q, float), np.asarray(taus, float)
    n, k = q.shape
    x = np.broadcast_to(np.asarray(x, float), (n,))
    out = np.empty(n)
    for i in range(n):
        qi, xi = q[i], x[i]
        j = int(np.searchsorted(qi, xi, side="right"))  # number of quantiles <= x
        if j == 0:  # below the lowest quantile: linear from 0 at the lower bound
            if lower is not None and lower <= xi and qi[0] > lower:
                out[i] = taus[0] * (xi - lower) / (qi[0] - lower)
            else:
                out[i] = 0.0
        elif j == k:  # at or above the highest quantile
            if upper is not None:
                if qi[-1] >= upper:
                    out[i] = 1.0
                else:
                    frac = min((xi - qi[-1]) / (upper - qi[-1]), 1.0)
                    out[i] = taus[-1] + (1 - taus[-1]) * frac
            else:
                dq = qi[-1] - qi[-2]
                b = dq / np.log((1 - taus[-2]) / (1 - taus[-1])) if dq > 0 else 0.0
                tail = np.exp(-(xi - qi[-1]) / b) if b > 0 else 0.0
                out[i] = 1 - (1 - taus[-1]) * tail
        else:  # q_{j-1} <= x < q_j, so q_j > q_{j-1}
            lo_q, hi_q = qi[j - 1], qi[j]
            out[i] = taus[j - 1] + (taus[j] - taus[j - 1]) * (xi - lo_q) / (hi_q - lo_q)
    return np.clip(out, 0.0, 1.0)


def exceedance_rate(y: np.ndarray, q: np.ndarray, taus: np.ndarray, tau: float) -> float:
    """Share of outcomes above the predicted ``tau``-quantile; 1 - tau if calibrated."""
    idx = np.flatnonzero(np.isclose(np.asarray(taus, float), tau))
    if idx.size != 1:
        raise ValueError(f"tau {tau} is not on the grid")
    return float(np.mean(np.asarray(y, float) > np.asarray(q, float)[:, idx[0]]))


def event_forecast_scores(p: np.ndarray, event: np.ndarray, bins: int = 10) -> dict[str, float]:
    """Brier score, expected calibration error and base rate of a forecast probability.

    Used for the probability of missing a latency deadline, P(y > D) = 1 - F_hat(D), and for
    the probability of a severe loss, P(PDR <= 0.1) = F_hat(0.1).
    """
    p, event = np.asarray(p, float), np.asarray(event, bool)
    return {
        "brier": brier_score(p, event),
        "ece": expected_calibration_error(p, event, bins),
        "base_rate": float(event.mean()),
        "mean_p": float(p.mean()),
    }
