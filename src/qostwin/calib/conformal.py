"""Calibration layers that wrap any quantile forecaster (docs/PRD.md section 7, paper Sec. III-E).

All three work on a full quantile grid ``taus`` (symmetric about 0.5, as ``DEFAULT_TAUS`` is),
so that CRPS and coverage can still be computed after calibration:

- ``SplitCQR``: conformalized quantile regression (Romano et al., 2019) applied to every
  symmetric pair (tau, 1 - tau) of the grid, each pair at its own level 1 - 2 tau.
- ``AdaptiveCQR``: the same scores, but the level of each pair is updated online as outcomes
  arrive (adaptive conformal inference, Gibbs and Candes, 2021).
- ``IsotonicRecalibration``: isotonic regression of the PIT values, which recalibrates the whole
  predictive distribution (Kuleshov et al., 2018).

Each calibrator is fitted on the calibration split of one horizon and applied to the test split.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from qostwin.eval.metrics import pit_randomized_from_quantiles


def _pairs(taus: np.ndarray) -> list[tuple[int, int]]:
    """Index pairs (lo, hi) with taus[lo] + taus[hi] = 1 and taus[lo] < 0.5."""
    taus = np.asarray(taus, float)
    pairs = []
    for i, tau in enumerate(taus):
        if tau >= 0.5:
            continue
        match = np.flatnonzero(np.isclose(taus, 1 - tau))
        if match.size != 1:
            raise ValueError(f"taus must be symmetric about 0.5; no partner for {tau}")
        pairs.append((i, int(match[0])))
    return pairs


def cqr_scores(q: np.ndarray, y: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Conformity scores max(q_lo - y, y - q_hi): positive when y falls outside the interval."""
    return np.maximum(q[:, lo] - y, y - q[:, hi])


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score (the finite-sample conformal quantile).

    When that rank exceeds n (alpha too small for the sample size) the interval would have to be
    infinite; we return the largest score instead, because an infinite bound would make CRPS
    infinite. When alpha >= 1 we return the smallest score, the tightest choice.
    """
    scores = np.sort(np.asarray(scores, float))
    n = scores.size
    if n == 0:
        return 0.0
    if alpha >= 1:
        return float(scores[0])
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    return float(scores[min(max(rank, 1), n) - 1])


class SplitCQR:
    """Split conformalized quantile regression on every symmetric pair of the quantile grid."""

    def __init__(self, taus: np.ndarray):
        self.taus = np.asarray(taus, float)
        self.pairs = _pairs(self.taus)
        self.q_hat: dict[tuple[int, int], float] = {}

    def fit(self, q_cal: np.ndarray, y_cal: np.ndarray) -> SplitCQR:
        y_cal = np.asarray(y_cal, float)
        for lo, hi in self.pairs:
            alpha = 1 - (self.taus[hi] - self.taus[lo])
            self.q_hat[(lo, hi)] = conformal_quantile(cqr_scores(q_cal, y_cal, lo, hi), alpha)
        return self

    def transform(self, q: np.ndarray) -> np.ndarray:
        out = np.array(q, float, copy=True)
        for (lo, hi), shift in self.q_hat.items():
            out[:, lo] -= shift
            out[:, hi] += shift
        return np.sort(out, axis=1)


class AdaptiveCQR:
    """Adaptive conformal inference on top of CQR scores, one level per quantile pair.

    The test rows are processed in time order. At each decision second the interval for pair j
    uses level 1 - alpha_j; the outcome of a forecast made at t for horizon h is only known at
    t + h, so the update alpha_j <- alpha_j + gamma (alpha_nominal - err) is applied then, once
    per revealed row. Revealed test scores join the calibration scores, so the score pool grows
    as the stream goes on. Different simulator runs are independent streams and are processed
    separately, each starting from the calibration scores.
    """

    def __init__(self, taus: np.ndarray, gamma: float = 0.005):
        self.taus = np.asarray(taus, float)
        self.pairs = _pairs(self.taus)
        self.gamma = gamma
        self.cal_scores: dict[tuple[int, int], np.ndarray] = {}

    def fit(self, q_cal: np.ndarray, y_cal: np.ndarray) -> AdaptiveCQR:
        y_cal = np.asarray(y_cal, float)
        for lo, hi in self.pairs:
            self.cal_scores[(lo, hi)] = cqr_scores(q_cal, y_cal, lo, hi)
        return self

    def transform_stream(
        self,
        q: np.ndarray,
        y: np.ndarray,
        t: np.ndarray,
        h: int,
        stream: np.ndarray | None = None,
        trust: np.ndarray | None = None,
    ) -> np.ndarray:
        """Calibrated quantiles for test rows, using each outcome only after it is revealed.

        ``trust`` (optional, one bool per row): outcomes of untrusted rows, for example reports
        from a car a detector has flagged, still get an interval but are not used to update the
        level or the score pool, so that false reports cannot steer the calibration.
        """
        q = np.asarray(q, float)
        y = np.asarray(y, float)
        t = np.asarray(t)
        stream = np.zeros(len(t), dtype=int) if stream is None else np.asarray(stream)
        trust = np.ones(len(t), dtype=bool) if trust is None else np.asarray(trust, bool)
        out = np.array(q, copy=True)
        for s in np.unique(stream):
            idx = np.flatnonzero(stream == s)
            out[idx] = self._one_stream(q[idx], y[idx], t[idx], h, trust[idx])
        return np.sort(out, axis=1)

    def _one_stream(
        self, q: np.ndarray, y: np.ndarray, t: np.ndarray, h: int, trust: np.ndarray | None = None
    ) -> np.ndarray:
        trust = np.ones(len(t), dtype=bool) if trust is None else trust
        out = np.array(q, copy=True)
        seconds = np.unique(t)
        for lo, hi in self.pairs:
            nominal = 1 - (self.taus[hi] - self.taus[lo])
            alpha = nominal
            pool = list(self.cal_scores[(lo, hi)])
            scores = cqr_scores(q, y, lo, hi)
            shift_used = np.zeros(len(t))  # the widening each row received
            revealed = np.zeros(len(t), dtype=bool)
            for sec in seconds:
                # Outcomes of forecasts whose target second t + h has passed are now known.
                for i in np.flatnonzero(~revealed & (t + h <= sec)):
                    revealed[i] = True
                    if not trust[i]:
                        continue
                    err = float(scores[i] > shift_used[i])
                    alpha += self.gamma * (nominal - err)
                    pool.append(scores[i])
                rows = np.flatnonzero(t == sec)
                shift = conformal_quantile(np.asarray(pool), alpha)
                out[rows, lo] -= shift
                out[rows, hi] += shift
                shift_used[rows] = shift
        return out


class IsotonicRecalibration:
    """Recalibrate the whole predictive distribution with an isotonic map of the PIT.

    On the calibration set, R(p) = P(PIT <= p) is fitted by isotonic regression. The calibrated
    quantile at level tau is the original predictive quantile at level R^-1(tau), interpolated
    linearly on the grid and clamped to the grid's end levels. Because of that clamp it cannot
    widen a forecast beyond its own outermost quantiles: for a strongly over-confident model,
    use the conformal layers instead.
    """

    def __init__(self, taus: np.ndarray, n_grid: int = 199):
        self.taus = np.asarray(taus, float)
        self.n_grid = n_grid

    def fit(self, q_cal: np.ndarray, y_cal: np.ndarray) -> IsotonicRecalibration:
        pit = np.sort(pit_randomized_from_quantiles(np.asarray(y_cal, float), q_cal, self.taus))
        ecdf = np.arange(1, pit.size + 1) / pit.size
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(pit, ecdf)
        grid = np.linspace(self.taus[0], self.taus[-1], self.n_grid)
        r = np.maximum.accumulate(self.iso.predict(grid))
        # Inverse map R^-1(tau): for each target level, the original level that reaches it.
        self.levels = np.interp(self.taus, r, grid, left=grid[0], right=grid[-1])
        return self

    def transform(self, q: np.ndarray) -> np.ndarray:
        q = np.sort(np.asarray(q, float), axis=1)
        out = np.column_stack(
            [np.array([np.interp(level, self.taus, row) for row in q]) for level in self.levels]
        )
        return np.sort(out, axis=1)


def forecast_regimes(frame, gain_threshold_db: float, pdr_outage: float = 0.1) -> np.ndarray:
    """Regime of each row as known at decision time (for group-conditional calibration).

    - ``outage``: the twin finds no path to any base station at the forecast position, or the
      last measured PDR is at most ``pdr_outage`` (the car is in an outage now);
    - ``weak``: the twin's best path gain at the forecast position is below
      ``gain_threshold_db`` (set on the calibration rows, see ``weak_gain_threshold``);
    - ``normal``: everything else.

    Only inputs available before the outcome are used, so the group can choose the calibration.
    """
    gain = np.asarray(frame["twin_rt_best_gain_db"], float)
    n_path = np.asarray(frame.get("twin_rt_n_bs_with_path", np.ones(len(gain))), float)
    pdr_last = np.asarray(frame.get("hist_pdr_last", np.ones(len(gain))), float)
    no_path = ~np.isfinite(gain) | (n_path == 0)
    outage = no_path | (pdr_last <= pdr_outage)
    weak = ~outage & (gain < gain_threshold_db)
    return np.where(outage, "outage", np.where(weak, "weak", "normal"))


def weak_gain_threshold(frame, quantile: float = 0.2) -> float:
    """The ``quantile`` of the finite twin gains of ``frame`` (the calibration rows)."""
    gain = np.asarray(frame["twin_rt_best_gain_db"], float)
    gain = gain[np.isfinite(gain)]
    return float(np.quantile(gain, quantile)) if gain.size else -np.inf


class MondrianCalibration:
    """Group-conditional (Mondrian) split CQR or ACI: one calibrator per group.

    Each group is calibrated on its own calibration rows, so that coverage holds within each
    group rather than only on average over all of them (Vovk et al., 2005, Ch. 4). A group
    with fewer than ``min_n`` calibration rows uses the pooled calibrator, because a conformal
    quantile from very few scores is unstable. With ``method="aci"`` each group's test rows form
    their own ACI streams (per run), so the level adapts to the group's own errors.
    """

    def __init__(
        self, taus: np.ndarray, method: str = "split_cqr", gamma: float = 0.005, min_n: int = 50
    ):
        if method not in ("split_cqr", "aci"):
            raise ValueError("method must be split_cqr or aci")
        self.taus, self.method, self.gamma, self.min_n = (
            np.asarray(taus, float),
            method,
            gamma,
            min_n,
        )

    def fit(self, q_cal: np.ndarray, y_cal: np.ndarray, g_cal: np.ndarray) -> MondrianCalibration:
        q_cal, y_cal, g_cal = np.asarray(q_cal, float), np.asarray(y_cal, float), np.asarray(g_cal)
        cls = SplitCQR if self.method == "split_cqr" else AdaptiveCQR
        make = (lambda: cls(self.taus)) if cls is SplitCQR else (lambda: cls(self.taus, self.gamma))
        self.pooled = make().fit(q_cal, y_cal)
        self.by_group = {}
        for g in np.unique(g_cal):
            m = g_cal == g
            if m.sum() >= self.min_n:
                self.by_group[g] = make().fit(q_cal[m], y_cal[m])
        return self

    def transform(self, q, g, y=None, t=None, h=1, stream=None) -> np.ndarray:
        q, g = np.asarray(q, float), np.asarray(g)
        out = np.array(q, copy=True)
        stream = np.zeros(len(q), dtype=int) if stream is None else np.asarray(stream)
        for grp in np.unique(g):
            m = g == grp
            cal = self.by_group.get(grp, self.pooled)
            if self.method == "split_cqr":
                out[m] = cal.transform(q[m])
            else:
                out[m] = cal.transform_stream(
                    q[m], np.asarray(y, float)[m], np.asarray(t)[m], h, stream=stream[m]
                )
        return out
