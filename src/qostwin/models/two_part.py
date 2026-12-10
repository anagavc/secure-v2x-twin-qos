"""Two-part (hurdle) forecaster for packet delivery ratio (paper Sec. III-E).

Most one-second windows deliver every packet, so PDR has a point mass at 1 (over 80% of rows
in Scenario A). A quantile grid cannot describe that well: every upper quantile sits at 1, so
the 90% interval almost always contains y and interval calibration has nothing to adjust. The
two-part model splits the forecast into

- p1 = P(PDR = 1 | x), a LightGBM classifier, and
- G(. | x), the distribution of PDR given that some packets were lost (PDR < 1), as LightGBM
  quantile regression trained only on rows with PDR < 1.

The predictive CDF is F(y) = (1 - p1) G(y) for y < 1 and F(1) = 1. Each part is calibrated
on the calibration split separately: p1 by isotonic regression, G by split CQR on the cal rows
with PDR < 1. Both parts can then be reported (a reliability score for p1, interval coverage
for the drop), and the combined quantiles are scored like any other model.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from qostwin.calib.conformal import SplitCQR
from qostwin.eval.metrics import DEFAULT_TAUS
from qostwin.models.lgbm_quantile import DEFAULT_PARAMS, LGBMQuantile

# PDR values at or above this count as "every packet delivered".
FULL_DELIVERY = 1.0 - 1e-9


def combine_quantiles(
    p1: np.ndarray, q_drop: np.ndarray, taus: np.ndarray, qs: np.ndarray
) -> np.ndarray:
    """Quantiles at levels ``qs`` of the mixture (1 - p1) G + p1 * (point mass at 1).

    ``q_drop`` holds G's quantiles at the grid ``taus``. The level tau of the mixture is 1 when
    tau >= 1 - p1, and otherwise G's quantile at tau / (1 - p1), interpolated linearly on the
    grid and clamped to its end levels (so it never goes below G's lowest grid quantile).
    """
    p1 = np.clip(np.asarray(p1, float), 0.0, 1.0)
    q_drop = np.sort(np.asarray(q_drop, float), axis=1)
    taus, qs = np.asarray(taus, float), np.asarray(qs, float)
    out = np.ones((len(p1), len(qs)))
    p_drop = 1.0 - p1
    for j, tau in enumerate(qs):
        rows = np.flatnonzero(tau < p_drop)
        level = tau / p_drop[rows]
        out[rows, j] = [np.interp(lv, taus, q_drop[i]) for lv, i in zip(level, rows, strict=True)]
    return out


class TwoPartPDR:
    """P(PDR = 1) classifier plus a quantile model of PDR given a loss, each with LightGBM."""

    def __init__(self, taus: np.ndarray = DEFAULT_TAUS, params: dict | None = None, seed: int = 0):
        self.taus = np.asarray(taus, float)
        self.params = dict(params or {})
        self.seed = seed
        self._iso: IsotonicRegression | None = None
        self._cqr: SplitCQR | None = None

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        y_train = np.asarray(y_train, float)
        full = y_train >= FULL_DELIVERY
        has_val = X_val is not None and len(X_val)
        self.clf = lgb.LGBMClassifier(
            objective="binary",
            random_state=self.seed,
            verbose=-1,
            **{**DEFAULT_PARAMS, **self.params},
        )
        kwargs = {}
        if has_val:
            kwargs = {
                "eval_X": X_val,
                "eval_y": (np.asarray(y_val, float) >= FULL_DELIVERY).astype(int),
                "callbacks": [lgb.early_stopping(50, verbose=False)],
            }
        self.clf.fit(X_train, full.astype(int), **kwargs)
        self.drop = LGBMQuantile(self.taus, self.params, self.seed)
        if has_val:
            val_drop = np.asarray(y_val, float) < FULL_DELIVERY
            self.drop.fit(
                X_train[~full], y_train[~full], X_val[val_drop], np.asarray(y_val)[val_drop]
            )
        else:
            self.drop.fit(X_train[~full], y_train[~full])
        self._iso, self._cqr = None, None

    def predict_parts(self, X: pd.DataFrame, calibrated: bool = False):
        """``(p1, q_drop)``: P(PDR = 1) and the quantiles of PDR given a loss, at ``taus``."""
        p1 = self.clf.predict_proba(X)[:, 1]
        q_drop = np.sort(self.drop.predict_quantiles(X, self.taus), axis=1)
        if calibrated:
            if self._iso is None:
                raise RuntimeError("call fit_calibration first")
            p1 = self._iso.predict(p1)
            q_drop = self._cqr.transform(q_drop)
        return p1, np.clip(q_drop, 0.0, 1.0)

    def fit_calibration(self, X_cal: pd.DataFrame, y_cal: np.ndarray) -> TwoPartPDR:
        """Calibrate each part on the calibration split: isotonic p1, split CQR on the drop."""
        y_cal = np.asarray(y_cal, float)
        full = y_cal >= FULL_DELIVERY
        p1, q_drop = self.predict_parts(X_cal)
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._iso.fit(p1, full.astype(float))
        self._cqr = SplitCQR(self.taus).fit(q_drop[~full], y_cal[~full])
        return self

    def predict_quantiles(
        self, X: pd.DataFrame, qs: np.ndarray, calibrated: bool = False
    ) -> np.ndarray:
        p1, q_drop = self.predict_parts(X, calibrated)
        return combine_quantiles(p1, q_drop, self.taus, qs)
