"""B1: persistence. The forecast for t + h is the empirical distribution of the last few seconds."""

from __future__ import annotations

import numpy as np
import pandas as pd


class Persistence:
    """Quantiles of the target's own values over the history window (columns ``lag_*``).

    ``lag_columns`` are the target's raw values at t, t - 1, ...; missing seconds are ignored.
    Rows with no value at all in the window fall back to the training marginal distribution.
    ``scale`` converts the lag values to the units of ``y`` (for example 1000 for s to ms), since
    the lag columns are stored in the dataset's own units.
    """

    def __init__(self, lag_columns: list[str], scale: float = 1.0):
        if not lag_columns:
            raise ValueError("persistence needs at least one lag column")
        self.lag_columns = list(lag_columns)
        self.scale = scale
        self._train_y: np.ndarray | None = None

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        self._train_y = np.asarray(y_train, float)

    def predict_quantiles(self, X: pd.DataFrame, qs: np.ndarray) -> np.ndarray:
        if self._train_y is None:
            raise RuntimeError("call fit first")
        lags = X[self.lag_columns].to_numpy(float) * self.scale
        empty = np.isnan(lags).all(axis=1)
        q = np.empty((len(X), len(qs)))
        if (~empty).any():
            q[~empty] = np.nanquantile(lags[~empty], qs, axis=1).T
        q[empty] = np.quantile(self._train_y, qs)
        return q
