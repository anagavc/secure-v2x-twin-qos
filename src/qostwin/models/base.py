"""The one interface every forecaster implements (docs/PRD.md section 7), plus shared helpers."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class ProbForecaster(Protocol):
    """A probabilistic forecaster: fit on a feature table, then predict quantiles."""

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> None: ...

    def predict_quantiles(self, X: pd.DataFrame, qs: np.ndarray) -> np.ndarray:
        """Quantiles with shape ``(len(X), len(qs))``."""
        ...


def finalize_quantiles(
    q: np.ndarray, lower: float | None = None, upper: float | None = None
) -> np.ndarray:
    """Sort each row so quantiles never cross, then clip to the target's range.

    Separately trained quantile models (one per level) can cross; sorting per row is the
    standard fix and never makes the pinball loss worse (Chernozhukov et al., 2010).
    """
    q = np.sort(np.asarray(q, float), axis=1)
    if lower is not None or upper is not None:
        q = np.clip(q, lower, upper)
    return q
