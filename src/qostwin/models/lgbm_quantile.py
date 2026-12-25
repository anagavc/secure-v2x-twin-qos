"""M1 (and B2, with fewer features): one LightGBM model per quantile level, pinball loss."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from qostwin.eval.metrics import DEFAULT_TAUS

DEFAULT_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}


class LGBMQuantile:
    """Gradient-boosted quantile regression, one model per level in ``taus``.

    Hyperparameters are fixed defaults (``DEFAULT_PARAMS``) that the config can override; any
    tuning must use the validation split only (project rules). With a validation set, each
    model stops adding trees once the validation pinball loss stops improving.
    """

    def __init__(
        self,
        taus: np.ndarray = DEFAULT_TAUS,
        params: dict | None = None,
        seed: int = 0,
        early_stopping: int = 50,
    ):
        self.taus = np.asarray(taus, float)
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.seed = seed
        self.early_stopping = early_stopping
        self._models: list[lgb.LGBMRegressor] = []

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        self._models = []
        for tau in self.taus:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=float(tau),
                random_state=self.seed,
                verbose=-1,
                **self.params,
            )
            kwargs = {}
            if X_val is not None and len(X_val):
                kwargs = {
                    "eval_X": X_val,
                    "eval_y": np.asarray(y_val, float),
                    "callbacks": [lgb.early_stopping(self.early_stopping, verbose=False)],
                }
            model.fit(X_train, np.asarray(y_train, float), **kwargs)
            self._models.append(model)

    def predict_quantiles(self, X: pd.DataFrame, qs: np.ndarray) -> np.ndarray:
        if not self._models:
            raise RuntimeError("call fit first")
        if not np.allclose(qs, self.taus):
            raise ValueError("LGBMQuantile predicts only the levels it was trained on")
        return np.column_stack([m.predict(X) for m in self._models])
