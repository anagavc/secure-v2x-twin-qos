"""B5: Gaussian-process channel uncertainty, after Abouamer et al. (WCL 2025) and Williams et al.
(2026), who model ray-traced channel statistics with a Gaussian process.

A GP maps the ray-traced channel features at the target time (plus the gain measured at decision
time) to the serving-link path gain that will be measured at the target time, with a Gaussian
predictive distribution. Gain samples from it are pushed through a channel-to-PDR curve fitted
on the training rows (``twin_point.logistic_curve``), and the PDR quantiles are those of the
pushed samples, snapped to the packet grid as in B3. The channel itself carries all the
uncertainty: given the gain, PDR is treated as known, as in the papers it follows.

Exact GP regression is cubic in the number of rows, so it is fitted on a random subset of at
most ``max_train`` training rows; kernel hyperparameters are fitted by marginal likelihood on
that subset (never on test rows).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from qostwin.baselines.twin_point import (
    fit_pdr_curve,
    infer_packets_per_window,
    logistic_curve,
    snap_to_packet_grid,
)

# Ray-traced channel statistics (after the prefix) and the gain measured at decision time.
RT_FEATURES = ("rt_best_gain_db", "rt_los_any", "rt_n_bs_with_path")
MEASURED_FEATURES = ("hist_path_gain_db_last",)
GAIN_TARGET = "y_path_gain_db"


class GPChannel:
    """GP on channel statistics, uncertainty pushed to PDR by sampling."""

    aux_targets = (GAIN_TARGET,)

    def __init__(
        self,
        max_train: int = 2000,
        n_samples: int = 400,
        rt_prefix: str = "oracle_",
        seed: int = 0,
    ):
        """``rt_prefix``: ``oracle_`` for true positions (Source A), ``twin_`` for forecasts."""
        self.max_train, self.n_samples, self.seed = max_train, n_samples, seed
        self.features = [rt_prefix + c for c in RT_FEATURES] + list(MEASURED_FEATURES)
        self._aux: pd.DataFrame | None = None

    def set_aux(self, aux_train: pd.DataFrame, aux_val: pd.DataFrame | None = None) -> None:
        """The measured target-time gain of the training rows (not a model input)."""
        self._aux = aux_train

    def _inputs(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise ValueError(f"B5 needs the features {missing} (set use_oracle or use_twin)")
        x = X[self.features].to_numpy(float)
        return np.where(np.isnan(x), self.x_fill, x)

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        if self._aux is None:
            raise RuntimeError("B5 needs the measured target-time gain: call set_aux first")
        missing = [c for c in self.features if c not in X_train.columns]
        if missing:
            raise ValueError(f"B5 needs the features {missing} (set use_oracle or use_twin)")
        gain = self._aux[GAIN_TARGET].to_numpy(float)
        y_train = np.asarray(y_train, float)
        self.g0, self.s = fit_pdr_curve(gain, y_train)
        self.n_packets = infer_packets_per_window(y_train)
        self.x_fill = np.nanmedian(X_train[self.features].to_numpy(float), axis=0)
        self.x_fill = np.where(np.isnan(self.x_fill), 0.0, self.x_fill)
        x = self._inputs(X_train)
        ok = np.isfinite(gain)
        rng = np.random.default_rng(self.seed)
        idx = np.flatnonzero(ok)
        if idx.size > self.max_train:
            idx = rng.choice(idx, self.max_train, replace=False)
        self.x_mean, self.x_std = x[idx].mean(axis=0), x[idx].std(axis=0)
        self.x_std = np.where(self.x_std > 0, self.x_std, 1.0)
        kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(x.shape[1])) + WhiteKernel(0.1)
        self.gp = GaussianProcessRegressor(kernel, normalize_y=True, random_state=self.seed)
        self.gp.fit((x[idx] - self.x_mean) / self.x_std, gain[idx])

    def predict_gain(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of the target-time gain (dB) per row."""
        z = (self._inputs(X) - self.x_mean) / self.x_std
        mean, std = self.gp.predict(z, return_std=True)
        return mean, std

    def predict_quantiles(self, X: pd.DataFrame, qs: np.ndarray) -> np.ndarray:
        mean, std = self.predict_gain(X)
        rng = np.random.default_rng(self.seed)
        gains = mean[:, None] + std[:, None] * rng.standard_normal((len(mean), self.n_samples))
        pdr = snap_to_packet_grid(logistic_curve(gains, self.g0, self.s), self.n_packets)
        return np.quantile(pdr, np.asarray(qs, float), axis=1).T
