"""B4: the Stenhammar et al. (2026) MLP, which predicts a Gaussian mean and variance.

Setup copied from the paper as summarised in docs/PRD.md section 7: hidden layers 256 and 128,
ReLU, dropout 0.2, Adam with learning rate 1e-3, batch size 32, Gaussian negative log-likelihood.
The epoch budget and early-stopping patience are ours (TODO(owner): check against the paper).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch import nn

from qostwin.models.torch_utils import Standardizer, mlp, train

MIN_VAR = 1e-6


def _gaussian_nll(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mean, var = out[:, 0], nn.functional.softplus(out[:, 1]) + MIN_VAR
    return nn.functional.gaussian_nll_loss(mean, y, var)


class StenhammarMLP:
    """Gaussian forecaster; quantiles are those of N(mean, var) in the original target units."""

    def __init__(
        self,
        hidden: tuple[int, ...] = (256, 128),
        dropout: float = 0.2,
        lr: float = 1e-3,
        batch_size: int = 32,
        max_epochs: int = 200,
        patience: int = 15,
        seed: int = 0,
    ):
        self.hidden, self.dropout, self.lr = tuple(hidden), dropout, lr
        self.batch_size, self.max_epochs, self.patience, self.seed = (
            batch_size,
            max_epochs,
            patience,
            seed,
        )
        self.net: nn.Module | None = None

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        torch.manual_seed(self.seed)
        self.scale = Standardizer().fit(X_train, y_train)
        net = mlp(X_train.shape[1], self.hidden, 2, self.dropout)
        has_val = X_val is not None and len(X_val) > 0
        self.net = train(
            net,
            _gaussian_nll,
            self.scale.x(X_train),
            self.scale.y(y_train),
            self.scale.x(X_val) if has_val else None,
            self.scale.y(y_val) if has_val else None,
            self.lr,
            self.batch_size,
            self.max_epochs,
            self.patience,
            self.seed,
        )

    def predict_mean_std(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean and standard deviation in the original target units."""
        if self.net is None:
            raise RuntimeError("call fit first")
        with torch.no_grad():
            out = self.net(self.scale.x(X))
        mean = out[:, 0].numpy() * self.scale.y_std + self.scale.y_mean
        var = nn.functional.softplus(out[:, 1]).numpy() + MIN_VAR
        return mean, np.sqrt(var) * self.scale.y_std

    def predict_quantiles(self, X: pd.DataFrame, qs: np.ndarray) -> np.ndarray:
        mean, std = self.predict_mean_std(X)
        return mean[:, None] + std[:, None] * stats.norm.ppf(np.asarray(qs))[None, :]
