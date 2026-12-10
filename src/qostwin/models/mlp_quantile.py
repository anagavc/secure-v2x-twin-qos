"""M2: a small MLP with one output per quantile level, trained on the summed pinball loss."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from qostwin.eval.metrics import DEFAULT_TAUS
from qostwin.models.torch_utils import Standardizer, mlp, train


def pinball_loss_torch(out: torch.Tensor, y: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
    """Mean over rows of the pinball loss summed over the quantile levels."""
    u = y[:, None] - out
    return torch.mean(torch.sum(u * (taus[None, :] - (u < 0).float()), dim=1))


class MLPQuantile:
    """Multi-quantile MLP; predicted quantiles are sorted to remove crossings."""

    def __init__(
        self,
        taus: np.ndarray = DEFAULT_TAUS,
        hidden: tuple[int, ...] = (128, 128),
        dropout: float = 0.1,
        lr: float = 1e-3,
        batch_size: int = 64,
        max_epochs: int = 200,
        patience: int = 15,
        seed: int = 0,
    ):
        self.taus = np.asarray(taus, float)
        self.hidden, self.dropout, self.lr = tuple(hidden), dropout, lr
        self.batch_size, self.max_epochs, self.patience, self.seed = (
            batch_size,
            max_epochs,
            patience,
            seed,
        )
        self.net = None

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        torch.manual_seed(self.seed)
        self.scale = Standardizer().fit(X_train, y_train)
        taus = torch.as_tensor(self.taus, dtype=torch.float32)
        net = mlp(X_train.shape[1], self.hidden, len(self.taus), self.dropout)
        has_val = X_val is not None and len(X_val) > 0
        self.net = train(
            net,
            lambda out, y: pinball_loss_torch(out, y, taus),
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

    def predict_quantiles(self, X: pd.DataFrame, qs: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("call fit first")
        if not np.allclose(qs, self.taus):
            raise ValueError("MLPQuantile predicts only the levels it was trained on")
        with torch.no_grad():
            out = self.net(self.scale.x(X)).numpy()
        return np.sort(out * self.scale.y_std + self.scale.y_mean, axis=1)
