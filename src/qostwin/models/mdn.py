"""M3: an MLP with a mixture density head (a mixture of K Gaussians per input).

The PRD suggests a beta mixture for PDR. A beta density cannot put mass exactly on PDR = 1, which
is where most pilot targets sit, so this first version uses a Gaussian mixture with a floor on
each component's width, and the quantiles are clipped to the target range afterwards.
TODO(owner): decide whether a zero/one-inflated beta mixture is worth adding for PDR.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from qostwin.models.mixture import mixture_quantiles
from qostwin.models.torch_utils import Standardizer, mlp, train

MIN_SIGMA = 1e-3  # in standardised target units


def _split(out: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits, mu, raw_sigma = out[:, :k], out[:, k : 2 * k], out[:, 2 * k :]
    return logits, mu, nn.functional.softplus(raw_sigma) + MIN_SIGMA


def mixture_nll(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood of a Gaussian mixture; ``out`` holds logits, means, widths."""
    k = out.shape[1] // 3
    logits, mu, sigma = _split(out, k)
    log_w = torch.log_softmax(logits, dim=1)
    z = (y[:, None] - mu) / sigma
    log_comp = -0.5 * z**2 - torch.log(sigma) - 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp(log_w + log_comp, dim=1).mean()


class MDN:
    """Mixture density network trained on negative log-likelihood."""

    def __init__(
        self,
        n_components: int = 3,
        hidden: tuple[int, ...] = (128, 128),
        dropout: float = 0.1,
        lr: float = 1e-3,
        batch_size: int = 64,
        max_epochs: int = 200,
        patience: int = 15,
        seed: int = 0,
    ):
        self.k, self.hidden, self.dropout, self.lr = n_components, tuple(hidden), dropout, lr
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
        net = mlp(X_train.shape[1], self.hidden, 3 * self.k, self.dropout)
        has_val = X_val is not None and len(X_val) > 0
        self.net = train(
            net,
            mixture_nll,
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

    def predict_mixture(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Weights, means and widths per row, in the original target units."""
        if self.net is None:
            raise RuntimeError("call fit first")
        with torch.no_grad():
            logits, mu, sigma = _split(self.net(self.scale.x(X)), self.k)
        w = torch.softmax(logits, dim=1).numpy()
        mu = mu.numpy() * self.scale.y_std + self.scale.y_mean
        return w, mu, sigma.numpy() * self.scale.y_std

    def predict_quantiles(self, X: pd.DataFrame, qs: np.ndarray) -> np.ndarray:
        return mixture_quantiles(*self.predict_mixture(X), qs)
