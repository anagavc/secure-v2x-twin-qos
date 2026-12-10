"""Shared pieces for the PyTorch models: input scaling and a plain training loop."""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn


class Standardizer:
    """Fill missing features with the training median, then scale features and target.

    Everything is fitted on the training rows only.
    """

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Standardizer:
        x = X.to_numpy(float)
        self.median = np.nanmedian(x, axis=0)
        self.median = np.where(np.isnan(self.median), 0.0, self.median)
        x = np.where(np.isnan(x), self.median, x)
        self.x_mean, self.x_std = x.mean(axis=0), x.std(axis=0)
        self.x_std = np.where(self.x_std > 0, self.x_std, 1.0)
        y = np.asarray(y, float)
        self.y_mean, self.y_std = float(y.mean()), float(y.std()) or 1.0
        return self

    def x(self, X: pd.DataFrame) -> torch.Tensor:
        x = X.to_numpy(float)
        x = np.where(np.isnan(x), self.median, x)
        return torch.as_tensor((x - self.x_mean) / self.x_std, dtype=torch.float32)

    def y(self, y: np.ndarray) -> torch.Tensor:
        y = (np.asarray(y, float) - self.y_mean) / self.y_std
        return torch.as_tensor(y, dtype=torch.float32)


def mlp(n_in: int, hidden: tuple[int, ...], n_out: int, dropout: float) -> nn.Sequential:
    """Fully connected ReLU network with dropout after each hidden layer."""
    layers: list[nn.Module] = []
    for width in hidden:
        layers += [nn.Linear(n_in, width), nn.ReLU(), nn.Dropout(dropout)]
        n_in = width
    layers.append(nn.Linear(n_in, n_out))
    return nn.Sequential(*layers)


def train(
    net: nn.Module,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor | None,
    y_val: torch.Tensor | None,
    lr: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
) -> nn.Module:
    """Adam with mini-batches; keeps the weights with the lowest validation loss.

    Without a validation set it simply trains for ``max_epochs``.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best_loss, best_state, bad_epochs = np.inf, None, 0
    for _ in range(max_epochs):
        net.train()
        order = torch.randperm(len(x_train), generator=gen)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            opt.zero_grad()
            loss_fn(net(x_train[idx]), y_train[idx]).backward()
            opt.step()
        if x_val is None or len(x_val) == 0:
            continue
        net.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(net(x_val), y_val))
        if val_loss < best_loss - 1e-6:
            best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(net.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net
