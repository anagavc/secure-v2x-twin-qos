"""M4: a deep ensemble of mixture density networks (Lakshminarayanan et al., 2017).

Members differ only in their random seed. The ensemble's predictive distribution is the equally
weighted mixture of the members' mixtures, so it adds the spread between members (model
uncertainty) to each member's own spread (noise).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qostwin.models.mixture import mixture_quantiles


def pool_mixtures(
    members: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-weight mixture of per-row mixtures: concatenate components, divide weights by M."""
    m = len(members)
    w = np.concatenate([w for w, _, _ in members], axis=1) / m
    mu = np.concatenate([mu for _, mu, _ in members], axis=1)
    sigma = np.concatenate([s for _, _, s in members], axis=1)
    return w, mu, sigma


class MDNEnsemble:
    """``n_members`` MDNs with seeds ``seed * 1000 + i``; other arguments go to each MDN."""

    def __init__(self, n_members: int = 5, seed: int = 0, **mdn_params):
        self.n_members, self.seed, self.mdn_params = n_members, seed, mdn_params
        self.members: list = []

    def fit(self, X_train, y_train, X_val=None, y_val=None) -> None:
        from qostwin.models.mdn import MDN  # needs torch; pool_mixtures does not

        self.members = []
        for i in range(self.n_members):
            member = MDN(seed=self.seed * 1000 + i, **self.mdn_params)
            member.fit(X_train, y_train, X_val, y_val)
            self.members.append(member)

    def predict_mixture(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.members:
            raise RuntimeError("call fit first")
        return pool_mixtures([m.predict_mixture(X) for m in self.members])

    def predict_quantiles(self, X: pd.DataFrame, qs: np.ndarray) -> np.ndarray:
        return mixture_quantiles(*self.predict_mixture(X), qs)
