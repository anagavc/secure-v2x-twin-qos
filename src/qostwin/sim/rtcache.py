"""Cheaper ray tracing for the real-time cycle (reviewer round 2, comment 2).

Two ways to trace less per update cycle without a GPU:

- **Batched horizons**: one cycle needs the channel at the forecast positions of every car for
  h = 1..5 s. Instead of one Sionna solve per horizon, all N x 5 positions go into one solve as
  receivers. The cost of a solve is dominated by launching rays from each base station, so one
  solve with five times the receivers is much cheaper than five solves.
- **Position cache**: a car's forecast for t + h made at t is close to its forecast for the same
  second made at t + 1 (horizon h - 1), and cars on the same street pass the same points. The
  cache keeps the traced gains on a grid of ``cell_m`` metres and reuses them for any position
  in the same cell, so only positions in new cells are traced. The price is a position error of
  at most ``cell_m * sqrt(2) / 2`` relative to the cell's first position, which ``check`` mode of
  ``scripts/bench/scalability_fast.py`` measures as a gain error.

``virtual_fleet`` builds N realistic, consecutive forecast tracks for the benchmark by reusing
the cars of several runs and time offsets, so that the cache sees real motion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class PositionCache:
    """Traced values per grid cell, filled by ``put`` and read by ``lookup``."""

    def __init__(self, cell_m: float):
        if cell_m <= 0:
            raise ValueError("cell_m must be positive")
        self.cell_m = float(cell_m)
        self.store: dict[tuple[int, int], np.ndarray] = {}
        self.hits = 0
        self.misses = 0

    def key(self, xy: np.ndarray) -> list[tuple[int, int]]:
        cells = np.floor(np.asarray(xy, float) / self.cell_m).astype(int)
        return [tuple(c) for c in cells]

    def lookup(self, xy: np.ndarray) -> tuple[np.ndarray, list[np.ndarray | None]]:
        """Mask of positions with a cached value, and the values (None where missing)."""
        vals = [self.store.get(k) for k in self.key(xy)]
        hit = np.array([v is not None for v in vals], dtype=bool)
        self.hits += int(hit.sum())
        self.misses += int((~hit).sum())
        return hit, vals

    def put(self, xy: np.ndarray, values: np.ndarray) -> None:
        for k, v in zip(self.key(xy), np.asarray(values), strict=True):
            self.store.setdefault(k, np.array(v, copy=True))

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else float("nan")


def unique_cells(xy: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
    """One representative position per occupied cell, and the index of each position's cell.

    Positions of the same cycle that fall into one cell are traced once.
    """
    cells = np.floor(np.asarray(xy, float) / cell_m).astype(int)
    _, first, inverse = np.unique(cells, axis=0, return_index=True, return_inverse=True)
    return np.asarray(xy, float)[first], inverse.ravel()


def virtual_fleet(queries: pd.DataFrame, n_cars: int, n_cycles: int, seed: int = 0) -> np.ndarray:
    """Forecast positions of ``n_cars`` virtual cars over ``n_cycles`` consecutive seconds.

    Returns an array of shape (n_cycles, n_cars, 5, 2): the (x_hat, y_hat) forecast for
    h = 1..5 made at each second. Each virtual car is a real (run, car) track from ``queries``
    (sample 0) started at a random second, so that consecutive cycles follow real motion; with
    more virtual cars than real tracks, tracks are reused at different start seconds.
    """
    q = queries[queries.get("sample", 0) == 0] if "sample" in queries else queries
    wide = q.pivot_table(index=["run_id", "car_id", "t"], columns="h", values=["x_hat", "y_hat"])
    wide = wide.dropna()
    tracks = []
    for (_run, _car), g in wide.groupby(level=[0, 1]):
        g = g.droplevel([0, 1]).sort_index()
        t = g.index.to_numpy()
        # keep the longest stretch of consecutive seconds
        breaks = np.flatnonzero(np.diff(t) != 1) + 1
        best = max(np.split(np.arange(len(t)), breaks), key=len)
        if len(best) >= n_cycles:
            xy = np.stack(
                [g["x_hat"].to_numpy()[best], g["y_hat"].to_numpy()[best]], axis=-1
            )  # (T, 5, 2)
            tracks.append(xy)
    if not tracks:
        raise ValueError(f"no track with {n_cycles} consecutive seconds")
    rng = np.random.default_rng(seed)
    out = np.empty((n_cycles, n_cars, 5, 2))
    for i in range(n_cars):
        tr = tracks[rng.integers(len(tracks))]
        start = rng.integers(0, len(tr) - n_cycles + 1)
        out[:, i] = tr[start : start + n_cycles]
    return out


def compare_best(test: np.ndarray, ref: np.ndarray, no_path_db: float = -300.0) -> dict:
    """Agreement of two best-server gains (dB), keeping path/no-path flips apart from gain error.

    A position has a path when its gain is finite and above ``no_path_db``. A flip is a position
    where exactly one of the two traces found a path; its "error" would be ~200 dB and says
    nothing about gain accuracy, so the gain error is computed only where both found a path.
    """
    test, ref = np.asarray(test, float), np.asarray(ref, float)
    ht = np.isfinite(test) & (test > no_path_db)
    hr = np.isfinite(ref) & (ref > no_path_db)
    both = ht & hr
    err = np.abs(test[both] - ref[both])
    out = {
        "n": int(test.size),
        "path_agreement": float(np.mean(ht == hr)) if test.size else float("nan"),
        "n_path_only_in_test": int(np.sum(ht & ~hr)),
        "n_path_only_in_ref": int(np.sum(~ht & hr)),
        "n_no_path_both": int(np.sum(~ht & ~hr)),
        "n_both": int(both.sum()),
    }
    if err.size:
        out.update(
            err_db_median=float(np.median(err)),
            err_db_p95=float(np.percentile(err, 95)),
            err_db_max=float(err.max()),
            share_err_gt_3db=float(np.mean(err > 3.0)),
        )
    return out


def largest_passing_fleet(results: list[dict], mode: str) -> int:
    """Largest fleet size N such that every tested size up to N meets the deadline (0 if none).

    Taking the largest passing size alone would report 50 cars when 25 fails, which run-to-run
    noise around the deadline can produce; a fleet size only counts if all smaller ones pass.
    """
    rows = sorted((r["n_cars"], r["meets_deadline"]) for r in results if r["mode"] == mode)
    best = 0
    for n, ok in rows:
        if not ok:
            break
        best = n
    return best
