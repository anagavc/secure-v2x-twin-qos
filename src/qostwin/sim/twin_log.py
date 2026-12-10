"""Logging format of the twin loop and its converter to model features (PRD milestone M4).

The twin runs offline on logged trajectories, in two steps:

1. ``qostwin`` writes the *queries*: for each car, decision second t and horizon h, the forecast
   position at t + h (``make_queries``; columns ``QUERY_COLUMNS``), optionally several sampled
   positions per forecast (``sample``) for trajectory-uncertainty propagation.
2. The owner's ray tracer (Sionna RT, run on the laptop CPU) traces every query position to every
   base station and writes the *twin log*: one row per (query, base station) with the columns
   ``TWIN_LOG_COLUMNS``, the same quantities as the Sionna log of Source A.

``twin_features`` turns a twin log into one feature row per (run, car, t, h), and
``attach_twin_features`` adds them, prefixed ``twin_``, to a horizon dataset. These are the
features of the proposed method: computed at *forecast* positions, unlike the ``oracle_`` ones.
"""

from __future__ import annotations

import pandas as pd

from qostwin.data.source_a import NO_PATH_DB, gain_or_nan

QUERY_COLUMNS = (
    "run_id",
    "car_id",
    "t",
    "h",
    "sample",
    "x_hat",
    "y_hat",
    "forecaster",
    "sigma_p",
    "fidelity",
)
TWIN_LOG_COLUMNS = (*QUERY_COLUMNS, "bs_id", "gain_rt_db", "los", "rt_time_ms")
KEYS = ["run_id", "car_id", "t", "h"]
TWIN_PREFIX = "twin_"


def make_queries(
    forecasts: pd.DataFrame,
    run_id: str,
    forecaster: str,
    sigma_p: float,
    fidelity: str,
) -> pd.DataFrame:
    """Twin queries from forecast positions (``forecast_all`` or ``sample_positions`` output)."""
    out = forecasts.copy()
    if "sample" not in out.columns:
        out["sample"] = 0
    out = out.assign(
        run_id=run_id, forecaster=forecaster, sigma_p=float(sigma_p), fidelity=fidelity
    )
    return out[list(QUERY_COLUMNS)].sort_values(KEYS + ["sample"]).reset_index(drop=True)


def validate_twin_log(log: pd.DataFrame) -> pd.DataFrame:
    """Check a twin log's columns and keys; returns it with typed ``t``, ``h`` and ``los``."""
    missing = set(TWIN_LOG_COLUMNS) - set(log.columns)
    if missing:
        raise ValueError(f"twin log is missing columns {sorted(missing)}")
    dup = log.duplicated(KEYS + ["sample", "bs_id"])
    if dup.any():
        raise ValueError(f"twin log has {int(dup.sum())} duplicate (query, bs_id) rows")
    if log["h"].lt(1).any():
        raise ValueError("twin log has horizons below 1")
    out = log.copy()
    out["t"], out["h"] = out["t"].astype(int), out["h"].astype(int)
    out["los"] = out["los"].astype(bool)
    return out


def twin_features(log: pd.DataFrame) -> pd.DataFrame:
    """One row per (run, car, t, h) of ray-traced features at the forecast position.

    Per query position (one sample): the best-server gain, its base station, whether any base
    station is in line of sight and how many have a ray path, as in
    ``source_a.best_server_features``. Over the samples of a query: the mean and standard
    deviation of the best gain (NaN gains, where no base station has a path, are skipped; the
    mean is NaN when no sample has a path), the share of samples with line of sight, and the mean
    number of base stations with a path. With a single sample per query the standard deviation
    is 0. The ray-tracing time is summed over samples and base stations, so it is the twin's cost
    for that forecast.
    """
    log = validate_twin_log(log)
    log["no_path"] = log["gain_rt_db"] <= NO_PATH_DB + 1e-6
    q = KEYS + ["sample"]
    best = log.sort_values("gain_rt_db", ascending=False).groupby(q, sort=False).head(1)
    per_sample = best.set_index(q)[["gain_rt_db", "bs_id"]].rename(
        columns={"gain_rt_db": "best_gain_db", "bs_id": "best_bs"}
    )
    grouped = log.groupby(q)
    per_sample["best_gain_db"] = gain_or_nan(per_sample["best_gain_db"])
    per_sample["los_any"] = grouped["los"].any()
    per_sample["n_bs_with_path"] = grouped["no_path"].apply(lambda x: int((~x).sum()))
    per_sample["rt_time_ms"] = grouped["rt_time_ms"].sum()
    per_sample = per_sample.reset_index()
    agg = per_sample.groupby(KEYS)
    out = pd.DataFrame(
        {
            "rt_best_gain_db": agg["best_gain_db"].mean(),
            "rt_best_gain_db_std": agg["best_gain_db"].std(ddof=0),
            "rt_best_bs": agg["best_bs"].agg(lambda s: s.mode().iloc[0]),
            "rt_los_any": agg["los_any"].mean(),
            "rt_n_bs_with_path": agg["n_bs_with_path"].mean(),
            "rt_n_samples": agg["sample"].nunique(),
            "rt_time_ms": agg["rt_time_ms"].sum(),
        }
    )
    return out.reset_index()


def attach_twin_features(ds: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Left-join twin features (prefixed ``twin_``) onto a horizon dataset by (run, car, t, h).

    Rows without a twin query keep NaN twin features; ``twin_rt_time_ms`` is a cost, not an input,
    and is excluded from the model features by ``experiments.e1.feature_columns``.
    """
    if "run_id" not in ds.columns:
        raise ValueError("the horizon dataset needs a run_id column")
    feats = features.rename(
        columns={c: f"{TWIN_PREFIX}{c}" for c in features.columns if c not in KEYS}
    )
    out = ds.merge(feats, on=KEYS, how="left")
    if len(out) != len(ds):
        raise ValueError("twin features are not unique per (run, car, t, h)")
    return out
