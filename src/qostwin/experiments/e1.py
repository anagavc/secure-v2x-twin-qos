"""E1: forecasting on Source A (docs/PRD.md section 9): models M1 to M4 and baselines B1 to B5.

For each target and horizon h:

1. Keep rows whose target exists. With ``mask_no_path`` (the default), seconds whose serving link
   had no ray path are a ray-tracing artefact (PDR forced to 0), so they are left out of
   training and of the main results, and reported separately as the ``no_path`` subset.
2. Train on the ``train`` block; its last ``val_fraction`` (by time) is held back for early
   stopping. The ``cal`` block is used only to fit the calibration layers (``calibration`` in
   the config: ``none``, ``split_cqr``, ``aci``, ``isotonic``, and ``parts`` for two-part
   models). The ``test`` block is used only for the reported numbers; ACI also consumes test
   outcomes, but only once each is revealed.
3. Score each model's quantiles, raw and calibrated, with ``evaluate_quantile_forecast`` plus a
   block-bootstrap interval on CRPS over time. Two-part PDR models (``two_part_lgbm``) also
   get scores for each part: Brier score and calibration error of P(PDR = 1), and coverage of
   the 90% interval of PDR given a loss, on the test rows that had a loss.

With ``data.test_paths`` (E5), the runs in those files are a held-out scenario: nothing is
trained or calibrated on them, and all their rows, whatever their split label, are scored as the
``shift`` subset (and ``shift_no_path``), next to the usual test block of the training scenario.

A ``models`` entry may list ``targets`` to run only on those targets. Models with
``aux_targets`` (B5) also receive those target-time columns of the training rows; they are
never model inputs.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from qostwin.baselines.persistence import Persistence
from qostwin.calib.conformal import (
    AdaptiveCQR,
    IsotonicRecalibration,
    MondrianCalibration,
    SplitCQR,
    forecast_regimes,
    weak_gain_threshold,
)
from qostwin.eval.metrics import (
    DEFAULT_TAUS,
    brier_score,
    cdf_from_quantiles,
    central_interval,
    coverage,
    coverage_by_group,
    crps_from_quantiles,
    evaluate_quantile_forecast,
    event_forecast_scores,
    exceedance_rate,
    expected_calibration_error,
    mean_width,
    stratified_block_bootstrap_ci,
)
from qostwin.models.base import finalize_quantiles

log = logging.getLogger("qostwin.e1")

# How each target is read from the horizon dataset. ``scale`` converts to the reported unit.
TARGETS = {
    "pdr": {"column": "y_pdr", "lags": "lag_pdr_", "scale": 1.0, "lower": 0.0, "upper": 1.0},
    "delay_ms": {
        "column": "y_delay_s",
        "lags": "lag_mean_delay_s_",
        "scale": 1000.0,
        "lower": 0.0,
        "upper": None,
    },
    # 95th-percentile delay per interval; needs FlowMonitor files with the delay patch.
    "lat95_ms": {
        "column": "y_lat95_s",
        "lags": "lag_delay_p95_s_",
        "scale": 1000.0,
        "lower": 0.0,
        "upper": None,
    },
}
FEATURE_PREFIXES = ("hist_", "now_", "lag_")
ORACLE_PREFIX = "oracle_"
TWIN_PREFIX = "twin_"
# Twin-log columns that describe the twin's cost, not the channel: never model inputs.
NOT_FEATURES = ("twin_rt_time_ms", "twin_rt_n_samples")


def feature_columns(ds: pd.DataFrame, use_oracle: bool, use_twin: bool = False) -> list[str]:
    """Model inputs: history, current state and lags, plus the numeric ray-tracing features at
    the true positions (``use_oracle``) or at the twin's forecast positions (``use_twin``).
    Targets, ids, split labels and the twin's cost columns are never inputs."""

    def numeric(c: str) -> bool:
        return pd.api.types.is_numeric_dtype(ds[c]) or pd.api.types.is_bool_dtype(ds[c])

    cols = [c for c in ds.columns if c.startswith(FEATURE_PREFIXES)]
    for flag, prefix in ((use_oracle, ORACLE_PREFIX), (use_twin, TWIN_PREFIX)):
        if flag:
            cols += [
                c
                for c in ds.columns
                if c.startswith(prefix) and c not in NOT_FEATURES and numeric(c)
            ]
    return cols


def make_model(
    spec: dict, taus: np.ndarray, seed: int, lag_columns: list[str], lag_scale: float = 1.0
):
    """Build a forecaster from one ``models`` entry of the experiment config.

    ``lag_scale`` converts the target's lag columns to the reported unit (persistence only).
    """
    kind, params = spec["kind"], dict(spec.get("params") or {})
    if kind == "persistence":
        return Persistence(lag_columns, scale=lag_scale)
    if kind == "lgbm_quantile":
        from qostwin.models.lgbm_quantile import LGBMQuantile

        return LGBMQuantile(taus=taus, params=params, seed=seed)
    if kind == "stenhammar_mlp":
        from qostwin.baselines.stenhammar_mlp import StenhammarMLP

        return StenhammarMLP(seed=seed, **params)
    if kind == "mdn":
        from qostwin.models.mdn import MDN

        return MDN(seed=seed, **params)
    if kind == "two_part_lgbm":
        from qostwin.models.two_part import TwoPartPDR

        return TwoPartPDR(taus=taus, params=params, seed=seed)
    if kind == "mlp_quantile":
        from qostwin.models.mlp_quantile import MLPQuantile

        return MLPQuantile(taus=taus, seed=seed, **params)
    if kind == "mdn_ensemble":
        from qostwin.models.ensemble import MDNEnsemble

        return MDNEnsemble(seed=seed, **params)
    if kind == "twin_point":
        from qostwin.baselines.twin_point import TwinPoint

        return TwinPoint(**params)
    if kind == "gp_channel":
        from qostwin.baselines.gp_channel import GPChannel

        return GPChannel(seed=seed, **params)
    raise ValueError(f"unknown model kind {kind!r}")


# "parts" calibrates each part of a two-part model separately (TwoPartPDR.fit_calibration);
# it is skipped for every other model.
CALIBRATIONS = ("none", "split_cqr", "aci", "isotonic", "parts")


def calibrate(
    method: str,
    q_cal: np.ndarray,
    y_cal: np.ndarray,
    q: np.ndarray,
    y: np.ndarray,
    te: pd.DataFrame,
    taus: np.ndarray,
    h: int,
    gamma: float,
    g_cal: np.ndarray | None = None,
    g_te: np.ndarray | None = None,
) -> np.ndarray:
    """Apply one calibration layer, fitted on the calibration rows, to test quantiles ``q``.

    ``mondrian_cqr`` and ``mondrian_aci`` (reviewer round 2, comment 6) calibrate each group of
    ``g_cal`` / ``g_te`` (regimes known at decision time) separately.

    ``y`` (test outcomes) is used only by ``aci``, and only after each outcome is revealed.
    Sensitivity variants (reviewer comment 10): ``aci:<gamma>`` sets the ACI step size, and
    ``split_cqr:<f>`` / ``aci:<gamma>:<f>`` use only the last fraction ``f`` of the calibration
    rows (they are in time order within each run, so the most recent part is kept).
    """
    if ":" in method:
        name, *args = method.split(":")
        if name == "split_cqr" and len(args) == 1:
            keep = _last_fraction(len(y_cal), float(args[0]))
            return calibrate(name, q_cal[keep], y_cal[keep], q, y, te, taus, h, gamma)
        if name == "aci" and len(args) in (1, 2):
            keep = _last_fraction(len(y_cal), float(args[1]) if len(args) == 2 else 1.0)
            return calibrate(name, q_cal[keep], y_cal[keep], q, y, te, taus, h, float(args[0]))
        raise ValueError(f"unknown calibration {method!r}")
    if method == "none":
        return q
    if method in ("mondrian_cqr", "mondrian_aci"):
        if g_cal is None or g_te is None:
            raise ValueError(f"{method} needs groups for the calibration and test rows")
        kind = "split_cqr" if method == "mondrian_cqr" else "aci"
        stream = te["run_id"].to_numpy() if "run_id" in te.columns else None
        mc = MondrianCalibration(taus, kind, gamma).fit(q_cal, y_cal, g_cal)
        return np.sort(mc.transform(q, g_te, y, te["t"].to_numpy(), h, stream), axis=1)
    if method == "split_cqr":
        return SplitCQR(taus).fit(q_cal, y_cal).transform(q)
    if method == "isotonic":
        return IsotonicRecalibration(taus).fit(q_cal, y_cal).transform(q)
    if method == "aci":
        stream = te["run_id"].to_numpy() if "run_id" in te.columns else None
        aci = AdaptiveCQR(taus, gamma=gamma).fit(q_cal, y_cal)
        return aci.transform_stream(q, y, te["t"].to_numpy(), h, stream=stream)
    raise ValueError(f"unknown calibration {method!r}")


def _last_fraction(n: int, fraction: float) -> np.ndarray:
    """Indices of the last ``fraction`` of ``n`` rows."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    return np.arange(n - max(1, int(round(fraction * n))), n)


def two_part_scores(
    p1: np.ndarray, q_drop: np.ndarray, y: np.ndarray, taus: np.ndarray
) -> dict[str, float]:
    """Scores for each part of a two-part PDR forecast.

    ``p1`` is the forecast P(PDR = 1) and ``q_drop`` the quantiles (at ``taus``) of PDR given a
    loss. The probability part is scored on every row (Brier score, expected calibration
    error); the drop part only on rows where PDR < 1 (90% coverage and width, CRPS).
    """
    from qostwin.models.two_part import FULL_DELIVERY

    y = np.asarray(y, float)
    full = y >= FULL_DELIVERY
    out = {
        "full_share": float(full.mean()),
        "p1_mean": float(np.mean(p1)),
        "brier_p1": brier_score(p1, full),
        "ece_p1": expected_calibration_error(p1, full),
        "n_drop": int((~full).sum()),
    }
    if (~full).any():
        lo, hi = central_interval(q_drop[~full], taus, 0.9)
        out["coverage_90_drop"] = coverage(y[~full], lo, hi)
        out["width_90_drop"] = mean_width(lo, hi)
        out["crps_drop"] = float(crps_from_quantiles(y[~full], q_drop[~full], taus).mean())
    return out


def split_validation_tail(train: pd.DataFrame, val_fraction: float, h: int):
    """Hold back the last ``val_fraction`` of the training block, by decision time.

    Fit rows whose target reaches into the validation period are dropped, as in
    ``split_time_blocks``, so early stopping never sees a label from its own fit rows.
    """
    if val_fraction <= 0:
        return train, train.iloc[0:0]
    t_cut = train["t"].quantile(1 - val_fraction)
    fit = train[train["t"] + h <= t_cut]
    val = train[train["t"] > t_cut]
    return fit, val


def crps_interval(
    t: np.ndarray,
    crps: np.ndarray,
    block_len: int,
    n_boot: int,
    seed: int,
    run_id: np.ndarray | None = None,
) -> tuple[float, float]:
    """95% interval of mean CRPS by a moving-block bootstrap over seconds.

    Rows are first averaged per (run, second): several cars share a second, but different
    simulator runs are independent, so their equal-numbered seconds are kept apart rather than
    merged (merging would understate the uncertainty). Each run's per-second series is resampled
    by its own moving-block bootstrap, so no block straddles two runs. Returns NaNs when there
    are fewer seconds than one block.
    """
    run_id = np.zeros(len(t), dtype=int) if run_id is None else np.asarray(run_id)
    keys = [pd.Series(run_id, name="run"), pd.Series(np.asarray(t), name="t")]
    per_second = pd.Series(crps).groupby(keys).mean().sort_index()
    if per_second.size < max(block_len, 2):
        return float("nan"), float("nan")
    series = [s.to_numpy() for _, s in per_second.groupby(level="run")]
    _, lo, hi = stratified_block_bootstrap_ci(series, block_len, n_boot=n_boot, seed=seed)
    return lo, hi


def _score(
    y: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray,
    te: pd.DataFrame,
    cfg: dict,
    seed: int,
    lower: float | None = None,
    upper: float | None = None,
) -> dict[str, float]:
    out = evaluate_quantile_forecast(y, q, taus, lower=lower, upper=upper)
    if "rmse_median" in out:
        out["mse_median"] = out["rmse_median"] ** 2
    boot = cfg.get("bootstrap", {})
    out["crps_ci_lo"], out["crps_ci_hi"] = crps_interval(
        te["t"].to_numpy(),
        crps_from_quantiles(y, q, taus),
        block_len=int(boot.get("block_len_s", 10)),
        n_boot=int(boot.get("n_boot", 1000)),
        seed=seed,
        run_id=te["run_id"].to_numpy() if "run_id" in te.columns else None,
    )
    out.update(tail_scores(y, q, taus, cfg, lower, upper))
    if "oracle_rt_los_any" in te.columns:
        lo, hi = central_interval(q, taus, 0.9)
        groups = np.where(te["oracle_rt_los_any"].astype(bool), "los", "nlos")
        for g, cov in coverage_by_group(y, lo, hi, groups).items():
            out[f"coverage_90_{g}"] = cov
    return out


def tail_scores(
    y: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray,
    cfg: dict,
    lower: float | None,
    upper: float | None,
) -> dict[str, float]:
    """Tail and event diagnostics (reviewer comments 2, 6 and 8).

    For every target: the share of outcomes above the predicted 0.95 and 0.975 quantiles.
    For PDR (upper bound 1): the forecast probability of a severe loss, P(PDR <= 0.1), scored
    by Brier score and calibration error. For the delays: the probability of missing each
    deadline in ``cfg["deadlines_ms"]`` (default 50 and 100 ms), P(y > D) = 1 - F_hat(D), from
    the reconstructed predictive CDF with its exponential upper tail.
    """
    out = {}
    for tau in (0.95, 0.975):
        if np.any(np.isclose(taus, tau)):
            out[f"exceed_{round(tau * 1000)}"] = exceedance_rate(y, q, taus, tau)
    if upper == 1.0:
        p = cdf_from_quantiles(q, taus, 0.1, lower, upper)
        for k, v in event_forecast_scores(p, y <= 0.1).items():
            out[f"severe_loss_{k}"] = v
    else:
        for d in cfg.get("deadlines_ms", [50, 100]):
            p = 1 - cdf_from_quantiles(q, taus, float(d), lower, upper)
            for k, v in event_forecast_scores(p, y > d).items():
                out[f"miss{d:g}_{k}"] = v
    return out


def regime_subsets(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Test rows by the delivery in the target window (reviewer comment 2): ``normal`` (PDR at
    least 0.95), ``degraded`` (between 0.1 and 0.95) and ``outage`` (PDR at most 0.1, or no
    ray-traced path on the serving link). Rows without a PDR outcome are left out."""
    te = d[d["split"] == "test"]
    pdr = te["y_pdr"]
    outage = (pdr <= 0.1) | te["target_no_path"].astype(bool)
    return {
        "regime_normal": te[(pdr >= 0.95) & ~outage],
        "regime_degraded": te[(pdr > 0.1) & (pdr < 0.95) & ~outage],
        "regime_outage": te[outage & pdr.notna()],
    }


def regime_masks(te: pd.DataFrame, g_te: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Masks of the test rows by realised regime (as ``regime_subsets``) and, if given, by the
    regime forecast at decision time. Names end in ``@main``: the rows keep the calibration
    that was run on the whole test stream."""
    pdr = te["y_pdr"].to_numpy(float)
    outage = (pdr <= 0.1) | te["target_no_path"].astype(bool).to_numpy()
    has = np.isfinite(pdr)
    out = {
        "regime_normal@main": has & (pdr >= 0.95) & ~outage,
        "regime_degraded@main": has & (pdr > 0.1) & (pdr < 0.95) & ~outage,
        "regime_outage@main": has & outage,
    }
    if g_te is not None:
        for g in ("normal", "weak", "outage"):
            out[f"forecast_{g}@main"] = np.asarray(g_te) == g
    return out


def run_e1(cfg: dict, seed: int, out_root: str | Path = "runs") -> Path:
    """Run E1 from a resolved config dict; returns the run directory.

    Writes ``config.yaml``, ``metrics.json``, ``predictions.parquet``, ``table.md`` and
    ``log.txt`` to ``<out_root>/<experiment>/<timestamp>_<seed>/``, where ``experiment`` is the
    config's ``experiment`` entry (default ``e1``).
    """
    name = str(cfg.get("experiment", "e1"))
    run_dir = Path(out_root) / name / f"{datetime.now():%Y%m%d-%H%M%S}_{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    handler = logging.FileHandler(run_dir / "log.txt")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        return _run(cfg, seed, run_dir)
    finally:
        log.removeHandler(handler)
        handler.close()


def load_shift_data(cfg: dict, ds: pd.DataFrame) -> pd.DataFrame | None:
    """Rows of the held-out scenario (``data.test_paths``), or None when the config has none.

    They must carry every column of the training data, and their ``run_id`` values must differ
    from those of the training runs, so the bootstrap never mixes the two scenarios."""
    test_paths = [Path(p).expanduser() for p in (cfg["data"].get("test_paths") or [])]
    if not test_paths:
        return None
    shift = pd.concat([pd.read_parquet(p) for p in test_paths], ignore_index=True)
    missing = sorted(set(ds.columns) - set(shift.columns))
    if missing:
        raise ValueError(f"held-out data lack the columns {missing}")
    if "run_id" in ds and set(ds["run_id"]) & set(shift["run_id"]):
        raise ValueError("held-out runs share run_id values with the training runs")
    log.info("loaded %d held-out rows from %s", len(shift), [str(p) for p in test_paths])
    return shift


def shift_subsets(
    shift: pd.DataFrame, h: int, col: str, mask_no_path: bool
) -> dict[str, pd.DataFrame]:
    """The held-out rows for horizon ``h`` and target column ``col``, split like the main test
    block into ``shift`` and, with ``mask_no_path``, ``shift_no_path``. Every split label is kept:
    no model sees these runs before they are scored."""
    d = shift[(shift["h"] == h) & shift[col].notna()]
    if not mask_no_path:
        return {"shift": d}
    return {"shift": d[~d["target_no_path"]], "shift_no_path": d[d["target_no_path"]]}


def _run(cfg: dict, seed: int, run_dir: Path) -> Path:
    cfg = {**cfg, "seed": seed}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    paths = [Path(p).expanduser() for p in cfg["data"]["paths"]]
    ds = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    log.info("loaded %d rows from %s", len(ds), [str(p) for p in paths])
    shift = load_shift_data(cfg, ds)
    taus = np.asarray(cfg.get("taus") or DEFAULT_TAUS, float)
    mask_no_path = bool(cfg.get("mask_no_path", True))
    calibrations = list(cfg.get("calibration") or ["none"])
    gamma = float(cfg.get("aci_gamma", 0.005))
    q_cols = [f"q{tau:.3f}" for tau in taus]

    records, predictions = [], []
    for target in cfg["targets"]:
        spec_t = TARGETS[target]
        col = spec_t["column"]
        if col not in ds.columns:
            log.warning("skipping target %s: column %s not in the data", target, col)
            continue
        lag_cols = sorted(c for c in ds.columns if c.startswith(spec_t["lags"]))
        for h in cfg["horizons"]:
            d = ds[(ds["h"] == h) & ds[col].notna()]
            clean = ~d["target_no_path"] if mask_no_path else pd.Series(True, index=d.index)
            train = d[(d["split"] == "train") & clean]
            if cfg.get("train_fraction", 1.0) < 1.0:  # learning curve (reviewer comment 10)
                t_cut = train["t"].quantile(1 - float(cfg["train_fraction"]))
                train = train[train["t"] >= t_cut]
            fit, val = split_validation_tail(train, float(cfg.get("val_fraction", 0.2)), h)
            # time order, so the calibration-size variants keep the most recent rows; every
            # calibration layer is invariant to the order of its calibration rows
            cal = d[(d["split"] == "cal") & clean].sort_values("t", kind="stable")
            tests = {"main": d[(d["split"] == "test") & clean]}
            if mask_no_path:
                tests["no_path"] = d[(d["split"] == "test") & d["target_no_path"]]
            if cfg.get("regimes"):
                tests.update(regime_subsets(d))
            if shift is not None:
                tests.update(shift_subsets(shift, h, col, mask_no_path))
            log.info(
                "%s h=%d: fit %d, val %d, test %s",
                target,
                h,
                len(fit),
                len(val),
                {k: len(v) for k, v in tests.items()},
            )
            for spec in cfg["models"]:
                if spec.get("targets") and target not in spec["targets"]:
                    continue
                cols = feature_columns(
                    ds, bool(spec.get("use_oracle", False)), bool(spec.get("use_twin", False))
                )
                scale = spec_t["scale"]
                model = make_model(spec, taus, seed, lag_cols, lag_scale=scale)
                aux = list(getattr(model, "aux_targets", ()))
                if aux:
                    missing = [c for c in aux if c not in ds.columns]
                    if missing:
                        log.warning("skipping %s: columns %s not in the data", spec["id"], missing)
                        continue
                    model.set_aux(fit[aux], val[aux])
                model.fit(
                    fit[cols].astype(float),
                    fit[col].to_numpy() * scale,
                    val[cols].astype(float),
                    val[col].to_numpy() * scale,
                )
                upper = None if spec_t["upper"] is None else spec_t["upper"] * scale
                q_cal = finalize_quantiles(
                    model.predict_quantiles(cal[cols].astype(float), taus), spec_t["lower"], upper
                )
                y_cal = cal[col].to_numpy() * scale
                two_part = hasattr(model, "fit_calibration")
                if two_part:
                    model.fit_calibration(cal[cols].astype(float), y_cal)
                mondrian = any(m.startswith("mondrian") for m in calibrations)
                if mondrian:
                    gain_th = weak_gain_threshold(cal)
                    g_cal = forecast_regimes(cal, gain_th)
                for subset, te in tests.items():
                    if te.empty:
                        continue
                    te = te.sort_values(["run_id", "t", "car_id"]) if "run_id" in te else te
                    g_te = forecast_regimes(te, gain_th) if mondrian else None
                    y = te[col].to_numpy() * scale
                    q_raw = model.predict_quantiles(te[cols].astype(float), taus)
                    q_raw = finalize_quantiles(q_raw, spec_t["lower"], upper)
                    for method in calibrations:
                        if method == "parts" and not two_part:
                            continue
                        if method == "parts":
                            q = model.predict_quantiles(te[cols].astype(float), taus, True)
                        else:
                            q = calibrate(
                                method,
                                q_cal,
                                y_cal,
                                q_raw,
                                y,
                                te,
                                taus,
                                int(h),
                                gamma,
                                g_cal if mondrian else None,
                                g_te,
                            )
                        q = finalize_quantiles(q, spec_t["lower"], upper)
                        scores = _score(y, q, taus, te, cfg, seed, spec_t["lower"], upper)
                        if subset == "main" and cfg.get("regimes"):
                            # Calibrated on the whole test stream, scored per realised regime
                            # (the deployable reading; the regime_* subsets above calibrate
                            # each regime's rows on their own) and per forecast regime.
                            for name, mask in regime_masks(te, g_te).items():
                                if mask.sum() == 0:
                                    continue
                                sc = _score(
                                    y[mask],
                                    q[mask],
                                    taus,
                                    te[mask],
                                    cfg,
                                    seed,
                                    spec_t["lower"],
                                    upper,
                                )
                                records.append(
                                    {
                                        "target": target,
                                        "h": int(h),
                                        "model": spec["id"],
                                        "calibration": method,
                                        "subset": name,
                                        "n": int(mask.sum()),
                                        **sc,
                                    }
                                )
                        p1 = np.full(len(te), np.nan)  # P(PDR = 1), two-part models only
                        if two_part and method in ("none", "parts"):
                            p1, q_drop = model.predict_parts(
                                te[cols].astype(float), calibrated=method == "parts"
                            )
                            scores.update(two_part_scores(p1, q_drop, y, taus))
                        records.append(
                            {
                                "target": target,
                                "h": int(h),
                                "model": spec["id"],
                                "calibration": method,
                                "subset": subset,
                                "n": len(te),
                                **scores,
                            }
                        )
                        frame = te[["run_id", "car_id", "t"]].reset_index(drop=True)
                        frame = frame.assign(
                            h=int(h),
                            target=target,
                            model=spec["id"],
                            calibration=method,
                            subset=subset,
                            y=y,
                            p1=p1,
                        )
                        predictions.append(
                            pd.concat([frame, pd.DataFrame(q, columns=q_cols)], axis=1)
                        )
                log.info("%s h=%d %s done", target, h, spec["id"])

    metrics = pd.DataFrame(records)
    (run_dir / "metrics.json").write_text(json.dumps(records, indent=2, default=float))
    pd.concat(predictions, ignore_index=True).to_parquet(
        run_dir / "predictions.parquet", index=False
    )
    (run_dir / "table.md").write_text(results_table(metrics, [m["id"] for m in cfg["models"]]))
    log.info("wrote %s", run_dir)
    return run_dir


def results_table(metrics: pd.DataFrame, model_order: list[str]) -> str:
    """Markdown tables of CRPS, 90% coverage and 90% width: models as rows, horizons as columns.

    With more than one calibration layer, each row is "model / calibration"."""
    if "calibration" not in metrics.columns:
        metrics = metrics.assign(calibration="none")
    calibs = list(dict.fromkeys(metrics["calibration"]))
    metrics = metrics.assign(
        row=metrics["model"] + (" / " + metrics["calibration"] if len(calibs) > 1 else "")
    )
    order = [m + (f" / {c}" if len(calibs) > 1 else "") for m in model_order for c in calibs]
    lines = ["# E1 results", ""]
    for (target, subset), part in metrics.groupby(["target", "subset"], sort=False):
        n_per_h = part.groupby("h")["n"].first().tolist()
        lines += [f"## {target}, {subset} test rows (n per horizon: {n_per_h})", ""]
        for metric, fmt in (("crps", "{:.4f}"), ("coverage_90", "{:.3f}"), ("width_90", "{:.4f}")):
            table = part.pivot(index="row", columns="h", values=metric)
            table = table.reindex([r for r in order if r in table.index])
            lines.append(f"**{metric}**")
            lines.append("")
            lines.append("| model | " + " | ".join(f"h={h}" for h in table.columns) + " |")
            lines.append("| --- |" + " --- |" * len(table.columns))
            for model, row in table.iterrows():
                lines.append(f"| {model} | " + " | ".join(fmt.format(v) for v in row) + " |")
            lines.append("")
        if "brier_p1" in part.columns and part["brier_p1"].notna().any():
            lines += _two_part_table(part, order)
    return "\n".join(lines)


def _two_part_table(part: pd.DataFrame, order: list[str]) -> list[str]:
    """Per-part scores of two-part models, one row per (model / calibration, horizon)."""
    rows = part[part["brier_p1"].notna()]
    rows = rows.assign(rank=rows["row"].map({r: i for i, r in enumerate(order)}))
    cols = ["brier_p1", "ece_p1", "coverage_90_drop", "width_90_drop", "crps_drop", "n_drop"]
    lines = ["**two-part scores**", "", "| model | h | " + " | ".join(cols) + " |"]
    lines.append("| --- | --- |" + " --- |" * len(cols))
    for _, r in rows.sort_values(["rank", "h"]).iterrows():
        cells = [f"{r[c]:.0f}" if c == "n_drop" else f"{r[c]:.4f}" for c in cols]
        lines.append(f"| {r['row']} | {r['h']} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines
