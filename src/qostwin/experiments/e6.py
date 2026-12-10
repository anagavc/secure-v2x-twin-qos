"""E6: the twin under attack (paper: security evaluation).

Models are trained and calibrated on clean data, as in E2, and then tested on the test block
under four attacks:

- S1, S2 (``attacks`` in the config): the reported positions of some cars are falsified
  (sudden offset or slow drag); the twin features of the test block come from ray tracing at
  the falsified positions (``make_twin_queries.py --attack``). Each attacked dataset carries
  the ground truth ``atk_attacked`` and the Kalman NIS ``atk_nis``.
- S3 (``s3``): some cars send false QoS reports. Their reported outcomes, which the adaptive
  calibration (ACI) learns from, are replaced by a fixed lie; the forecasts are unchanged.
- S4 (``s4``): an attacker inside the twin's data feed shifts the ray-traced gain features of
  some cars by +/- ``delta_db`` dB, choosing per row the sign that hurts most (worst case).

Three detectors run on every car-second (``qostwin.security.detect``): D1 (Kalman NIS), D2 (the
twin's gain at the reported position against the gain the car measured), D3 (the PIT of the
car's reported outcomes). Each one is a CUSUM whose threshold is set on the clean calibration
block to a target false-alarm rate. The trust gate forecasts every flagged car with the
fallback model (no twin features) for ``gate_hold_s`` seconds after an alarm, and ACI ignores
the outcomes of flagged cars.

Writes ``metrics.json`` (one record per target, horizon, model variant, calibration, scenario
and subset), ``detection.json`` and ``config.yaml`` to ``runs/e6/<timestamp>_<seed>/``.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from qostwin.eval.metrics import (
    DEFAULT_TAUS,
    crps_from_quantiles,
    evaluate_quantile_forecast,
    pit_randomized_from_quantiles,
)
from qostwin.experiments.e1 import (
    TARGETS,
    calibrate,
    crps_interval,
    feature_columns,
    make_model,
    split_validation_tail,
)
from qostwin.models.base import finalize_quantiles
from qostwin.security.detect import (
    EmpiricalScore,
    combine,
    cusum,
    detection_metrics,
    hold,
    pit_z,
    two_sided_cusum,
)
from qostwin.security.gate import gate_quantiles

log = logging.getLogger("qostwin.e6")

KEYS = ["run_id", "car_id", "t"]
MEASURED_GAIN = "hist_path_gain_db_last"
TWIN_GAIN = "twin_rt_best_gain_db"
# Twin features that carry the ray-traced gain; S4 shifts all of them.
TWIN_GAIN_COLUMNS = ("twin_rt_best_gain_db",)


# --- detectors -----------------------------------------------------------------------------


def threshold_for_far(
    score: np.ndarray,
    stream: np.ndarray,
    t: np.ndarray,
    drift: float,
    far: float,
    two_sided: bool = False,
    grid: np.ndarray | None = None,
    h_max: float = 1e4,
) -> float:
    """Smallest CUSUM threshold whose false-alarm rate on clean data is at most ``far``.

    Searches ``grid`` first (0.5 to 60 by default) and then keeps raising the threshold by 25%
    until the rate is met, up to ``h_max``; raises if even ``h_max`` does not meet it.
    """
    grid = np.linspace(0.5, 60, 240) if grid is None else np.asarray(grid, float)
    fn = two_sided_cusum if two_sided else cusum
    h = float(grid[-1])
    for h in grid:
        if fn(score, stream, t, drift, h)[1].mean() <= far:
            return float(h)
    while h < h_max:
        h *= 1.25
        if fn(score, stream, t, drift, h)[1].mean() <= far:
            return float(h)
    raise ValueError(f"no CUSUM threshold up to {h_max} meets a false-alarm rate of {far}")


def nis_score(nis: np.ndarray) -> np.ndarray:
    """NIS/2: Exp(1) if the NIS is chi-square(2) (kept for reference; real tracks are not)."""
    return np.asarray(nis, float) / 2.0


def d2_residual(rows: pd.DataFrame, h1: pd.DataFrame) -> np.ndarray:
    """Measured gain at t minus the twin's gain for the same scene, per row of ``rows``.

    The measurement of the window ending at t uses the scene at t - 1, which is the twin's
    h = 1 query of decision second t - 1 (the filtered reported position at t - 1).
    """
    twin = h1[[*KEYS, TWIN_GAIN]].assign(t=h1["t"] + 1)
    merged = rows[KEYS].merge(twin, on=KEYS, how="left")
    return rows[MEASURED_GAIN].to_numpy(float) - merged[TWIN_GAIN].to_numpy(float)


class Detectors:
    """D1 and D2 with thresholds set on clean calibration rows (one row per car-second)."""

    def __init__(self, cfg: dict):
        d = cfg.get("detectors", {})
        self.far = float(d.get("false_alarm_rate", 0.01))
        self.drift1 = float(d.get("d1_drift", 1.5))
        self.drift2 = float(d.get("d2_drift", 1.0))
        self.drift3 = float(d.get("d3_drift", 0.5))
        self.hold_s = int(cfg.get("gate_hold_s", 10))

    def fit(self, cal: pd.DataFrame, cal_h1: pd.DataFrame) -> Detectors:
        stream = _stream(cal)
        t = cal["t"].to_numpy()
        # Both scores are calibrated on the clean calibration block: D1 maps the NIS to Exp(1)
        # and D2 maps the residual to N(0, 1) through their empirical distributions there.
        self.nis_cal = EmpiricalScore().fit(cal["atk_nis"])
        u1 = self.nis_cal.exp_score(cal["atk_nis"])
        self.th1 = threshold_for_far(u1, stream, t, self.drift1, self.far)
        r = d2_residual(cal, cal_h1)
        self.res = EmpiricalScore().fit(r)
        z = np.nan_to_num(self.res.normal_score(r))
        self.th2 = threshold_for_far(z, stream, t, self.drift2, self.far, two_sided=True)
        self.cal_far = {
            "D1": float(cusum(u1, stream, t, self.drift1, self.th1)[1].mean()),
            "D2": float(two_sided_cusum(z, stream, t, self.drift2, self.th2)[1].mean()),
        }
        log.info(
            "detector thresholds: D1 %.2f, D2 %.2f; false-alarm rate on cal %s",
            self.th1,
            self.th2,
            self.cal_far,
        )
        return self

    def alarms(self, rows: pd.DataFrame, h1: pd.DataFrame) -> dict[str, np.ndarray]:
        stream, t = _stream(rows), rows["t"].to_numpy()
        _, a1 = cusum(self.nis_cal.exp_score(rows["atk_nis"]), stream, t, self.drift1, self.th1)
        z = np.nan_to_num(self.res.normal_score(d2_residual(rows, h1)))
        _, a2 = two_sided_cusum(z, stream, t, self.drift2, self.th2)
        return {"D1": a1, "D2": a2, "D1+D2": combine(a1, a2)}

    def fit_d3(self, pit_cal: np.ndarray, cal: pd.DataFrame) -> Detectors:
        self.th3 = threshold_for_far(
            pit_z(pit_cal), _stream(cal), cal["t"].to_numpy(), self.drift3, self.far, True
        )
        return self

    def d3(self, pit: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
        _, a3 = two_sided_cusum(
            pit_z(pit), _stream(rows), rows["t"].to_numpy(), self.drift3, self.th3
        )
        return a3


def _stream(rows: pd.DataFrame) -> np.ndarray:
    return (rows["run_id"].astype(str) + "/" + rows["car_id"].astype(str)).to_numpy()


def flags_by_key(rows: pd.DataFrame, alarm: np.ndarray, hold_s: int) -> pd.DataFrame:
    """Per (run, car, t): the gate flag (alarm held for ``hold_s`` s)."""
    flag = hold(alarm, _stream(rows), rows["t"].to_numpy(), hold_s)
    return rows[KEYS].assign(flag=flag)


def lookup_flags(te: pd.DataFrame, flags: pd.DataFrame) -> np.ndarray:
    """The flag of each test row's (run, car, decision second); False where none."""
    return te[KEYS].merge(flags, on=KEYS, how="left")["flag"].fillna(False).to_numpy(bool)


# --- scoring -----------------------------------------------------------------------------


def score_subsets(
    y: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray,
    te: pd.DataFrame,
    subsets: dict[str, np.ndarray],
    spec_t: dict,
    scale: float,
) -> dict[str, dict[str, float]]:
    upper = None if spec_t["upper"] is None else spec_t["upper"] * scale
    out = {}
    for name, mask in subsets.items():
        if mask.sum() == 0:
            continue
        s = evaluate_quantile_forecast(y[mask], q[mask], taus, lower=spec_t["lower"], upper=upper)
        out[name] = {"n": int(mask.sum()), **s}
    return out


def paired_crps_change(
    y: np.ndarray, q_a: np.ndarray, q_b: np.ndarray, taus: np.ndarray, te: pd.DataFrame, seed: int
) -> dict[str, float]:
    """Mean CRPS of b minus a, relative to a, with a paired block-bootstrap interval."""
    ca, cb = crps_from_quantiles(y, q_a, taus), crps_from_quantiles(y, q_b, taus)
    lo, hi = crps_interval(te["t"].to_numpy(), cb - ca, 10, 1000, seed, te["run_id"].to_numpy())
    base = ca.mean()
    return {
        "crps_change_pct": float(100 * (cb.mean() - base) / base),
        "crps_change_ci_lo_pct": float(100 * lo / base),
        "crps_change_ci_hi_pct": float(100 * hi / base),
    }


# --- the experiment ------------------------------------------------------------------------


def run_e6(cfg: dict, seed: int, out_root: str | Path = "runs") -> Path:
    run_dir = Path(out_root) / "e6" / f"{datetime.now():%Y%m%d-%H%M%S}_{seed}"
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


def _load(paths) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(Path(p).expanduser()) for p in paths], ignore_index=True)


def _run(cfg: dict, seed: int, run_dir: Path) -> Path:
    cfg = {**cfg, "seed": seed}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    ds = _load(cfg["data"]["paths"])
    for col in ("atk_nis", "atk_attacked"):
        if col not in ds.columns:
            raise ValueError(f"clean data lack {col}: attach the clean NIS side files first")
    attacks = {name: _load(paths) for name, paths in (cfg.get("attacks") or {}).items()}
    taus = np.asarray(cfg.get("taus") or DEFAULT_TAUS, float)
    gamma = float(cfg.get("aci_gamma", 0.005))
    rng = np.random.default_rng(seed)
    test_runs = sorted(ds["run_id"].unique())

    # Detectors D1, D2 on one row per car-second (h = 1), thresholds from the clean cal block.
    det = Detectors(cfg)
    h1 = ds[ds["h"] == 1]
    det.fit(h1[h1["split"] == "cal"], h1)
    scen_rows = {"clean": h1[h1["split"] == "test"]}
    scen_h1 = {"clean": h1}
    for name, a in attacks.items():
        a1 = a[a["h"] == 1]
        scen_rows[name], scen_h1[name] = a1[a1["split"] == "test"], a1
    detection, flags = {}, {}
    detection["thresholds"] = {"D1": det.th1, "D2": det.th2, "cal_false_alarm_rate": det.cal_far}
    for name, rows in scen_rows.items():
        alarms = det.alarms(rows, scen_h1[name])
        truth = rows["atk_attacked"].to_numpy(bool)
        detection[name] = {
            k: detection_metrics(v, truth, _stream(rows), rows["t"].to_numpy())
            for k, v in alarms.items()
        }
        flags[name] = flags_by_key(rows, alarms["D1+D2"], det.hold_s)
        log.info("%s detection: %s", name, detection[name])

    # S3 and S4 pick their own attacked cars: n per run, reproducible.
    s3 = cfg.get("s3") or {}
    s4 = cfg.get("s4") or {}
    liars = {
        r: set(
            rng.choice(
                sorted(ds.loc[ds["run_id"] == r, "car_id"].unique()),
                size=int(s3.get("n_cars", 2)),
                replace=False,
            )
        )
        for r in test_runs
    }
    tamper = {
        r: set(
            rng.choice(
                sorted(ds.loc[ds["run_id"] == r, "car_id"].unique()),
                size=int(s4.get("n_cars", 2)),
                replace=False,
            )
        )
        for r in test_runs
    }

    records = []
    for target in cfg["targets"]:
        spec_t = TARGETS[target]
        col, scale = spec_t["column"], spec_t["scale"]
        upper = None if spec_t["upper"] is None else spec_t["upper"] * scale
        for h in cfg["horizons"]:
            d = ds[(ds["h"] == h) & ds[col].notna() & ~ds["target_no_path"]]
            train = d[d["split"] == "train"]
            fit, val = split_validation_tail(train, float(cfg.get("val_fraction", 0.2)), h)
            cal = d[d["split"] == "cal"]
            for pair in cfg["models"]:
                if pair.get("targets") and target not in pair["targets"]:
                    continue
                models, cols = {}, {}
                for role in ("twin", "fallback"):
                    spec = pair[role]
                    cols[role] = feature_columns(ds, False, bool(spec.get("use_twin", False)))
                    m = make_model(spec, taus, seed, [], lag_scale=scale)
                    m.fit(
                        fit[cols[role]].astype(float),
                        fit[col].to_numpy() * scale,
                        val[cols[role]].astype(float),
                        val[col].to_numpy() * scale,
                    )
                    models[role] = m

                def predict(role, rows, _m=models, _c=cols, _lo=spec_t["lower"], _up=upper):
                    q = _m[role].predict_quantiles(rows[_c[role]].astype(float), taus)
                    return finalize_quantiles(q, _lo, _up)

                q_cal = {r: predict(r, cal) for r in models}
                y_cal = cal[col].to_numpy() * scale
                base = {"target": target, "h": int(h), "pair": pair["id"]}

                # S1, S2 and the clean reference: no defence, gate, fallback only.
                for name in scen_rows:
                    src = ds if name == "clean" else attacks[name]
                    te = src[(src["h"] == h) & src[col].notna() & ~src["target_no_path"]]
                    te = te[te["split"] == "test"].sort_values(["run_id", "t", "car_id"])
                    y = te[col].to_numpy() * scale
                    q_tw, q_fb = predict("twin", te), predict("fallback", te)
                    flag = lookup_flags(te, flags[name])
                    attacked_car = te.groupby(["run_id", "car_id"])["atk_attacked"].transform("any")
                    subsets = {
                        "all": np.ones(len(te), bool),
                        "under_attack": te["atk_attacked"].to_numpy(bool),
                        "honest_cars": ~attacked_car.to_numpy(bool),
                    }
                    q_gated = gate_quantiles(q_tw, q_fb, flag)
                    variants = {
                        "twin": ("twin", q_tw),
                        "gated": ("twin", q_gated),
                        "fallback": ("fallback", q_fb),
                    }
                    for vname, (cal_role, q) in variants.items():
                        for method in cfg.get("calibration", ["none", "split_cqr", "aci"]):
                            qc = calibrate(method, q_cal[cal_role], y_cal, q, y, te, taus, h, gamma)
                            qc = finalize_quantiles(qc, spec_t["lower"], upper)
                            scored = score_subsets(y, qc, taus, te, subsets, spec_t, scale)
                            for sub, sc in scored.items():
                                rec = {**base, "scenario": name, "variant": vname}
                                records.append({**rec, "calibration": method, "subset": sub, **sc})
                    mask = subsets["under_attack"]
                    if name != "clean" and mask.any():
                        change = paired_crps_change(
                            y[mask], q_tw[mask], q_gated[mask], taus, te[mask], seed
                        )
                        rec = {**base, "scenario": name, "variant": "gated_vs_twin"}
                        records.append(
                            {**rec, "calibration": "none", "subset": "under_attack", **change}
                        )

                te = d[d["split"] == "test"].sort_values(["run_id", "t", "car_id"])
                y = te[col].to_numpy() * scale
                q_tw = predict("twin", te)

                # S3: liars' reported outcomes feed ACI; honest cars' coverage is what suffers.
                if s3:
                    liar = np.array(
                        [c in liars[r] for r, c in zip(te["run_id"], te["car_id"], strict=True)]
                    )
                    pit_cal = pit_randomized_from_quantiles(
                        y_cal, q_cal["twin"], taus, lower=spec_t["lower"], upper=upper, seed=seed
                    )
                    det.fit_d3(pit_cal, cal)
                    for mode in s3.get("modes", ["optimistic", "pessimistic"]):
                        y_rep = y.copy()
                        y_rep[liar] = lie(mode, target, y, scale)
                        pit = pit_randomized_from_quantiles(
                            y_rep, q_tw, taus, lower=spec_t["lower"], upper=upper, seed=seed
                        )
                        a3 = det.d3(pit, te)
                        trust = ~hold(a3, _stream(te), te["t"].to_numpy(), det.hold_s)
                        stream = te["run_id"].to_numpy()
                        variants = {
                            "aci_clean": calibrate(
                                "aci", q_cal["twin"], y_cal, q_tw, y, te, taus, h, gamma
                            ),
                            "aci_poisoned": calibrate(
                                "aci", q_cal["twin"], y_cal, q_tw, y_rep, te, taus, h, gamma
                            ),
                            "aci_guarded": aci_with_trust(
                                q_cal["twin"], y_cal, q_tw, y_rep, te, taus, h, gamma, trust, stream
                            ),
                        }
                        for vname, q in variants.items():
                            q = finalize_quantiles(q, spec_t["lower"], upper)
                            subs = {"honest_cars": ~liar, "liars": liar}
                            for sub, sc in score_subsets(
                                y, q, taus, te, subs, spec_t, scale
                            ).items():
                                records.append(
                                    {
                                        **base,
                                        "scenario": f"S3-{mode}",
                                        "variant": vname,
                                        "calibration": "aci",
                                        "subset": sub,
                                        **sc,
                                    }
                                )
                        detection.setdefault(f"S3-{mode}", {})[f"{target}/h{h}/D3"] = (
                            detection_metrics(a3, liar, _stream(te), te["t"].to_numpy())
                        )

                # S4: worst-case shift of the twin gain features on the tampered cars' rows.
                if s4:
                    victim = np.array(
                        [c in tamper[r] for r, c in zip(te["run_id"], te["car_id"], strict=True)]
                    )
                    for delta in s4.get("delta_db", [3.0, 6.0]):
                        worst, crps_worst = q_tw.copy(), crps_from_quantiles(y, q_tw, taus)
                        for sign in (1.0, -1.0):
                            shifted = te.copy()
                            for c in TWIN_GAIN_COLUMNS:
                                shifted.loc[victim, c] = shifted.loc[victim, c] + sign * delta
                            q_s = predict("twin", shifted)
                            c_s = crps_from_quantiles(y, q_s, taus)
                            take = victim & (c_s > crps_worst)
                            worst[take], crps_worst[take] = q_s[take], c_s[take]
                        records.append(
                            {
                                **base,
                                "scenario": f"S4-{delta:g}dB",
                                "variant": "twin",
                                "calibration": "none",
                                "subset": "tampered",
                                **paired_crps_change(
                                    y[victim], q_tw[victim], worst[victim], taus, te[victim], seed
                                ),
                            }
                        )
                log.info("%s h=%d %s done", target, h, pair["id"])

    (run_dir / "metrics.json").write_text(json.dumps(records, indent=2, default=float))
    (run_dir / "detection.json").write_text(json.dumps(detection, indent=2, default=float))
    log.info("wrote %s", run_dir)
    return run_dir


def lie(mode: str, target: str, y: np.ndarray, scale: float) -> float:
    """The outcome a lying car reports.

    ``optimistic``: perfect service (PDR 1, the lowest observed delay), which pulls ACI towards
    narrower intervals. ``pessimistic``: total loss for PDR, or ten times the 99th-percentile
    observed delay, which pushes ACI towards wider intervals.
    """
    if target == "pdr":
        return 1.0 * scale if mode == "optimistic" else 0.0
    if mode == "optimistic":
        return float(np.nanmin(y))
    return float(10 * np.nanpercentile(y, 99))


def aci_with_trust(q_cal, y_cal, q, y_rep, te, taus, h, gamma, trust, stream):
    """ACI that ignores the reported outcomes of flagged cars."""
    from qostwin.calib.conformal import AdaptiveCQR

    aci = AdaptiveCQR(taus, gamma=gamma).fit(q_cal, y_cal)
    return aci.transform_stream(q, y_rep, te["t"].to_numpy(), h, stream=stream, trust=trust)
