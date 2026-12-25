"""E6, round 4: two more detectors and a soft gate, next to the D1+D2 gate of E6.

Same data, M1 models (LightGBM quantile twin and fallback), D1/D2 detectors, 10 s hold and
false-alarm targets as E6/e6r2; gate analysis only. Adds:

- **D5, forecast impact**: how far the twin forecast's median is from the fallback (no-twin)
  forecast's median, per decision second. For each target and horizon the difference is
  standardised with its median and MAD on the clean calibration block, and the score of a car
  second is the largest absolute standardised difference over targets and horizons. An alarm
  is raised when the score exceeds its (1 - far) quantile on the calibration block (a per-check
  false-alarm rate of ``far``). Gate ``D1+D2+D5``: an alarm of any of the three.
- **D2c, a faster D2**: the same standardised D2 residual with a CUSUM drift of 0.5 instead of
  1.0 (the textbook choice for a one-standard-deviation shift), two-sided since an attack can
  move the residual either way; threshold set on the calibration block to the same false-alarm
  target. Gate ``D1+D2c``.
- **Soft gate**: instead of switching, the forecast blends twin and fallback quantiles,
  q = (1 - w) q_twin + w q_fallback, with w from the detector statistics: for each of D1 and
  D2, 0 at or below the statistic's 95th percentile on the calibration block, 1 at its alarm
  threshold, linear in between; w is the larger of the two, and 1 while the hard gate's flag is
  on. Gate ``D1+D2/soft``.

Every threshold, percentile and standardisation comes from the clean calibration block; none is
chosen with test or attack data. Writes ``rows.parquet`` (per-row CRPS of twin, fallback and
each gate, M1), ``alarms.parquet`` (per decision second: truth, alarms and flags of each
detector and gate), ``records.json`` (mean CRPS per target, horizon, scenario, gate, subset),
``detection.json``, ``thresholds.json`` and ``config.yaml``.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from qostwin.eval.metrics import DEFAULT_TAUS, crps_from_quantiles
from qostwin.experiments.e1 import TARGETS, feature_columns, make_model, split_validation_tail
from qostwin.experiments.e6 import KEYS, Detectors, _load, _stream, d2_residual, threshold_for_far
from qostwin.models.base import finalize_quantiles
from qostwin.security.detect import combine, cusum, detection_metrics, hold, two_sided_cusum
from qostwin.security.gate import gate_quantiles

log = logging.getLogger("qostwin.e6r4")
D2C_DRIFT = 0.5
SOFT_LOW_Q = 0.95


def robust_standardiser(x: np.ndarray) -> tuple[float, float]:
    """Median and MAD-based scale (1.4826 MAD) of the finite values of ``x``.

    When more than half the values are equal (MAD = 0, as for PDR, whose twin and fallback
    medians are both 1 most of the time) the scale falls back to the standard deviation, so
    that a tiny difference does not give a huge score. (The first round-4 run used a floor of
    1e-12 instead, which made D5 react to any PDR difference; see a18.)"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    med = float(np.median(x))
    mad = float(1.4826 * np.median(np.abs(x - med)))
    if mad < 1e-9:
        mad = float(np.std(x))
    return med, max(mad, 1e-12)


def impact_score(diffs: pd.DataFrame, std: dict) -> pd.Series:
    """D5 score per decision second: the largest |standardised median difference| over the
    (target, horizon) columns of ``diffs`` (indexed by KEYS without h)."""
    z = pd.DataFrame(
        {k: np.abs((diffs[k] - std[k][0]) / std[k][1]) for k in diffs.columns}, index=diffs.index
    )
    return z.max(axis=1, skipna=True)


def soft_weight(stat: np.ndarray, low: float, high: float) -> np.ndarray:
    """0 at or below ``low``, 1 at or above ``high``, linear in between."""
    if high <= low:
        return (np.asarray(stat, float) >= high).astype(float)
    return np.clip((np.asarray(stat, float) - low) / (high - low), 0.0, 1.0)


def blend_quantiles(q_twin: np.ndarray, q_fb: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(1 - w) q_twin + w q_fallback per row (monotone in tau if both inputs are)."""
    w = np.asarray(w, float)[:, None]
    return (1.0 - w) * np.asarray(q_twin, float) + w * np.asarray(q_fb, float)


def run_e6r4(cfg: dict, seed: int, out_root: str | Path = "runs") -> Path:
    run_dir = Path(out_root) / "e6r4" / f"{datetime.now():%Y%m%d-%H%M%S}_{seed}"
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


def _run(cfg: dict, seed: int, run_dir: Path) -> Path:
    cfg = {**cfg, "seed": seed}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    ds = _load(cfg["data"]["paths"])
    attacks = {name: _load(paths) for name, paths in (cfg.get("attacks") or {}).items()}
    taus = np.asarray(cfg.get("taus") or DEFAULT_TAUS, float)
    base_far = float(cfg.get("detectors", {}).get("false_alarm_rate", 0.005))
    far_list = sorted({base_far, *[float(f) for f in cfg.get("far_sweep", [])]})
    hold_s = int(cfg.get("gate_hold_s", 10))
    pair = next(p for p in cfg["models"] if p["id"] == "M1")

    h1 = ds[ds["h"] == 1]
    h1_cal = h1[h1["split"] == "cal"]
    scen = {"clean": (h1[h1["split"] == "test"], h1, ds)}
    for name, a in attacks.items():
        a1 = a[a["h"] == 1]
        scen[name] = (a1[a1["split"] == "test"], a1, a)

    # --- models (M1) per target and horizon, as in e6r2; medians for D5 on every row
    models: dict = {}
    med_cal, med_scen = {}, {name: {} for name in scen}
    for target in cfg["targets"]:
        spec_t = TARGETS[target]
        col, scale = spec_t["column"], spec_t["scale"]
        upper = None if spec_t["upper"] is None else spec_t["upper"] * scale
        for h in cfg["horizons"]:
            d = ds[(ds["h"] == h) & ds[col].notna() & ~ds["target_no_path"]]
            fit, val = split_validation_tail(
                d[d["split"] == "train"], float(cfg.get("val_fraction", 0.2)), h
            )
            mm, cols = {}, {}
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
                mm[role] = m

            def predict(role, rows, _m=mm, _c=cols, _lo=spec_t["lower"], _up=upper):
                q = _m[role].predict_quantiles(rows[_c[role]].astype(float), taus)
                return finalize_quantiles(q, _lo, _up)

            models[(target, h)] = predict
            k = f"{target}|h{h}"
            i50 = int(np.argmin(np.abs(taus - 0.5)))

            def med_diff(rows, _p=predict, _i=i50):
                return _p("twin", rows)[:, _i] - _p("fallback", rows)[:, _i]

            c = ds[(ds["h"] == h) & (ds["split"] == "cal")]
            med_cal[k] = pd.Series(med_diff(c), index=pd.MultiIndex.from_frame(c[KEYS]))
            for name, (_, _, src) in scen.items():
                te = src[(src["h"] == h) & (src["split"] == "test")]
                med_scen[name][k] = pd.Series(
                    med_diff(te), index=pd.MultiIndex.from_frame(te[KEYS])
                )
            log.info("%s h=%d models done", target, h)

    # --- detectors, all fitted on the clean calibration block
    std = {k: robust_standardiser(v.to_numpy()) for k, v in med_cal.items()}
    s5_cal = impact_score(pd.DataFrame(med_cal), std)
    stream_c, t_c = _stream(h1_cal), h1_cal["t"].to_numpy()
    thresholds: dict = {"d5_standardiser": {k: list(v) for k, v in std.items()}}
    det_far = {}
    for far in far_list:
        c = {**cfg, "detectors": {**cfg.get("detectors", {}), "false_alarm_rate": far}}
        det = Detectors(c).fit(h1_cal, h1)
        z_cal = np.nan_to_num(det.res.normal_score(d2_residual(h1_cal, h1)))
        th2c = threshold_for_far(z_cal, stream_c, t_c, D2C_DRIFT, far, two_sided=True)
        th5 = float(np.quantile(s5_cal.dropna().to_numpy(), 1.0 - far))
        det_far[far] = (det, th2c, th5)
        thresholds[f"{far:g}"] = {"D1": det.th1, "D2": det.th2, "D2c": th2c, "D5": th5}
    det, _, _ = det_far[base_far]
    u1_cal = det.nis_cal.exp_score(h1_cal["atk_nis"])
    s1_cal, _ = cusum(u1_cal, stream_c, t_c, det.drift1, np.inf)
    z_cal = np.nan_to_num(det.res.normal_score(d2_residual(h1_cal, h1)))
    s2_cal, _ = two_sided_cusum(z_cal, stream_c, t_c, det.drift2, np.inf)
    soft_low = (
        float(np.quantile(s1_cal, SOFT_LOW_Q)),
        float(np.quantile(s2_cal, SOFT_LOW_Q)),
    )
    thresholds["soft_low_D1_D2"] = list(soft_low)
    (run_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2, default=float))
    log.info("thresholds: %s", json.dumps(thresholds, default=float)[:1500])

    # --- alarms and gate flags per scenario (decision seconds = h = 1 test rows)
    detection: dict = {}
    flags: dict = {}  # (scenario, gate) -> frame of KEYS + flag (+ w for soft gates)
    alarm_frames = []
    for name, (rows, sh1, _) in scen.items():
        truth = rows["atk_attacked"].to_numpy(bool)
        stream, t = _stream(rows), rows["t"].to_numpy()
        s5 = impact_score(pd.DataFrame(med_scen[name]), std)
        s5 = s5.reindex(pd.MultiIndex.from_frame(rows[KEYS])).to_numpy()
        af = rows[KEYS].assign(scenario=name, attacked=truth)
        for far, (dt, th2c, th5) in det_far.items():
            al = dt.alarms(rows, sh1)
            z = np.nan_to_num(dt.res.normal_score(d2_residual(rows, sh1)))
            _, a2c = two_sided_cusum(z, stream, t, D2C_DRIFT, th2c)
            a5 = np.nan_to_num(s5, nan=-np.inf) > th5
            alarms = {
                "D1+D2": al["D1+D2"],
                "D5": a5,
                "D2c": a2c,
                "D1+D2+D5": combine(al["D1+D2"], a5),
                "D1+D2c": combine(al["D1"], a2c),
            }
            for k, a in alarms.items():
                gate = f"{k}@{far:g}"
                detection.setdefault(name, {})[gate] = detection_metrics(a, truth, stream, t)
                af[f"alarm|{gate}"] = a
                if k != "D5" and k != "D2c":
                    fl = hold(a, stream, t, hold_s)
                    af[f"flag|{gate}"] = fl
                    flags[(name, gate)] = rows[KEYS].assign(flag=fl, w=fl.astype(float))
            if far == base_far:
                s1, _ = cusum(dt.nis_cal.exp_score(rows["atk_nis"]), stream, t, dt.drift1, np.inf)
                s2, _ = two_sided_cusum(z, stream, t, dt.drift2, np.inf)
                w = np.maximum(
                    soft_weight(s1, soft_low[0], dt.th1), soft_weight(s2, soft_low[1], dt.th2)
                )
                hard = hold(al["D1+D2"], stream, t, hold_s)
                w = np.where(hard, 1.0, w)
                gate = f"D1+D2@{far:g}/soft"
                af[f"w|{gate}"] = w
                af["score|D5"] = s5
                flags[(name, gate)] = rows[KEYS].assign(flag=hard, w=w)
        alarm_frames.append(af)
    pd.concat(alarm_frames, ignore_index=True).to_parquet(run_dir / "alarms.parquet", index=False)
    (run_dir / "detection.json").write_text(json.dumps(detection, indent=2, default=float))

    # --- CRPS of twin, fallback and every gate (M1), per row and as records
    records, dumped = [], []
    for target in cfg["targets"]:
        spec_t = TARGETS[target]
        col, scale = spec_t["column"], spec_t["scale"]
        for h in cfg["horizons"]:
            predict = models[(target, h)]
            base = {"target": target, "h": int(h), "pair": "M1"}
            for name, (_, _, src) in scen.items():
                te = src[(src["h"] == h) & src[col].notna() & ~src["target_no_path"]]
                te = te[te["split"] == "test"].sort_values(["run_id", "t", "car_id"])
                y = te[col].to_numpy() * scale
                q_tw, q_fb = predict("twin", te), predict("fallback", te)
                c_tw = crps_from_quantiles(y, q_tw, taus)
                c_fb = crps_from_quantiles(y, q_fb, taus)
                att = te["atk_attacked"].to_numpy(bool)
                att_car = (
                    te.groupby(["run_id", "car_id"])["atk_attacked"].transform("any")
                ).to_numpy(bool)
                frame = te[KEYS].assign(
                    target=target,
                    h=int(h),
                    scenario=name,
                    attacked=att,
                    attacked_car=att_car,
                    crps_twin=c_tw.astype(np.float32),
                    crps_fallback=c_fb.astype(np.float32),
                )
                subsets = {"under_attack": att, "honest_cars": ~att_car, "all": None}
                for (sname, gate), fl in flags.items():
                    if sname != name:
                        continue
                    w = te[KEYS].merge(fl[[*KEYS, "w"]], on=KEYS, how="left")["w"]
                    w = w.fillna(0.0).to_numpy(float)
                    if gate.endswith("/soft"):
                        q_g = blend_quantiles(q_tw, q_fb, w)
                    else:
                        q_g = gate_quantiles(q_tw, q_fb, w > 0.5)
                    c_g = crps_from_quantiles(y, q_g, taus)
                    frame[f"crps_gated|{gate}"] = c_g.astype(np.float32)
                    for sub, m in subsets.items():
                        m = np.ones(len(y), bool) if m is None else m
                        if not m.any():
                            continue
                        records.append(
                            {
                                **base,
                                "scenario": name,
                                "gate": gate,
                                "subset": sub,
                                "n": int(m.sum()),
                                "crps_twin": float(c_tw[m].mean()),
                                "crps_gated": float(c_g[m].mean()),
                                "crps_fallback": float(c_fb[m].mean()),
                                "gated_share": float(w[m].mean()),
                            }
                        )
                dumped.append(frame.reset_index(drop=True))
            log.info("%s h=%d scored", target, h)
    pd.concat(dumped, ignore_index=True).to_parquet(run_dir / "rows.parquet", index=False)
    (run_dir / "records.json").write_text(json.dumps(records, indent=1, default=float))
    log.info("wrote %s", run_dir)
    return run_dir
