"""New security experiments for the split-out security paper (N1, N2, N3, N5).

Same data, models, detectors and thresholds as E6/E6r2 (``experiments.e6``), plus:

- **N3, multi-cell check D2m.** D2 compares the measured serving-cell gain with the strongest
  gain the twin predicts at the reported position. D2m compares every base station: for each
  base station b the residual r_b = measured gain of b at t minus the twin's gain of b at its
  h = 1 query of t - 1 (columns ``mc_meas_<b>``, ``mc_twin_<b>`` from
  ``scripts/data/attach_cells.py``). "No path" enters as a floor gain, ``floor_margin_db`` below
  the weakest finite gain of the clean calibration block, so that a path where the car measures
  none is a large residual. Each r_b is mapped to N(0, 1) by its clean-calibration ECDF, the
  statistic is the mean of z_b^2 over the base stations, mapped to N(0, 1) by its own
  clean-calibration ECDF, and a one-sided CUSUM (drift ``d2_drift``) raises the alarm, with the
  threshold for the same false-alarm target as D1 and D2.
- **N1, N2.** No new code: N1 passes attacked datasets built at urban GNSS error (with map
  matching) and the matching clean datasets; N2 passes the attacks of the twin-aware attacker
  (``qostwin.sim.mimic``). Both run through the same detection and gate analysis.
- **N5, cost to a decision.** A go/no-go rule on top of each forecast, fixed before the runs:
  "go" for a PDR target when the forecast's ``tau`` quantile is at least the threshold, for a
  delay target when it is at most the threshold. A go is *unsafe* when the realised value then
  misses the threshold, a no-go is *missed* when the realised value meets it. Delay thresholds
  are quantiles of the realised delay on the training block (a budget the link meets that often),
  so no test data are used to set them. Reported for the unprotected twin, each gate and the
  fallback, on attacked forecasts and on honest cars.

Writes ``detection.json``, ``records.json`` and ``config.yaml``.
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
from qostwin.experiments.e6 import KEYS, Detectors, _load, _stream, lookup_flags
from qostwin.models.base import finalize_quantiles
from qostwin.security.detect import (
    EmpiricalScore,
    combine,
    cusum,
    detection_metrics,
    hold,
)
from qostwin.security.gate import gate_quantiles

log = logging.getLogger("qostwin.e6n")

MC_TWIN, MC_MEAS = "mc_twin_", "mc_meas_"


# --- N3: the multi-cell check -----------------------------------------------------------------


def cell_ids(rows: pd.DataFrame) -> list[str]:
    """Base stations with both a twin and a measured column."""
    tw = {c[len(MC_TWIN) :] for c in rows.columns if c.startswith(MC_TWIN)}
    me = {c[len(MC_MEAS) :] for c in rows.columns if c.startswith(MC_MEAS)}
    return sorted(tw & me)


def cell_residuals(rows: pd.DataFrame, h1: pd.DataFrame, floor_db: float) -> np.ndarray:
    """Per row of ``rows`` and base station: measured gain at t minus the twin's at t - 1.

    The twin's gains come from the h = 1 rows ``h1`` of decision second t - 1 (as in
    ``e6.d2_residual``). No path on either side is the gain ``floor_db``; a row whose twin query
    is missing gives NaN for every base station. Shape (len(rows), n_bs).
    """
    bs = cell_ids(rows)
    if not bs:
        raise ValueError("no mc_twin_/mc_meas_ columns: run scripts/data/attach_cells.py")
    tw_cols = [MC_TWIN + b for b in bs]
    twin = h1[[*KEYS, *tw_cols]].assign(t=h1["t"] + 1)
    merged = rows[KEYS].merge(twin, on=KEYS, how="left", indicator=True)
    has_query = (merged["_merge"] == "both").to_numpy()
    tw = merged[tw_cols].to_numpy(float)
    me = rows[[MC_MEAS + b for b in bs]].to_numpy(float)
    tw = np.where(np.isfinite(tw), tw, floor_db)
    me = np.where(np.isfinite(me), me, floor_db)
    r = me - tw
    r[~has_query] = np.nan
    return r


def gain_floor(rows: pd.DataFrame, margin_db: float) -> float:
    """``margin_db`` below the weakest finite per-cell gain (twin or measured) in ``rows``."""
    cols = [c for c in rows.columns if c.startswith((MC_TWIN, MC_MEAS))]
    g = rows[cols].to_numpy(float)
    return float(np.nanmin(g) - margin_db)


class MultiCell:
    """D2m: threshold and score maps fitted on the clean calibration block."""

    def __init__(self, drift: float, far: float, floor_margin_db: float = 10.0):
        self.drift, self.far, self.margin = float(drift), float(far), float(floor_margin_db)

    def _stat(self, r: np.ndarray) -> np.ndarray:
        z = np.column_stack([m.normal_score(r[:, j]) for j, m in enumerate(self.maps)])
        with np.errstate(all="ignore"):
            return np.nanmean(z**2, axis=1)

    def fit(self, cal: pd.DataFrame, cal_h1: pd.DataFrame) -> MultiCell:
        from qostwin.experiments.e6 import threshold_for_far

        self.floor = gain_floor(cal, self.margin)
        r = cell_residuals(cal, cal_h1, self.floor)
        self.maps = [EmpiricalScore().fit(r[:, j]) for j in range(r.shape[1])]
        self.stat_map = EmpiricalScore().fit(self._stat(r))
        u = np.nan_to_num(self.stat_map.normal_score(self._stat(r)))
        stream, t = _stream(cal), cal["t"].to_numpy()
        self.th = threshold_for_far(u, stream, t, self.drift, self.far)
        self.cal_far = float(cusum(u, stream, t, self.drift, self.th)[1].mean())
        log.info(
            "D2m: floor %.1f dB, threshold %.2f, cal FAR %.4f", self.floor, self.th, self.cal_far
        )
        return self

    def alarms(self, rows: pd.DataFrame, h1: pd.DataFrame) -> np.ndarray:
        r = cell_residuals(rows, h1, self.floor)
        u = np.nan_to_num(self.stat_map.normal_score(self._stat(r)))
        return cusum(u, _stream(rows), rows["t"].to_numpy(), self.drift, self.th)[1]


# --- N5: decisions -------------------------------------------------------------------------


def decide(q: np.ndarray, taus: np.ndarray, tau: float, threshold: float, kind: str) -> np.ndarray:
    """Go (True) when the ``tau`` quantile meets the threshold: >= for "lower", <= for "upper"."""
    j = int(np.argmin(np.abs(np.asarray(taus) - tau)))
    if not np.isclose(taus[j], tau):
        raise ValueError(f"tau {tau} is not one of the forecast levels")
    if kind == "lower":
        return q[:, j] >= threshold
    if kind == "upper":
        return q[:, j] <= threshold
    raise ValueError("kind must be 'lower' or 'upper'")


def realised_ok(y: np.ndarray, threshold: float, kind: str) -> np.ndarray:
    """Whether the realised value meets the threshold (same direction as ``decide``)."""
    return y >= threshold if kind == "lower" else y <= threshold


def decision_stats(go: np.ndarray, ok: np.ndarray) -> dict[str, float]:
    """Rates per forecast: go, unsafe go (go but missed), missed go (no-go but met), wrong."""
    go, ok = np.asarray(go, bool), np.asarray(ok, bool)
    n = len(go)
    if n == 0:
        return {"n": 0}
    return {
        "n": int(n),
        "go_rate": float(go.mean()),
        "ok_rate": float(ok.mean()),
        "unsafe_go_rate": float((go & ~ok).mean()),
        "missed_go_rate": float((~go & ok).mean()),
        "wrong_rate": float((go != ok).mean()),
    }


# --- the experiment ------------------------------------------------------------------------


def run_e6n(cfg: dict, seed: int, out_root: str | Path = "runs") -> Path:
    run_dir = Path(out_root) / "e6n" / f"{datetime.now():%Y%m%d-%H%M%S}_{seed}"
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
    det_cfg = cfg.get("detectors", {})
    far = float(det_cfg.get("false_alarm_rate", 0.005))
    hold_s = int(cfg.get("gate_hold_s", 10))
    use_mc = bool(cfg.get("multicell", True))

    h1 = ds[ds["h"] == 1]
    h1_cal = h1[h1["split"] == "cal"]
    det = Detectors(cfg).fit(h1_cal, h1)
    mc = None
    if use_mc:
        mc = MultiCell(float(det_cfg.get("d2_drift", 1.0)), far, cfg.get("floor_margin_db", 10.0))
        mc.fit(h1_cal, h1)
    scen = {"clean": (h1[h1["split"] == "test"], h1, ds)}
    for name, a in attacks.items():
        a1 = a[a["h"] == 1]
        scen[name] = (a1[a1["split"] == "test"], a1, a)

    detection: dict = {"thresholds": {"D1": det.th1, "D2": det.th2}, "cal_far": det.cal_far}
    if mc is not None:
        detection["thresholds"]["D2m"] = mc.th
        detection["cal_far"]["D2m"] = mc.cal_far
        detection["floor_db"] = mc.floor
    flags: dict = {}
    for name, (rows, sh1, _) in scen.items():
        truth = rows["atk_attacked"].to_numpy(bool)
        stream, t = _stream(rows), rows["t"].to_numpy()
        al = det.alarms(rows, sh1)
        if mc is not None:
            al["D2m"] = mc.alarms(rows, sh1)
            al["D1+D2m"] = combine(al["D1"], al["D2m"])
            al["D1+D2+D2m"] = combine(al["D1"], al["D2"], al["D2m"])
        for k, a in al.items():
            detection.setdefault(name, {})[k] = detection_metrics(a, truth, stream, t)
            if k.startswith("D1+"):
                flags[(name, k)] = rows[KEYS].assign(flag=hold(a, stream, t, hold_s))
    log.info("detection: %s", json.dumps(detection, default=float)[:3000])
    (run_dir / "detection.json").write_text(json.dumps(detection, indent=2, default=float))

    records: list[dict] = []
    decisions = cfg.get("decisions") or []
    for target in cfg["targets"]:
        spec_t = TARGETS[target]
        col, scale = spec_t["column"], spec_t["scale"]
        upper = None if spec_t["upper"] is None else spec_t["upper"] * scale
        dec_t = [d for d in decisions if d["target"] == target]
        for h in cfg["horizons"]:
            d = ds[(ds["h"] == h) & ds[col].notna() & ~ds["target_no_path"]]
            train = d[d["split"] == "train"]
            fit, val = split_validation_tail(train, float(cfg.get("val_fraction", 0.2)), h)
            # Decision thresholds: fixed values or quantiles of the training block's outcomes.
            dec_th = []
            for dd in dec_t:
                if "threshold" in dd:
                    th = float(dd["threshold"])
                else:
                    th = float(np.quantile(train[col].to_numpy() * scale, dd["train_quantile"]))
                dec_th.append((dd, th))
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
                base = {"target": target, "h": int(h), "pair": pair["id"]}
                for name, (_, _, src) in scen.items():
                    te = src[(src["h"] == h) & src[col].notna() & ~src["target_no_path"]]
                    te = te[te["split"] == "test"].sort_values(["run_id", "t", "car_id"])
                    if te.empty:
                        continue
                    y = te[col].to_numpy() * scale
                    q = {
                        r: finalize_quantiles(
                            models[r].predict_quantiles(te[cols[r]].astype(float), taus),
                            spec_t["lower"],
                            upper,
                        )
                        for r in models
                    }
                    att = te["atk_attacked"].to_numpy(bool)
                    att_car = (
                        te.groupby(["run_id", "car_id"])["atk_attacked"].transform("any")
                    ).to_numpy(bool)
                    subsets = {"under_attack": att, "honest_cars": ~att_car}
                    variants = {"twin": q["twin"], "fallback": q["fallback"]}
                    flagged = {}
                    for (sname, gate), fl in flags.items():
                        if sname == name:
                            flagged[gate] = lookup_flags(te, fl)
                            variants[gate] = gate_quantiles(q["twin"], q["fallback"], flagged[gate])
                    crps = {k: crps_from_quantiles(y, v, taus) for k, v in variants.items()}
                    for sub, m in subsets.items():
                        if not m.any():
                            continue
                        rec = {**base, "analysis": "crps", "scenario": name, "subset": sub}
                        rec["n"] = int(m.sum())
                        rec.update({f"crps|{k}": float(c[m].mean()) for k, c in crps.items()})
                        rec.update({f"flagged|{k}": float(f[m].mean()) for k, f in flagged.items()})
                        records.append(rec)
                        for dd, th in dec_th:
                            ok = realised_ok(y[m], th, dd["kind"])
                            for k, v in variants.items():
                                go = decide(v[m], taus, float(dd["tau"]), th, dd["kind"])
                                records.append(
                                    {
                                        **base,
                                        "analysis": "decision",
                                        "decision": dd["id"],
                                        "threshold": th,
                                        "scenario": name,
                                        "subset": sub,
                                        "forecast": k,
                                        **decision_stats(go, ok),
                                    }
                                )
                log.info("%s h=%d %s done", target, h, pair["id"])
    (run_dir / "records.json").write_text(json.dumps(records, indent=2, default=float))
    log.info("wrote %s", run_dir)
    return run_dir
