"""E6, second review round: a closer look at the trust gate (reviewer round 2, comments 3, 4, 9).

Uses the same data, models, detectors and thresholds as E6 (``experiments.e6``) and adds:

- **Gate ablation and threshold trade-off** (comments 7 and 9): the gate driven by D1 only, D2
  only and D1+D2, and D1+D2 at several false-alarm targets. For each: detection rate, delay,
  false-alarm rate, and the CRPS of the gated forecast on attacked and honest cars, against the
  unprotected twin and against a forecaster that always falls back (no twin at all).
- **Cost of detection delay** (comment 9): for every attacked forecast, whether the gate had
  flagged the car yet; the number and share of forecasts made for an attacked car before it was
  flagged, and the extra CRPS they carry over the fallback, by seconds since the attack began.
- **Position and QoS lies together** (comment 4): the cars whose positions are spoofed also
  send pessimistic QoS reports during the attack; ACI without and with the gate (D1+D2+D3).
- **A detector-aware attacker** (comment 4): the attacked car also reports the path gain the
  twin predicts at the false position, plus noise drawn from clean residuals, so that D2 sees a
  normal residual. Detection only.
- **Attacks on the twin's own features, with detection** (comment 3): S4 in 30 s episodes, with
  a constant shift of +delta or -delta dB on the twin's gain feature. D2 reads the same feature
  store as the learner, so a shifted feature shows up as a shifted residual. Detection, gate and
  fallback CRPS on the tampered cars.
- **More attackers** (comment 4): S3 and S4 with 1, 2, 3, 5 and 7 attacked cars per run (S1 and
  S2 with more cars are separate attacked datasets, passed as more scenarios).

Writes ``records.json`` (one record per analysis row), ``detection.json`` and ``config.yaml``.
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
    central_interval,
    crps_from_quantiles,
    pit_randomized_from_quantiles,
)
from qostwin.experiments.e1 import (
    TARGETS,
    calibrate,
    feature_columns,
    make_model,
    split_validation_tail,
)
from qostwin.experiments.e6 import (
    KEYS,
    MEASURED_GAIN,
    TWIN_GAIN,
    TWIN_GAIN_COLUMNS,
    Detectors,
    _load,
    _stream,
    aci_with_trust,
    d2_residual,
    lie,
    lookup_flags,
)
from qostwin.models.base import finalize_quantiles
from qostwin.security.detect import (
    audit_alarms,
    detection_metrics,
    episodes,
    hold,
    hold_escalating,
)
from qostwin.security.gate import gate_quantiles
from qostwin.sim.attacks import schedule_attacks

log = logging.getLogger("qostwin.e6r2")


# --- pieces that the tests check -----------------------------------------------------------


def episode_clock(attacked: np.ndarray, stream: np.ndarray, t: np.ndarray):
    """Episode number and seconds since the episode began for every attacked row (-1 if clean)."""
    ep_id = np.full(len(t), -1)
    since = np.full(len(t), -1)
    for k, rows in enumerate(episodes(attacked, stream, t)):
        rows = rows[np.argsort(np.asarray(t)[rows])]
        ep_id[rows] = k
        since[rows] = np.asarray(t)[rows] - np.asarray(t)[rows[0]]
    return ep_id, since


def delay_cost(
    crps_gated: np.ndarray,
    crps_fallback: np.ndarray,
    crps_twin: np.ndarray,
    flagged: np.ndarray,
    ep_id: np.ndarray,
    since: np.ndarray,
    bins: tuple[int, ...] = (0, 5, 10, 20, 30),
) -> dict[str, float]:
    """What detection delay costs on the attacked rows (``ep_id >= 0``).

    - ``unflagged_share``: share of attacked forecasts made before (or without) a flag, that is
      forecasts that still used the falsified twin features;
    - ``unflagged_per_episode``: their mean number per episode, per horizon;
    - ``extra_crps_gated_pct``: total CRPS of the gated forecasts over the attacked rows, minus
      that of always falling back, relative to the latter (the price of waiting for a flag);
    - ``extra_crps_twin_pct``: the same for the unprotected twin (the price of no gate);
    - ``ratio_<a>_<b>``: mean CRPS of gated over fallback for attacked rows ``a`` to ``b - 1``
      seconds into the episode.
    """
    att = ep_id >= 0
    if not att.any():
        return {}
    fb = crps_fallback[att].sum()
    out = {
        "n_attacked": float(att.sum()),
        "n_episodes": float(len(np.unique(ep_id[att]))),
        "unflagged_share": float((~flagged[att]).mean()),
        "unflagged_per_episode": float((~flagged[att]).sum() / len(np.unique(ep_id[att]))),
        "extra_crps_gated_pct": float(100 * (crps_gated[att].sum() - fb) / fb),
        "extra_crps_twin_pct": float(100 * (crps_twin[att].sum() - fb) / fb),
    }
    for a, b in zip(bins[:-1], bins[1:], strict=True):
        m = att & (since >= a) & (since < b)
        if m.any():
            out[f"ratio_{a}_{b}"] = float(crps_gated[m].mean() / crps_fallback[m].mean())
    return out


def consistent_reports(
    rows: pd.DataFrame, h1: pd.DataFrame, clean_residuals: np.ndarray, seed: int
) -> pd.DataFrame:
    """Rows in which every attacked car reports the gain the twin predicts at its false position.

    The twin's h = 1 gain of decision second t - 1 is what D2 compares with the measurement at
    t; an attacker who knows it reports that value plus a residual drawn from clean data, so
    D2's residual looks clean. Unattacked rows are unchanged.
    """
    rng = np.random.default_rng(seed)
    twin = h1[[*KEYS, TWIN_GAIN]].assign(t=h1["t"] + 1)
    pred = rows[KEYS].merge(twin, on=KEYS, how="left")[TWIN_GAIN].to_numpy(float)
    att = rows["atk_attacked"].to_numpy(bool) & np.isfinite(pred)
    r = np.asarray(clean_residuals, float)
    r = r[np.isfinite(r)]
    out = rows.copy()
    gain = out[MEASURED_GAIN].to_numpy(float, copy=True)
    gain[att] = pred[att] + rng.choice(r, size=int(att.sum()))
    out[MEASURED_GAIN] = gain
    return out


def tamper_schedule(
    frame: pd.DataFrame, n_cars: int, seed: int, duration_s: int = 30, gap_s: int = 20
) -> np.ndarray:
    """Per row of ``frame`` (test rows of all runs), True while an S4 episode is active.

    The tampered cars and episode times come from ``schedule_attacks`` per run, on the test
    block's time range, with the same 30 s on, 20 s off pattern as S1 and S2.
    """
    active = np.zeros(len(frame), dtype=bool)
    for k, (run, part) in enumerate(frame.groupby("run_id", sort=True)):
        cars = sorted(part["car_id"].unique())
        eps = schedule_attacks(
            cars,
            int(part["t"].min()),
            int(part["t"].max()),
            "offset",
            n_cars=n_cars,
            duration_s=duration_s,
            gap_s=gap_s,
            seed=seed + 1000 * k,
        )
        idx = np.flatnonzero((frame["run_id"] == run).to_numpy())
        t = frame["t"].to_numpy()[idx]
        car = frame["car_id"].to_numpy()[idx]
        for ep in eps:
            active[idx[(car == ep.car_id) & ep.active(t)]] = True
    return active


def shift_features(frame: pd.DataFrame, mask: np.ndarray, delta_db: float) -> pd.DataFrame:
    """Copy of ``frame`` with the twin gain features of the ``mask`` rows shifted by delta."""
    out = frame.copy()
    for c in TWIN_GAIN_COLUMNS:
        out.loc[mask, c] = out.loc[mask, c] + delta_db
    return out


def interval_stats(q: np.ndarray, y: np.ndarray, taus: np.ndarray, level: float = 0.9):
    lo, hi = central_interval(q, taus, level)
    return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo))


# --- the experiment ------------------------------------------------------------------------


def run_e6r2(cfg: dict, seed: int, out_root: str | Path = "runs") -> Path:
    run_dir = Path(out_root) / "e6r2" / f"{datetime.now():%Y%m%d-%H%M%S}_{seed}"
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


def _flags(rows: pd.DataFrame, alarm: np.ndarray, hold_s: int) -> pd.DataFrame:
    return rows[KEYS].assign(flag=hold(alarm, _stream(rows), rows["t"].to_numpy(), hold_s))


def _run(cfg: dict, seed: int, run_dir: Path) -> Path:
    cfg = {**cfg, "seed": seed}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    ds = _load(cfg["data"]["paths"])
    attacks = {name: _load(paths) for name, paths in (cfg.get("attacks") or {}).items()}
    taus = np.asarray(cfg.get("taus") or DEFAULT_TAUS, float)
    gamma = float(cfg.get("aci_gamma", 0.005))
    base_far = float(cfg.get("detectors", {}).get("false_alarm_rate", 0.005))
    far_list = sorted({base_far, *[float(f) for f in cfg.get("far_sweep", [])]})
    hold_s = int(cfg.get("gate_hold_s", 10))

    # --- detectors at every false-alarm target, fitted on the clean calibration block
    h1 = ds[ds["h"] == 1]
    h1_cal = h1[h1["split"] == "cal"]
    dets = {}
    for far in far_list:
        c = {**cfg, "detectors": {**cfg.get("detectors", {}), "false_alarm_rate": far}}
        dets[far] = Detectors(c).fit(h1_cal, h1)
    clean_res = d2_residual(h1_cal, h1)
    scen = {"clean": (h1[h1["split"] == "test"], h1, ds)}
    for name, a in attacks.items():
        a1 = a[a["h"] == 1]
        scen[name] = (a1[a1["split"] == "test"], a1, a)

    detection: dict = {"thresholds": {f"{f:g}": [d.th1, d.th2] for f, d in dets.items()}}
    flags: dict = {}  # (scenario, gate) -> flag frame
    for name, (rows, sh1, _) in scen.items():
        truth = rows["atk_attacked"].to_numpy(bool)
        stream, t = _stream(rows), rows["t"].to_numpy()
        for far, det in dets.items():
            al = det.alarms(rows, sh1)
            for k in ("D1", "D2", "D1+D2"):
                gate = f"{k}@{far:g}"
                detection.setdefault(name, {})[gate] = detection_metrics(al[k], truth, stream, t)
                if far == base_far or k == "D1+D2":
                    flags[(name, gate)] = _flags(rows, al[k], hold_s)
                if k == "D1+D2":
                    esc = hold_escalating(al[k], stream, t, hold_s)
                    flags[(name, gate + "/esc")] = rows[KEYS].assign(flag=esc)
        if name != "clean" and cfg.get("consistent_attacker", True):
            det = dets[base_far]
            rows_c = consistent_reports(rows, sh1, clean_res, seed)
            al = det.alarms(rows_c, sh1)
            for k in ("D2", "D1+D2"):
                detection[name][f"{k}@{base_far:g}/consistent"] = detection_metrics(
                    al[k], truth, stream, t
                )
            # The same attacker against D2 fed by the network's own measurement of the car's
            # signal (the base station's uplink measurement), which the car cannot falsify:
            # the measured gain is then the true one, whatever the car reports.
            al_net = det.alarms(rows, sh1)
            detection[name][f"D1+D2@{base_far:g}/consistent/network"] = detection_metrics(
                al_net["D1+D2"], truth, stream, t
            )
    log.info("detection: %s", json.dumps(detection, default=float)[:2000])

    records: list[dict] = []
    test_runs = sorted(ds["run_id"].unique())
    rng = np.random.default_rng(seed)
    s3 = cfg.get("s3") or {}
    s4 = cfg.get("s4") or {}
    main_gate = f"D1+D2@{base_far:g}"
    # Optional per-row CRPS dump (M1 pair only) for bootstrap intervals over attack episodes;
    # ``gate_only`` skips the S3/S4 analyses, which the dump does not need.
    dump = bool(cfg.get("dump_rows", False))
    gate_only = bool(cfg.get("gate_only", False))
    dumped: list[pd.DataFrame] = []

    for target in cfg["targets"]:
        spec_t = TARGETS[target]
        col, scale = spec_t["column"], spec_t["scale"]
        upper = None if spec_t["upper"] is None else spec_t["upper"] * scale
        for h in cfg["horizons"]:
            d = ds[(ds["h"] == h) & ds[col].notna() & ~ds["target_no_path"]]
            fit, val = split_validation_tail(
                d[d["split"] == "train"], float(cfg.get("val_fraction", 0.2)), h
            )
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

                def crps(q, y):
                    return crps_from_quantiles(y, q, taus)

                # 1. Gate ablation, thresholds, delay cost, combined lies: S1/S2 and clean.
                for name, (_, _, src) in scen.items():
                    te = src[(src["h"] == h) & src[col].notna() & ~src["target_no_path"]]
                    te = te[te["split"] == "test"].sort_values(["run_id", "t", "car_id"])
                    y = te[col].to_numpy() * scale
                    q_tw, q_fb = predict("twin", te), predict("fallback", te)
                    c_tw, c_fb = crps(q_tw, y), crps(q_fb, y)
                    att = te["atk_attacked"].to_numpy(bool)
                    att_car = (
                        te.groupby(["run_id", "car_id"])["atk_attacked"].transform("any")
                    ).to_numpy(bool)
                    subsets = {"under_attack": att, "honest_cars": ~att_car, "all": None}
                    keep = dump and pair["id"] == "M1"
                    if keep:
                        ep_id, _ = episode_clock(att, _stream(te), te["t"].to_numpy())
                        frame = te[KEYS].assign(
                            target=target,
                            h=int(h),
                            scenario=name,
                            attacked=att,
                            attacked_car=att_car,
                            episode=ep_id,
                            crps_twin=c_tw.astype(np.float32),
                            crps_fallback=c_fb.astype(np.float32),
                        )
                    for (sname, gate), fl in flags.items():
                        if sname != name:
                            continue
                        flag = lookup_flags(te, fl)
                        c_g = crps(gate_quantiles(q_tw, q_fb, flag), y)
                        if keep and gate.startswith("D1+D2@"):
                            frame[f"crps_gated|{gate}"] = c_g.astype(np.float32)
                            if gate == main_gate:
                                frame["flag"] = flag
                        for sub, m in subsets.items():
                            m = np.ones(len(y), bool) if m is None else m
                            if not m.any():
                                continue
                            records.append(
                                {
                                    **base,
                                    "analysis": "gate",
                                    "scenario": name,
                                    "gate": gate,
                                    "subset": sub,
                                    "n": int(m.sum()),
                                    "crps_twin": float(c_tw[m].mean()),
                                    "crps_gated": float(c_g[m].mean()),
                                    "crps_fallback": float(c_fb[m].mean()),
                                    "flagged_share": float(flag[m].mean()),
                                }
                            )
                        if gate == main_gate and att.any():
                            ep_id, since = episode_clock(att, _stream(te), te["t"].to_numpy())
                            records.append(
                                {
                                    **base,
                                    "analysis": "delay",
                                    "scenario": name,
                                    "gate": gate,
                                    **delay_cost(c_g, c_fb, c_tw, flag, ep_id, since),
                                }
                            )
                    if keep:
                        dumped.append(frame.reset_index(drop=True))
                    # Position and QoS lies together: attacked cars also report total loss.
                    if name != "clean" and s3 and att.any():
                        y_rep = y.copy()
                        y_rep[att] = lie("pessimistic", target, y, scale)
                        pit_cal = pit_randomized_from_quantiles(
                            y_cal,
                            q_cal["twin"],
                            taus,
                            lower=spec_t["lower"],
                            upper=upper,
                            seed=seed,
                        )
                        det = dets[base_far].fit_d3(pit_cal, cal)
                        pit = pit_randomized_from_quantiles(
                            y_rep, q_tw, taus, lower=spec_t["lower"], upper=upper, seed=seed
                        )
                        a3 = det.d3(pit, te)
                        flag12 = lookup_flags(te, flags[(name, main_gate)])
                        untrusted = flag12 | hold(a3, _stream(te), te["t"].to_numpy(), hold_s)
                        q_g = gate_quantiles(q_tw, q_fb, flag12)
                        runs = te["run_id"].to_numpy()
                        variants = {
                            "aci_clean": calibrate(
                                "aci", q_cal["twin"], y_cal, q_tw, y, te, taus, h, gamma
                            ),
                            "aci_poisoned": calibrate(
                                "aci", q_cal["twin"], y_cal, q_tw, y_rep, te, taus, h, gamma
                            ),
                            "aci_guarded": aci_with_trust(
                                q_cal["twin"],
                                y_cal,
                                q_g,
                                y_rep,
                                te,
                                taus,
                                h,
                                gamma,
                                ~untrusted,
                                runs,
                            ),
                        }
                        honest = ~att_car
                        for vname, q in variants.items():
                            q = finalize_quantiles(q, spec_t["lower"], upper)
                            cov, width = interval_stats(q[honest], y[honest], taus)
                            records.append(
                                {
                                    **base,
                                    "analysis": "combined",
                                    "scenario": name,
                                    "variant": vname,
                                    "subset": "honest_cars",
                                    "coverage90": cov,
                                    "width90": width,
                                }
                            )

                te = d[d["split"] == "test"].sort_values(["run_id", "t", "car_id"])
                y = te[col].to_numpy() * scale
                q_tw = predict("twin", te)
                c_tw = crps(q_tw, y)

                if gate_only:
                    continue
                # 2. S3 with more liars: honest cars' ACI coverage and width.
                for n_liars in s3.get("n_cars_list", []):
                    liars = {
                        r: set(
                            rng.choice(
                                sorted(ds.loc[ds["run_id"] == r, "car_id"].unique()),
                                size=int(n_liars),
                                replace=False,
                            )
                        )
                        for r in test_runs
                    }
                    liar = np.array(
                        [c in liars[r] for r, c in zip(te["run_id"], te["car_id"], strict=True)]
                    )
                    pit_cal = pit_randomized_from_quantiles(
                        y_cal, q_cal["twin"], taus, lower=spec_t["lower"], upper=upper, seed=seed
                    )
                    det = dets[base_far].fit_d3(pit_cal, cal)
                    y_rep = y.copy()
                    y_rep[liar] = lie("pessimistic", target, y, scale)
                    pit = pit_randomized_from_quantiles(
                        y_rep, q_tw, taus, lower=spec_t["lower"], upper=upper, seed=seed
                    )
                    a3 = det.d3(pit, te)
                    trust = ~hold(a3, _stream(te), te["t"].to_numpy(), hold_s)
                    trust_esc = ~hold_escalating(a3, _stream(te), te["t"].to_numpy(), hold_s)
                    runs = te["run_id"].to_numpy()
                    for vname, q in {
                        "aci_guarded_escalating": aci_with_trust(
                            q_cal["twin"], y_cal, q_tw, y_rep, te, taus, h, gamma, trust_esc, runs
                        ),
                        "aci_poisoned": calibrate(
                            "aci", q_cal["twin"], y_cal, q_tw, y_rep, te, taus, h, gamma
                        ),
                        "aci_guarded": aci_with_trust(
                            q_cal["twin"], y_cal, q_tw, y_rep, te, taus, h, gamma, trust, runs
                        ),
                    }.items():
                        q = finalize_quantiles(q, spec_t["lower"], upper)
                        cov, width = interval_stats(q[~liar], y[~liar], taus)
                        records.append(
                            {
                                **base,
                                "analysis": "s3_scale",
                                "n_attackers": int(n_liars),
                                "variant": vname,
                                "coverage90": cov,
                                "width90": width,
                                **{
                                    f"d3_{k}": v
                                    for k, v in detection_metrics(
                                        a3, liar, _stream(te), te["t"].to_numpy()
                                    ).items()
                                },
                            }
                        )

                # 3. S4 in episodes, with D2 on the tampered feature store and the gate.
                for n_cars in s4.get("n_cars_list", []):
                    active_all = tamper_schedule(ds[ds["split"] == "test"], int(n_cars), seed)
                    test_all = ds[ds["split"] == "test"]
                    act = test_all[KEYS].assign(active=active_all).drop_duplicates(KEYS)
                    on = te[KEYS].merge(act, on=KEYS, how="left")["active"].fillna(False)
                    on = on.to_numpy(bool)
                    rows = h1[h1["split"] == "test"]
                    on_h1 = rows[KEYS].merge(act, on=KEYS, how="left")["active"].fillna(False)
                    on_h1 = on_h1.to_numpy(bool)
                    for delta in s4.get("delta_db", [3.0, 6.0]):
                        for sign in (1.0, -1.0):
                            dd = sign * float(delta)
                            # D2 needs the tampered h = 1 gain of the previous second too.
                            h1_t = shift_features(h1, _on(h1, act), dd)
                            rows_t = shift_features(rows, on_h1, dd)
                            al = dets[base_far].alarms(rows_t, h1_t)
                            st_t, t_t = _stream(rows_t), rows_t["t"].to_numpy()
                            gates = {"D2": al["D1+D2"]}
                            for rate in s4.get("audit_rates", [0.01, 0.05]):
                                _, a4 = audit_alarms(on_h1, len(cfg["horizons"]), rate, seed)
                                gates[f"D4@{rate:g}"] = a4
                                gates[f"D2+D4@{rate:g}"] = al["D1+D2"] | a4
                            te_t = shift_features(te, on, dd)
                            q_t = predict("twin", te_t)
                            q_fb = predict("fallback", te)
                            c_t, c_fb = crps(q_t, y), crps(q_fb, y)
                            for gname, alarm in gates.items():
                                for esc in (False, True):
                                    hold_fn = hold_escalating if esc else hold
                                    fl = rows_t[KEYS].assign(flag=hold_fn(alarm, st_t, t_t, hold_s))
                                    flag = lookup_flags(te_t, fl)
                                    c_g = crps(gate_quantiles(q_t, q_fb, flag), y)
                                    det_m = detection_metrics(alarm, on_h1, st_t, t_t)
                                    records.append(
                                        {
                                            **base,
                                            "analysis": "s4",
                                            "gate": gname + ("/esc" if esc else ""),
                                            "n_attackers": int(n_cars),
                                            "delta_db": dd,
                                            "n": int(on.sum()),
                                            "crps_clean_twin": float(c_tw[on].mean()),
                                            "crps_tampered_twin": float(c_t[on].mean()),
                                            "crps_gated": float(c_g[on].mean()),
                                            "crps_fallback": float(c_fb[on].mean()),
                                            "flagged_share": float(flag[on].mean()),
                                            "flagged_share_honest": float(flag[~on].mean()),
                                            **{f"det_{k}": v for k, v in det_m.items()},
                                        }
                                    )
                log.info("%s h=%d %s done", target, h, pair["id"])

    if dumped:
        pd.concat(dumped, ignore_index=True).to_parquet(run_dir / "rows.parquet")
    (run_dir / "records.json").write_text(json.dumps(records, indent=2, default=float))
    (run_dir / "detection.json").write_text(json.dumps(detection, indent=2, default=float))
    log.info("wrote %s", run_dir)
    return run_dir


def _on(frame: pd.DataFrame, act: pd.DataFrame) -> np.ndarray:
    """Rows of ``frame`` whose (run, car, t) is in an active S4 episode."""
    return frame[KEYS].merge(act, on=KEYS, how="left")["active"].fillna(False).to_numpy(bool)
