"""Item 13: what the attacks the gate misses do to the twin, per attack episode.

For S1-offset25, S1-offset10 and S2-drag1 (07-e6-v2 data, 10 seeds, test block, h = 1 rows):
re-run the D1 and D2 detectors exactly as ``qostwin.experiments.e6`` does (thresholds from the
clean calibration block, no model involved), check the episode detection rates against the stored
detection.json, then per episode record:

- detected by D1+D2 (an alarm while the episode is active);
- |twin best-server gain at the falsified position - twin gain at the honest reported position|
  (same car-second of the clean data set) and - the oracle gain at the true position;
- share of seconds where the twin's strongest BS differs from the honest twin's / the oracle's;
- share of seconds where the twin finds no path at the falsified position.

Then medians for detected vs undetected episodes and a two-sided Mann-Whitney U p-value.
The CRPS damage per episode needs the M1 forecasts on attacked and clean rows, which no stored
run keeps (07-e6-v2 saved only aggregate metrics); see ``crps_damage`` in the output.
"""

import json
import sys

import numpy as np
import pandas as pd
import yaml
from _common import HOME, OUT, write
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(HOME / "paper1-jtit-wt/src"))
from qostwin.experiments.e6 import KEYS, Detectors, _load, _stream  # noqa: E402
from qostwin.security.detect import episodes  # noqa: E402

R = OUT.parent
RUN = HOME / "runs-jtit/07-e6-v2/e6/20261201-114014_0"
NOPATH = -299.0
COLS = ["twin_rt_best_gain_db", "twin_rt_best_bs", "oracle_rt_best_gain_db", "oracle_rt_best_bs"]

cfg = yaml.safe_load((RUN / "config.yaml").read_text())
stored = json.loads((R / "07-e6-v2/detection.json").read_text())
ds = _load(cfg["data"]["paths"])
h1 = ds[ds["h"] == 1]
det = Detectors(cfg).fit(h1[h1["split"] == "cal"], h1)
honest = h1[KEYS + COLS].rename(columns={c: f"honest_{c}" for c in COLS})


def gain_gap(a: pd.Series, b: pd.Series) -> pd.Series:
    """|a - b| where both have a path (NaN otherwise)."""
    ok = (a > NOPATH) & (b > NOPATH)
    return (a - b).abs().where(ok)


def summary(x: pd.Series) -> dict:
    x = x.dropna()
    return {"n": len(x), "median": float(x.median()) if len(x) else None}


out = {"item": "Per-episode effect of S1/S2 on the twin, detected vs undetected", "attacks": {}}
for name, paths in cfg["attacks"].items():
    a = _load(paths)
    a1 = a[a["h"] == 1]
    rows = a1[a1["split"] == "test"].reset_index(drop=True)
    alarm = det.alarms(rows, a1)["D1+D2"]
    truth = rows["atk_attacked"].to_numpy(bool)
    stream, t = _stream(rows), rows["t"].to_numpy()
    rows = rows.merge(honest, on=KEYS, how="left")
    eps = []
    for idx in episodes(truth, stream, t):
        e = rows.iloc[idx]
        tw = e["twin_rt_best_gain_db"]
        eps.append(
            {
                "run_id": str(e["run_id"].iloc[0]),
                "car_id": str(e["car_id"].iloc[0]),
                "t_start": int(e["t"].min()),
                "seconds": len(e),
                "detected": bool(alarm[idx].any()),
                "gap_vs_honest_twin_mean_db": gain_gap(tw, e["honest_twin_rt_best_gain_db"]).mean(),
                "gap_vs_honest_twin_median_db": gain_gap(
                    tw, e["honest_twin_rt_best_gain_db"]
                ).median(),
                "gap_vs_oracle_mean_db": gain_gap(tw, e["oracle_rt_best_gain_db"]).mean(),
                "gap_vs_oracle_median_db": gain_gap(tw, e["oracle_rt_best_gain_db"]).median(),
                "bs_differs_from_honest_twin": float(
                    (e["twin_rt_best_bs"] != e["honest_twin_rt_best_bs"]).mean()
                ),
                "bs_differs_from_oracle": float(
                    (e["twin_rt_best_bs"] != e["oracle_rt_best_bs"]).mean()
                ),
                "no_path_share": float((tw <= NOPATH).mean()),
            }
        )
    e = pd.DataFrame(eps)
    rate = e["detected"].mean()
    ref = stored[name]["D1+D2"]
    if len(e) != ref["n_episodes"] or abs(rate - ref["detection_rate"]) > 1e-9:
        raise SystemExit(f"{name}: replication {rate}/{len(e)} != stored {ref}")
    metrics = [c for c in e.columns if c.startswith(("gap_", "bs_", "no_path"))]
    comp = {}
    for c in metrics:
        d, u = e.loc[e["detected"], c].dropna(), e.loc[~e["detected"], c].dropna()
        p = mannwhitneyu(d, u).pvalue if len(d) and len(u) else None
        p = float(p) if p is not None and np.isfinite(p) else None
        comp[c] = {"detected": summary(d), "undetected": summary(u), "mann_whitney_p": p}
    out["attacks"][name] = {
        "n_episodes": len(e),
        "n_detected": int(e["detected"].sum()),
        "replicates_stored_detection_json": True,
        "detected_vs_undetected": comp,
        "episodes": json.loads(e.to_json(orient="records")),
    }
    print(name, len(e), int(e["detected"].sum()), file=sys.stderr)

out["crps_damage"] = {
    "status": "not computable from stored outputs",
    "why": "07-e6-v2 kept metrics.json and detection.json only; no per-row forecasts",
    "needed": "train M1 (twin role) per target and horizon on the clean train block as in E6 and "
    "predict the attacked and clean test rows; no ns-3 and no ray tracing",
    "run_time_estimate": "about 1 h for M1 twin only (07-e6-v2 took 4.5 h for both models, "
    "two pairs, three calibrations and S3/S4 on top)",
}
write("a13_undetected_episodes.json", out)
