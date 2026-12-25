"""Item 14: bootstrap intervals over attack episodes for the CRPS changes of the gate tables, and
per-episode damage of undetected attacks.

Input: the per-row CRPS dumps (rows.parquet, M1) of the e6r2 re-runs made by
scripts/sweeps/e6r2_dump.sh for gate-v2, scale and fleet10/25/50 (same configs as the stored
runs). Each re-run's gate records are first checked against the stored records.json.

Clusters for the bootstrap: on attacked rows, one attack episode (run, car, contiguous attacked
seconds, the same across targets and horizons); on clean / honest rows, 10 s blocks per
(run, car). 2000 resamples of clusters, percentile 95% interval. Statistics are the ones the
table scripts print:

- r2 tables: mean over (target, horizon) of 100 (new - ref) / ref;
- e6_gate: per target, 100 (mean over horizons of new - of ref) / ref (from gate-v2's
  D1+D2@0.005, which uses the E6 data, models and detectors; checked against the table values).

Damage per episode: CRPS of the unprotected twin on the attacked rows minus the twin's CRPS on the
same (run, car, t, target, h) of the clean data, relative to the clean group mean, averaged over
the episode's rows; detected = D1+D2 alarm while the episode is active (refit as in a13).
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
DUMP = HOME / "runs-jtit/a14"
B, SEED, BLOCK_S = 2000, 0, 10
GATE = "D1+D2@0.005"
TARGETS = ("pdr", "delay_ms", "lat95_ms")
ATTACKS = ("S1-offset25", "S1-offset10", "S2-drag1")


def load_block(block: str):
    rd = sorted((DUMP / block).glob("e6r2/*/rows.parquet"))[-1].parent
    rows = pd.read_parquet(rd / "rows.parquet")
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    if block.endswith("-e6order"):  # checked against 07-e6-v2 in e6_check()
        return rows, cfg, "results-jtit/07-e6-v2", str(rd)
    new = pd.DataFrame(json.loads((rd / "records.json").read_text()))
    sd = sorted((R / "round2" / block).glob("e6r2/*/records.json"))[-1]
    old = pd.DataFrame(json.loads(sd.read_text()))
    k = ["target", "h", "pair", "scenario", "gate", "subset"]
    a = old[old["analysis"] == "gate"].set_index(k)[["crps_twin", "crps_gated", "crps_fallback"]]
    b = new[new["analysis"] == "gate"].set_index(k)[a.columns]
    a, b = a.sort_index(), b.sort_index()
    if not a.index.equals(b.index) or not np.allclose(a.to_numpy(), b.to_numpy(), rtol=1e-9):
        raise SystemExit(f"{block}: re-run gate records differ from the stored ones")
    return rows, cfg, str(sd.parent.relative_to(R.parent)), str(rd)


def add_clusters(rows: pd.DataFrame) -> pd.DataFrame:
    """Cluster id per row: attack episode on attacked rows, 10 s block per car otherwise."""
    rows = rows.copy()
    stream = rows["run_id"].astype(str) + "/" + rows["car_id"].astype(str)
    rows["cluster"] = stream + "#b" + (rows["t"] // BLOCK_S).astype(str)
    for sc, g in rows[rows["attacked"]].groupby("scenario"):
        u = g[KEYS].drop_duplicates()
        s = (u["run_id"].astype(str) + "/" + u["car_id"].astype(str)).to_numpy()
        t = u["t"].to_numpy()
        ep = np.full(len(u), -1)
        for k, idx in enumerate(episodes(np.ones(len(u), bool), s, t)):
            ep[idx] = k
        u = u.assign(ep=ep)
        m = g[KEYS].merge(u, on=KEYS, how="left")["ep"].to_numpy()
        rows.loc[g.index, "cluster"] = f"{sc}#e" + pd.Series(m, index=g.index).astype(str)
    return rows


def boot(sub: pd.DataFrame, new: str, ref: str, stat: str) -> dict:
    """Point value and percentile interval of a CRPS change, resampling clusters."""
    sub = sub.assign(grp=sub["target"] + "|" + sub["h"].astype(str))
    groups = sorted(sub["grp"].unique())
    cl = pd.Categorical(sub["cluster"])
    gi = pd.Categorical(sub["grp"], categories=groups).codes
    nc, ng = len(cl.categories), len(groups)
    S = np.zeros((3, nc, ng))
    for j, col in enumerate((new, ref)):
        np.add.at(S[j], (cl.codes, gi), sub[col].to_numpy(float))
    np.add.at(S[2], (cl.codes, gi), 1.0)
    rng = np.random.default_rng(SEED)
    w = np.stack([np.bincount(rng.integers(0, nc, nc), minlength=nc) for _ in range(B)])
    w = np.vstack([np.ones(nc), w])
    tot = np.einsum("bc,kcg->kbg", w, S)
    mn, mr = tot[0] / tot[2], tot[1] / tot[2]
    if stat == "mean_rel":
        v = np.nanmean(100 * (mn - mr) / mr, axis=1)
    else:  # per target, mean over horizons first
        tg = np.array([g.split("|")[0] for g in groups])
        v = {
            t: 100 * (mn[:, tg == t].mean(1) - mr[:, tg == t].mean(1)) / mr[:, tg == t].mean(1)
            for t in TARGETS
            if (tg == t).any()
        }
        return {
            t: {
                "value": float(x[0]),
                "lo": float(np.percentile(x[1:], 2.5)),
                "hi": float(np.percentile(x[1:], 97.5)),
            }  # fmt: skip
            for t, x in v.items()
        } | {"n_clusters": nc}
    return {
        "value": float(v[0]),
        "lo": float(np.percentile(v[1:], 2.5)),
        "hi": float(np.percentile(v[1:], 97.5)),
        "n_clusters": nc,
        "n_rows": len(sub),
    }


def subset(rows, sc, which):
    r = rows[rows["scenario"] == sc]
    if which == "under_attack":
        return r[r["attacked"]]
    if which == "honest_cars":
        return r[~r["attacked_car"]]
    return r


def damage(rows: pd.DataFrame, cfg: dict) -> dict:
    """Per-episode relative damage of the unprotected twin, detected vs undetected."""
    ds = _load(cfg["data"]["paths"])
    h1 = ds[ds["h"] == 1]
    c = {**cfg, "detectors": {**cfg.get("detectors", {}), "false_alarm_rate": 0.005}}
    det = Detectors(c).fit(h1[h1["split"] == "cal"], h1)
    clean = rows[rows["scenario"] == "clean"][[*KEYS, "target", "h", "crps_twin"]]
    ref = clean.groupby(["target", "h"])["crps_twin"].mean().rename("ref_mean")
    out = {}
    for sc in ATTACKS:
        if sc not in cfg["attacks"]:
            continue
        a = _load(cfg["attacks"][sc])
        a1 = a[a["h"] == 1]
        te = a1[a1["split"] == "test"].reset_index(drop=True)
        alarm = det.alarms(te, a1)["D1+D2"]
        truth = te["atk_attacked"].to_numpy(bool)
        eps = []
        for idx in episodes(truth, _stream(te), te["t"].to_numpy()):
            e = te.iloc[idx]
            eps.append((e["run_id"].iloc[0], e["car_id"].iloc[0], int(e["t"].min()),
                        int(e["t"].max()), bool(alarm[idx].any())))  # fmt: skip
        r = rows[(rows["scenario"] == sc) & rows["attacked"]][
            [*KEYS, "target", "h", "crps_twin"]
        ].merge(clean, on=[*KEYS, "target", "h"], suffixes=("", "_clean"))
        r = r.join(ref, on=["target", "h"])
        r["rel"] = (r["crps_twin"] - r["crps_twin_clean"]) / r["ref_mean"]
        per = []
        for run, car, t0, t1, hit in eps:
            m = (r["run_id"] == run) & (r["car_id"] == car) & r["t"].between(t0, t1)
            if m.any():
                per.append({"detected": hit, "damage_rel_pct": float(100 * r.loc[m, "rel"].mean())})
        p = pd.DataFrame(per)
        d, u = p[p["detected"]]["damage_rel_pct"], p[~p["detected"]]["damage_rel_pct"]
        out[sc] = {
            "n_episodes": len(p),
            "n_detected": int(p["detected"].sum()),
            "median_damage_pct_detected": float(d.median()) if len(d) else None,
            "median_damage_pct_undetected": float(u.median()) if len(u) else None,
            "mann_whitney_p": float(mannwhitneyu(d, u).pvalue) if len(d) and len(u) else None,
            "episodes": per,
        }
    return out


def e6_check(rows: pd.DataFrame) -> dict:
    """Max |difference| between the re-run's mean CRPS and 07-e6-v2's metrics (M1, no calibration)
    for twin, gated (D1+D2 at 0.5%) and fallback, per scenario, subset, target and horizon."""
    m = pd.DataFrame(json.loads((R / "07-e6-v2/metrics.json").read_text()))
    m = m[(m["pair"] == "M1") & (m["calibration"] == "none")]
    m = m[m["variant"].isin(["twin", "gated", "fallback"])]
    col = {"twin": "crps_twin", "gated": f"crps_gated|{GATE}", "fallback": "crps_fallback"}
    worst, n = 0.0, 0
    for (sc, sub, t, h, v), x in m.groupby(["scenario", "subset", "target", "h", "variant"]):
        if sc not in ("clean", *ATTACKS) or sub not in ("all", "under_attack", "honest_cars"):
            continue
        r = subset(rows, sc, sub)
        r = r[(r["target"] == t) & (r["h"] == h)]
        if len(r) != int(x["n"].iloc[0]):
            raise SystemExit(f"row count differs for {sc} {sub} {t} {h}: {len(r)} vs {x['n']}")
        rel = abs(r[col[v]].astype(float).mean() / x["crps"].iloc[0] - 1)
        worst, n = max(worst, rel), n + 1
    return {"cells_compared": n, "max_relative_difference": worst}


res = {}
# gate-v2: r2_far, e6_gate, damage
rows, cfg, src, rd = load_block("gate-v2")
rows = add_clusters(rows)
far = {}
for f in ("0.001", "0.0025", "0.005", "0.01", "0.02", "0.05"):
    g = f"crps_gated|D1+D2@{f}"
    far[f"D1+D2@{f}"] = {
        "honest_gated_vs_twin": boot(subset(rows, "clean", "all"), g, "crps_twin", "mean_rel"),
        "attacked_gated_vs_fallback": {
            sc: boot(subset(rows, sc, "under_attack"), g, "crps_fallback", "mean_rel")
            for sc in ATTACKS
        },
    }
far["always_fall_back"] = boot(
    subset(rows, "clean", "all"), "crps_fallback", "crps_twin", "mean_rel"
)
res["r2_far"] = {"source": src, "rerun": rd, "rows": far}
g = f"crps_gated|{GATE}"
rows, cfg, src, rd = load_block("gate-v2-e6order")
rows = add_clusters(rows)
check = e6_check(rows)
if check["max_relative_difference"] > 1e-5:  # float32 dump
    raise SystemExit(f"e6order re-run does not reproduce 07-e6-v2: {check}")
e6 = {"clean/all/gated": boot(subset(rows, "clean", "all"), g, "crps_twin", "per_target"),
      "clean/all/fallback": boot(subset(rows, "clean", "all"), "crps_fallback", "crps_twin",
                                 "per_target")}  # fmt: skip
for sc in ATTACKS:
    ua, hc = subset(rows, sc, "under_attack"), subset(rows, sc, "honest_cars")
    e6[f"{sc}/attacked/gated"] = boot(ua, g, "crps_twin", "per_target")
    e6[f"{sc}/attacked/fallback"] = boot(ua, "crps_fallback", "crps_twin", "per_target")
    e6[f"{sc}/honest/gated"] = boot(hc, g, "crps_twin", "per_target")
    e6[f"{sc}/attacked/twin_vs_fallback"] = boot(ua, "crps_twin", "crps_fallback", "per_target")
    e6[f"{sc}/attacked/gated_vs_fallback"] = boot(ua, g, "crps_fallback", "per_target")
res["e6_gate"] = {
    "source": "e6r2 gate analysis with the 07-e6-v2 file order (seeds 1..10), D1+D2@0.005",
    "rerun": rd,
    "reproduces_07_e6_v2_metrics": check,
    "rows": e6,
}
res["damage_by_detection"] = {"source": res["e6_gate"]["source"], **damage(rows, cfg)}
print("gate-v2 done", file=sys.stderr)


def attack_rows(rows, sc, esc=True):
    ua, hc = subset(rows, sc, "under_attack"), subset(rows, sc, "honest_cars")
    out = {
        "twin_vs_fallback": boot(ua, "crps_twin", "crps_fallback", "mean_rel"),
        "gated_vs_fallback": boot(ua, g, "crps_fallback", "mean_rel"),
        "honest_gated_vs_twin": boot(hc, g, "crps_twin", "mean_rel"),
    }
    if esc:
        out["esc_vs_fallback"] = boot(ua, g + "/esc", "crps_fallback", "mean_rel")
    return out


rows, cfg, src, rd = load_block("scale")
rows = add_clusters(rows)
res["r2_scale"] = {
    "source": src,
    "rerun": rd,
    "rows": {sc: attack_rows(rows, sc) for sc in cfg["attacks"]},
}
print("scale done", file=sys.stderr)

fleet = {}
for block, n in (("fleet10-s147", 10), ("fleet25", 25), ("fleet50", 50)):
    rows, cfg, src, rd = load_block(block)
    rows = add_clusters(rows)
    fleet[f"{n} cars"] = {
        "source": src,
        "honest_gated_vs_twin": boot(subset(rows, "clean", "all"), g, "crps_twin", "mean_rel"),
        **{sc: attack_rows(rows, sc, esc=False) for sc in ("S1-offset25", "S2-drag1")},
    }
    print(block, "done", file=sys.stderr)
res["r2_fleet"] = fleet

write(
    "a14_crps_episode_cis.json",
    {
        "item": "Bootstrap 95% intervals over attack episodes for the gate CRPS changes",
        "resamples": B,
        "clusters": "attack episode on attacked rows; 10 s block per car on clean/honest rows",
        "tables": res,
    },
)
