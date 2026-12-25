"""Item 18: round-4 detectors (D5, D2c) and soft gate, next to the D1+D2 gate of E6.

Input: one e6r4 run (runs-jtit/round4/e6r4/e6r4/<stamp>/: alarms.parquet, rows.parquet,
thresholds.json), made with the 07-e6-v2 data in its file order (seed1..seed10). Its D1+D2
gate at 0.5% is first checked against every 07-e6-v2 M1 CRPS cell.

Per gate and attack:
- detection rate over episodes with a 95% Wilson interval, median delay;
- false-alarm rate per check on clean test seconds, 95% interval from a bootstrap over 10 s
  blocks per (run, car) (as a15);
- CRPS: gated vs fallback on attacked rows and twin vs fallback, 95% intervals from a bootstrap
  over attack episodes (as a14); gated vs twin on clean rows (10 s blocks);
- damage of the unprotected twin per episode, detected vs undetected by the gate's detector,
  with a Mann-Whitney test (as a14).

Writes results-jtit/round4/e6r4/a18_round4_gates.json and .md, and copies the run's small files
(config.yaml, thresholds.json, detection.json, records.json, log.txt) next to them.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _common import HOME, OUT, write
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(HOME / "paper1-jtit-wt/src"))
from qostwin.security.detect import episodes  # noqa: E402

R = OUT.parent
# python a18_round4_gates.py [<e6r4 run dir> <results subfolder of round4>]
RUN = (
    Path(sys.argv[1])
    if len(sys.argv) > 2
    else sorted((HOME / "runs-jtit/round4/e6r4/e6r4").glob("*/rows.parquet"))[-1].parent
)
DST = R / "round4" / (sys.argv[2] if len(sys.argv) > 2 else "e6r4")
B, SEED, BLOCK_S = 2000, 0, 10
ATTACKS = ("S1-offset25", "S1-offset10", "S2-drag1")
TARGETS = ("pdr", "delay_ms", "lat95_ms")
BASE = "0.005"
GATES = ["D1+D2", "D1+D2+D5", "D1+D2c", "D1+D2/soft"]
SWEEP = ["0.001", "0.0025", "0.005", "0.01", "0.02", "0.05"]
DETECTOR = {"D1+D2/soft": "D1+D2"}  # the soft gate uses D1+D2's alarms
KEYS = ["run_id", "car_id", "t"]


def gname(g: str, far: str) -> str:
    base, _, suffix = g.partition("/")
    return f"{base}@{far}" + (f"/{suffix}" if suffix else "")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - hw), float(c + hw))


def stream(df: pd.DataFrame) -> np.ndarray:
    return (df["run_id"].astype(str) + "/" + df["car_id"].astype(str)).to_numpy()


def block_far(alarm: np.ndarray, rows: pd.DataFrame) -> dict:
    blk = pd.Series(stream(rows)) + "#" + (rows["t"].to_numpy() // BLOCK_S).astype(str)
    g = pd.DataFrame({"b": blk.to_numpy(), "a": alarm.astype(float)}).groupby("b")["a"]
    s, c = g.sum().to_numpy(), g.count().to_numpy()
    idx = np.random.default_rng(SEED).integers(0, len(s), (B, len(s)))
    boot = s[idx].sum(1) / c[idx].sum(1)
    return {"rate": float(s.sum() / c.sum()), "lo": float(np.percentile(boot, 2.5)),
            "hi": float(np.percentile(boot, 97.5)), "n_seconds": int(c.sum())}  # fmt: skip


def detection(al: pd.DataFrame, col: str) -> dict:
    a = al[col].to_numpy(bool)
    eps = episodes(al["attacked"].to_numpy(bool), stream(al), al["t"].to_numpy())
    t = al["t"].to_numpy()
    hit, delay = [], []
    for e in eps:
        e = e[np.argsort(t[e])]
        f = np.flatnonzero(a[e])
        hit.append(bool(f.size))
        if f.size:
            delay.append(float(t[e[f[0]]] - t[e[0]]))
    k, n = int(sum(hit)), len(eps)
    lo, hi = wilson(k, n)
    med = float(np.median(delay)) if delay else None
    rate = k / n if n else float("nan")
    return {"detected": k, "n_episodes": n, "rate": rate, "lo": lo, "hi": hi, "median_delay_s": med}


def add_clusters(rows: pd.DataFrame, al: pd.DataFrame) -> pd.DataFrame:
    """Attack episode on attacked rows, 10 s block per (run, car) elsewhere (as a14)."""
    rows = rows.copy()
    rows["cluster"] = stream(rows) + "#b" + (rows["t"] // BLOCK_S).astype(str)
    for sc in ATTACKS:
        a = al[al["scenario"] == sc]
        ep = np.full(len(a), -1)
        att = a["attacked"].to_numpy(bool)
        for k, idx in enumerate(episodes(att, stream(a), a["t"].to_numpy())):
            ep[idx] = k
        m = a[KEYS].assign(ep=ep)
        sel = (rows["scenario"] == sc) & rows["attacked"]
        e = rows.loc[sel, KEYS].merge(m, on=KEYS, how="left")["ep"].to_numpy()
        rows.loc[sel, "cluster"] = f"{sc}#e" + pd.Series(e, index=rows.index[sel]).astype(str)
    return rows


def boot(sub: pd.DataFrame, new: str, ref: str) -> dict:
    """Mean over (target, h) of 100 (new - ref) / ref with an interval over clusters (a14)."""
    grp = sub["target"] + "|" + sub["h"].astype(str)
    groups = sorted(grp.unique())
    cl = pd.Categorical(sub["cluster"])
    gi = pd.Categorical(grp, categories=groups).codes
    nc, ng = len(cl.categories), len(groups)
    S = np.zeros((3, nc, ng))
    for j, col in enumerate((new, ref)):
        np.add.at(S[j], (cl.codes, gi), sub[col].to_numpy(float))
    np.add.at(S[2], (cl.codes, gi), 1.0)
    rng = np.random.default_rng(SEED)
    w = np.vstack([np.ones(nc), np.stack([np.bincount(rng.integers(0, nc, nc), minlength=nc)
                                          for _ in range(B)])])  # fmt: skip
    tot = np.einsum("bc,kcg->kbg", w, S)
    v = np.nanmean(100 * (tot[0] / tot[2] - tot[1] / tot[2]) / (tot[1] / tot[2]), axis=1)
    return {"value": float(v[0]), "lo": float(np.percentile(v[1:], 2.5)),
            "hi": float(np.percentile(v[1:], 97.5)), "n_clusters": nc}  # fmt: skip


def damage(rows: pd.DataFrame, al: pd.DataFrame, sc: str, col: str) -> dict:
    clean = rows[rows["scenario"] == "clean"][[*KEYS, "target", "h", "crps_twin"]]
    ref = clean.groupby(["target", "h"])["crps_twin"].mean().rename("ref_mean")
    r = rows[(rows["scenario"] == sc) & rows["attacked"]][[*KEYS, "target", "h", "crps_twin"]]
    r = r.merge(clean, on=[*KEYS, "target", "h"], suffixes=("", "_clean")).join(
        ref, on=["target", "h"]
    )
    r["rel"] = (r["crps_twin"] - r["crps_twin_clean"]) / r["ref_mean"]
    a = al[al["scenario"] == sc].reset_index(drop=True)
    t = a["t"].to_numpy()
    per = []
    for e in episodes(a["attacked"].to_numpy(bool), stream(a), t):
        run, car = a.loc[e[0], "run_id"], a.loc[e[0], "car_id"]
        m = (r["run_id"] == run) & (r["car_id"] == car) & r["t"].between(t[e].min(), t[e].max())
        if m.any():
            per.append((bool(a.loc[e, col].any()), float(100 * r.loc[m, "rel"].mean())))
    d = [x for hit, x in per if hit]
    u = [x for hit, x in per if not hit]
    return {"n_episodes": len(per), "n_detected": len(d),
            "median_damage_pct_detected": float(np.median(d)) if d else None,
            "median_damage_pct_undetected": float(np.median(u)) if u else None,
            "mann_whitney_p": float(mannwhitneyu(d, u).pvalue) if d and u else None}  # fmt: skip


def e6_check(rows: pd.DataFrame) -> dict:
    """D1+D2@0.005 of this run against 07-e6-v2's M1 metrics, cell by cell (as a14)."""
    m = pd.DataFrame(json.loads((R / "07-e6-v2/metrics.json").read_text()))
    m = m[(m["pair"] == "M1") & (m["calibration"] == "none")]
    col = {"twin": "crps_twin", "gated": f"crps_gated|D1+D2@{BASE}", "fallback": "crps_fallback"}
    worst, n = 0.0, 0
    for (sc, sub, t, h, v), x in m.groupby(["scenario", "subset", "target", "h", "variant"]):
        if v not in col or sc not in ("clean", *ATTACKS):
            continue
        if sub not in ("all", "under_attack", "honest_cars"):
            continue
        r = rows[(rows["scenario"] == sc) & (rows["target"] == t) & (rows["h"] == h)]
        r = r[r["attacked"]] if sub == "under_attack" else r
        r = r[~r["attacked_car"]] if sub == "honest_cars" else r
        if len(r) != int(x["n"].iloc[0]):
            raise SystemExit(f"row count differs for {sc} {sub} {t} {h}")
        worst = max(worst, abs(r[col[v]].astype(float).mean() / x["crps"].iloc[0] - 1))
        n += 1
    return {"cells_compared": n, "max_relative_difference": float(worst)}


if __name__ == "__main__":
    al = pd.read_parquet(RUN / "alarms.parquet")
    rows = pd.read_parquet(RUN / "rows.parquet")
    check = e6_check(rows)
    if check["max_relative_difference"] > 1e-5:
        raise SystemExit(f"D1+D2 gate does not reproduce 07-e6-v2: {check}")
    rows = add_clusters(rows, al)
    clean_al = al[al["scenario"] == "clean"]

    def gate_block(g: str, far: str, crps: bool = True) -> dict:
        det = gname(DETECTOR.get(g, g), far)
        out = {"false_alarm_rate": block_far(clean_al[f"alarm|{det}"].to_numpy(bool), clean_al)}
        col = f"crps_gated|{gname(g, far)}"
        if crps:
            cl = rows[rows["scenario"] == "clean"]
            out["honest_gated_vs_twin"] = boot(cl, col, "crps_twin")
        for sc in ATTACKS:
            a = al[al["scenario"] == sc]
            o = {"detection": detection(a, f"alarm|{det}")}
            if crps:
                ua = rows[(rows["scenario"] == sc) & rows["attacked"]]
                o["gated_vs_fallback"] = boot(ua, col, "crps_fallback")
                o["damage_by_detection"] = damage(rows, al, sc, f"alarm|{det}")
            out[sc] = o
        return out

    res = {"rerun": str(RUN), "reproduces_07_e6_v2_D1D2": check, "gates_at_0.5pct": {},
           "sweep": {}, "twin_vs_fallback": {}}  # fmt: skip
    for sc in ATTACKS:
        ua = rows[(rows["scenario"] == sc) & rows["attacked"]]
        res["twin_vs_fallback"][sc] = boot(ua, "crps_twin", "crps_fallback")
    for g in GATES:
        res["gates_at_0.5pct"][g] = gate_block(g, BASE)
        print(g, "done", file=sys.stderr)
    for g in ("D1+D2", "D1+D2+D5"):
        res["sweep"][g] = {f: gate_block(g, f) for f in SWEEP}
        print(g, "sweep done", file=sys.stderr)
    DST.mkdir(parents=True, exist_ok=True)
    for f in ("config.yaml", "thresholds.json", "detection.json", "records.json", "log.txt"):
        shutil.copy(RUN / f, DST / f)
    path = write("a18_round4_gates.json", {"item": "Round-4 detectors and soft gate", **res})
    shutil.move(path, DST / "a18_round4_gates.json")

    def num(x, nd):
        return "--" if x is None else f"{x:.{nd}f}"

    def f(x):
        return f"{x['value']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}]"

    lines = ["# a18: round-4 detectors and soft gate (M1, 07-e6-v2 data and order)", "",
             f"D1+D2 gate reproduces 07-e6-v2: {check['cells_compared']} cells, max rel. diff "
             f"{check['max_relative_difference']:.1e}.", "",
             "## At 0.5% per check", "",
             "| gate | false alarms % [95% CI] | honest: gated vs twin % | attack "
             "| detected [95% CI] | median delay s | gated vs fallback % "
             "| damage det./undet. % (p) |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for g, o in res["gates_at_0.5pct"].items():
        fa = o["false_alarm_rate"]
        for sc in ATTACKS:
            d, dm = o[sc]["detection"], o[sc]["damage_by_detection"]
            lines.append(
                f"| {g} | {100 * fa['rate']:.2f} [{100 * fa['lo']:.2f}, {100 * fa['hi']:.2f}] | "
                f"{f(o['honest_gated_vs_twin'])} | {sc} | {d['detected']}/{d['n_episodes']} "
                f"[{100 * d['lo']:.0f}, {100 * d['hi']:.0f}%] | {d['median_delay_s']} | "
                f"{f(o[sc]['gated_vs_fallback'])} | "
                f"{num(dm['median_damage_pct_detected'], 0)} / "
                f"{num(dm['median_damage_pct_undetected'], 0)} "
                f"({num(dm['mann_whitney_p'], 3)}) |"
            )  # fmt: skip
    lines += ["", "Twin vs fallback on attacked rows: "
              + "; ".join(f"{sc} {f(v)}" for sc, v in res["twin_vs_fallback"].items()), "",
              "## False-alarm sweep (per check)", "",
              "| gate | target | false alarms % | honest: gated vs twin % | "
              + " | ".join(f"{sc}: gated vs fallback %" for sc in ATTACKS) + " |",
              "|---|---|---|---|" + "---|" * len(ATTACKS)]  # fmt: skip
    for g, sw in res["sweep"].items():
        for far, o in sw.items():
            lines.append(
                f"| {g} | {100 * float(far):g}% | {100 * o['false_alarm_rate']['rate']:.2f} | "
                f"{f(o['honest_gated_vs_twin'])} | "
                + " | ".join(f(o[sc]["gated_vs_fallback"]) for sc in ATTACKS) + " |"
            )  # fmt: skip
    (DST / "a18_round4_gates.md").write_text("\n".join(lines) + "\n")
    print("wrote", DST)
