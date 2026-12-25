"""Item 15: 95% block-bootstrap intervals for the false-alarm rates in the detection tables.

A false alarm is an alarm on a clean car-second. Seconds of one car are correlated, so the
Wilson intervals of a11 are too narrow. Here the detectors are refitted exactly as the stored runs
did (thresholds on the clean calibration block; checked against detection.json), and the share
of alarmed clean seconds is resampled in 10 s blocks per (run, car), 2000 resamples, percentile
interval.

Tables: e6_detection (07-e6-v2, D1, D2, D1+D2 at 0.5%), r2_far (gate-v2, D1+D2 at each target),
r2_scale (non-attacked rows of each scale scenario), r2_fleet (clean, D1+D2 at 0.5%).
"""

import json
import sys

import numpy as np
import pandas as pd
import yaml
from _common import HOME, OUT, write

sys.path.insert(0, str(HOME / "paper1-jtit-wt/src"))
from qostwin.experiments.e6 import Detectors, _load, _stream  # noqa: E402

R = OUT.parent
B, BLOCK_S, SEED = 2000, 10, 0


def block_ci(alarm: np.ndarray, rows: pd.DataFrame, clean: np.ndarray) -> dict:
    """Rate of alarms on clean rows with a block bootstrap over (stream, 10 s block)."""
    blk = pd.Series(_stream(rows)).astype(str) + "#" + (rows["t"].to_numpy() // BLOCK_S).astype(str)
    df = pd.DataFrame({"b": blk.to_numpy()[clean], "a": alarm[clean].astype(float)})
    g = df.groupby("b")["a"].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(g), (B, len(g)))
    boot = s[idx].sum(1) / c[idx].sum(1)
    return {
        "rate": float(s.sum() / c.sum()),
        "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)),
        "n_seconds": int(c.sum()),
        "n_blocks": len(g),
    }


def fit(cfg: dict, far: float):
    c = {**cfg, "detectors": {**cfg.get("detectors", {}), "false_alarm_rate": far}}
    ds = _load(cfg["data"]["paths"])
    h1 = ds[ds["h"] == 1]
    return Detectors(c).fit(h1[h1["split"] == "cal"], h1), h1


def scen_rows(cfg: dict, name: str, h1: pd.DataFrame):
    if name == "clean":
        return h1[h1["split"] == "test"].reset_index(drop=True), h1
    a = _load(cfg["attacks"][name])
    a1 = a[a["h"] == 1]
    return a1[a1["split"] == "test"].reset_index(drop=True), a1


def check(v: dict, stored: float, label: str) -> dict:
    if abs(v["rate"] - stored) > 1e-9:
        raise SystemExit(f"{label}: refit {v['rate']} != stored {stored}")
    return v


T = {}
# e6_detection
run = HOME / "runs-jtit/07-e6-v2/e6/20261201-114014_0"
cfg = yaml.safe_load((run / "config.yaml").read_text())
st = json.loads((R / "07-e6-v2/detection.json").read_text())
det, h1 = fit(cfg, 0.005)
rows, sh1 = scen_rows(cfg, "clean", h1)
al = det.alarms(rows, sh1)
clean = ~rows["atk_attacked"].to_numpy(bool)
T["e6_detection"] = {
    f"clean/{k}": check(block_ci(al[k], rows, clean), st["clean"][k]["false_alarm_rate"], k)
    for k in ("D1", "D2", "D1+D2")
}
print("e6_detection", T["e6_detection"], file=sys.stderr)


def r2(block: str):
    rd = sorted((R / "round2" / block).glob("e6r2/*/detection.json"))[-1].parent
    return yaml.safe_load((rd / "config.yaml").read_text()), json.loads(
        (rd / "detection.json").read_text()
    )


# r2_far (gate-v2)
cfg, st = r2("gate-v2")
T["r2_far"] = {}
ds_rows = None
for f in ("0.001", "0.0025", "0.005", "0.01", "0.02", "0.05"):
    det, h1 = fit(cfg, float(f))
    rows, sh1 = scen_rows(cfg, "clean", h1)
    al = det.alarms(rows, sh1)["D1+D2"]
    key = f"D1+D2@{f}"
    T["r2_far"][key] = check(
        block_ci(al, rows, np.ones(len(rows), bool)), st["clean"][key]["false_alarm_rate"], key
    )
print("r2_far done", file=sys.stderr)

# r2_scale: false alarms on the non-attacked rows of each scenario
cfg, st = r2("scale")
det, h1 = fit(cfg, 0.005)
T["r2_scale"] = {}
for name in cfg["attacks"]:
    rows, sh1 = scen_rows(cfg, name, h1)
    al = det.alarms(rows, sh1)["D1+D2"]
    clean = ~rows["atk_attacked"].to_numpy(bool)
    T["r2_scale"][name] = check(
        block_ci(al, rows, clean), st[name]["D1+D2@0.005"]["false_alarm_rate"], name
    )
print("r2_scale done", file=sys.stderr)

# r2_fleet
T["r2_fleet"] = {}
for block, n in (("fleet10-s147", 10), ("fleet25", 25), ("fleet50", 50)):
    cfg, st = r2(block)
    det, h1 = fit(cfg, 0.005)
    rows, sh1 = scen_rows(cfg, "clean", h1)
    al = det.alarms(rows, sh1)["D1+D2"]
    T["r2_fleet"][f"{n} cars"] = check(
        block_ci(al, rows, np.ones(len(rows), bool)),
        st["clean"]["D1+D2@0.005"]["false_alarm_rate"],
        block,
    )

write(
    "a15_false_alarm_cis.json",
    {
        "item": "Block-bootstrap 95% intervals for false-alarm rates (10 s blocks per car)",
        "resamples": B,
        "block_s": BLOCK_S,
        "tables": T,
    },
)
