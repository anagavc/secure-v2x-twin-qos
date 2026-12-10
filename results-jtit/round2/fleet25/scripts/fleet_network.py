"""Per-seed network and RB summaries for the fleet tables (same definitions as summary.txt).

    python fleet_network.py OUTDIR RUNDIR [RUNDIR ...]     (paper1-jtit-wt venv)

Writes OUTDIR/network.json {seedN: {cars, pdr, delay_mean_ms, delay_p95_of_p95_ms}} and
OUTDIR/rbstats.json {seedN: {cellK: {mean, p95, max}}}, over the full run (600 s).
pdr = sum rx / sum tx over all FlowMonitor rows; delay_mean_ms = mean of the per-row mean delay;
delay_p95_of_p95_ms = 95th percentile of the per-row p95 delay. RB use = DlRbUtil per cell.
"""
import glob, json, re, sys
from pathlib import Path
import pandas as pd
from qostwin.data.source_a import load_flowmonitor

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
net, rbs = {}, {}
for d in sys.argv[2:]:
    seed = "seed" + re.search(r"seed(\d+)", Path(d).name).group(1)
    fm = load_flowmonitor(glob.glob(f"{d}/*flowmonitor*.csv")[0])
    net[seed] = {"run": str(Path(d).relative_to(Path(d).parents[1])), "cars": int(fm.car_id.nunique()),
                 "pdr": float(fm.rx.sum() / fm.tx.sum()),
                 "delay_mean_ms": float(1e3 * fm.mean_delay_s.mean()),
                 "delay_p95_of_p95_ms": float(1e3 * fm.delay_p95_s.quantile(0.95))}
    rb = pd.read_csv(glob.glob(f"{d}/*rbstats.csv")[0])
    rbs[seed] = {f"cell{k}": {"mean": float(v.mean()), "p95": float(v.quantile(0.95)), "max": float(v.max())}
                 for k, v in rb.groupby("CellId")["DlRbUtil"]}
for name, obj in [("network.json", net), ("rbstats.json", rbs)]:
    (out / name).write_text(json.dumps(obj, indent=1) + "\n")
print(json.dumps(net, indent=1))
