"""Fleet summary against 10 cars. usage: python fleet_summary.py N  (run with the paper1-jtit-wt venv, cwd = worktree)"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "scripts/figures")
from tab_jtit import load_metrics, twin_gain
from qostwin.data.source_a import load_flowmonitor
N = sys.argv[1]
R = Path("<work>/runs-jtit/round2"); S = Path("<work>/runs-scenario-a")
last = lambda p: sorted(Path(p).iterdir())[-1]
out = []
def P(*a): s = " ".join(str(x) for x in a); print(s); out.append(s)

P(f"# fleet{N} vs 10 cars (seeds 1, 4, 7)")
P("\n## Network (full 600 s; 10 cars = seed{1,4,7}-normal-rbstats, same settings + rbStats)")
P("run            cars   PDR    delay mean  delay p95-of-p95  RB mean/p95 per cell")
for lab, dirs in [("10 cars", [S / f"seed{s}-normal-rbstats" for s in (1, 4, 7)]),
                  (f"{N} cars", [S / f"fleet{N}/seed{s}" for s in (1, 4, 7)])] if N != "10-s147" else [("10 cars", [S / f"seed{s}-normal-rbstats" for s in (1, 4, 7)])]:
    for d in dirs:
        fm = load_flowmonitor(glob.glob(f"{d}/*flowmonitor*.csv")[0])
        rb = pd.read_csv(glob.glob(f"{d}/*rbstats.csv")[0]).groupby("CellId").DlRbUtil
        cells = " ".join(f"c{k} {v.mean():.2f}/{v.quantile(.95):.2f}" for k, v in rb)
        P(f"{lab:8} {d.name:20} {fm.car_id.nunique():3} {fm.rx.sum()/fm.tx.sum():.3f}  {1e3*fm.mean_delay_s.mean():6.1f} ms  "
          f"{1e3*fm.delay_p95_s.quantile(.95):6.0f} ms   {cells}")

P("\n## E2 (e2-outage-mondrian, sigma 0): twin CRPS change vs baseline (%, mean over h=1..5; negative = twin better)")
P("## and 90% coverage of M1 with ACI / Mondrian-ACI; regimes are regime_*@main (calibrated on the whole stream,\n## scored per regime). 10 cars = round-2 mondrian block (10 seeds) unless a seed-matched fleet10-s147 run exists")
ref10 = R / "fleet10-s147/e2-outage-mondrian"
runs = {"10 cars": last(ref10 if ref10.exists() and N != "10-s147" else R / "e2-outage-mondrian"), f"{N} cars": last(R / f"fleet{N}/e2-outage-mondrian")}
for lab, run in runs.items():
    m = load_metrics(run)
    P(f"-- {lab} ({run.name})")
    P("regime            n(pdr h1)  M1/pdr  M1/delay  M1/lat95  M1-2P/pdr | ACI cov pdr/delay/lat95 | Mondrian-ACI cov pdr/delay/lat95")
    for sub in ["main", "regime_normal@main", "regime_degraded@main", "regime_outage@main"]:
        if sub not in set(m.subset): continue
        g = twin_gain(m, sub)
        mm = m[(m.model == "M1") & (m.subset == sub)]
        cov = lambda cal, t: mm[(mm.calibration == cal) & (mm.target == t)].coverage_90.mean()
        n = mm[(mm.target == "pdr") & (mm.calibration == "none")].n
        n = int(n.iloc[0]) if len(n) else 0
        f = lambda k: f"{g.get(k, np.nan):+7.1f}"
        P(f"{sub:17} {n:8}  {f('M1/pdr')}  {f('M1/delay_ms')}  {f('M1/lat95_ms')}  {f('M1-2P/pdr')}   | "
          f"{cov('aci','pdr'):.3f}/{cov('aci','delay_ms'):.3f}/{cov('aci','lat95_ms'):.3f}  | "
          f"{cov('mondrian_aci','pdr'):.3f}/{cov('mondrian_aci','delay_ms'):.3f}/{cov('mondrian_aci','lat95_ms'):.3f}")

P("\n## Gate (e6r2, D1+D2@0.005; CRPS % = mean over pdr/delay/lat95 x h, pair M1). 10 cars = fleet10-s147 (seeds 1, 4, 7) if present, else gate-v2 (10 seeds)")
P("run      scenario      eps  det(D1+D2)  det(net)  delay_s  FA     twin_vs_fb%  gated_vs_fb%  esc_vs_fb%  honest%  clean FA  clean cost%")
ref6 = R / "fleet10-s147/e6r2"
for lab, run in [("10 cars", last(ref6) if ref6.exists() and N != "10-s147" else R / "e6r2/20261205-163315_0"), (f"{N} cars", last(R / f"fleet{N}/e6r2"))]:
    d = json.load(open(run / "detection.json")); r = pd.DataFrame(json.load(open(run / "records.json")))
    cl = r[(r.analysis == "gate") & (r.scenario == "clean") & (r.pair == "M1") & (r.subset == "all") & (r.gate == "D1+D2@0.005")]
    for s in ["S1-offset25", "S2-drag1"]:
        e = d[s]
        m = r[(r.analysis == "gate") & (r.scenario == s) & (r.pair == "M1")]
        ua = lambda gt: m[(m.subset == "under_attack") & (m.gate == gt)]
        hc = m[(m.subset == "honest_cars") & (m.gate == "D1+D2@0.005")]
        x = ua("D1+D2@0.005"); xe = ua("D1+D2@0.005/esc")
        net = e.get("D1+D2@0.005/consistent/network", {}).get("detection_rate", np.nan)
        P(f"{lab:8} {s:12} {int(e['D1+D2@0.005']['n_episodes']):4}  {e['D1+D2@0.005']['detection_rate']:.3f}      {net:.3f}    "
          f"{e['D1+D2@0.005']['delay_s']:5.1f}   {e['D1+D2@0.005']['false_alarm_rate']:.4f}  "
          f"{100*(x.crps_twin/x.crps_fallback-1).mean():+8.1f}     {100*(x.crps_gated/x.crps_fallback-1).mean():+8.1f}     "
          f"{100*(xe.crps_gated/xe.crps_fallback-1).mean():+8.1f}   {100*(hc.crps_gated/hc.crps_twin-1).mean():+6.2f}   "
          f"{d['clean']['D1+D2@0.005']['false_alarm_rate']:.4f}   {100*(cl.crps_gated/cl.crps_twin-1).mean():+6.2f}")
Path(f"<work>/runs-jtit/round2/fleet{N}/summary.txt").write_text("\n".join(out) + "\n")
