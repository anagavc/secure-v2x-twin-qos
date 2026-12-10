# 17-highload: higher traffic load (reviewer comment 9)

Made 2026-12-03 on the MacBook (M1), branch m7-security. Small files only. The world runs,
datasets and predictions stay on the laptop.

## Setting

- **Simulator**: ns3-rt-mobility local branch `bg-traffic` (b7f59d082, on top of `batched-rt`
  2e8ec7fd3; patch `<work>/pilot-run/ns3-rt-mobility-bg-traffic.patch`).
- **Option `--bgRateMbps=R`** (default 0 = off). It turns the commented-out background flow of
  the pilot example into one static UE per eNB, 30 m from it at 1.5 m height. That UE receives
  a constant-rate UDP downlink flow of R Mb/s (1200 B packets, from 1 s on) from its own remote
  host, which has its own 1 Gb/s link to the PGW. The background UEs:
  - are left out of Sionna (`SionnaBypassNode`: ns-3 Friis model only);
  - are created after every vehicle object;
  - are not in FlowMonitor;
  - are not counted in `CellLoad`.

  Mobility, the vehicles' packet sizes and the vehicles' ray tracing are therefore those of the
  normal-load run with the same seed. The cells feel the load through RB sharing and the extra
  inter-cell interference.
- **Option `--rbStats=1`** writes `*-rbstats.csv`: per second and cell, the DL RB utilisation,
  the part used by the background UE, and the delivered background rate. RBs are recovered from
  the TB size and MCS of the `DlScheduling` trace; every TB matched the TBS table.
- **Option off reproduces the normal runs**. For the seed-1 batched 60 s run and for the full
  600 s seed-7 batched run (with `--rbStats=1`), every traffic column of the FlowMonitor is
  identical to the earlier runs (rx, tx, delays, cell, load, positions). SINR, RSRP and Gain
  differ by at most 0.012 dB in 2% of rows, which is Sionna's run-to-run noise.
- **Rate**: 5 Mb/s per cell, chosen from 60 s pilots on seed 1 (`pilot_summary.json`).

  | per cell | RB use | mean delay | mean p95 | mean PDR |
  | --- | --- | --- | --- | --- |
  | 0 | 0.28 | 24.5 ms | 66 ms | 0.800 |
  | 1 Mb/s | 0.45 | 29.0 | 72 | 0.802 |
  | 2 Mb/s | 0.58 | 31.2 | 76 | 0.796 |
  | 5 Mb/s | 0.76 | 40.0 | 88 | 0.789 |
  | 10, 20, 30 Mb/s | 1.00 | 22.1 | 99 | 0.808 |

  At 10 Mb/s and above, the CQA scheduler gives every free RB to the always-backlogged
  background UE, so all three rates give the same saturated result. 5 Mb/s loads the cells
  clearly without saturating them, and the background flow is fully delivered (5.0 Mb/s).

## Full runs (seeds 1, 4, 7, batched, `load_summary.json`)

The normal-load reference reruns the same seeds in batched mode with only `--rbStats=1`.
Means over car-seconds (t ≥ 2 s) and over the three seeds:

| | normal | high load (5 Mb/s per cell) |
| --- | --- | --- |
| DL RB utilisation (mean over cells) | 0.289 | 0.772 (0.498 background) |
| RB utilisation, 95th pct of cell-seconds | 0.62 | 0.93 |
| mean PDR | 0.801 | 0.782 |
| share of car-seconds with PDR = 1 | 0.702 | 0.649 |
| mean per-second delay | 23.5 ms | 34.6 ms |
| mean per-second p95 delay | 67.2 ms | 82.3 ms |
| mean SINR | 6.3 dB | 0.8 dB |

## Datasets

Built with `bash scripts/sweeps/highload.sh data`, exactly as the normal-load sigma_p = 0
(`clean`) data:
- `build_source_a.py` with run ids `scenA-highload-seedN`;
- Kalman twin queries, offline twin ray tracing (`twin_raytrace.py`, 20–30 min per seed);
- `attach_twin.py --reported-positions`.

The twin queries differ slightly from the normal-load ones. Under load, cars lose their serving
cell in slightly different seconds, so the observed tracks differ. For seed 1, 237 of 26 540
queries have a different forecast position, and 25 queries exist in only one of the two runs.
The time-block splits are as in the normal-load runs (test block t = 481–599 s).

## (a) Retrained on the high-load runs: `e2/`, `e2-analyses/`

`python -m qostwin.run --experiment e2 --seed 0 --data <highload>/scenA-highload-seed{1,4,7}.parquet`,
then `reviewer_analyses.py` (paired block bootstrap, Holm over the 35 comparisons of the file).
The normal-load reference is `08-sigma0-s147` and `15-analyses/08-sigma0-s147`.

The table gives the CRPS change of the twin model against the same model without the twin,
averaged over h = 1–5 (`compare/crps_pairs.csv`). It then counts the horizons, out of 5, where
the 95% interval excludes 0 and where the Holm-adjusted p is below 0.05.

| pair, target | normal: change, CI excl. 0, Holm | high load: change, CI excl. 0, Holm |
| --- | --- | --- |
| M1 vs B2, PDR | −3.4%, 4/5, 4/5 | −3.2%, 5/5, 2/5 |
| M1-2P vs B2-2P, PDR | −3.9%, 5/5, 3/5 | −4.1%, 5/5, 1/5 |
| M1 vs B2, mean delay | −3.3%, 4/5, 3/5 | −4.2%, 4/5, 3/5 |
| M1 vs B2, p95 latency | −2.1%, 3/5, 1/5 | −2.4%, 3/5, 1/5 |

In every seed the twin lowers the CRPS of every pair under high load (`e2-analyses/per_seed.csv`).

90% coverage, mean over h (`compare/coverage.csv`):

| | normal: none / split CQR / ACI | high load: none / split CQR / ACI |
| --- | --- | --- |
| M1 delay | 0.870 / 0.903 / 0.902 | 0.851 / 0.893 / 0.894 |
| M1 p95 latency | 0.912 / 0.917 / 0.910 | 0.880 / 0.907 / 0.900 |
| M1 PDR | 0.954 / 0.954 / 0.955 | 0.945 / 0.945 / 0.948 |
| M1-2P PDR | 0.960 / 0.960 / 0.962 | 0.950 / 0.950 / 0.957 |

Mean CRPS of M1 at high load: PDR 0.0529, delay 12.23 ms, p95 latency 35.26 ms. At normal
load: 0.0482, 9.71 ms, 34.85 ms.

## (b) Shift test, no retraining: `e5-shift/`, `e5-shift-analyses-{shift,main}/`

`python -m qostwin.run --experiment e5 --seed 0 --data <clean>/scenA-seed{1,4,7}.parquet
--test-data <highload>/shift-test/scenA-highload-seed{1,4,7}.parquet`

- The models are trained and calibrated on the normal-load seeds 1, 4, 7.
- The held-out data are only the **test blocks** (t = 481–599 s) of the high-load runs. Those
  seconds share their mobility with the normal-load runs, but no model saw them in training.
- The scored rows are the same as in (a) (13 214 PDR rows, 13 012 delay rows).
- Subset `main` of this run reproduces `08-sigma0-s147` exactly.
- ACI adapts online over each held-out run.

| | normal-trained on high load (shift) | retrained on high load (a) |
| --- | --- | --- |
| M1 vs B2 CRPS change: PDR / delay / p95 | −5.0% / −4.8% / −2.7% | −3.2% / −4.2% / −2.4% |
| M1-2P vs B2-2P, PDR | −4.6% | −4.1% |
| Holm-significant horizons (M1 vs B2 PDR, delay, p95; 2P) | 5, 5, 3; 4 of 5 | 2, 3, 1; 1 of 5 |
| M1 CRPS: PDR / delay / p95 | 0.0594 / 15.84 ms / 41.59 ms | 0.0529 / 12.23 / 35.26 |

Without retraining, the CRPS is 12–15% higher for PDR, about 30% higher for delay and about 18%
higher for p95 latency than with retraining, for every model. The twin's relative gain stays.

90% coverage on the shift rows, none / split CQR / ACI:

| | |
| --- | --- |
| M1 delay | 0.886 / 0.887 / 0.894 |
| M1 p95 latency | 0.872 / 0.872 / 0.893 |
| B2 p95 latency | 0.884 / 0.884 / 0.895 |
| M1 PDR | 0.941 / 0.941 / 0.944 |
| M1-2P PDR | 0.941 / 0.941 / 0.949 |

Split CQR calibrated on normal load undercovers the latency targets slightly. ACI moves them
back towards 0.90 within the 119 s test block.

## Commands and files

- World runs: `runs-scenario-a/run_highload_gated.sh 1 4 7` (`NS3_EXTRA_ARGS="--bgRateMbps=5
  --rbStats=1"`, `NS3RT_BATCH_LOC=1`). Normal-load RB reference: `run_normalrb_gated.sh 1 4 7`.
- Data: `scripts/sweeps/highload.sh data`. Experiments: `datasets-jtit/run_17_train.sh` (above).
- Summaries: `scripts/analysis/load_summary.py` (`load_summary.json`, `pilot_summary.json`),
  `scripts/analysis/highload_compare.py --run normal=results-jtit/08-sigma0-s147 --run
  highload=results-jtit/17-highload/e2 --run e5=results-jtit/17-highload/e5-shift --out
  results-jtit/17-highload/compare`.
- The two earlier commits "17-highload/e2 (status 1)" and "e5-shift (status 1)" were a log
  path error of the queue script (no run started). The status-0 files replace them.
