# Calibrated QoS forecasting and report checking with a V2X network digital twin

Code and result files for the manuscripts

> V. Anaga, M. A. Umoren, B. U. Stephen, S. Thomas and P. Asuquo, "Detecting False Vehicle
> Reports in a V2X Network Digital Twin Using Ray Tracing", manuscript in preparation (version
> 1.1.0 of this code), and
>
> V. Anaga, M. A. Umoren, B. U. Stephen, S. Thomas and P. Asuquo, "Calibrated Packet-Level QoS
> Forecasting in a V2X Network Digital Twin", manuscript in preparation.

Version 1.0.0 was released with an earlier, combined manuscript.

The code forecasts packet-level quality of service for each connected vehicle 1 to 5 s ahead:
packet delivery ratio (PDR), mean delay and 95th-percentile latency. The forecasts use
ray-traced channel features from a network digital twin at the vehicles' forecast positions.
Conformal layers (split CQR, ACI and Mondrian variants) calibrate the forecast intervals. A trust
gate falls back to a measurement-only forecast when the detectors flag a vehicle as dishonest:
D1 Kalman innovation test, D2 twin-vs-measured gain check, D3 conformal monitor and D4 feature
audit.

## Contents

| Path | What |
| --- | --- |
| `src/qostwin/` | Library: data loading, twin features, models, calibration, metrics, attacks and detectors |
| `configs/` | One YAML file per experiment (`configs/experiment/`), model and calibration settings |
| `scripts/data/` | Build horizon datasets from ns-3 FlowMonitor logs; make and attach twin queries |
| `scripts/sweeps/` | Shell scripts that ran every experiment in the paper, in order |
| `scripts/bench/` | Real-time cycle benchmark (10 to 200 vehicles, batched tracing and position cache) |
| `scripts/realdata/` | Check on the public Berlin V2X measurements |
| `scripts/figures/` | Every table and figure of the paper, from the result files |
| `results-jtit/` | Small result files of every run (metrics, detection, configs, logs); `secpaper/` holds the new experiments of the report-checking paper |
| `tests/` | Unit tests (`make test`) |

Large files are not included: the simulator output, the Parquet datasets and the per-window
predictions. They can be regenerated as described below.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ml]"
make test
```

All runs in the paper used a laptop CPU (Apple M1, 8 cores, no GPU).

## Reproducing the results

1. **Simulations.** The reference world is the open ns-3 and Sionna RT framework
   ns3-rt-mobility (Stenhammar et al., arXiv:2604.12888), in its Munich urban
   vehicle-to-network setting. We used 10 vehicles, seeds 1 to 10, plus new base-station sites
   on seeds 101-104 and 106. The 25- and 50-vehicle runs need the small patch in
   `results-jtit/round2/fleet25/scripts/ns3-rt-mobility-groupcounts.patch` (option
   `--groupCounts`).
2. **Datasets.** `scripts/data/build_source_a.py` turns each run's FlowMonitor and Sionna logs into
   a horizon dataset. `scripts/data/make_twin_queries.py`, `twin_raytrace.py` and
   `attach_twin.py` add the twin features at forecast positions, with or without position
   attacks.
3. **Experiments.** `python -m qostwin.run --experiment <name> --data ...` runs one experiment
   from `configs/experiment/<name>.yaml`. It writes `config.yaml`, `metrics.json`, `table.md` and
   `log.txt`. The order and inputs of every run are in `scripts/sweeps/jtit_revision.sh`,
   `highload.sh` and `round2.sh`. In those scripts and in the stored configs, `<work>` stands for
   the local working folder.
4. **Tables.** For example, the second-round tables:
   `python scripts/figures/tab_round2.py --results results-jtit/round2 --out out/tables`.

## New in version 1.1.0: the report-checking experiments

- `src/qostwin/experiments/e6n.py` (`configs/experiment/e6n.yaml`): the multi-cell check D2m,
  the gates D1+D2, D1+D2m and D1+D2+D2m, and go/no-go decision rules on the forecasts.
- `src/qostwin/sim/mimic.py`, `scripts/data/mimic_angles.py`: the twin-aware attacker, which
  picks each attack direction from a wardriving map of measured gains built from the other runs.
- `scripts/data/attach_cells.py`: per-base-station twin and measured gains for D2m.
- `src/qostwin/sim/mapmatch.py`: map matching of the reported positions (urban GNSS runs).
- `scripts/sweeps/security_paper.sh`: the runs of the paper, in order (blocks `n1-data`, `n1`,
  `n2-data`, `n23`); `scripts/figures/tab_secpaper.py` writes its tables and figure from
  `results-jtit/secpaper/` (the paper also uses five tables of `tab_round2.py`).
- `results-jtit/secpaper/n1-gnss-{3,5}m` are a first three-run version of the urban GNSS
  experiment, replaced by the ten-run `n1-gnss-{3,5}m-s10`.

The paper's numbers can be checked against `results-jtit/` without rerunning anything.
`results-jtit/README.md` maps each folder to its experiment.

## Licence and citation

MIT licence (see `LICENSE`). If you use this code, please cite it as given in `CITATION.cff`.
