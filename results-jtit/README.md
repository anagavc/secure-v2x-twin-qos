# JTIT revision results (laptop runs, branch m7-security)

Small result files only (metrics.json, detection.json, table.md, log.txt per step); predictions
and datasets stay on the laptop.

## Inputs used (MacBook M1)

- FM: `<work>/runs-scenario-a`, FM_CSV `$FM/seed$s*/scenA-seed$s-flowmonitor-*.csv`
  (seeds 1-5 in `seedN/`, 6-10 in `seedN-batched/`)
- HZ: `<work>/runs-scenario-a/datasets-v3` (no-path NaN rebuild, used for the v3 E2 runs)
- TWIN_LOGS / TWIN_LOGS1: `<work>/runs-scenario-a/twin/seedN/twinlog_kalman_s{0,1}.parquet`
  (linked as `log-seedN.parquet` under `datasets-jtit/twinlogs/sigma{0,1}`)
- SCENE: `<work>/ns3-rt-mobility/src/sionna/scenarios/SionnaExampleScenario/munich.xml`
- E5 new sites: `<work>/data/raw/scenario_a_newsites` (seeds 101-104, 106; datasets-v3,
  twin/seedN/twinlog_kalman_s1.parquet)
- OUT: `<work>/runs-scenario-a/datasets-jtit` (new-site e2fix: `scenario_a_newsites/datasets-jtit`)

## NOISE_SEED

The E2 (and E5) sigma_p = 1 m queries were made with `--seed N` for seed N
(`runs-scenario-a/twin/run_twin_all.sh`, `run_twin_seeds.sh`). Regenerating them with the
m7-security code and `--seed N` gives queries identical to the originals (checked for seeds 1, 7
and new-site 101: every column equal), so the e2fix datasets reuse the E2 ray tracing.
After e2fix only `now_x`/`now_y` differ from datasets-v3 sigma1 (mean |diff| 0.80 m); the clean
sigma0 datasets equal datasets-v3 sigma0 in every column, plus `atk_attacked`, `atk_nis`.
