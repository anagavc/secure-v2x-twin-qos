#!/usr/bin/env bash
# High-load setting (JTIT reviewer comment 9): data and experiments for results-jtit/17-highload.
#
# World runs (ns3-rt-mobility branch bg-traffic, batched ray tracing), one after another:
#   NS3RT_BATCH_LOC=1 NS3_EXTRA_ARGS="--bgRateMbps=5 --rbStats=1" OUT_DIR=$FM/seed<N>-highload \
#       $FM/run_scenario_a.sh <N>          (runs-scenario-a/run_highload_gated.sh 1 4 7)
# Each eNB gets one static background UE with a 5 Mb/s CBR downlink flow; mobility and the
# vehicles' ray tracing are those of the normal-load run with the same seed.
#
# Blocks (run from the repo root, with the variables of the JTIT queue's env.sh):
#   FM=<work>/runs-scenario-a   SCENE=.../munich.xml   OUT=.../datasets-jtit
#   bash scripts/sweeps/highload.sh data     # datasets + twin features (sigma_p = 0)
#   bash scripts/sweeps/highload.sh paths    # prints the dataset paths used by the experiments
# The experiments (qostwin.run e2 on the high-load seeds; e5 trained on the normal-load clean
# seeds with the high-load test blocks as the held-out data) are listed in the 17-highload
# README.
#
# Twin features: made exactly as for the normal-load sigma_p = 0 data (queries, offline ray
# tracing, attach with --reported-positions), about 1.5 h of ray tracing per seed. The queries
# are not identical to the normal-load ones: under load, cars lose their serving cell in
# slightly different seconds, so the twin's observed tracks (FlowMonitor rows) differ a little.
set -euo pipefail

: "${FM:?set FM}" "${SCENE:?set SCENE}" "${OUT:?set OUT}"
SEEDS=${SEEDS:-"1 4 7"}
HL=$OUT/highload

case "${1:-}" in
  data)
    mkdir -p "$HL/hz" "$HL/shift-test"
    for s in $SEEDS; do
      run=$FM/seed$s-highload id=scenA-highload-seed$s
      fm=$(ls "$run"/scenA-seed$s-flowmonitor-*.csv)
      python scripts/data/build_source_a.py --flowmonitor "$fm" \
        --sionna-log "$run/scenA-seed$s-sionna_log.csv" --run-id "$id" --out "$HL/hz/$id.parquet"
      python scripts/data/make_twin_queries.py --flowmonitor "$fm" --run-id "$id" \
        --forecaster kalman --seed "$s" --out "$HL/q-seed$s.parquet"
      [[ -f $HL/log-seed$s.parquet ]] || python scripts/data/twin_raytrace.py \
        --queries "$HL/q-seed$s.parquet" --scene "$SCENE" --out "$HL/log-seed$s.parquet"
      python scripts/data/attach_twin.py --dataset "$HL/hz/$id.parquet" \
        --twin-log "$HL/log-seed$s.parquet" --attack-log "$HL/q-seed${s}_attack.parquet" \
        --reported-positions --out "$HL/$id.parquet"
      # Shift test: only the test block (the normal-load models never saw these seconds)
      python -c "import pandas as pd, sys; d = pd.read_parquet(sys.argv[1]); \
d[d['split'] == 'test'].to_parquet(sys.argv[2], index=False)" \
        "$HL/$id.parquet" "$HL/shift-test/$id.parquet"
    done
    ;;
  paths)
    for s in $SEEDS; do echo "$HL/scenA-highload-seed$s.parquet"; done
    ;;
  *)
    echo "usage: $0 data|paths" >&2
    exit 1
    ;;
esac
