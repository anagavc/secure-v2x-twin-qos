#!/usr/bin/env bash
# Data generation for the JTIT revision (security experiments and reviewer comments 1 and 3).
#
# Everything here reuses the Scenario A simulator runs: no new ns-3 runs are needed. Each block
# writes twin queries, ray-traces them and attaches the twin features to the horizon datasets.
# Set the variables below to the folders used for E2 on this machine, then run one block at a
# time (each prints how long it took):
#
#   FM=<work>/runs-scenario-a        # FlowMonitor CSVs: <FM>/seed<N>/*.csv (see FM_CSV)
#   HZ=<work>/datasets-v2            # horizon datasets: <HZ>/scenA-seed<N>.parquet
#   SCENE=<work>/.../munich.xml      # the Sionna scene used for E2
#   OUT=<work>/datasets-v3-jtit      # new outputs
#   bash scripts/sweeps/jtit_revision.sh clean|e2fix|attacks|sweep|errors|mismatch
#
# Blocks and their approximate cost on the M1 laptop (E2 took about 5 h per 10 seeds):
#   clean     NIS side files for the clean sigma_p = 0 twin (no ray tracing), minutes
#   e2fix     E2 sigma_p = 1 m datasets with the noisy position also in now_x, now_y, minutes
#   attacks   S1 offset 25 m and 10 m, S2 drag 1 m/s; test block only, 10 seeds, about 1 h each
#   sweep     sigma_p 0.25, 0.5, 2, 3, 5 m, seeds 1, 4, 7, about 1.5 h each
#   errors    bias, AR(1) and Student-t errors at 1 m, seeds 1, 4, 7, about 1.5 h each
#   mismatch  wrong materials, wrong antenna pattern, seeds 1, 4, 7, about 1.5 h each
set -euo pipefail

: "${FM:?set FM}" "${HZ:?set HZ}" "${SCENE:?set SCENE}" "${OUT:?set OUT}"
FM_CSV=${FM_CSV:-'$FM/seed$s/*.csv'}  # pattern for one seed's FlowMonitor CSV
ALL_SEEDS=${ALL_SEEDS:-"1 2 3 4 5 6 7 8 9 10"}
SUB_SEEDS=${SUB_SEEDS:-"1 4 7"}

here=$(cd "$(dirname "$0")" && pwd)
# fm_csv and one(): queries -> ray tracing -> attach (skips a run whose output exists)
source "$here/lib.sh"

case "${1:-}" in
  clean)
    # TWIN_LOGS: folder with the E2 sigma_p = 0 twin logs, log-seed<N>.parquet (or adapt).
    : "${TWIN_LOGS:?set TWIN_LOGS to the E2 sigma0 twin-log folder}"
    mkdir -p "$OUT/clean"
    for s in $ALL_SEEDS; do
      fm=$(fm_csv "$s")
      python scripts/data/make_twin_queries.py --flowmonitor "$fm" \
        --run-id "scenA-seed$s" --forecaster kalman --seed "$s" --out "$OUT/clean/q-seed$s.parquet"
      python scripts/data/attach_twin.py --dataset "$HZ/scenA-seed$s.parquet" \
        --twin-log "$TWIN_LOGS/log-seed$s.parquet" \
        --attack-log "$OUT/clean/q-seed${s}_attack.parquet" --reported-positions \
        --out "$OUT/clean/scenA-seed$s.parquet"
    done
    ;;
  e2fix)
    # E2 at sigma_p = 1 m gave the twin noisy positions but the learner the true ones (now_x,
    # now_y). Rebuild the sigma 1 m datasets with the same noise in both, reusing the E2 ray
    # tracing. NOISE_SEED must be the --seed used for the E2 sigma 1 queries (check their log).
    : "${TWIN_LOGS1:?set TWIN_LOGS1 to the E2 sigma1 twin-log folder}"
    mkdir -p "$OUT/e2fix-sigma1"
    for s in $ALL_SEEDS; do
      fm=$(fm_csv "$s")
      python scripts/data/make_twin_queries.py --flowmonitor "$fm" \
        --run-id "scenA-seed$s" --forecaster kalman --sigma-p 1 --seed "${NOISE_SEED:-$s}" \
        --out "$OUT/e2fix-sigma1/q-seed$s.parquet"
      python scripts/data/attach_twin.py --dataset "$HZ/scenA-seed$s.parquet" \
        --twin-log "$TWIN_LOGS1/log-seed$s.parquet" \
        --attack-log "$OUT/e2fix-sigma1/q-seed${s}_attack.parquet" --reported-positions \
        --out "$OUT/e2fix-sigma1/scenA-seed$s.parquet"
    done
    ;;
  attacks)
    for s in $ALL_SEEDS; do
      one S1-offset25 "$s" --only-test --attack offset --attack-magnitude 25
      one S1-offset10 "$s" --only-test --attack offset --attack-magnitude 10
      one S2-drag1 "$s" --only-test --attack drag --attack-speed 1.0
    done
    ;;
  sweep)
    for sig in 0.25 0.5 2 3 5; do
      for s in $SUB_SEEDS; do one "sigma$sig" "$s" --sigma-p "$sig"; done
    done
    ;;
  errors)
    for kind in bias ar1 student; do
      for s in $SUB_SEEDS; do one "err-$kind-1m" "$s" --sigma-p 1 --error-kind "$kind"; done
    done
    ;;
  mismatch)
    for s in $SUB_SEEDS; do
      one mismatch-materials "$s" -- --permittivity-scale 1.5 --conductivity-scale 0.5
      one mismatch-antenna "$s" -- --tx-pattern tr38901
    done
    ;;
  *)
    echo "usage: $0 clean|e2fix|attacks|sweep|errors|mismatch" >&2
    exit 1
    ;;
esac
