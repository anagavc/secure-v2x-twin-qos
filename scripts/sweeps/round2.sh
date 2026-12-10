#!/usr/bin/env bash
# Second review round (JTIT, Major Revision 2): data and experiments, in the order to run them.
#
# Same variables as jtit_revision.sh (FM, HZ, SCENE, OUT, FM_CSV), plus
#   CLEAN=$OUT/clean          clean sigma_p = 0 datasets with NIS side files (E6 training data)
#   E2S0=<E2 sigma0 datasets> horizon datasets with twin features, outage windows kept (E2-outage)
#   BERLIN=<cellular_dataframe.parquet from IEEE DataPort>
#   RES=<work>/runs-jtit/round2
#
#   bash scripts/sweeps/round2.sh berlin      # comment 1, real data; minutes
#   bash scripts/sweeps/round2.sh mondrian    # comment 6; about 1 h
#   bash scripts/sweeps/round2.sh gate        # comments 3, 4, 7, 9 on the existing E6 attacks; 1-2 h
#   bash scripts/sweeps/round2.sh fast        # comment 2, faster ray tracing benchmark; 2-3 h
#   bash scripts/sweeps/round2.sh fast2       # rerun of fast with the path-agreement check, one
#                                             # solve vs solves of 50 receivers; 2-4 h, run alone
#   bash scripts/sweeps/round2.sh scale-data  # comment 4, attacked datasets: 33 runs (seeds 1, 4, 7),
#                                             # about 3.5 min each
#   bash scripts/sweeps/round2.sh scale       # comment 4, gate analysis on them; 1-2 h
set -euo pipefail

: "${OUT:?set OUT}" "${RES:?set RES}"
SUB_SEEDS=${SUB_SEEDS:-"1 4 7"}
here=$(cd "$(dirname "$0")" && pwd)

case "${1:-}" in
  berlin)
    : "${BERLIN:?set BERLIN to cellular_dataframe.parquet}"
    python scripts/realdata/berlin_check.py --data "$BERLIN" --out "$RES/berlin"
    ;;
  mondrian)
    : "${E2S0:?set E2S0}"
    python -m qostwin.run --experiment e2 --config e2-outage-mondrian --out-root "$RES" \
      --data "$E2S0"/*.parquet
    ;;
  gate)
    : "${CLEAN:?set CLEAN}"
    python -m qostwin.run --experiment e6r2 --out-root "$RES" --data "$CLEAN"/scenA-seed*.parquet \
      --attack S1-offset25 "$OUT"/S1-offset25/scenA-seed*.parquet \
      --attack S1-offset10 "$OUT"/S1-offset10/scenA-seed*.parquet \
      --attack S2-drag1 "$OUT"/S2-drag1/scenA-seed*.parquet
    ;;
  fast)
    : "${SCENE:?set SCENE}" "${CLEAN:?set CLEAN}"
    for cfg in "full:3:100000" "lowB:3:10000"; do
      IFS=: read -r tag depth spp <<<"$cfg"
      python scripts/bench/scalability_fast.py --scene "$SCENE" \
        --queries "$CLEAN"/q-seed1.parquet "$CLEAN"/q-seed4.parquet "$CLEAN"/q-seed7.parquet \
        --dataset "$CLEAN"/scenA-seed1.parquet --max-depth "$depth" --samples-per-src "$spp" \
        --check --out "$RES/fast-$tag.json"
    done
    ;;
  fast2)
    # The fast block's check compared against a reference traced in one solve, which the
    # per-source path cap can truncate at large fleets. This rerun traces the reference in
    # solves of 10 receivers and counts path/no-path flips separately from the gain error.
    : "${SCENE:?set SCENE}" "${CLEAN:?set CLEAN}"
    for cfg in "full:3:100000" "lowB:3:10000"; do
      IFS=: read -r tag depth spp <<<"$cfg"
      for rx in 0 50; do
        out="$RES/fast2-$tag-rx$rx.json"
        [ -s "$out" ] && { echo "skip $out"; continue; }
        python scripts/bench/scalability_fast.py --scene "$SCENE" \
          --queries "$CLEAN"/q-seed1.parquet "$CLEAN"/q-seed4.parquet "$CLEAN"/q-seed7.parquet \
          --dataset "$CLEAN"/scenA-seed1.parquet --max-depth "$depth" --samples-per-src "$spp" \
          --modes batched batched+cache --max-rx-per-solve "$rx" --check --out "$out"
      done
    done
    ;;
  scale-data)
    # one() from lib.sh: queries with the attack, ray tracing, attach; skips finished runs.
    : "${FM:?set FM}" "${HZ:?set HZ}" "${SCENE:?set SCENE}"
    FM_CSV=${FM_CSV:-'$FM/seed$s/*.csv'}
    source "$here/lib.sh"
    for s in $SUB_SEEDS; do
      for n in 1 3 5 7; do
        one "S2-drag1-n$n" "$s" --only-test --attack drag --attack-speed 1.0 --attack-cars "$n"
        one "S1-offset25-n$n" "$s" --only-test --attack offset --attack-magnitude 25 \
          --attack-cars "$n"
      done
      for n in 3 7; do
        one "S2-drag1-coord-n$n" "$s" --only-test --attack drag --attack-speed 1.0 \
          --attack-cars "$n" --attack-coordinated
      done
      one "S2-drag025" "$s" --only-test --attack drag --attack-speed 0.25
    done
    ;;
  scale)
    : "${CLEAN:?set CLEAN}"
    args=()
    for tag in S2-drag1-n1 S2-drag1-n3 S2-drag1-n5 S2-drag1-n7 S1-offset25-n1 S1-offset25-n3 \
      S1-offset25-n5 S1-offset25-n7 S2-drag1-coord-n3 S2-drag1-coord-n7 S2-drag025; do
      args+=(--attack "$tag" "$OUT/$tag"/scenA-seed*.parquet)
    done
    python -m qostwin.run --experiment e6r2 --out-root "$RES" --data "$CLEAN"/scenA-seed*.parquet \
      --set s3='{}' s4='{}' "${args[@]}"
    ;;
  *)
    echo "usage: $0 berlin|mondrian|gate|fast|fast2|scale-data|scale" >&2
    exit 1
    ;;
esac
