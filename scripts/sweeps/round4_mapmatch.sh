#!/bin/bash
# Round 4, item 1: map matching. The round-3 urban-GNSS settings (same error draws: same kind,
# sigma and seed) with the reported track snapped to the road segments (--map-match), twin
# re-traced at the snapped-track forecasts, learners given the snapped positions; E2 on seeds
# 1, 4, 7. Resumable: finished data files are skipped by one(), finished E2 runs by .done.
# Small result files go to results-jtit/round4/<tag>/ and are committed locally (not pushed).
#   caffeinate -i bash scripts/sweeps/round4_mapmatch.sh
set -uo pipefail
source <work>/runs-jtit/round2/env-round2.sh
cd <work>/paper1-jtit-wt
here=scripts/sweeps
source $here/lib.sh
R4=<work>/runs-jtit/round4; mkdir -p $R4/logs
LOG=$R4/round4.log
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
SETTINGS=${SETTINGS:-"mm-gnss-3m:gnss:3 mm-gnss-5m:gnss:5 mm-gnssodo-3m:gnss_odo:3 mm-gnssodo-5m:gnss_odo:5"}
for cfg in $SETTINGS; do
  IFS=: read -r tag kind sig <<<"$cfg"
  root=$R4/$tag
  [[ -f $root/.done ]] && { say "skip $tag (done)"; continue; }
  say "data $tag ($kind, $sig m, map matched)"
  for s in 1 4 7; do
    one "$tag" "$s" --sigma-p "$sig" --error-kind "$kind" --map-match >> $R4/logs/data-$tag.log 2>&1 \
      || { say "data $tag seed $s FAILED"; continue 2; }
  done
  say "e2 $tag"; t0=$(date +%s); mkdir -p $root
  python -m qostwin.run --seed 0 --out-root $root --experiment e2 \
    --data $OUT/$tag/scenA-seed{1,4,7}.parquet > $R4/logs/e2-$tag.log 2>&1; st=$?
  run=$(ls -td $root/*/*/ 2>/dev/null | head -1)
  dst=results-jtit/round4/$tag; mkdir -p $dst
  [[ -n $run ]] && for f in metrics.json table.md log.txt config.yaml; do [[ -f $run/$f ]] && cp $run/$f $dst/; done
  { echo "run: $run"; echo "status: $st"; echo "wall_s: $(( $(date +%s) - t0 ))"; echo "error kind: $kind, sigma_p: $sig m, map matched, seeds 1 4 7"; } > $dst/run.txt
  say "e2 $tag status $st"
  git add $dst && git -c user.name="Anaga Victor" -c user.email="anagavc@gmail.com" \
    commit -q -m "Round 4 results: $tag" -- $dst || say "commit $tag failed"
  [[ $st -eq 0 ]] && touch $root/.done
done
say "round4 map matching finished"
