#!/bin/bash
# Round 3: realistic positioning. E2 (seeds 1, 4, 7) with urban-GNSS-like errors and with a
# GNSS + odometry fused track (qostwin.sim.noise kinds gnss, gnss_odo), then the other error
# kinds at 2 m. Resumable: finished data files are skipped by one(), finished E2 runs by .done.
# Results (small files only) go to results-jtit/round3/<tag>/, committed as the owner.
#   caffeinate -i bash scripts/sweeps/round3_positioning.sh
set -uo pipefail
source <work>/runs-jtit/round2/env-round2.sh
cd <work>/paper1-jtit-wt
here=scripts/sweeps
source $here/lib.sh
R3=<work>/runs-jtit/round3; mkdir -p $R3/logs
LOG=$R3/round3.log
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
SETTINGS=${SETTINGS:-"gnss-3m:gnss:3 gnss-5m:gnss:5 gnssodo-3m:gnss_odo:3 gnssodo-5m:gnss_odo:5 err-bias-2m:bias:2 err-ar1-2m:ar1:2 err-student-2m:student:2"}
commit() {  # tag
  git add results-jtit/round3/$1 && git -c user.name="Anaga Victor" -c user.email="anagavc@gmail.com" \
    commit -q -m "Round 3 results: $1" -- results-jtit/round3/$1 || say "commit $1 failed"
  for i in 1 2 3 4; do git pull -q --rebase origin m7-security && git push -q origin m7-security && break; sleep $((i*15)); done
}
for cfg in $SETTINGS; do
  IFS=: read -r tag kind sig <<<"$cfg"
  root=$R3/$tag
  [[ -f $root/.done ]] && { say "skip $tag (done)"; continue; }
  say "data $tag ($kind, $sig m)"
  for s in 1 4 7; do
    one "$tag" "$s" --sigma-p "$sig" --error-kind "$kind" >> $R3/logs/data-$tag.log 2>&1 \
      || { say "data $tag seed $s FAILED"; continue 2; }
  done
  say "e2 $tag"; t0=$(date +%s); mkdir -p $root
  python -m qostwin.run --seed 0 --out-root $root --experiment e2 \
    --data $OUT/$tag/scenA-seed{1,4,7}.parquet > $R3/logs/e2-$tag.log 2>&1; st=$?
  run=$(ls -td $root/*/*/ 2>/dev/null | head -1)
  dst=results-jtit/round3/$tag; mkdir -p $dst
  [[ -n $run ]] && for f in metrics.json table.md log.txt config.yaml; do [[ -f $run/$f ]] && cp $run/$f $dst/; done
  { echo "run: $run"; echo "status: $st"; echo "wall_s: $(( $(date +%s) - t0 ))"; echo "error kind: $kind, sigma_p: $sig m, seeds 1 4 7"; } > $dst/run.txt
  say "e2 $tag status $st"
  commit $tag
  [[ $st -eq 0 ]] && touch $root/.done
done
say "round3 positioning finished"
