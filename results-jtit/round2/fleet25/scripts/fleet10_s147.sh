#!/bin/zsh
# Seed-matched 10-car reference for the fleet results: E2 (e2-outage-mondrian) and e6r2 (s3, s4 off)
# on the existing 10-car datasets, seeds 1, 4, 7 only. Starts after the fleet queue has finished.
# Done-markers in fleet-done/ (f10-e2, f10-e6r2); safe to rerun.
R=<work>/runs-scenario-a; DONE=$R/fleet-done; L=$R/fleet_queue.log
RES=<work>/runs-jtit/round2/fleet10-s147; DJ=$R/datasets-jtit
until [[ -f $DONE/ALL ]]; do sleep 120; done
source $DJ/env.sh; source <work>/paper1-jtit-wt/.venv/bin/activate
export PATH=$DJ/bin:$PATH; cd <work>/paper1-jtit-wt; mkdir -p $RES
S="1 4 7"; cl=(); for s in ${=S}; do cl+=($DJ/clean/scenA-seed$s.parquet); done
run() {  # name cmd...
  local name=$1; shift; [[ -f $DONE/$name ]] && return 0
  local a; for a in 1 2 3; do
    echo "$(date '+%F %T') $name attempt $a start" >> $L; touch $DONE/.start-$name
    if "$@" > $R/fleet-logs/$name.a$a.out 2>&1; then touch $DONE/$name; echo "$(date '+%F %T') $name done" >> $L; return 0; fi
    echo "$(date '+%F %T') $name attempt $a FAILED" >> $L; mkdir -p $RES/_failed
    find $RES -mindepth 2 -maxdepth 2 -type d -newer $DONE/.start-$name ! -path "*/_failed/*" -exec mv {} $RES/_failed/ \;
  done; return 1
}
att=(); for t in S1-offset25 S2-drag1; do att+=(--attack $t); for s in ${=S}; do att+=($DJ/$t/scenA-seed$s.parquet); done; done
run f10-e2 python -m qostwin.run --experiment e2 --config e2-outage-mondrian --out-root $RES --data $cl || exit 1
run f10-e6r2 python -m qostwin.run --experiment e6r2 --out-root $RES --data $cl --set "s3={}" "s4={}" $att || exit 1
echo "$(date '+%F %T') fleet10-s147 all done" >> $L
