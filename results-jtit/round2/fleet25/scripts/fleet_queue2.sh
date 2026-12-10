#!/bin/zsh
# Fleet-size queue (JTIT reviewer comment 5), resumable. Safe to start at any time, any number of
# times: a lock lets only one copy run, every step writes a done-marker only after it exits 0,
# and finished steps are skipped. A failed step is cleaned up and retried up to 2 times.
# No battery gating: run under `caffeinate -i` (the LaunchAgent does); sleep only suspends it.
#   start:  caffeinate -i <work>/runs-scenario-a/fleet_queue2.sh
#   status: cat runs-scenario-a/fleet_queue.log ; ls runs-scenario-a/fleet-done/
R=<work>/runs-scenario-a
L=$R/fleet_queue.log
DONE=$R/fleet-done
LOCK=$R/fleet-queue.lock
RES=<work>/runs-jtit/round2
mkdir -p $DONE
log() { echo "$(date '+%F %T') $*" >> $L; }

remove_agent() {  # the login item is only needed until the fleet queue is finished
  launchctl bootout gui/$(id -u)/local.phd.fleet-queue 2>/dev/null
  rm -f ~/Library/LaunchAgents/local.phd.fleet-queue.plist
}
[[ -f $DONE/ALL ]] && { remove_agent; exit 0; }
if ! mkdir $LOCK 2>/dev/null; then
  if kill -0 $(cat $LOCK/pid 2>/dev/null) 2>/dev/null; then exit 0; fi  # another queue is running
  rm -rf $LOCK; mkdir $LOCK || exit 1                                    # stale lock
fi
echo $$ > $LOCK/pid
trap 'rm -rf $LOCK' EXIT
trap 'exit 1' INT TERM HUP
log "queue start (pid $$)"

kill_8103() {  # leftover ns-3 / Sionna processes of a broken world run
  pkill -f "ns3-dev-pilot-sionna-example" 2>/dev/null
  pkill -f "sionna_server_script.py" 2>/dev/null
  pkill -f "run_scenario_a.sh" 2>/dev/null
  sleep 5
  for p in $(lsof -nP -t -i UDP:8103 2>/dev/null); do kill $p 2>/dev/null; done
}

world_ok() { grep -q "NS3_DONE.*status=0" $R/fleet$1/seed$2/timing.txt 2>/dev/null && grep -q SERVER_DONE $R/fleet$1/seed$2/timing.txt; }

# step NAME CLEANUP-CMD -- CMD...   (marker $DONE/NAME; up to 3 attempts)
step() {
  local name=$1 cleanup=$2; shift 3
  [[ -f $DONE/$name ]] && return 0
  local a
  for a in 1 2 3; do
    log "$name attempt $a start"
    touch $DONE/.start-$name
    if "$@" > $R/fleet-logs/$name.a$a.out 2>&1; then
      touch $DONE/$name; log "$name done"; return 0
    fi
    log "$name attempt $a FAILED (see fleet-logs/$name.a$a.out)"
    eval "$cleanup"
  done
  log "$name gave up after 3 attempts; queue stops"; exit 1
}
mkdir -p $R/fleet-logs

typeset -A GC; GC[25]=5,10,3,2,3,2; GC[50]=10,20,5,5,5,5
world() {  # N S
  local n=$1 s=$2 out=$R/fleet$1/seed$2
  while pgrep -f "run_scenario_a.sh" >/dev/null; do sleep 30; done  # a run already in progress (e.g. from the old queue)
  world_ok $n $s && return 0
  [[ -e $out ]] && mv $out $out.failed-$(date +%Y%m%d-%H%M%S)
  NUM_CARS=$n OUT_DIR=$out NS3RT_BATCH_LOC=1 NS3_EXTRA_ARGS="--groupCounts=${GC[$n]} --rbStats=1" \
    $R/run_scenario_a.sh $s
  world_ok $n $s
}
world_cleanup='kill_8103'
fd() { bash $R/fleet_data.sh "$@"; }
exp_cleanup() {  # move run folders made by the failed attempt out of the way
  local n=$1 name=$2
  mkdir -p $RES/fleet$n/_failed
  find $RES/fleet$n -mindepth 2 -maxdepth 2 -type d -newer $DONE/.start-$name ! -path "*/_failed/*" \
    -exec mv {} $RES/fleet$n/_failed/ \; 2>/dev/null
}

for s in 1 4 7; do for n in 25 50; do
  step world-$n-s$s "$world_cleanup" -- world $n $s
done; done
for n in 25 50; do
  for s in 1 4 7; do
    step hz-$n-s$s "fd clean-partial $n hz $s" -- fd hz $n $s
    for tag in clean S1-offset25 S2-drag1; do
      step twin-$n-s$s-$tag "fd clean-partial $n twin $s $tag" -- fd twin $n $s $tag
    done
  done
  step e2-$n "exp_cleanup $n e2-$n" -- fd e2 $n
  step e6r2-$n "exp_cleanup $n e6r2-$n" -- fd e6r2 $n
  step rb-$n "fd clean-partial $n rb" -- fd rb $n
  touch $DONE/FLEET$n; log "fleet$n all done"
done
touch $DONE/ALL; log "queue done; removing LaunchAgent local.phd.fleet-queue"
remove_agent
