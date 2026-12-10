#!/usr/bin/env bash
# Fleet-size data and experiments (JTIT reviewer comment 5); one step per call, called by
# fleet_queue.sh (which keeps done-markers and retries). Steps:
#   hz N S          horizon dataset (Source A, as datasets-v3)  -> datasets-fleetN/hz/scenA-seedS.parquet
#   twin N S TAG    TAG = clean | S1-offset25 | S2-drag1: Kalman queries, ray tracing, attach
#                   (--reported-positions) via lib.sh one()      -> datasets-fleetN/TAG/scenA-seedS.parquet
#   e2 N            E2 e2-outage-mondrian on the clean seeds     -> runs-jtit/round2/fleetN/
#   e6r2 N          e6r2 on clean, S1-offset25, S2-drag1 (s3, s4 off)
#   rb N            per-cell DL RB use summary                   -> runs-jtit/round2/fleetN/rbstats.json
#   clean-partial STEP...   remove the partial outputs of a failed step (used before a retry)
set -euo pipefail
step=$1; N=$2
WT=<work>/paper1-jtit-wt
source <work>/runs-scenario-a/datasets-jtit/env.sh   # SCENE
source $WT/.venv/bin/activate
export PATH=<work>/runs-scenario-a/datasets-jtit/bin:$PATH  # Sionna shim first
export FM=<work>/runs-scenario-a
export FM_CSV="\$FM/fleet$N/seed\$s/scenA-seed\$s-flowmonitor-*.csv"
export OUT=$FM/datasets-fleet$N HZ=$FM/datasets-fleet$N/hz
RES=<work>/runs-jtit/round2/fleet$N
SEEDS="1 4 7"
cd $WT
source scripts/sweeps/lib.sh

case "$step" in
  hz)
    s=$3; mkdir -p "$HZ"
    python scripts/data/build_source_a.py --flowmonitor "$(fm_csv "$s")" \
      --sionna-log "$FM/fleet$N/seed$s/scenA-seed$s-sionna_log.csv" \
      --run-id "scenA-seed$s" --out "$HZ/scenA-seed$s.parquet"
    ;;
  twin)
    s=$3; tag=$4
    case "$tag" in
      clean) one clean "$s" ;;
      S1-offset25) one S1-offset25 "$s" --only-test --attack offset --attack-magnitude 25 ;;
      S2-drag1) one S2-drag1 "$s" --only-test --attack drag --attack-speed 1.0 ;;
      *) echo "unknown twin tag $tag" >&2; exit 2 ;;
    esac
    ;;
  e2)
    mkdir -p "$RES"
    python -m qostwin.run --experiment e2 --config e2-outage-mondrian --out-root "$RES" \
      --data $(for s in $SEEDS; do echo "$OUT/clean/scenA-seed$s.parquet"; done)
    ;;
  e6r2)
    mkdir -p "$RES"
    args=()
    for tag in S1-offset25 S2-drag1; do
      args+=(--attack "$tag" $(for s in $SEEDS; do echo "$OUT/$tag/scenA-seed$s.parquet"; done))
    done
    python -m qostwin.run --experiment e6r2 --out-root "$RES" \
      --data $(for s in $SEEDS; do echo "$OUT/clean/scenA-seed$s.parquet"; done) \
      --set s3='{}' s4='{}' "${args[@]}"
    ;;
  rb)
    mkdir -p "$RES"
    python - "$FM" "$N" "$RES/rbstats.json" <<'EOF'
import glob, json, sys
import pandas as pd
fm, n, out = sys.argv[1], sys.argv[2], sys.argv[3]
res = {}
for f in sorted(glob.glob(f"{fm}/fleet{n}/seed*/*rbstats.csv")):
    d = pd.read_csv(f)
    res[f.split("/")[-2]] = {f"cell{k}": {"mean": float(v.mean()), "p95": float(v.quantile(0.95)),
                                          "max": float(v.max())}
                             for k, v in d.groupby("CellId")["DlRbUtil"]}
with open(out + ".tmp", "w") as fh:
    json.dump(res, fh, indent=1)
import os; os.replace(out + ".tmp", out)
print(json.dumps(res, indent=1))
EOF
    ;;
  clean-partial)
    # args after N: the failed step and its arguments
    what=$3
    case "$what" in
      hz) rm -f "$HZ/scenA-seed$4.parquet" ;;
      twin) d="$OUT/$5"; rm -f "$d/scenA-seed$4.parquet" "$d/q-seed$4.parquet" \
              "$d/q-seed$4_attack.parquet" "$d/log-seed$4.parquet" ;;
      rb) rm -f "$RES/rbstats.json" "$RES/rbstats.json.tmp" ;;
    esac
    ;;
  *) echo "usage: $0 hz|twin|e2|e6r2|rb|clean-partial N ..." >&2; exit 1 ;;
esac
