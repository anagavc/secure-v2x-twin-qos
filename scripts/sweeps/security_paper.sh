#!/bin/bash
# New experiments for the security paper (2026-12-22; owner chose N1, N2 + N3 and N5).
#
#   N1  checks at urban GNSS error: S1 (25 m, 10 m) and S2 (1 m/s) with every car's position at
#       3 m and 5 m GNSS error, map matched, seeds 1, 4, 7 (same error draws as round 4)
#   N2  twin-aware attacker: S1 25 m and S2 1 m/s with the direction chosen to match the
#       measured gains (serving cell, or all cells), wardriving database from the other 9 runs
#   N3  multi-cell check D2m (e6n), on every scenario above
#   N5  go/no-go decisions (e6n), on every scenario above
#
# Needs the round-2 environment (FM, HZ, SCENE, OUT, CLEAN, FM_CSV) plus
#   SIONNA_GLOB  pattern of one seed's world Sionna log, e.g. '$FM/seed$s/*sionna*.csv'
#   TWIN_LOGS    folder with the E2 sigma_p = 0 twin logs log-seed<N>.parquet used for $CLEAN
# Blocks (resumable; each finished step leaves a .done marker):
#   bash scripts/sweeps/security_paper.sh n1-data n1 n2-data n23 all
# Small result files go to results-jtit/secpaper/<block>/.
set -uo pipefail
cd "$(dirname "$0")/../.."
: "${FM:?}" "${HZ:?}" "${SCENE:?}" "${OUT:?}" "${CLEAN:?}" "${SIONNA_GLOB:?}" "${TWIN_LOGS:?}"
FM_CSV=${FM_CSV:-'$FM/seed$s/*.csv'}
source scripts/sweeps/lib.sh
PY=${PY:-python}
RES=${RES:-$HOME/Documents/phd/runs-jtit/secpaper}
MC=$OUT/mc  # datasets with the per-cell columns of attach_cells.py
mkdir -p "$RES/logs" "$MC"
LOG=$RES/secpaper.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
SUB=${N1_SEEDS:-"1 4 7"}  # N1 seeds; N1_SEEDS="1 2 ... 10" for the full rerun
N1_SUFFIX=${N1_SUFFIX:-}  # e.g. -s10: results go to n1-gnss-<sig>m<suffix>
ALL="1 2 3 4 5 6 7 8 9 10"
ATTACKS=("S1-offset25:--attack offset --attack-magnitude 25"
  "S1-offset10:--attack offset --attack-magnitude 10"
  "S2-drag1:--attack drag --attack-speed 1.0")

sionna_log() {  # world Sionna log of seed $1 (same one-folder rule as fm_csv)
  local s=$1 f
  f=$(eval "ls -d $SIONNA_GLOB" 2>/dev/null | head -1)
  [ -n "$f" ] || { echo "no Sionna log for seed $s ($SIONNA_GLOB)" >&2; return 1; }
  echo "$f"
}

cells() {  # cells <dataset dir> <twin-log dir or file pattern with $s> <out tag> <seeds>
  local dir=$1 logs=$2 tag=$3 seeds=$4 s
  mkdir -p "$MC/$tag"
  for s in $seeds; do
    [ -f "$MC/$tag/scenA-seed$s.parquet" ] && continue
    $PY scripts/data/attach_cells.py --dataset "$dir/scenA-seed$s.parquet" \
      --twin-log "$(eval echo "$logs")" --sionna-log "$(sionna_log "$s")" \
      --out "$MC/$tag/scenA-seed$s.parquet" || return 1
  done
}

e6n() {  # e6n <block> <clean tag> <seeds> <attack tags...>
  local block=$1 clean=$2 seeds=$3; shift 3
  [ -f "$RES/$block/.done" ] && { say "skip e6n $block (done)"; return 0; }
  local args=() tag s files
  for tag in "$@"; do
    files=(); for s in $seeds; do files+=("$MC/$tag/scenA-seed$s.parquet"); done
    args+=(--attack "$tag" "${files[@]}")
  done
  files=(); for s in $seeds; do files+=("$MC/$clean/scenA-seed$s.parquet"); done
  say "e6n $block: clean $clean, attacks $*"; local t0; t0=$(date +%s)
  mkdir -p "$RES/$block"
  $PY -m qostwin.run --experiment e6n --seed 0 --out-root "$RES/$block" --data "${files[@]}" \
    "${args[@]}" > "$RES/logs/e6n-$block.log" 2>&1; local st=$?
  local run; run=$(ls -td "$RES/$block"/e6n/*/ 2>/dev/null | head -1)
  local dst=results-jtit/secpaper/$block; mkdir -p "$dst"
  [ -n "$run" ] && for f in detection.json records.json log.txt config.yaml; do
    [ -f "$run/$f" ] && cp "$run/$f" "$dst/"; done
  { echo "run: $run"; echo "status: $st"; echo "wall_s: $(( $(date +%s) - t0 ))"; } > "$dst/run.txt"
  say "e6n $block status $st, $(( $(date +%s) - t0 )) s"
  [ $st -eq 0 ] && touch "$RES/$block/.done"
  return $st
}

n1_data() {
  local sig a tag args s
  for sig in 3 5; do
    # Clean map-matched GNSS data for any seed round 4 did not build (round-4 settings).
    for s in $SUB; do
      say "N1 clean data mm-gnss-${sig}m seed $s"
      one "mm-gnss-${sig}m" "$s" --sigma-p "$sig" --error-kind gnss --map-match \
        >> "$RES/logs/data-mm-gnss-${sig}m.log" 2>&1 || { say "N1 clean seed $s FAILED"; return 1; }
    done
    for a in "${ATTACKS[@]}"; do
      tag="mm${sig}-${a%%:*}"; args=${a#*:}
      for s in $SUB; do
        say "N1 data $tag seed $s"
        # shellcheck disable=SC2086
        one "$tag" "$s" --only-test $args --sigma-p "$sig" --error-kind gnss --map-match \
          >> "$RES/logs/data-$tag.log" 2>&1 || { say "N1 data $tag seed $s FAILED"; return 1; }
      done
      cells "$OUT/$tag" "\$OUT/$tag/log-seed\$s.parquet" "$tag" "$SUB" || return 1
    done
    cells "$OUT/mm-gnss-${sig}m" "\$OUT/mm-gnss-${sig}m/log-seed\$s.parquet" "mm-gnss-${sig}m" "$SUB" \
      || return 1
  done
}

n1() {
  for sig in 3 5; do
    e6n "n1-gnss-${sig}m$N1_SUFFIX" "mm-gnss-${sig}m" "$SUB" "mm${sig}-S1-offset25" "mm${sig}-S1-offset10" \
      "mm${sig}-S2-drag1" || return 1
  done
}

n2_data() {
  local mode kind tag args s other db q wd=$OUT/n2-angles/wardriving
  mkdir -p "$wd"
  for s in $ALL; do  # one wardriving file per run, reused as the others' database
    [ -f "$wd/wd-seed$s.parquet" ] && continue
    $PY scripts/data/mimic_angles.py --flowmonitor "$(fm_csv "$s")" --sionna-log "$(sionna_log "$s")" \
      --dump-wardriving "$wd/wd-seed$s.parquet" >> "$RES/logs/wardriving.log" 2>&1 || return 1
  done
  for mode in serving all; do
    for kind in "offset25:--attack offset --attack-magnitude 25" "drag1:--attack drag --attack-speed 1.0"; do
      tag="N2-$mode-${kind%%:*}"; args=${kind#*:}
      mkdir -p "$OUT/n2-angles/$tag"
      for s in $ALL; do
        q="$OUT/n2-angles/$tag/angles-seed$s.parquet"
        if [ ! -f "$q" ]; then
          db=(); for other in $ALL; do
            [ "$other" = "$s" ] && continue
            db+=("$wd/wd-seed$other.parquet")
          done
          say "N2 angles $tag seed $s"
          # shellcheck disable=SC2086
          $PY scripts/data/mimic_angles.py --flowmonitor "$(fm_csv "$s")" \
            --sionna-log "$(sionna_log "$s")" --db "${db[@]}" --run-id "scenA-seed$s" --seed "$s" \
            $args --mode "$mode" --out "$q" >> "$RES/logs/angles-$tag.log" 2>&1 \
            || { say "N2 angles $tag seed $s FAILED"; return 1; }
        fi
        say "N2 data $tag seed $s"
        # shellcheck disable=SC2086
        one "$tag" "$s" --only-test $args --attack-angles "$q" >> "$RES/logs/data-$tag.log" 2>&1 \
          || { say "N2 data $tag seed $s FAILED"; return 1; }
      done
      cells "$OUT/$tag" "\$OUT/$tag/log-seed\$s.parquet" "$tag" "$ALL" || return 1
    done
  done
}

n23() {
  local a
  cells "$CLEAN" "\$TWIN_LOGS/log-seed\$s.parquet" clean "$ALL" || return 1
  for a in "${ATTACKS[@]}"; do
    cells "$OUT/${a%%:*}" "\$OUT/${a%%:*}/log-seed\$s.parquet" "${a%%:*}" "$ALL" || return 1
  done
  e6n n23-exact clean "$ALL" S1-offset25 S1-offset10 S2-drag1 N2-serving-offset25 \
    N2-serving-drag1 N2-all-offset25 N2-all-drag1
}

for block in "$@"; do
  case $block in
    n1-data) n1_data || exit 1 ;;
    n1) n1 || exit 1 ;;
    n2-data) n2_data || exit 1 ;;
    n23) n23 || exit 1 ;;
    all) n1_data && n1 && n2_data && n23 || exit 1 ;;
    *) echo "usage: $0 n1-data|n1|n2-data|n23|all ..." >&2; exit 1 ;;
  esac
done
say "security paper runs finished: $*"
