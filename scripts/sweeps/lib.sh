# Shared by jtit_revision.sh and round2.sh (bash 3.2 compatible, as on macOS).
# Needs FM, HZ, SCENE, OUT and FM_CSV set by the caller.

# One seed's FlowMonitor CSV. Fails if FM_CSV matches files in more than one folder (a loose
# glob such as seed$s* also matches seed1-highload/, which sorts before seed1/).
fm_csv() {
  local s=$1 files dirs
  files=$(eval "ls -d $FM_CSV" 2>/dev/null) || true
  [ -n "$files" ] || { echo "fm_csv: no file matches $FM_CSV for seed $s" >&2; return 1; }
  dirs=$(printf '%s\n' "$files" | xargs -n1 dirname | sort -u)
  if [ "$(printf '%s\n' "$dirs" | wc -l)" -gt 1 ]; then
    echo "fm_csv: FM_CSV matches several folders for seed $s:" >&2
    printf '  %s\n' $dirs >&2
    return 1
  fi
  printf '%s\n' "$files" | head -1
}

# queries -> ray tracing -> attach; args: tag seed extra-query-args... -- extra-rt-args...
one() {
  local tag=$1 s=$2; shift 2
  local qargs=() rtargs=()
  while [[ $# -gt 0 && $1 != -- ]]; do qargs+=("$1"); shift; done
  [[ $# -gt 0 ]] && shift
  rtargs=("$@")
  local dir="$OUT/$tag"
  if [[ -f "$dir/scenA-seed$s.parquet" ]]; then
    echo "skip $tag seed $s: $dir/scenA-seed$s.parquet exists"
    return 0
  fi
  local fm
  fm=$(fm_csv "$s") || return 1
  mkdir -p "$dir"
  python scripts/data/make_twin_queries.py --flowmonitor "$fm" --run-id "scenA-seed$s" \
    --forecaster kalman --seed "$s" ${qargs[@]+"${qargs[@]}"} --out "$dir/q-seed$s.parquet"
  python scripts/data/twin_raytrace.py --queries "$dir/q-seed$s.parquet" --scene "$SCENE" \
    ${rtargs[@]+"${rtargs[@]}"} --out "$dir/log-seed$s.parquet"
  python scripts/data/attach_twin.py --dataset "$HZ/scenA-seed$s.parquet" \
    --twin-log "$dir/log-seed$s.parquet" --attack-log "$dir/q-seed${s}_attack.parquet" \
    --reported-positions --out "$dir/scenA-seed$s.parquet"
}

