#!/bin/bash
# Re-run the e6r2 gate analysis of the stored round-2 runs with a per-row CRPS dump (M1 only),
# for bootstrap intervals over attack episodes (scripts/audit/a14_crps_episode_cis.py).
# Each block reuses its stored config.yaml (same data, seed, detectors) plus dump_rows and
# gate_only. Runs under nice so other jobs keep priority. Resumable: skips blocks with .done.
# A block named <block>-e6order reuses <block>'s config with every file list in numeric seed order
# (seed1..seed10), the order 07-e6-v2 used; the round-2 glob gave seed1, seed10, seed2, ...
# LightGBM depends on training-row order, so only this order reproduces 07-e6-v2 (see a16).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-$HOME/Documents/phd/runs-jtit/a14}
BLOCKS=${BLOCKS:-"gate-v2 scale fleet10-s147 fleet25 fleet50"}
mkdir -p "$OUT"
for b in $BLOCKS; do
  [ -f "$OUT/$b/.done" ] && continue
  src=$(ls results-jtit/round2/"${b%-e6order}"/e6r2/*/config.yaml | tail -1)
  cdir="$OUT/$b/configs"; mkdir -p "$cdir/experiment"
  { grep -v '^experiment:' "$src"; echo "dump_rows: true"; echo "gate_only: true"; } \
    > "$cdir/experiment/e6r2_dump.yaml"
  if [[ $b == *-e6order ]]; then
    .venv/bin/python scripts/sweeps/seed_order.py "$cdir/experiment/e6r2_dump.yaml"
  fi
  echo "$(date '+%F %T') start $b (from $src)"
  nice -n 15 .venv/bin/python -m qostwin.run --experiment e6r2 --config-dir "$cdir" \
    --config e6r2_dump --out-root "$OUT/$b" > "$OUT/$b/run.log" 2>&1
  touch "$OUT/$b/.done"
  echo "$(date '+%F %T') done $b"
done
