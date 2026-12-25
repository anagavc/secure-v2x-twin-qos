#!/bin/bash
# Item 10: rerun of the antenna sanity check (first 15 s of seed 1), outputs kept in runs-jtit/audit-a10.
# The twin is retraced with the current twin_raytrace.py, isotropic (the reference setting) and
# with the TR 38.901 sector pattern; a10_antenna_rerun.py compares them with the stored logs.
set -euo pipefail
source <work>/runs-jtit/round2/env-round2.sh
cd <work>/paper1-jtit-wt
D=<work>/runs-jtit/audit-a10; mkdir -p $D
Q=$OUT/mismatch-antenna/q-seed1.parquet
python scripts/data/twin_raytrace.py --queries $Q --scene $SCENE --max-seconds 15 --out $D/iso-seed1.parquet 2>&1 | tail -2
python scripts/data/twin_raytrace.py --queries $Q --scene $SCENE --max-seconds 15 --tx-pattern tr38901 --out $D/tr38901-seed1.parquet 2>&1 | tail -2
cd scripts/audit && python a10_antenna_rerun.py
