#!/usr/bin/env bash
# Step 12, harmonic cutoff, after run_step11_mac.sh has finished.  Safe to repeat: finished searches are skipped.
#   nohup caffeinate -is bash scripts/run_step12_mac.sh > run12.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
until grep -q "STEP 11 DONE" run11.log; do sleep 20; done
echo "== cutoff $(date -u)"; "$PY" -u python/step12_cutoff.py run --workers 8 --big 2
"$PY" python/step12_cutoff.py report | tee results/step12/report.txt
echo "STEP 12 DONE $(date -u)"
