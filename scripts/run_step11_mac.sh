#!/usr/bin/env bash
# Step 11, vortex field 2, after run_step10b_mac.sh has finished.  Safe to repeat: finished searches and chains are skipped.
#   nohup caffeinate -is bash scripts/run_step11_mac.sh > run11.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
until grep -q "STEP 10B DONE" run10b.log; do sleep 20; done
echo "== climbs $(date -u)"; "$PY" -u python/step11_field2.py climb --workers 8
"$PY" python/step11_field2.py peaks | tee results/step11/peaks.txt
echo "== sampling $(date -u)"; "$PY" -u python/step11_field2.py run --workers 8
"$PY" python/step11_field2.py analyze --workers 8 | tee results/step11/analysis.txt
echo "STEP 11 DONE $(date -u)"
