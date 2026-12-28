#!/usr/bin/env bash
# Step 14, vortex field 2 at N = 224 from both states.  Safe to repeat: finished chains are skipped.
#   nohup caffeinate -is bash scripts/run_step14_mac.sh > run14.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
echo "== sampling $(date -u)"; "$PY" -u python/step14_field2.py run --workers 8
"$PY" python/step14_field2.py analyze --workers 8 | tee results/step14/analysis.txt
echo "STEP 14 DONE $(date -u)"
