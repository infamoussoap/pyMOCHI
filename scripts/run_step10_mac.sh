#!/usr/bin/env bash
# Step 10 on the laptop, at most 8 processes at once.  Safe to repeat: finished chains are skipped.
#   nohup caffeinate -is bash scripts/run_step10_mac.sh > run10.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
echo "start $(date -u) | $(shasum -a 256 fast/zeitlin_fast_da.Darwin)"
for N in 104 112 88; do
  echo "== N = $N sampling $(date -u)"; "$PY" -u python/step10_field15.py run --N $N --workers 8
  "$PY" python/step10_field15.py analyze --N $N --workers 8 | tee results/step10/analysis_N$N.txt
done
"$PY" python/step10_field15.py summary | tee results/step10/summary.txt
echo "STEP 10 DONE $(date -u)"
