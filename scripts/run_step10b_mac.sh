#!/usr/bin/env bash
# Step 10, addition: field 15 at N = 72 and 80, after run_step10_mac.sh has finished.  Safe to repeat.
#   nohup caffeinate -is bash scripts/run_step10b_mac.sh > run10b.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
until grep -q "STEP 10 DONE" run10.log; do sleep 20; done
for N in 72 80; do
  echo "== N = $N sampling $(date -u)"; "$PY" -u python/step10b_field15.py run --N $N --workers 8
  "$PY" python/step10b_field15.py analyze --N $N --workers 8 | tee results/step10/analysis_N$N.txt
done
"$PY" python/step10b_field15.py summary | tee results/step10/summary_N72_N80.txt
echo "STEP 10B DONE $(date -u)"
