#!/usr/bin/env bash
# All of step 6 on the laptop, set WORKERS to limit concurrency.  Safe to repeat: finished jobs are skipped.
#   nohup caffeinate -is bash scripts/run_step6_mac.sh > run6.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
WORKERS=${WORKERS:-8}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$PY" -c 'import numpy, flint'
mkdir -p results/step6
echo "start $(date -u) | $(shasum -a 256 fast/zeitlin_fast_dump.Darwin)"
echo "== step 1, sampling $(date -u)"; "$PY" -u python/step6_sampler.py run --workers "$WORKERS"
echo "== step 2, theory $(date -u)";   "$PY" -u python/step6_theory.py run --workers "$WORKERS"
echo "== analysis $(date -u)"
"$PY" python/step6_sampler.py analyze --workers "$WORKERS" > results/step6/analysis_sampler.txt
"$PY" python/step6_theory.py analyze > results/step6/analysis_theory.txt
echo "STEP 6 DONE $(date -u)"
