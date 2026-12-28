#!/usr/bin/env bash
# Step 9 on the laptop: entropy climbs, theory only.  Safe to repeat: finished searches are skipped.
#   nohup caffeinate -is bash scripts/run_step9_mac.sh > run9.log 2>&1 &
# Number of searches at once: results/step9/workers.txt (0 to 8), read every few seconds.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$PY" -c 'import numpy, flint'
mkdir -p results/step9
echo "start $(date -u) | $(shasum -a 256 python/step9_climbs.py)"
"$PY" -u python/step9_climbs.py run
echo "STEP 9 CLIMBS DONE $(date -u)"
