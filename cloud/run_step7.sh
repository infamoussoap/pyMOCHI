#!/usr/bin/env bash
# All of step 7 (equilibrium at N = 128).  Safe to repeat: finished chains are skipped.   PRICE = the machine's price in dollars per hour.
#   PRICE=0.68 SHUTDOWN=1 nohup bash cloud/run_step7.sh > run7.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PRICE:?set PRICE to the hourly price of this machine}"
SHUTDOWN=${SHUTDOWN:-0}
BUDGET=${BUDGET:-5}
WORKERS=${WORKERS:-$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)}
export ZEITLIN_DUMP="$PWD/fast/zeitlin_fast_dump.$(uname -s)" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
trap '[ "$SHUTDOWN" = 1 ] && sudo shutdown -h +5 || true' EXIT      # also after a failure, so an idle machine never keeps billing
[ -x "$ZEITLIN_DUMP" ] || { echo "STOP: build fast/ first"; exit 1; }
sha256sum --quiet -c cloud/step7_inputs.sha256 || { echo "STOP: a file is not the version that was tested"; exit 1; }
echo "start $(date -u) | $WORKERS workers | $(sha256sum "$ZEITLIN_DUMP")"
python3 -u python/step7_sampler.py pilot --price "$PRICE" --budget "$BUDGET" --workers "$WORKERS"      # stops here if the projection is over BUDGET
python3 -u python/step7_sampler.py run --workers "$WORKERS"
python3 -u python/step7_sampler.py analyze --workers "$WORKERS" > results/step7/analysis.txt
echo "STEP 7 DONE $(date -u)"
