#!/usr/bin/env bash
# All of step 8 (equilibrium at N = 256).  Safe to repeat: finished chains are skipped.
#   PRICE = the machine's price in dollars per hour, BUDGET = the total James agreed to.
#   PRICE=... BUDGET=... SHUTDOWN=1 nohup bash cloud/run_step8.sh > run8.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PRICE:?set PRICE to the hourly price of this machine}" "${BUDGET:?set BUDGET to the total James agreed to}"
SHUTDOWN=${SHUTDOWN:-0}
WORKERS=${WORKERS:-$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)}
export ZEITLIN_DA="$PWD/fast/zeitlin_fast_da.$(uname -s)" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
trap '[ "$SHUTDOWN" = 1 ] && sudo shutdown -h +5 || true' EXIT      # also after a failure, so an idle machine never keeps billing
[ -x "$ZEITLIN_DA" ] || { echo "STOP: build fast/ first"; exit 1; }
sha256sum --quiet -c cloud/step8_inputs.sha256 || { echo "STOP: a file is not the version that was tested"; exit 1; }
echo "start $(date -u) | $WORKERS workers | $(sha256sum "$ZEITLIN_DA")"
python3 -u python/step8_sampler.py pilot --price "$PRICE" --budget "$BUDGET" --workers "$WORKERS"      # stops here if the projection is over BUDGET
python3 -u python/step8_sampler.py run --workers "$WORKERS"
python3 -u python/step8_sampler.py check      # no kurtosis here: the analysis waits for the predictions
echo "STEP 8 DONE $(date -u)"
