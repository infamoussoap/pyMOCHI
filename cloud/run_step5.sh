#!/usr/bin/env bash
# All of step 5 (longer family B flows).  Safe to repeat: finished jobs are skipped.   PRICE = the machine's price in dollars per hour.
#   PRICE=0.68 SHUTDOWN=1 nohup bash cloud/run_step5.sh > run5.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PRICE:?set PRICE to the hourly price of this machine}"
SHUTDOWN=${SHUTDOWN:-0}
BUDGET=${BUDGET:-5}
WORKERS=${WORKERS:-$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)}
export ZEITLIN_MC="$PWD/fast/zeitlin_fast.$(uname -s)" OPENBLAS_NUM_THREADS=1
trap '[ "$SHUTDOWN" = 1 ] && sudo shutdown -h +5 || true' EXIT      # also after a failure, so an idle machine never keeps billing
[ -x "$ZEITLIN_MC" ] || { echo "STOP: build fast/ first"; exit 1; }
sha256sum --quiet -c cloud/step5_inputs.sha256 || { echo "STOP: the restart files are not the ones from step 3"; exit 1; }
echo "start $(date -u) | $WORKERS workers | restart files match | $(sha256sum "$ZEITLIN_MC")"
python3 -u python/step5_vortices.py pilot --price "$PRICE" --budget "$BUDGET" --workers "$WORKERS"      # stops here if the projection is over BUDGET
python3 -u python/step5_vortices.py run --workers "$WORKERS"
