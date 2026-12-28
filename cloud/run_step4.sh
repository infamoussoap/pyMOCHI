#!/usr/bin/env bash
# All of step 4 (N = 128).  Safe to repeat: finished jobs are skipped.   PRICE = the machine's price in dollars per hour.
#   PRICE=2.53 SHUTDOWN=1 nohup bash cloud/run_step4.sh > run4.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PRICE:?set PRICE to the hourly price of this machine}"
SHUTDOWN=${SHUTDOWN:-0}
BUDGET=${BUDGET:-50}
WORKERS=${WORKERS:-$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)}
export ZEITLIN_MC="$PWD/fast/zeitlin_fast.$(uname -s)"
trap '[ "$SHUTDOWN" = 1 ] && sudo shutdown -h +5 || true' EXIT      # also after a failure, so an idle machine never keeps billing
[ -s results/step4/PREDICTION.txt ] || { echo "STOP: results/step4/PREDICTION.txt is missing. The prediction must be written before these runs."; exit 1; }
[ -x "$ZEITLIN_MC" ] || { echo "STOP: build fast/ first"; exit 1; }
echo "start $(date -u) | $WORKERS workers | $(sha256sum "$ZEITLIN_MC")"
python3 -u python/n128.py pilot --price "$PRICE" --budget "$BUDGET" --workers "$WORKERS"      # stops here if the projection is over BUDGET
python3 -u python/n128.py run --workers "$WORKERS"
