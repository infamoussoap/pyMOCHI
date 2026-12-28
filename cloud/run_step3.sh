#!/usr/bin/env bash
# All of step 3.  Safe to repeat: finished jobs are skipped.   PRICE = the machine's price in dollars per hour.
#   PRICE=2.54 SHUTDOWN=1 nohup bash cloud/run_step3.sh > run3.log 2>&1 &
# To share the work between machines:  ONLY=main  on one and  ONLY=noise,half,B,P,ext64  on the other.  BUDGET = dollars for this machine.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PRICE:?set PRICE to the hourly price of this machine}"
SHUTDOWN=${SHUTDOWN:-0}
ONLY=${ONLY:-main,noise,half,B,P,ext64}
BUDGET=${BUDGET:-40}
WORKERS=${WORKERS:-$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)}
export OPENBLAS_NUM_THREADS=1
trap '[ "$SHUTDOWN" = 1 ] && sudo shutdown -h +5 || true' EXIT      # also after a failure, so an idle machine never keeps billing
echo "start $(date -u) | $WORKERS workers | $ONLY"
python3 -u python/step3_scaling.py pilot --price "$PRICE" --budget "$BUDGET" --only "$ONLY" --workers "$WORKERS"      # stops here if the projection is over BUDGET
status=0
python3 -u python/step3_scaling.py run --only "$ONLY" --workers "$WORKERS" || status=1
python3 python/step3_scaling.py analyze | tee results/step3/analysis.txt
[ "$status" = 0 ] && echo "ALL DONE $(date -u)" || { echo "SOME JOBS FAILED, see above $(date -u)"; exit 1; }
