#!/bin/bash
# Waits until the other equilibrium chains have ended (two empty checks 30 s apart), then runs fields 5-32.
cd "$(dirname "$0")/../.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 ZEITLIN_BAND=$PWD/experiments/bands/zeitlin_fast_blas.Darwin
echo "$(date -u) waiting"
empty=0
while [ $empty -lt 2 ]; do
  if pgrep -x zeitlin_mc.Darwin >/dev/null || pgrep -f laptop_eq96_B.py >/dev/null; then empty=0; else empty=$((empty+1)); fi
  sleep 30
done
echo "$(date -u) starting part 2"
exec nice -n 10 "${PYTHON:-python3}" experiments/bands/band_test.py run --seeds 5-32 --workers 4 > results/bands/run_part2.log 2>&1
