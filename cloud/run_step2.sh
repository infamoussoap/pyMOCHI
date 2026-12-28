#!/usr/bin/env bash
# Everything for step 2 at N = 32 and 64.  Safe to repeat: finished jobs are skipped.
#   nohup bash cloud/run_step2.sh > run.log 2>&1 &
# Settings (environment variables): SEEDS=1-32  T=20000  TRAJ=3000  OUT=results/step2_gcp  WORKERS=<physical cores>  SHUTDOWN=0
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-1-32}; T=${T:-20000}; TRAJ=${TRAJ:-3000}; OUT=${OUT:-results/step2_gcp}; SHUTDOWN=${SHUTDOWN:-0}
WORKERS=${WORKERS:-$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)}
export OPENBLAS_NUM_THREADS=1
echo "start $(date -u) | fields $SEEDS | T $T | $WORKERS workers | $OUT"
go() { python3 -u python/step2_relaxation.py run --seeds "$SEEDS" --T "$T" --traj "$TRAJ" --workers "$WORKERS" --out "$OUT" "$@"; }
go --N 64 --dt 0.025                  # the decisive runs come first
go --N 32 --dt 0.05
go --N 64 --dt 0.0125 --tag half      # time-step check
go --N 32 --dt 0.025 --tag half
if [ -f "$OUT/N64_seed8_eq1_final.bin" ]; then  # the comparison that was fixed in advance
  python3 python/step2_relaxation.py analyze --seeds 1-8 --out "$OUT" > "$OUT/analysis_fields_1-8.txt"
fi
python3 python/step2_relaxation.py analyze --seeds "$SEEDS" --out "$OUT" > "$OUT/analysis_all_fields.txt"
echo "ALL DONE $(date -u)"
if [ "$SHUTDOWN" = 1 ]; then sudo shutdown -h +5; fi
