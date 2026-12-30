#!/usr/bin/env bash
# On a dedicated Linux VM, opt in to poweroff with SHUTDOWN=1.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $(uname -s) != Linux || $# != 3 || $1 != gs://*/* ]]; then
    echo "Usage on Linux: bash cloud/run_experiment.sh gs://BUCKET/RUN WORKERS MAX_HOURS" >&2
    exit 2
fi

if [[ ! $2 =~ ^[1-9][0-9]*$ || ! $3 =~ ^[0-9]+([.][0-9]+)?$ || ! $3 =~ [1-9] ]]; then
    echo 'Supply a positive worker count and a positive time limit in hours.' >&2
    exit 2
fi

if [[ ${SHUTDOWN:-0} == 1 ]]; then
    sudo -n -l /sbin/shutdown -h now >/dev/null
    trap 'sudo -n /sbin/shutdown -h now' EXIT
fi

exec_python=${PYTHON:-python3}
"$exec_python" -u python/experiment.py worker "$1" --workers "$2" --max-hours "$3"
