#!/usr/bin/env bash
# MIT License
# Copyright (c) 2026 Nikhil Sunder
#
# Run the numbered notebooks in order, each in a fresh kernel, stopping at the
# first failure.
#
# Usage:
#   scripts/run_notebooks.sh            # all notebooks
#   scripts/run_notebooks.sh 07         # 07 onward
#   scripts/run_notebooks.sh 07 09      # 07 through 09

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NB_DIR="$REPO_ROOT/notebooks"
LOG_DIR="$NB_DIR/logs"
FROM="${1:-0}"
TO="${2:-99}"

command -v jupyter >/dev/null 2>&1 || { echo "jupyter not found on PATH; activate the env first" >&2; exit 1; }

mkdir -p "$LOG_DIR"
cd "$NB_DIR"

ran=0
total_start=$SECONDS

for nb in [0-9][0-9]_*.ipynb; do
    [ -e "$nb" ] || { echo "no NN_*.ipynb notebooks in $NB_DIR" >&2; exit 1; }

    num="${nb%%_*}"
    # 10# forces base 10 so 08 and 09 are not read as invalid octal.
    if (( 10#$num < 10#$FROM || 10#$num > 10#$TO )); then
        continue
    fi

    log="$LOG_DIR/${nb%.ipynb}.log"
    printf '[%s] %s ... ' "$(date +%H:%M:%S)" "$nb"
    start=$SECONDS

    if jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 \
        "$nb" >"$log" 2>&1; then
        printf 'ok (%ds)\n' "$(( SECONDS - start ))"
        ran=$(( ran + 1 ))
    else
        printf 'FAILED (%ds)\n' "$(( SECONDS - start ))"
        echo "---- last 40 lines of $log ----" >&2
        tail -n 40 "$log" >&2
        exit 1
    fi
done

echo "done: $ran notebook(s) in $(( SECONDS - total_start ))s"