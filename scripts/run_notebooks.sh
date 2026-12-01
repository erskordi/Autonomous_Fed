#!/usr/bin/env bash
# MIT License
# Copyright (c) 2026 Nikhil Sunder
#
# Run the numbered notebooks in order, each in a fresh kernel, stopping at the
# first failure. Starts the run monitor (scripts/watch_exhibits.py) if it is
# not already serving, and records every step in notebooks/logs/run_events.tsv.
#
# Usage:
#   scripts/run_notebooks.sh            # all notebooks
#   scripts/run_notebooks.sh 07         # 07 onward
#   scripts/run_notebooks.sh 07 09      # 07 through 09
#
# Environment:
#   AUTOFED_WATCH=0         do not start the monitor
#   AUTOFED_WATCH_PORT=N    monitor port (default 8765)
#   PYTHON=/path/to/python  interpreter for the monitor (default: python)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NB_DIR="$REPO_ROOT/notebooks"
LOG_DIR="$NB_DIR/logs"
EVENTS="$LOG_DIR/run_events.tsv"
FROM="${1:-0}"
TO="${2:-99}"
PORT="${AUTOFED_WATCH_PORT:-8765}"
RUN_ID="$(date +%Y%m%d-%H%M%S)"

command -v jupyter >/dev/null 2>&1 || { echo "jupyter not found on PATH; activate the env first" >&2; exit 1; }

mkdir -p "$LOG_DIR"
cd "$NB_DIR"

# One event per line: epoch, run id, kind, notebook, value.
emit() { printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$RUN_ID" "$1" "${2:-}" "${3:-}" >>"$EVENTS"; }

selected=()
for nb in [0-9][0-9]_*.ipynb; do
    [ -e "$nb" ] || { echo "no NN_*.ipynb notebooks in $NB_DIR" >&2; exit 1; }
    num="${nb%%_*}"
    # 10# forces base 10 so 08 and 09 are not read as invalid octal.
    if (( 10#$num >= 10#$FROM && 10#$num <= 10#$TO )); then
        selected+=("$nb")
    fi
done
[ "${#selected[@]}" -gt 0 ] || { echo "no notebooks between $FROM and $TO" >&2; exit 1; }

emit begin "" "$$"
for nb in "${selected[@]}"; do emit plan "$nb"; done
trap 'emit end "" aborted; echo; echo "aborted" >&2; exit 130' INT TERM

if [ "${AUTOFED_WATCH:-1}" != "0" ]; then
    if ! curl -fs -m 1 "http://127.0.0.1:$PORT/api/ping" >/dev/null 2>&1; then
        nohup "${PYTHON:-python}" "$REPO_ROOT/scripts/watch_exhibits.py" --port "$PORT" \
            >"$LOG_DIR/monitor.log" 2>&1 &
        disown
    fi
    echo "monitor: http://127.0.0.1:$PORT/"
fi

ran=0
total_start=$SECONDS

for nb in "${selected[@]}"; do
    log="$LOG_DIR/${nb%.ipynb}.log"
    printf '[%s] %s ... ' "$(date +%H:%M:%S)" "$nb"
    start=$SECONDS
    emit start "$nb"

    # --debug makes nbconvert log each cell as it starts; the monitor reads that for cell progress.
    if jupyter nbconvert --to notebook --execute --inplace --debug \
        --ExecutePreprocessor.timeout=-1 \
        "$nb" >"$log" 2>&1; then
        emit ok "$nb" "$(( SECONDS - start ))"
        printf 'ok (%ds)\n' "$(( SECONDS - start ))"
        ran=$(( ran + 1 ))
    else
        emit fail "$nb" "$(( SECONDS - start ))"
        emit end "" failed
        printf 'FAILED (%ds)\n' "$(( SECONDS - start ))"
        echo "---- last 40 lines of $log ----" >&2
        tail -n 40 "$log" >&2
        exit 1
    fi
done

emit end "" ok
echo "done: $ran notebook(s) in $(( SECONDS - total_start ))s"
