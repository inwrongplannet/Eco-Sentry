#!/usr/bin/env bash
# On a server: train the design ideas for one EXP-5 run, two at a time, then power off. usage: screen.sh <run> [max hours]
set -uo pipefail
cd "$HOME/ecosentry"; export W="${WORK:-$HOME/work}"; exec >> "$W/screen.log" 2>&1
trap 'echo "$(date) exit code $?"; touch "$W/SCREEN_DONE"; sudo shutdown -h +60' EXIT   # an hour to copy results
rm -f "$W/SCREEN_DONE"; mkdir -p "$W/logs"; sudo shutdown -h +$((60 * ${2:-6}))          # hard limit
echo "$(date) start run $1"
one() { for try in 1 2; do
    "$HOME/venv/bin/python" -u scripts/screen_improvements.py run --work "$W" --job "$1" >> "$W/logs/screen_${1/\//_}.log" 2>&1 && { echo "$(date) finished $1"; return 0; }
    echo "$(date) FAILED $1 (attempt $try)"; done; return 1; }
export -f one
printf "%s/run_$1\n" ${IDEAS:-all_three graded memory peak} | xargs -P 2 -I{} bash -c 'one {}'
