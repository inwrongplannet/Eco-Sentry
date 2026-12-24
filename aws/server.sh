#!/usr/bin/env bash
# Runs on each server, detached: server.sh <shard i/n>. Cache, short trial, this server's jobs, then power off.
# Power-off only STOPS the instance (its shutdown behaviour is "stop"), so results stay on disk.
# Safe to run again: finished jobs are skipped and interrupted ones resume.
set -uo pipefail
cd "$HOME/ecosentry"
exec >> "${WORK:-$HOME/work}/server.log" 2>&1
PY="$HOME/venv/bin/python"; W="${WORK:-$HOME/work}"; SHARD="$1"; P="$(nproc)"; R="scripts/final_runner.py"
trap 'echo "$(date) exit code $?"; touch "$W/FINISHED"; sudo shutdown -h +60' EXIT   # an hour to copy results
echo "$(date) start shard $SHARD"
rm -f "$W/FINISHED"
sudo shutdown -h +$((60 * ${MAX_HOURS:-24}))   # hard limit; replaced by the +60 above when done
$PY $R cache --work "$W" --shard "$SHARD" --esc50 "$HOME/data/ESC-50" --us8k "$HOME/data/UrbanSound8K" --fsc22 "$HOME/data/FSC22" --parallel "$P" || exit 1
if [ ! -f "$W/PILOT_OK" ]; then
  mkdir -p "$W/pilot"; ln -sfn "$W/clips" "$W/pilot/clips"; ln -sfn "$W/cache" "$W/pilot/cache"
  $PY -u $R run --work "$W/pilot" --job "$($PY $R jobs --work "$W" --shard "$SHARD" | head -1)" --epochs 2 || exit 1   # never reported
  touch "$W/PILOT_OK"
fi
$PY -u $R all --work "$W" --shard "$SHARD" --parallel "$P"
$PY $R check --work "$W" --shard "$SHARD"
