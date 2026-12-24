#!/usr/bin/env bash
# One pass: pull finished results and logs from every server, then rebuild the reports.
# usage: sync.sh <work> <servers.txt> <python>;  exit 0 = all servers finished, 1 = still running, 2 = problem
set -uo pipefail
W="$1"; HERE="$(cd "$(dirname "$0")/.." && pwd)"; SSH="ssh -i $HOME/.ssh/ecosentry-rerun -o ConnectTimeout=20 -o ServerAliveInterval=30"
n=0; fin=0; bad=0
while read -r id ip _ <&3; do
  n=$((n + 1)); mkdir -p "$W/servers/$n"
  rsync -a -e "$SSH" --exclude 'checkpoint*' --exclude '*.tmp' "ubuntu@${ip}:${REMOTE:-work}/runs" "$W/" 2>/dev/null
  rsync -a -e "$SSH" --include '/*.log' --include '/progress.json' --include '/FINISHED' --include '/package_versions.txt' --include '/logs/***' --exclude '*' "ubuntu@${ip}:${REMOTE:-work}/" "$W/servers/$n/" || echo "server $n: not reachable"
  [ -f "$W/servers/$n/FINISHED" ] && fin=$((fin + 1))
  grep -q FAILED "$W/servers/$n/server.log" 2>/dev/null && { bad=1; echo "server $n: $(grep -c FAILED "$W/servers/$n/server.log") failed attempts"; }
  echo "server $n: $(tail -1 "$W/servers/$n/server.log" 2>/dev/null)"
done 3< "$2"
"$3" "$HERE/scripts/${REPORT:-final_report.py}" --work "$W" --out "$W/results"
[ $fin = $n ] && exit 0; [ $bad = 1 ] && exit 2; exit 1
