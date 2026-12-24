#!/usr/bin/env bash
# Copy screening results every 10 min; exit when all servers are done, a job failed twice, or servers stay unreachable for 1 h.
# usage: watch_screen.sh <work> <servers.txt> <python>
W="$1"; SSH="ssh -i $HOME/.ssh/ecosentry-rerun -o ConnectTimeout=15 -o ServerAliveInterval=30"; lost=0
while :; do
  n=0; up=0; fin=0; bad=0
  while read -r id ip _ <&3; do n=$((n + 1)); mkdir -p "$W/servers/$n"
    rsync -a -e "$SSH" --exclude 'checkpoint*' --exclude '*.tmp' "ubuntu@${ip}:${REMOTE:-work}/screen" "$W/" 2>/dev/null &&
    rsync -a -e "$SSH" --include '/screen.log' --include '/SCREEN_DONE' --include '/logs/' --include '/logs/screen_*' --exclude '*' "ubuntu@${ip}:${REMOTE:-work}/" "$W/servers/$n/" 2>/dev/null && up=$((up + 1))
    [ -f "$W/servers/$n/SCREEN_DONE" ] && fin=$((fin + 1))
    grep -q 'attempt 2' "$W/servers/$n/screen.log" 2>/dev/null && bad=1
  done 3< "$2"
  [ $up = 0 ] && lost=$((lost + 1)) || lost=0
  if [ $fin = $n ] || [ $bad = 1 ] || [ $lost -ge 6 ]; then
    echo "finished servers $fin/$n, failed=$bad, unreachable checks=$lost"; tail -n 3 "$W"/servers/*/screen.log
    "$3" -W ignore "$(dirname "$0")/../scripts/screen_improvements.py" ${REPORT:-report} --work "$W" ${BASE:+--base "$BASE"}; exit 0
  fi
  sleep 600
done
