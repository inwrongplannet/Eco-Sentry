#!/usr/bin/env bash
# On a server: stop our own processes and resume from checkpoints.  usage: restart.sh <shard i/n> <max hours>
for pat in 'aws/server\.sh' 'final_runner\.py all' 'final_runner\.py run'; do   # supervisor first, so nothing is respawned
  pkill -9 -f "$pat"
done
sleep 1
cd ~/ecosentry
~/venv/bin/python -W ignore -m pytest -q tests/test_final_runner.py -k 'kernel or denormals or resume' 2>&1 | tail -1
MAX_HOURS="$2" setsid nohup bash aws/server.sh "$1" >/dev/null 2>&1 </dev/null &
sleep 100
echo "running jobs: $(pgrep -fc 'final_runner\.py run'), supervisor: $(pgrep -fc 'aws/server\.sh')"
grep -h resumed ~/work/logs/*.log; tail -2 ~/work/server.log
