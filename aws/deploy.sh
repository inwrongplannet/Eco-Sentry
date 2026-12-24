#!/usr/bin/env bash
# Send code and frozen clip lists to every server and start setup.  usage: deploy.sh <work> <servers.txt>
set -uo pipefail
SSH="ssh -i $HOME/.ssh/ecosentry-rerun -o StrictHostKeyChecking=accept-new"; HERE="$(cd "$(dirname "$0")/.." && pwd)"
for ip in $(awk '{print $2}' "$2"); do (
  set -e; H="ubuntu@${ip}"
  $SSH "$H" 'mkdir -p ~/ecosentry ~/work'
  rsync -a -e "$SSH" --exclude .git --exclude /results --exclude /artifacts --exclude /assets --exclude /docs --exclude __pycache__ --exclude .pytest_cache "$HERE/" "$H:ecosentry/"
  rsync -a -e "$SSH" "$1/clips" "$H:work/"
  $SSH "$H" 'nohup bash ~/ecosentry/aws/setup.sh > ~/setup.log 2>&1 </dev/null & sleep 1; ls ~/ecosentry/aws | wc -l'
  echo "$ip deployed" ) & done; wait
