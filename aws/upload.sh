#!/usr/bin/env bash
# Upload only the audio files named in the frozen clip lists to one server, then verify every checksum there.
# usage: upload.sh <ip> <work> <esc50> <us8k> <fsc22>     (safe to rerun: continues where it stopped)
set -euo pipefail
HOST="ubuntu@$1"; W="$2"; ROOTS=("$3" "$4" "$5"); NAMES=(ESC-50 UrbanSound8K FSC22)
SSH="ssh -i $HOME/.ssh/ecosentry-rerun -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
$SSH "$HOST" 'mkdir -p ~/data/{ESC-50,UrbanSound8K,FSC22}'
rm -rf "$W/up"; mkdir -p "$W/up"
for i in 0 1 2; do
  d="${NAMES[$i]}"
  python3 -I -c 'import csv,sys; [print(r["file"]) for r in csv.DictReader(open(sys.argv[1])) if r["dataset"]==sys.argv[2]]' "$W/clips/all.csv" "$d" > "$W/up/$d.txt"
  (cd "${ROOTS[$i]}" && tr '\n' '\0' < "$W/up/$d.txt" | xargs -0 sha256sum) > "$W/up/$d.sha256" &
  split -n r/3 "$W/up/$d.txt" "$W/up/$d.part."
done
pids=()
for i in 0 1 2; do
  for part in "$W/up/${NAMES[$i]}".part.*; do
    rsync -az --partial -e "$SSH" --files-from="$part" "${ROOTS[$i]}/" "$HOST:data/${NAMES[$i]}/" & pids+=($!)
  done
done
wait
rsync -a -e "$SSH" "$W"/up/*.sha256 "$HOST:data/"
$SSH "$HOST" 'cd ~/data; for d in ESC-50 UrbanSound8K FSC22; do (cd $d && sha256sum -c --quiet ../$d.sha256) && echo "$d verified $(wc -l < $d.sha256)"; done; echo UPLOAD_DONE'
