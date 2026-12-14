#!/usr/bin/env bash
# quick/run_queue.sh QUEUE_FILE -- run final_sweep.sh once per queue line, in order.
# Each line: CFG REP wl:rate [wl:rate ...]   (blank lines and # comments ignored)
# Finished lines are appended to QUEUE_FILE.done; touch /workspace/final/STOP to stop
# after the current point (remaining points and lines are skipped, servers are stopped).
set -uo pipefail
Q="${1:?queue file}"
L=/workspace/final/queue.log
while IFS= read -r line; do
  case "$line" in ''|'#'*) continue ;; esac
  if grep -qxF "$line" "$Q.done" 2>/dev/null; then continue; fi
  if [ -e /workspace/final/STOP ]; then echo "[$(date +%T)] STOP: not starting '$line'" >>"$L"; break; fi
  echo "[$(date +%T)] start: $line" >>"$L"
  # shellcheck disable=SC2086
  bash /workspace/pilot/quick/final_sweep.sh $line
  rc=$?
  echo "[$(date +%T)] end rc=$rc: $line" >>"$L"
  [ "$rc" -eq 0 ] && echo "$line" >>"$Q.done"
done <"$Q"
echo "[$(date +%T)] queue finished" >>"$L"
