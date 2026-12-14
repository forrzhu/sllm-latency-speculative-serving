#!/usr/bin/env bash
# quick/run_queue2.sh QUEUE_FILE -- supplementary queue (2026-12-14).
# Lines:  ENV=V [ENV=V ...] :: CFG REP wl:rate [...]   -> env ... quick/final_sweep2.sh CFG REP ...
#         RUN <command ...>                              -> bash -c "<command>"
# Finished lines are appended to QUEUE_FILE.done; touch /workspace/final/STOP to stop.
# 2026-12-14: every step runs under `timeout` (STEP_TIMEOUT_S, default 2400 s). After a timeout or a
# failure, leftover vLLM servers and load clients are killed so the next step starts clean.
set -uo pipefail
Q="${1:?queue file}"
L="${QUEUE_LOG:-/workspace/final/queue2.log}"
while IFS= read -r line; do
  case "$line" in ''|'#'*) continue ;; esac
  if grep -qxF "$line" "$Q.done" 2>/dev/null; then continue; fi
  if [ -e /workspace/final/STOP ]; then echo "[$(date +%T)] STOP: not starting '$line'" >>"$L"; break; fi
  echo "[$(date +%T)] start: $line" >>"$L"
  T="${STEP_TIMEOUT_S:-2400}"
  case "$line" in
    RUN\ *) timeout -k 60 "$T" bash -c "${line#RUN }" ;;
    *::*)
      envpart="${line%%::*}"; args="${line#*::}"
      # shellcheck disable=SC2086
      timeout -k 60 "$T" env $envpart bash /workspace/pilot/quick/final_sweep2.sh $args ;;
    *) echo "bad line" ; false ;;
  esac
  rc=$?
  if [ "$rc" -ne 0 ]; then
    [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ] && echo "[$(date +%T)] TIMEOUT after ${T}s: $line" >>"$L"
    pkill -f "[v]llm serve" ; pkill -f "[p]ilot_client" ; pkill -f "[t]s_sampler" ; sleep 15
  fi
  echo "[$(date +%T)] end rc=$rc: $line" >>"$L"
  [ "$rc" -eq 0 ] && echo "$line" >>"$Q.done"
done <"$Q"
echo "[$(date +%T)] queue finished" >>"$L"
