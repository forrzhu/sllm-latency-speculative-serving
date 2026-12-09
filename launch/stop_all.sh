#!/usr/bin/env bash
# launch/stop_all.sh -- stop the processes that the pilot launch scripts started for one
# run, and nothing else.
#
#   launch/stop_all.sh <run_id | /path/to/run_dir> [grace_s]
#
# How "only processes it started" is enforced: every launch exports a unique
# PILOT_LAUNCH_TOKEN into the process it starts and records it in procs/<name>.proc.
# This script signals a pid only if that pid's environment carries the recorded token
# (/proc/<pid>/environ on Linux). A pid that cannot be verified is reported and left
# alone; the script then exits with status 1. No `pkill`, no `killall`, no name matching.
#
# Order: proxy first, then workers. SIGTERM, wait up to grace_s (default STOP_GRACE_S),
# then SIGKILL for verified survivors. It deletes nothing: logs and records stay, and a
# procs/<name>.stopped marker plus stop.log are added. It does not touch the machine,
# the container, the GPU driver or any cloud resource.
#
# Status: tested locally against stub processes on macOS (process-group fallback path).
# The /proc path and the behaviour of real vLLM workers on SIGTERM are untested until GPU.
set -euo pipefail

# shellcheck source=launch/_lib.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

[ "$#" -ge 1 ] && [ "$#" -le 2 ] || {
  sed -n '2,5p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

pilot_load_common_env
pilot_resolve_run_dir "$1"
GRACE="${2:-$STOP_GRACE_S}"
pilot_is_uint "$GRACE" || pilot_usage_die "grace_s must be an integer number of seconds"

STOP_LOG="$RUN_DIR/stop.log"
slog() {
  printf '%s %s\n' "$(pilot_utc)" "$*" >>"$STOP_LOG"
  pilot_info "$*"
}

# Proxy records first, then the rest.
ORDERED=()
for f in "$RUN_DIR"/procs/*.proc; do
  [ -e "$f" ] || continue
  [ "$(pilot_proc_get "$f" role)" = "proxy" ] && ORDERED+=("$f")
done
for f in "$RUN_DIR"/procs/*.proc; do
  [ -e "$f" ] || continue
  [ "$(pilot_proc_get "$f" role)" = "proxy" ] || ORDERED+=("$f")
done
[ "${#ORDERED[@]}" -gt 0 ] || pilot_die "no process records in $RUN_DIR/procs"

UNVERIFIED=0
slog "stop requested for $RUN_DIR (grace ${GRACE}s)"

for f in "${ORDERED[@]}"; do
  name="$(pilot_proc_get "$f" name)"
  pid="$(pilot_proc_get "$f" pid)"
  pgid="$(pilot_proc_get "$f" pgid)"
  token="$(pilot_proc_get "$f" token)"
  if [ -z "$pid" ] || [ -z "$token" ]; then
    slog "$name: record $f has no pid/token; skipped"
    UNVERIFIED=1
    continue
  fi

  owned="$(pilot_owned_pids "$token" "$pgid" | tr '\n' ' ')"
  if [ -z "${owned// /}" ]; then
    if pilot_pid_running "$pid"; then
      slog "$name: pid $pid is alive but its environment could not be verified against the recorded token (or the pid now belongs to an unrelated process); NOT signalled"
      UNVERIFIED=1
    else
      slog "$name: no process carries the recorded token (already exited)"
      [ -e "${f%.proc}.stopped" ] || printf 'stopped_utc=%s\nresult=already_exited\n' "$(pilot_utc)" >"${f%.proc}.stopped"
    fi
    continue
  fi

  slog "$name: SIGTERM to verified pid(s): $owned"
  for p in $owned; do kill -TERM "$p" 2>/dev/null || true; done

  waited=0
  while [ "$waited" -lt "$GRACE" ]; do
    alive=""
    for p in $owned; do
      if pilot_pid_running "$p"; then alive="$alive$p "; fi
    done
    [ -z "$alive" ] && break
    sleep 1
    waited=$((waited + 1))
  done

  result="terminated"
  survivors="$(pilot_owned_pids "$token" "$pgid" | tr '\n' ' ')"
  if [ -n "${survivors// /}" ]; then
    slog "$name: still running after ${GRACE}s; SIGKILL to verified pid(s): $survivors"
    for p in $survivors; do kill -KILL "$p" 2>/dev/null || true; done
    sleep 1
    result="killed"
    left="$(pilot_owned_pids "$token" "$pgid" | tr '\n' ' ')"
    if [ -n "${left// /}" ]; then
      slog "$name: pid(s) $left survived SIGKILL"
      UNVERIFIED=1
      result="survived_sigkill"
    fi
  fi
  slog "$name: $result after ${waited}s"
  printf 'stopped_utc=%s\nresult=%s\npids=%s\n' "$(pilot_utc)" "$result" "$owned" >"${f%.proc}.stopped"
done

if [ "$UNVERIFIED" -ne 0 ]; then
  slog "finished with unverified or surviving processes; inspect them by hand (the pids are in $RUN_DIR/procs)"
  exit 1
fi
slog "all recorded processes of $RUN_DIR are stopped; GPU memory release is not checked here (nvidia-smi)"
