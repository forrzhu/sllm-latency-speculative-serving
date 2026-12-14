#!/usr/bin/env bash
# quick/final_sweep2.sh -- supplementary runs (2026-12-14): parameterised copy of final_sweep.sh.
#   env: WINDOW_S (60) DRAIN_S (90) FINAL_ROOT (required) ARRIVALS=two|split (two)
#        split = ONE Poisson stream at the full rate (seed from rate/workload/rep), dealt round-robin to
#                the replicas; identical arrivals and prompts for co-located and P/D cells.
#        two   = the original design: one independent Poisson stream of rate/2 per replica.
#        PD_RESTART_EACH=1 restarts a P/D deployment before every point after the first.
#        QC_LOGPROBS=1 records 30 greedy outputs with top-5 logprobs once per configuration.
#   CFG adds M1C512 / M1C1024 (M1 with a 512 / 1,024-token chunk budget).
#   Every point gets ts.jsonl: 1 Hz vLLM gauges + 0.5 Hz GPU state (quick/ts_sampler.py).
#
#   quick/final_sweep.sh <CFG> <REP> <wl:rate> [wl:rate ...]
#
#   CFG  B0 | M1 | M3 | M3D | M5N | M2 | M4
#        M3D = M3 engine with the calibrated num_speculative_tokens_per_batch_size schedule
#              (/workspace/final/calib/m3d_spec.json)
#        M5N = chunked prefill + n-gram (prompt lookup) speculation, K=3
#        M2/M4 = 1P1D with NixlConnector (launch/serve_pd_nixl.sh)
#   REP  0 | 1 | 2  -> arrival-seed offset 0 | 500 | 2500 (rep 0 reproduces the midpoint seeds)
#   wl   prefill (~3072 in / max 128 out, natural EOS) | decode (~256 in / max 512 out)
#        | trace (Azure conversation trace replay, lengths from the trace, ignore_eos)
#
# Arrivals: colocated cells split the load over two replicas (prefill/decode: one Poisson
# stream of rate/2 per replica; trace: the trace schedule dealt round-robin). P/D cells send
# the whole load to the proxy. 60 s window, 90 s drain, 120 s request timeout, greedy.
set -uo pipefail
. /workspace/final/podenv.sh
CFG="${1:?CFG}"; REP="${2:?REP}"; shift 2
WINDOW_S="${WINDOW_S:-60}"; DRAIN_S="${DRAIN_S:-90}"; ARRIVALS="${ARRIVALS:-two}"
ROOT="${FINAL_ROOT:?set FINAL_ROOT}"
PR=/workspace/final/control/prompts
TR=/workspace/final/trace
PC="python3 -m pilot_client"
case "$REP" in 0) OFF=0 ;; 1) OFF=500 ;; 2) OFF=2500 ;; *) OFF=$(( REP * 1000 + 500 )) ;; esac
RES="$ROOT/$CFG/rep$REP"; mkdir -p "$RES"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$RES/sweep.log"; }
NGRAM_JSON='{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_max":4,"prompt_lookup_min":2}'
case "$CFG" in
  B0|M1|M3|M3D|M5N|M1C512|M1C1024) PORTS="8001 8002"; MPORTS="8001 8002" ;;
  M2|M4) PORTS="8000"; MPORTS="8010 8020" ;;
  *) echo "unknown config $CFG"; exit 2 ;;
esac
# REPLICA=a (2026-12-14, one-GPU fallback): deploy only replica a (GPU 0, port 8001) and drive it with
# its round-robin half of the full-rate stream; the other half is generated but not sent.
SPLIT_PORTS="$PORTS"
if [ "${REPLICA:-}" = "a" ]; then
  case "$CFG" in M2|M4) echo "REPLICA=a is only for co-located configurations"; exit 2 ;; esac
  PORTS=8001; MPORTS=8001
fi

# deploy_start: launch the configuration under a fresh RUN_ID, wait for readiness, smoke test.
deploy_start() {
  RUN_ID="fin-$(echo "$CFG" | tr A-Z a-z)-rep$REP-$(date +%H%M%S)"
  echo "$RUN_ID" >>"$RES/run_ids.txt"
  case "$CFG" in
    B0|M1|M3)
      launch/serve_colocated.sh "$CFG" 0 8001 "$RUN_ID" replica-a >>"$RES/launch.txt" 2>&1 &&
        { [ "${REPLICA:-}" = "a" ] || launch/serve_colocated.sh "$CFG" 1 8002 "$RUN_ID" replica-b >>"$RES/launch.txt" 2>&1; } || return 1 ;;
    M1C512|M1C1024)
      local envf=launch/final_c${CFG#M1C}.env
      PILOT_COMMON_ENV="$envf" launch/serve_colocated.sh M1 0 8001 "$RUN_ID" replica-a >>"$RES/launch.txt" 2>&1 &&
        { [ "${REPLICA:-}" = "a" ] || PILOT_COMMON_ENV="$envf" launch/serve_colocated.sh M1 1 8002 "$RUN_ID" replica-b >>"$RES/launch.txt" 2>&1; } || return 1 ;;
    M3D|M5N)
      if [ "$CFG" = "M3D" ]; then SJ="$(cat /workspace/final/calib/m3d_spec.json)"; else SJ="$NGRAM_JSON"; fi
      echo "$SJ" >"$RES/spec.json"
      PILOT_SPEC_JSON_OVERRIDE="$SJ" launch/serve_colocated.sh M3 0 8001 "$RUN_ID" replica-a >>"$RES/launch.txt" 2>&1 &&
        { [ "${REPLICA:-}" = "a" ] || PILOT_SPEC_JSON_OVERRIDE="$SJ" launch/serve_colocated.sh M3 1 8002 "$RUN_ID" replica-b >>"$RES/launch.txt" 2>&1; } || return 1 ;;
    M2|M4)
      launch/serve_pd_nixl.sh "$CFG" "$RUN_ID" >>"$RES/launch.txt" 2>&1 || return 1 ;;
  esac
  if [ "$CFG" != "M2" ] && [ "$CFG" != "M4" ]; then
    launch/wait_ready.sh "$RUN_ID" 1800 >"$RES/wait_ready_$RUN_ID.txt" 2>&1 || return 1
  fi
  log "ready $CFG rep$REP ($RUN_ID)"
  $PC smoke --base-url "http://127.0.0.1:${PORTS%% *}" --model qwen3-8b --prompts "$PR/decode.jsonl" \
    --greedy --n 4 --max-tokens 64 --request-timeout-s 120 --fail-fast --out "$RES/smoke_$RUN_ID" \
    >"$RES/smoke_$RUN_ID.summary.json" 2>&1 || { log "SMOKE FAILED"; return 1; }
}
deploy_stop() {
  for port in $MPORTS; do curl -s "http://127.0.0.1:$port/metrics" >"$RES/final_metrics_${RUN_ID}_$port.txt" 2>/dev/null || true; done
  mkdir -p "$RES/logs_$RUN_ID"; cp /workspace/final-runs/"$RUN_ID"/*.log "$RES/logs_$RUN_ID/" 2>/dev/null || true
  launch/stop_all.sh "$RUN_ID" >"$RES/stop_$RUN_ID.txt" 2>&1 || log "stop_all problem"
  sleep 5
}
# busy_count: requests running + waiting summed over all engine ports (0 = idle)
busy_count() {
  local port tot=0 v
  for port in $MPORTS; do
    v=$(curl -s --max-time 5 "http://127.0.0.1:$port/metrics" | awk '/^vllm:num_requests_(running|waiting)\{/ {s+=$2} END {printf "%d", s+0}')
    tot=$(( tot + ${v:-0} ))
  done
  echo "$tot"
}
# nixl_count: completed KV transfers on the decode worker (P/D only; 0 otherwise)
nixl_count() {
  case "$CFG" in M2|M4) curl -s --max-time 5 "http://127.0.0.1:8020/metrics" | awk '/^vllm:nixl_bytes_transferred_count\{/ {s+=$2} END {printf "%d", s+0}' ;; *) echo 0 ;; esac
}
# ensure_idle: wait up to IDLE_WAIT_S for every engine to be idle; otherwise restart the deployment.
ensure_idle() {
  local t0 b
  t0=$(date +%s)
  while :; do
    b=$(busy_count)
    if [ "$b" -eq 0 ]; then
      case "$CFG" in M2|M4) ;; *) return 0 ;; esac
      local c1 c2; c1=$(nixl_count); sleep 15; c2=$(nixl_count)
      [ "$c1" = "$c2" ] && [ "$(busy_count)" -eq 0 ] && return 0
      b="nixl:$c1->$c2"
    fi
    if [ $(( $(date +%s) - t0 )) -ge "${IDLE_WAIT_S:-180}" ]; then
      log "not idle after ${IDLE_WAIT_S:-180}s ($b): restarting deployment"
      deploy_stop
      deploy_start || return 1
      return 0
    fi
    sleep 5
  done
}

deploy_start || { log "launch failed"; launch/stop_all.sh "$RUN_ID" >/dev/null 2>&1; exit 1; }

# quality check with logprobs (once per configuration per FINAL_ROOT)
qc_logprobs() {
  [ "${QC_LOGPROBS:-0}" = "1" ] || return 0
  [ -e "$ROOT/$CFG/qclp_done" ] && return 0
  [ -e /workspace/final/STOP ] && return 0
  local rc
  $PC smoke --base-url "http://127.0.0.1:${PORTS%% *}" --model qwen3-8b --prompts "$PR/decode.jsonl" \
    --greedy --params '{"logprobs": 5}' --n 30 --concurrency 1 --max-tokens 128 --request-timeout-s 300 \
    --out "$ROOT/$CFG/qclp_c1" >"$ROOT/$CFG/qclp_c1.summary.json" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] && touch "$ROOT/$CFG/qclp_done"
  log "logprob quality check recorded (rc=$rc)"
}
qc_logprobs

split_schedule() { # full_schedule out_dir port...
  python3 - "$@" <<'EOF'
import json, sys
from pilot_client import schedule as S
full, d, ports = sys.argv[1], sys.argv[2], sys.argv[3:]
rows, _ = S.load_schedule(full)
meta = S.load_schedule_meta(full)
for j, port in enumerate(ports):
    part = [dict(r) for k, r in enumerate(rows) if k % len(ports) == j]
    for idx, r in enumerate(part): r["index"] = idx
    m = dict(meta, n_requests=len(part), split=f"{j}/{len(ports)} round-robin of {full}")
    m.pop("sha256", None)
    S.write_schedule(f"{d}/sched_{port}.jsonl", part, m)
EOF
}

point() { # wl rate
  local wl="$1" rate="$2" tag="${1}_r${2}" n i=0 port seed prompts params="" pids=()
  local d="$RES/$tag"
  if [ -e "$d/done" ]; then log "skip $tag (done)"; return 0; fi
  if [ -e "/workspace/final/STOP" ]; then log "STOP file present, skipping $tag"; return 0; fi
  if [ "${PD_RESTART_EACH:-0}" = "1" ] && [ "${NPTS:-0}" -gt 0 ]; then
    log "restarting P/D deployment before $tag"; deploy_stop; deploy_start || { log "restart failed before $tag"; return 1; }
  fi
  NPTS=$(( ${NPTS:-0} + 1 ))
  ensure_idle || { log "deployment restart failed before $tag"; return 1; }
  rm -rf "$d"; mkdir -p "$d"
  echo "start_busy=$(busy_count) run_id=$RUN_ID replica=${REPLICA:-both}" >"$d/start_state.txt"
  n=$(echo $SPLIT_PORTS | wc -w)
  case "$wl" in
    prefill|decode)
      prompts="$PR/$wl.jsonl"
      if [ "$ARRIVALS" = "split" ]; then
        local mt=128; [ "$wl" = "decode" ] && mt=512
        seed=$(python3 -c "print(7000 + int(round($rate*100)) * 10 + ${#wl} + $OFF)")
        $PC schedule --prompts "$prompts" \
          --classes "{\"$wl\": {\"weight\": 1, \"prompt_class\": \"$wl\", \"max_tokens\": $mt}}" \
          --rate "$rate" --window-s "$WINDOW_S" --seed "$seed" \
          --allow-prompt-reuse --id-prefix "s_" --out "$d/sched_full.jsonl" >/dev/null || { log "schedule failed $tag"; return 1; }
        split_schedule "$d/sched_full.jsonl" "$d" $SPLIT_PORTS || { log "split failed"; return 1; }
      else
      local mt=128; [ "$wl" = "decode" ] && mt=512
      for port in $PORTS; do
        seed=$(( 1000 * i + ${rate%.*} * 10 + ${#wl} + OFF ))
        $PC schedule --prompts "$prompts" \
          --classes "{\"$wl\": {\"weight\": 1, \"prompt_class\": \"$wl\", \"max_tokens\": $mt}}" \
          --rate "$(python3 -c "print($rate/$n)")" --window-s "$WINDOW_S" --seed "$seed" \
          --allow-prompt-reuse --id-prefix "p${port}_" --out "$d/sched_$port.jsonl" >/dev/null || { log "schedule failed $tag"; return 1; }
        i=$((i + 1))
      done
      fi ;;
    trace)
      prompts="$TR/prompts.jsonl"; params='{"ignore_eos": true}'
      local full="$TR/sched_r${rate}_rep${REP}.jsonl"
      [ -s "$full" ] || { log "no trace schedule $full, skip"; return 0; }
      split_schedule "$full" "$d" $SPLIT_PORTS || { log "trace split failed"; return 1; }
      ;;
    *) log "unknown workload $wl"; return 1 ;;
  esac
  for port in $MPORTS; do $PC scrape --url "http://127.0.0.1:$port/metrics" --out "$d/metrics_before_$port.json" >/dev/null 2>&1; done
  log "point $CFG rep$REP $tag start (window ${WINDOW_S}s, arrivals $ARRIVALS)"
  rm -f "$d/ts.stop"; python3 /workspace/pilot/quick/ts_sampler.py "$d/ts.jsonl" "$(echo $MPORTS | tr ' ' ,)" 1 "$d/ts.stop" &
  local spid=$!
  for port in $PORTS; do
    if [ -n "$params" ]; then
      $PC run --base-url "http://127.0.0.1:$port" --model qwen3-8b --greedy --params "$params" --prompts "$prompts" \
        --schedule "$d/sched_$port.jsonl" --window-s "$WINDOW_S" --drain-s "$DRAIN_S" \
        --request-timeout-s 120 --out "$d/rec_$port" >"$d/run_$port.log" 2>&1 &
    else
      $PC run --base-url "http://127.0.0.1:$port" --model qwen3-8b --greedy --prompts "$prompts" \
        --schedule "$d/sched_$port.jsonl" --window-s "$WINDOW_S" --drain-s "$DRAIN_S" \
        --request-timeout-s 120 --out "$d/rec_$port" >"$d/run_$port.log" 2>&1 &
    fi
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || log "client $p exit $?"; done
  sleep 5; touch "$d/ts.stop"; wait "$spid" 2>/dev/null
  for port in $MPORTS; do $PC scrape --url "http://127.0.0.1:$port/metrics" --out "$d/metrics_after_$port.json" >/dev/null 2>&1; done
  touch "$d/done"
  log "point $CFG rep$REP $tag done"
}

for pt in "$@"; do point "${pt%%:*}" "${pt##*:}" || { deploy_stop; exit 1; }; done
log "stopping $RUN_ID"
deploy_stop
