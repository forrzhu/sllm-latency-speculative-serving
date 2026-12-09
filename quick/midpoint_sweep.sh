#!/usr/bin/env bash
# quick/midpoint_sweep.sh -- midpoint "first controlled comparison" (NOT a gate run).
#
#   quick/midpoint_sweep.sh <B0|M1|M3|M2> [rates_prefill] [rates_decode]
#
# Uses the prepared launch scripts and launch/runpod.env unchanged, so every configuration
# runs with the proposal's pinned model, drafter, flags and 2-GPU layout:
#   B0/M1/M3  two colocated TP1 replicas (GPU0:8001, GPU1:8002); the offered load is split
#             evenly by giving each replica its own Poisson schedule at rate/2
#   M2        1 prefill + 1 decode Mooncake worker over tcp, client talks to the proxy (:8000)
# Two workloads (proposal section 7 "first experiment"):
#   prefill   ~3072-token arXiv input, max_tokens 128   (prefill-heavy)
#   decode    ~256-token arXiv input,  max_tokens 512   (decode-heavy)
# Greedy decoding, natural EOS with the cap, thinking disabled, 60 s arrival window,
# 90 s drain, 120 s request timeout. One repetition per point. Results are preliminary:
# no gate qualification, provisional SLOs, Poisson arrivals instead of trace replay.
set -uo pipefail

CFG="${1:?config B0|M1|M3|M2}"
RATES_PREFILL="${2-1 2 4}"
RATES_DECODE="${3-2 4 8}"
WINDOW_S=60
DRAIN_S=90

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
export PILOT_COMMON_ENV="${PILOT_COMMON_ENV:-launch/runpod.env}"
OUT_ROOT="${MIDPOINT_ROOT:-/workspace/midpoint}"
PROMPTS="$OUT_ROOT/prompts"
mkdir -p "$OUT_ROOT" "$PROMPTS"
RUN_ID="mid-${CFG}-$(date +%H%M%S)"
RES="$OUT_ROOT/results/$RUN_ID"
mkdir -p "$RES"
PC="python3 -m pilot_client"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$RES/sweep.log"; }

# ---------------------------------------------------------------- start servers
case "$CFG" in
  B0|M1|M3)
    launch/serve_colocated.sh "$CFG" 0 8001 "$RUN_ID" replica-a || exit 1
    launch/serve_colocated.sh "$CFG" 1 8002 "$RUN_ID" replica-b || exit 1
    PORTS="8001 8002"; TOKPORT=8001; NGPU=2 ;;
  M2|M4)
    launch/serve_pd.sh "$CFG" tcp "$RUN_ID" || exit 1
    PORTS="8000"; TOKPORT=8010; NGPU=2 ;;
  *) echo "unknown config $CFG"; exit 2 ;;
esac
log "waiting for $CFG ($RUN_ID)"
launch/wait_ready.sh "$RUN_ID" 1800 >"$RES/wait_ready.txt" 2>&1 || { log "NOT READY, see $RES/wait_ready.txt"; tail -40 "$RES/wait_ready.txt"; exit 1; }
log "ready"

# ---------------------------------------------------------------- prompts (built once)
TK='{"enable_thinking": false}'
if [ ! -s "$PROMPTS/prefill.jsonl" ]; then
  $PC workload --tokenize-url "http://127.0.0.1:$TOKPORT/tokenize" --model qwen3-8b \
    --source corpus/arxiv_validation_a.txt --spec prefill:3072:150 \
    --render chat --chat-template-kwargs "$TK" --out "$PROMPTS/prefill.jsonl" >"$PROMPTS/prefill.build.json" || exit 1
fi
if [ ! -s "$PROMPTS/decode.jsonl" ]; then
  $PC workload --tokenize-url "http://127.0.0.1:$TOKPORT/tokenize" --model qwen3-8b \
    --source corpus/arxiv_validation_b.txt --spec decode:256:150 \
    --render chat --chat-template-kwargs "$TK" --out "$PROMPTS/decode.jsonl" >"$PROMPTS/decode.build.json" || exit 1
fi

# correctness smoke (closed loop, fail fast) before any load
SMOKE_URL="http://127.0.0.1:${PORTS%% *}"
$PC smoke --base-url "$SMOKE_URL" --model qwen3-8b --prompts "$PROMPTS/decode.jsonl" \
  --greedy --n 4 --max-tokens 64 --request-timeout-s 120 --fail-fast --out "$RES/smoke" \
  >"$RES/smoke.summary.json" 2>&1 || { log "SMOKE FAILED"; tail -30 "$RES/smoke.summary.json"; exit 1; }
log "smoke ok"

# ---------------------------------------------------------------- one load point
point() {  # <workload> <max_tokens> <rate>
  local wl="$1" mt="$2" rate="$3" n port i=0 seed tag pids=()
  tag="${wl}_r${rate}"
  mkdir -p "$RES/$tag"
  n=$(echo $PORTS | wc -w)
  for port in $PORTS; do
    seed=$(( 1000 * i + ${rate%.*} * 10 + ${#wl} + ${SEED_OFFSET:-0} ))
    $PC schedule --prompts "$PROMPTS/$wl.jsonl" \
      --classes "{\"$wl\": {\"weight\": 1, \"prompt_class\": \"$wl\", \"max_tokens\": $mt}}" \
      --rate "$(python3 -c "print($rate/$n)")" --window-s "$WINDOW_S" --seed "$seed" \
      --allow-prompt-reuse --id-prefix "p${port}_" --out "$RES/$tag/sched_$port.jsonl" >/dev/null || return 1
    $PC scrape --url "http://127.0.0.1:$port/metrics" --out "$RES/$tag/metrics_before_$port.json" >/dev/null 2>&1
    i=$((i + 1))
  done
  log "point $CFG $tag start"
  for port in $PORTS; do
    $PC run --base-url "http://127.0.0.1:$port" --model qwen3-8b --greedy --prompts "$PROMPTS/$wl.jsonl" \
      --schedule "$RES/$tag/sched_$port.jsonl" --window-s "$WINDOW_S" --drain-s "$DRAIN_S" \
      --request-timeout-s 120 --out "$RES/$tag/rec_$port" >"$RES/$tag/run_$port.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || log "client $p exit $?"; done
  for port in $PORTS; do
    # P/D: the proxy has no /metrics; scrape both workers instead
    $PC scrape --url "http://127.0.0.1:$port/metrics" --out "$RES/$tag/metrics_after_$port.json" >/dev/null 2>&1
  done
  log "point $CFG $tag done"
}

for r in $RATES_PREFILL; do point prefill 128 "$r"; done
for r in $RATES_DECODE;  do point decode  512 "$r"; done

# server-side spec-decode counters for M3/M4 (all worker ports)
for port in 8001 8002 8010 8020; do
  curl -s "http://127.0.0.1:$port/metrics" >"$RES/final_metrics_$port.txt" 2>/dev/null || true
done
echo "server logs: /workspace/pilot-runs/$RUN_ID" >>"$RES/sweep.log"
log "all points done; stopping servers"
launch/stop_all.sh "$RUN_ID" >"$RES/stop.txt" 2>&1 || log "stop_all reported a problem, see $RES/stop.txt"
echo "$RES"
