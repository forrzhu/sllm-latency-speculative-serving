#!/usr/bin/env bash
# quick/calib_k.sh -- calibrate the load-aware draft-length schedule (final phase, 2026-12-13).
# Closed loop, fixed concurrency C in {1,4,8,16,32,48,64}, one replica per GPU, decode-shaped
# requests (256-token held-out arXiv input, 256 output tokens, greedy). Each engine is the M3
# engine (chunked prefill + EAGLE-3) with a constant draft length forced through
# num_speculative_tokens_per_batch_size, so K=0 runs the same engine with drafting off.
#   round 1: GPU0 K=3, GPU1 K=1      round 2: GPU0 K=0, GPU1 K=2
# Held-out text: the second half of corpus B (main decode prompts use its first ~175K chars).
set -uo pipefail
. /workspace/final/podenv.sh
C_ROOT="${CALIB_ROOT:-/workspace/final/calib}"; mkdir -p "$C_ROOT"
PC="python3 -m pilot_client"
CONCS="${CALIB_CONCS:-1 4 8 16 32 48 64}"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$C_ROOT/calib.log"; }
if [ ! -s "$C_ROOT/calib_source.txt" ]; then
  python3 - <<'EOF'
s = open("corpus/arxiv_validation_b.txt", encoding="utf-8").read()
cut = s.index("\n\n", len(s) // 2) + 2
open("/workspace/final/calib/calib_source.txt", "w", encoding="utf-8").write(s[cut:])
print("held-out chars", len(s) - cut, "starting at", cut)
EOF
fi
spec_json() { # K
  printf '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","revision":"08610ffa01dd9f16731fe8f627b85905b6aa51c4","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"num_speculative_tokens_per_batch_size":[[1,256,%s]]}' "$1"
}
start_engine() { # K GPU PORT RID NAME
  PILOT_SPEC_JSON_OVERRIDE="$(spec_json "$1")" launch/serve_colocated.sh M3 "$2" "$3" "$4" "$5" >"$C_ROOT/launch_$4_$5.txt" 2>&1
}
measure() { # K PORT
  local k="$1" port="$2" c n
  for c in $CONCS; do
    n=$(( c * 3 )); [ "$n" -lt 12 ] && n=12; [ "$n" -gt "${CALIB_MAX_N:-200}" ] && n="${CALIB_MAX_N:-200}"
    $PC smoke --base-url "http://127.0.0.1:$port" --model qwen3-8b --prompts "$C_ROOT/prompts/calib.jsonl" \
      --greedy --n "$n" --concurrency "$c" --max-tokens 256 --request-timeout-s 300 \
      --out "$C_ROOT/k${k}_c${c}" >"$C_ROOT/k${k}_c${c}.summary.json" 2>&1
    $PC scrape --url "http://127.0.0.1:$port/metrics" --out "$C_ROOT/k${k}_c${c}.metrics.json" >/dev/null 2>&1
  done
  log "K=$k done"
}
round() { # KA KB TAG
  local rid="calib-$3-$(date +%H%M%S)"
  start_engine "$1" 0 8001 "$rid" replica-a && start_engine "$2" 1 8002 "$rid" replica-b || { log "launch failed $rid"; launch/stop_all.sh "$rid"; return 1; }
  launch/wait_ready.sh "$rid" 1800 >"$C_ROOT/ready_$rid.txt" 2>&1 || { log "not ready $rid"; launch/stop_all.sh "$rid"; return 1; }
  if [ ! -s "$C_ROOT/prompts/calib.jsonl" ]; then
    mkdir -p "$C_ROOT/prompts"
    $PC workload --tokenize-url http://127.0.0.1:8001/tokenize --model qwen3-8b \
      --source "$C_ROOT/calib_source.txt" --spec calib:256:${CALIB_NPROMPTS:-200} \
      --render chat --chat-template-kwargs '{"enable_thinking": false}' \
      --out "$C_ROOT/prompts/calib.jsonl" >"$C_ROOT/prompts/calib.build.json" || { log "prompt build failed"; launch/stop_all.sh "$rid" >/dev/null 2>&1; sleep 5; return 1; }
  fi
  measure "$1" 8001 & local pa=$!
  measure "$2" 8002 & local pb=$!
  wait $pa $pb
  launch/stop_all.sh "$rid" >/dev/null 2>&1; sleep 5
}
log "calibration start"
round 3 1 r1
round 0 2 r2
log "calibration finished"
