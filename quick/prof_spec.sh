#!/usr/bin/env bash
# quick/prof_spec.sh -- PyTorch Profiler traces of the EAGLE-3 engine at fixed draft length K and fixed
# closed-loop concurrency C. GPU0: K=3, GPU1: K=0 (same engine, drafter loaded, schedule forces K).
# For each C: steady load on both servers, 2 s profile window, trace + metrics snapshots saved.
set -uo pipefail
. /workspace/final/podenv.sh
OUT=/workspace/final/supp/prof; mkdir -p "$OUT"
PR=/workspace/final/control/prompts
serve() { # gpu port K
  local spec="{\"method\": \"eagle3\", \"model\": \"RedHatAI/Qwen3-8B-speculator.eagle3\", \"revision\": \"08610ffa01dd9f16731fe8f627b85905b6aa51c4\", \"num_speculative_tokens\": 3, \"draft_tensor_parallel_size\": 1, \"num_speculative_tokens_per_batch_size\": [[1, 256, $3]]}"
  local prof="{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$OUT/k$3/raw\", \"torch_profiler_with_stack\": false, \"ignore_frontend\": true}"
  mkdir -p "$OUT/k$3/raw"
  CUDA_VISIBLE_DEVICES=$1 VLLM_LOGGING_LEVEL=INFO VLLM_SERVER_DEV_MODE=1 nohup vllm serve Qwen/Qwen3-8B \
    --revision b968826d9c46dd6066d109eabc6255188de91218 --tokenizer-revision b968826d9c46dd6066d109eabc6255188de91218 \
    --served-model-name qwen3-8b --dtype bfloat16 --max-model-len 8192 --seed 0 --tensor-parallel-size 1 \
    --host 127.0.0.1 --port "$2" --gpu-memory-utilization 0.92 --max-num-seqs 256 --generation-config vllm \
    --default-chat-template-kwargs '{"enable_thinking": false}' --stream-interval 1 --attention-backend FLASH_ATTN \
    --no-enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 2048 --long-prefill-token-threshold 0 \
    --speculative-config "$spec" --profiler-config "$prof" >"$OUT/server_k$3.log" 2>&1 &
  echo $! >"$OUT/server_k$3.pid"
}
serve 0 8101 3
serve 1 8102 0
for port in 8101 8102; do
  for i in $(seq 1 180); do curl -sf "http://127.0.0.1:$port/health" >/dev/null && break; sleep 5; done
done
curl -sf http://127.0.0.1:8101/health >/dev/null && curl -sf http://127.0.0.1:8102/health >/dev/null || { echo "servers not ready"; kill $(cat "$OUT"/server_k*.pid); exit 1; }
for C in 1 8 32 64; do
  n=$(( C * 8 )); [ "$n" -lt 16 ] && n=16
  for port in 8101 8102; do
    python3 -m pilot_client smoke --base-url "http://127.0.0.1:$port" --model qwen3-8b --prompts "$PR/decode.jsonl" \
      --greedy --n "$n" --concurrency "$C" --max-tokens 256 --request-timeout-s 300 --no-raw-events \
      --out "$OUT/load_c${C}_$port" >"$OUT/load_c${C}_$port.summary.json" 2>&1 &
  done
  sleep 20
  for port in 8101 8102; do curl -s "http://127.0.0.1:$port/metrics" >"$OUT/metrics_c${C}_${port}_before.txt"; done
  for port in 8101 8102; do curl -s -X POST "http://127.0.0.1:$port/start_profile" >/dev/null & done; wait
  date +%s.%N >"$OUT/window_c$C.txt"; sleep 2; date +%s.%N >>"$OUT/window_c$C.txt"
  for port in 8101 8102; do curl -s -X POST "http://127.0.0.1:$port/stop_profile" >/dev/null & done; wait
  for port in 8101 8102; do curl -s "http://127.0.0.1:$port/metrics" >"$OUT/metrics_c${C}_${port}_after.txt"; done
  for K in 3 0; do
    for i in $(seq 1 60); do ls "$OUT/k$K/raw"/*.gz >/dev/null 2>&1 && break; sleep 2; done
    sleep 3; mkdir -p "$OUT/k$K/c$C"; mv "$OUT/k$K/raw"/* "$OUT/k$K/c$C/" 2>/dev/null
  done
  pkill -f "load_c${C}_" ; sleep 3
  echo "[$(date +%T)] C=$C captured: $(ls "$OUT"/k3/c$C "$OUT"/k0/c$C 2>/dev/null | tr '\n' ' ')"
done
kill $(cat "$OUT"/server_k*.pid) 2>/dev/null; sleep 15
pkill -f "port 810[12]" 2>/dev/null; sleep 5
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
exit 0
