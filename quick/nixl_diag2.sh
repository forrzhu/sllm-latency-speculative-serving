#!/usr/bin/env bash
# quick/nixl_diag2.sh TAG "EXTRA_ENV" VISIBLE_BOTH -- one M2 deployment with extra UCX env, 4 sequential
# 3k-token prompts, then NIXL bytes / transfer time and the UCX lane configuration.
set -uo pipefail
. /workspace/final/podenv.sh
TAG="$1"; EXTRA="$2"; VB="${3:-0}"
OUT=/workspace/final/supp/nixl_diag/$TAG; mkdir -p "$OUT"
RUN_ID="diag-$TAG-$(date +%H%M%S)"; echo "$RUN_ID extra=[$EXTRA] visible_both=$VB" >"$OUT/run_id.txt"
PD_VISIBLE_BOTH="$VB" PD_EXTRA_ENV="UCX_LOG_LEVEL=info $EXTRA" launch/serve_pd_nixl.sh M2 "$RUN_ID" >"$OUT/launch.txt" 2>&1 ||
  { echo "launch failed" >>"$OUT/launch.txt"; cp /workspace/final-runs/"$RUN_ID"/*.log "$OUT/" 2>/dev/null; launch/stop_all.sh "$RUN_ID" >/dev/null 2>&1; exit 0; }
timeout 300 python3 -m pilot_client smoke --base-url http://127.0.0.1:8000 --model qwen3-8b \
  --prompts /workspace/final/control/prompts/prefill.jsonl --greedy --n 4 --concurrency 1 --max-tokens 16 \
  --request-timeout-s 120 --out "$OUT/req" >"$OUT/req.summary.json" 2>&1
sleep 12
curl -s http://127.0.0.1:8020/metrics | grep -E "^vllm:nixl_(bytes_transferred|xfer_time_seconds)_(sum|count)|^vllm:nixl_num_failed" >"$OUT/nixl_metrics.txt"
cp /workspace/final-runs/"$RUN_ID"/*.log "$OUT/" 2>/dev/null
launch/stop_all.sh "$RUN_ID" >"$OUT/stop.txt" 2>&1
grep -h "ucp_context_0 intra-node cfg" "$OUT"/decode.log | sed -E 's/^.*INFO +//' | sort | uniq -c >"$OUT/lanes.txt"
exit 0
