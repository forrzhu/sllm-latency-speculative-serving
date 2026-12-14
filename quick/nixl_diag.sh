#!/usr/bin/env bash
# quick/nixl_diag.sh -- which UCX transport/protocol does NixlConnector use between the two A40s?
# One M2 deployment with UCX_PROTO_INFO=y / UCX_LOG_LEVEL=info, 4 sequential 3k-token prompts.
set -uo pipefail
. /workspace/final/podenv.sh
OUT=/workspace/final/supp/nixl_diag; mkdir -p "$OUT"
RUN_ID="diag-nixl-$(date +%H%M%S)"; echo "$RUN_ID" >"$OUT/run_id.txt"
PD_EXTRA_ENV="UCX_PROTO_INFO=y UCX_LOG_LEVEL=info" launch/serve_pd_nixl.sh M2 "$RUN_ID" >"$OUT/launch.txt" 2>&1 ||
  { echo "launch failed" >>"$OUT/launch.txt"; launch/stop_all.sh "$RUN_ID" >/dev/null 2>&1; exit 1; }
python3 -m pilot_client smoke --base-url http://127.0.0.1:8000 --model qwen3-8b \
  --prompts /workspace/final/control/prompts/prefill.jsonl --greedy --n 4 --concurrency 1 --max-tokens 16 \
  --request-timeout-s 120 --out "$OUT/req" >"$OUT/req.summary.json" 2>&1
sleep 12
curl -s http://127.0.0.1:8020/metrics | grep -E "^vllm:nixl_(bytes_transferred|xfer_time_seconds)_(sum|count)" >"$OUT/nixl_metrics.txt"
cp /workspace/final-runs/"$RUN_ID"/*.log "$OUT/" 2>/dev/null
launch/stop_all.sh "$RUN_ID" >"$OUT/stop.txt" 2>&1
grep -h -i -E "ucp_proto|proto|cuda_ipc|cuda_copy|tcp|rndv|zcopy|bcopy|transport|tl_name|lane|UCX " "$OUT"/*.log |
  sed -E 's/^.*\] //' | sort | uniq -c | sort -rn | head -150 >"$OUT/ucx_summary.txt"
exit 0
