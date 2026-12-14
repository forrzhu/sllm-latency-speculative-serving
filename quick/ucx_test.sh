#!/usr/bin/env bash
# quick/ucx_test.sh -- KV-transfer throughput of NIXL P/D under transport variants (2026-12-13).
# 8 sequential prefill-heavy requests (432 MiB KV each) per variant; reads the decode worker's
# "KV Transfer metrics" lines.
set -uo pipefail
. /workspace/final/podenv.sh
U=/workspace/final/ucx; mkdir -p "$U"
PC="python3 -m pilot_client"
variant() { # TAG VISIBLE_BOTH UCX_TLS [EXTRA_ENV]
  local rid="ucx-$1-$(date +%H%M%S)"
  PD_VISIBLE_BOTH="$2" PD_UCX_TLS="$3" PD_EXTRA_ENV="${4:-}" launch/serve_pd_nixl.sh M2 "$rid" >"$U/$1_launch.txt" 2>&1 || { echo "$1 launch failed" | tee -a "$U/ucx.log"; launch/stop_all.sh "$rid" >/dev/null 2>&1; sleep 5; return; }
  $PC smoke --base-url http://127.0.0.1:8000 --model qwen3-8b --prompts /workspace/final/control/prompts/prefill.jsonl \
    --greedy --n 8 --max-tokens 16 --request-timeout-s 300 --out "$U/$1" >"$U/$1.summary.json" 2>&1
  sleep 12
  { echo "== $1 (visible_both=$2 ucx_tls=${3:-default} extra=${4:-})"
    grep "KV Transfer metrics" /workspace/final-runs/$rid/decode.log | sed 's/.*KV Transfer metrics: //' | cut -c1-200
    python3 - "$U/$1.jsonl" <<'PY'
import json, sys
sys.path.insert(0, "/workspace/pilot")
from pilot_client import metrics as M
rs = [json.loads(l) for l in open(sys.argv[1])]
t = sorted(M.request_metrics(r)["ttft"] for r in rs if r.get("status") == "success")
print(f"  ttft(ms) min {1000*t[0]:.0f} median {1000*t[len(t)//2]:.0f} max {1000*t[-1]:.0f}  ok {len(t)}/{len(rs)}")
PY
  } | tee -a "$U/ucx.log"
  launch/stop_all.sh "$rid" >/dev/null 2>&1; sleep 5
}
if [ -n "${UCX_VARIANTS:-}" ]; then
  eval "$UCX_VARIANTS"
else
  variant base 0 ""
  variant both 1 ""
  variant both_ipc 1 "cuda_ipc,cuda_copy,sm,self,tcp"
fi
echo "ucx test finished" | tee -a "$U/ucx.log"
