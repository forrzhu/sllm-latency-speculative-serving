#!/usr/bin/env bash
# launch/serve_pd_nixl.sh -- 1 prefill + 1 decode worker on one host with vLLM's NixlConnector,
# plus the pinned NIXL toy proxy (final phase, 2026-12-13).
#
#   launch/serve_pd_nixl.sh <M2|M4> <run_id>
#
#   M2  P/D disaggregation, ordinary decode
#   M4  P/D disaggregation + EAGLE-3 on BOTH workers (NIXL compatibility matrix: P and D
#       must use compatible speculation configs; docs/features/nixl_connector_compatibility.md)
#
# Same serve flags as the colocated cells (pilot_build_serve_cmd), chunked prefill with the
# PD_* budget on both workers, NixlConnector kv-transfer config as in
# docs/features/nixl_connector_usage.md "Basic Usage (on the same host)" at v0.32.0.
# Client talks to the proxy on PD_PROXY_PORT; /tokenize and /metrics are on the workers.
set -euo pipefail

# shellcheck source=launch/_lib.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

[ "$#" -eq 2 ] || pilot_usage_die "usage: launch/serve_pd_nixl.sh <M2|M4> <run_id>"
CONFIG="$1"
RUN_ID_ARG="$2"
case "$CONFIG" in M2 | M4) ;; *) pilot_usage_die "configuration must be M2 or M4, got '$CONFIG'" ;; esac

pilot_load_common_env
pilot_validate_common
pilot_resolve_bins
pilot_require_target_revision
pilot_resolve_runner

# vLLM v0.32.0 tests/v1/kv_connector/nixl_integration/toy_proxy_server.py, fetched 2026-12-13
PROXY="$PILOT_LAUNCH_DIR/../vendor/toy_proxy_server.py"
PROXY_PIN_SHA256="1210e5525cc0c57f891734b682d3f8939aa7456a672bea16b44f03b6707136ff"
[ -r "$PROXY" ] || pilot_die "proxy not found: $PROXY"
[ "$(pilot_sha256 "$PROXY")" = "$PROXY_PIN_SHA256" ] || pilot_die "proxy sha256 differs from the pinned copy"

P_SIDE_PORT="${PD_NIXL_P_SIDE_PORT:-5600}"
D_SIDE_PORT="${PD_NIXL_D_SIDE_PORT:-5601}"
NIXL_LOG_LEVEL="${PD_NIXL_LOG_LEVEL:-$LOG_LEVEL_COLOCATED}"

pilot_plan_run_dir "$RUN_ID_ARG" "$CONFIG"
for n in prefill decode proxy; do pilot_require_unused_name "$n"; done
pilot_check_gpu "$PD_PREFILL_GPU"
pilot_check_gpu "$PD_DECODE_GPU"
pilot_check_port_free "$BIND_HOST" "$PD_PREFILL_PORT" "prefill"
pilot_check_port_free "$BIND_HOST" "$PD_DECODE_PORT" "decode"
pilot_check_port_free "$BIND_HOST" "$PD_PROXY_PORT" "proxy"
pilot_check_snapshot "$MODEL_ID" "$TARGET_REVISION" "target"
if [ "$CONFIG" = "M4" ]; then pilot_check_snapshot "$DRAFT_MODEL_ID" "$DRAFT_REVISION" "draft"; fi

pilot_create_run_dir "$CONFIG" "pd-nixl"
{
  printf 'kv_connector=NixlConnector\n'
  printf 'ucx_tls=%s\n' "${PD_UCX_TLS:-<unset: UCX default>}"
  printf 'visible_both=%s\n' "${PD_VISIBLE_BOTH:-0}"
  printf 'extra_env=%s\n' "${PD_EXTRA_ENV:-}"
  printf 'proxy=%s sha256=%s\n' "$PROXY" "$PROXY_PIN_SHA256"
} >>"$RUN_DIR/deployment.txt"

KV_JSON_P='{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"}'
KV_JSON_D='{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'
pilot_json_check "prefill kv-transfer-config" "$KV_JSON_P"
pilot_json_check "decode kv-transfer-config" "$KV_JSON_D"

# PD_VISIBLE_BOTH=1: each worker sees BOTH GPUs, its own first (P "0,1", D "1,0"), so UCX
# can use CUDA IPC / peer access between the two processes. Each engine still runs on its
# first visible device only (TP=1).
nixl_worker() { # NAME GPU PORT KV_JSON SIDE_PORT
  local vis="$2"
  if [ "${PD_VISIBLE_BOTH:-0}" = "1" ]; then
    if [ "$2" = "$PD_PREFILL_GPU" ]; then vis="$PD_PREFILL_GPU,$PD_DECODE_GPU"; else vis="$PD_DECODE_GPU,$PD_PREFILL_GPU"; fi
  fi
  pilot_common_proc_env "$vis" "$NIXL_LOG_LEVEL"
  PROC_ENV+=("VLLM_NIXL_SIDE_CHANNEL_PORT=$5" "UCX_NET_DEVICES=${PD_UCX_NET_DEVICES:-all}")
  if [ -n "${PD_UCX_TLS:-}" ]; then PROC_ENV+=("UCX_TLS=$PD_UCX_TLS"); fi
  # PD_EXTRA_ENV: space-separated KEY=VALUE pairs for both workers, e.g. VLLM_KV_CACHE_LAYOUT=BLNHC
  # (cross-layer contiguous KV blocks: one NIXL descriptor per block instead of one per layer).
  local kv; for kv in ${PD_EXTRA_ENV:-}; do PROC_ENV+=("$kv"); done
  pilot_build_serve_cmd "$3"
  pilot_add_scheduler_args chunked "$PD_MAX_NUM_BATCHED_TOKENS" "$PD_LONG_PREFILL_TOKEN_THRESHOLD"
  if [ "$CONFIG" = "M4" ]; then pilot_add_speculation_args; fi
  PROC_CMD+=(--kv-transfer-config "$4")
}

nixl_worker prefill "$PD_PREFILL_GPU" "$PD_PREFILL_PORT" "$KV_JSON_P" "$P_SIDE_PORT"
pilot_launch prefill worker "$BIND_HOST" "$PD_PREFILL_PORT" \
  "config=$CONFIG" "gpu=$PD_PREFILL_GPU" "kv_role=kv_producer" \
  "health_url=http://$BIND_HOST:$PD_PREFILL_PORT/health"

nixl_worker decode "$PD_DECODE_GPU" "$PD_DECODE_PORT" "$KV_JSON_D" "$D_SIDE_PORT"
pilot_launch decode worker "$BIND_HOST" "$PD_DECODE_PORT" \
  "config=$CONFIG" "gpu=$PD_DECODE_GPU" "kv_role=kv_consumer" \
  "health_url=http://$BIND_HOST:$PD_DECODE_PORT/health"

pd_fail() {
  pilot_warn "$1"
  pilot_warn "stop with: launch/stop_all.sh $RUN_ID"
  exit 1
}
if ! pilot_is_dry_run; then
  pilot_wait_all_ready "$WORKER_READY_TIMEOUT_S" "$RUN_DIR/procs/prefill.proc" "$RUN_DIR/procs/decode.proc" ||
    pd_fail "prefill/decode workers did not become ready"
fi

PROC_ENV=("PYTHONUNBUFFERED=1")
PROC_CMD=(
  "$PILOT_PYTHON_BIN_RESOLVED" "$PROXY"
  --host "$BIND_HOST" --port "$PD_PROXY_PORT"
  --prefiller-hosts "$BIND_HOST" --prefiller-ports "$PD_PREFILL_PORT"
  --decoder-hosts "$BIND_HOST" --decoder-ports "$PD_DECODE_PORT"
)
pilot_launch proxy proxy "$BIND_HOST" "$PD_PROXY_PORT" \
  "config=$CONFIG" \
  "ready_log_line=Application startup complete."

if pilot_is_dry_run; then pilot_info "run directory: $RUN_DIR"; exit 0; fi
pilot_wait_all_ready "$PROXY_READY_TIMEOUT_S" "$RUN_DIR/procs/proxy.proc" ||
  pd_fail "the proxy did not start"
pilot_info "run directory: $RUN_DIR"
pilot_info "client base URL (proxy): http://$BIND_HOST:$PD_PROXY_PORT  workers: P $PD_PREFILL_PORT, D $PD_DECODE_PORT"
exec bash "$PILOT_LAUNCH_DIR/wait_ready.sh" "$RUN_DIR"
