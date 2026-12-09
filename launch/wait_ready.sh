#!/usr/bin/env bash
# launch/wait_ready.sh -- wait until every process recorded in a run directory is ready,
# then save the native read-backs of what the servers actually resolved.
#
#   launch/wait_ready.sh <run_id | /path/to/run_dir> [timeout_s]
#
# Ready means:
#   worker   GET /health returns 200          src: vllm/entrypoints/serve/instrumentator/health.py:22-33
#   prefill  additionally GET <bootstrap>/query returns a non-empty JSON object
#                                             src: vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_utils.py:56, :177-178
#   proxy    its log contains "All prefiller instances are ready." (the proxy has no health route)
#                                             src: examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:62-63, :356-363
# Exit status: 0 all ready; 1 a process died or the timeout expired (its last log lines
# are printed). The script starts nothing, stops nothing and deletes nothing.
#
# Status: the probes are verified in the pinned source; their behaviour against a real
# server is untested until GPU. The waiting logic was tested locally against stub
# processes only. The log lines listed under "read-back" are expectations from source:
# "NOT SEEN" below is information for Gate A, not a failure of this script.
set -euo pipefail

# shellcheck source=launch/_lib.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

[ "$#" -ge 1 ] && [ "$#" -le 2 ] || {
  sed -n '2,6p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

pilot_load_common_env
pilot_resolve_run_dir "$1"
TIMEOUT="${2:-$WORKER_READY_TIMEOUT_S}"
pilot_is_uint "$TIMEOUT" || pilot_usage_die "timeout must be an integer number of seconds"

PROCS=()
for f in "$RUN_DIR"/procs/*.proc; do
  [ -e "$f" ] || continue
  [ -e "${f%.proc}.stopped" ] && continue
  PROCS+=("$f")
done
[ "${#PROCS[@]}" -gt 0 ] || pilot_die "no running-process records in $RUN_DIR/procs (dry run, or already stopped)"

pilot_wait_all_ready "$TIMEOUT" "${PROCS[@]}" || exit 1

# ---------------------------------------------------------------- read-backs
# readback_line FILE LOG PATTERN SOURCE
readback_line() {
  local out="$1" log="$2" pat="$3" src="$4" mode="${5:-fixed}" hit
  if [ "$mode" = "regex" ]; then
    hit="$(grep -E -m 1 -- "$pat" "$log" 2>/dev/null || true)"
  else
    hit="$(grep -F -m 1 -- "$pat" "$log" 2>/dev/null || true)"
  fi
  if [ -n "$hit" ]; then
    printf 'SEEN      [%s]\n          %s\n' "$src" "$hit" >>"$out"
  else
    printf 'NOT SEEN  [%s]\n          pattern: %s\n' "$src" "$pat" >>"$out"
  fi
}

for f in "${PROCS[@]}"; do
  name="$(pilot_proc_get "$f" name)"
  role="$(pilot_proc_get "$f" role)"
  log="$(pilot_proc_get "$f" log)"
  host="$(pilot_proc_get "$f" host)"
  port="$(pilot_proc_get "$f" port)"
  config="$(pilot_proc_get "$f" config)"
  kv_role="$(pilot_proc_get "$f" kv_role)"
  [ "$role" = "worker" ] || continue
  out="$RUN_DIR/$name.readback.txt"
  {
    printf '# Read-back for %s (config %s) written %s\n' "$name" "$config" "$(pilot_utc)"
    printf '# Patterns are log templates read in the pinned source; a first real run decides whether they appear.\n'
  } >"$out"
  readback_line "$out" "$log" "non-default args:" "vllm/entrypoints/serve/utils/api_utils.py:284-286"
  readback_line "$out" "$log" "Initializing a V1 LLM engine" "vllm/v1/engine/core.py:133-137"
  readback_line "$out" "$log" "Using V2 Model Runner" "vllm/v1/worker/gpu_worker.py:517-518 (absent means Model Runner V1)"
  readback_line "$out" "$log" "attention backend out of potential backends" "vllm/platforms/cuda.py:506-514 (automatic selection)"
  # The argument of 'Using %s backend.' is an AttentionBackendEnum member, a plain Enum
  # without __str__ (vllm/v1/attention/backends/registry.py:34), so the line reads
  # 'Using AttentionBackendEnum.FLASH_ATTN backend.'. Python Enum formatting, untested until GPU.
  readback_line "$out" "$log" "Using (AttentionBackendEnum\\.)?[A-Z0-9_]+ backend\\." "vllm/platforms/cuda.py:446 (forced backend: 'Using %s backend.')" regex
  readback_line "$out" "$log" "Using FlashAttention version" "vllm/v1/attention/backends/flash_attn.py:1117-1120"
  readback_line "$out" "$log" "Chunked prefill is enabled with max_num_batched_tokens=" "vllm/config/scheduler.py:306-310 (only when chunking is on)"
  readback_line "$out" "$log" "does not officially support disabling chunked prefill" "vllm/engine/arg_utils.py:3005-3008 (expected for strict B0 only)"
  readback_line "$out" "$log" "Model loading took" "vllm/v1/worker/gpu/model_runner.py:424-428 (includes draft weights)"
  readback_line "$out" "$log" "Available KV cache memory:" "vllm/v1/worker/gpu_worker.py:759-762"
  readback_line "$out" "$log" "KV cache size:" "vllm/v1/core/kv_cache_utils.py:2327-2334"
  readback_line "$out" "$log" "SECURITY WARNING: Development endpoints are enabled" "vllm/entrypoints/serve/__init__.py:43-47"
  case "$config" in
    M3 | M4)
      readback_line "$out" "$log" "Using Eagle3 auxiliary layers from" "vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:25-30"
      ;;
  esac
  if [ -n "$kv_role" ]; then
    MC="vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"
    readback_line "$out" "$log" "Initializing Mooncake Transfer Engine worker" "$MC:1181"
    readback_line "$out" "$log" "The Mooncake Transfer Engine is using" "$MC:1208-1210 (CONFIGURED protocol string, not the effective transport)"
    readback_line "$out" "$log" "Mooncake Transfer Engine initialized at" "$MC:1219-1223 (DEBUG)"
    readback_line "$out" "$log" "MooncakeConnector setting KV cache layout to LBHNC" "$MC:744-748"
    readback_line "$out" "$log" "Registering KV_Caches." "$MC:1979"
    readback_line "$out" "$log" "registered block_lens=" "$MC:2180-2184 (DEBUG)"
    n="$(grep -c -F -- "Mooncake register view layer=" "$log" 2>/dev/null || true)"
    printf 'COUNT     [%s:2804-2819 (DEBUG, one line per registered layer)]\n          "Mooncake register view layer=" lines: %s\n' "$MC" "${n:-0}" >>"$out"
    if [ "$kv_role" = "kv_producer" ]; then
      readback_line "$out" "$log" "Mooncake Bootstrap Server started at" "vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_utils.py:108"
    fi
    printf 'TODO(GATE-A) effective transport: read the non-vLLM (Mooncake) lines around engine init in %s by eye; their format is NOT FOUND AT PIN.\n' "$log" >>"$out"
  fi
  # Full resolved VllmConfig, including scheduler_config. Needs VLLM_SERVER_DEV_MODE=1.
  # src: vllm/entrypoints/serve/dev/server_info/api_router.py:43-59; vllm/entrypoints/launchers/api_server/routers.py:40-43
  if [ "$SERVER_DEV_MODE" = "1" ]; then
    if pilot_http_get "http://$host:$port/server_info?config_format=json" "$RUN_DIR/$name.server_info.json"; then
      printf 'SAVED     /server_info?config_format=json -> %s.server_info.json\n' "$name" >>"$out"
    else
      printf 'NOT SAVED /server_info?config_format=json did not return 200\n' >>"$out"
    fi
  fi
  pilot_info "read-back written: $out"
done

{
  printf 'ready_utc=%s\n' "$(pilot_utc)"
  for f in "${PROCS[@]}"; do printf 'ready=%s\n' "$(pilot_proc_get "$f" name)"; done
} >>"$RUN_DIR/ready.txt"
pilot_info "all ${#PROCS[@]} process(es) in $RUN_DIR are ready"
