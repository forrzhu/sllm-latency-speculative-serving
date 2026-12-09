#!/usr/bin/env bash
# launch/serve_pd.sh -- start the Mooncake prefill/decode deployment for M2 or M4:
# one prefill worker (GPU PD_PREFILL_GPU), one decode worker (GPU PD_DECODE_GPU) and the
# native example proxy.
#
#   launch/serve_pd.sh <M2|M4> <protocol> <run_id>
#
#   M2        ordinary decode on both workers
#   M4        the same EAGLE-3 drafter on BOTH workers, K = NUM_SPECULATIVE_TOKENS on both
#   protocol  REQUIRED, no default: the Mooncake transport string written into
#             kv_connector_extra_config.mooncake_protocol on both workers (rdma | tcp).
#             The pin's own default is "rdma" when the key is absent; this script never
#             relies on it.
#
# Status: flag, key and env names are verified in the pinned source (vLLM v0.32.0, commit
# 5df63a7203cdb9328d824a27b682e77c7b9928be; "# src:" comments). The launch recipe as a
# combination is untested until GPU. Use PILOT_DRY_RUN=1 to compose and record the three
# commands without starting anything.
#
# The script starts P and D, waits until both answer /health and P's bootstrap server
# lists an engine, then starts the proxy and waits for its ready line. It never deletes
# or overwrites anything. If a step fails it leaves the already started processes
# running and says how to stop them (launch/stop_all.sh <run_id>).
set -euo pipefail

# shellcheck source=launch/_lib.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

usage() {
  sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

[ "$#" -eq 3 ] || usage
CONFIG="$1"
PROTOCOL="$2"
RUN_ID_ARG="$3"

case "$CONFIG" in
  M2 | M4) ;;
  B0 | M1 | M3) pilot_usage_die "$CONFIG is a colocated configuration; use launch/serve_colocated.sh" ;;
  *) pilot_usage_die "configuration must be M2 or M4, got '$CONFIG'" ;;
esac
case "$PROTOCOL" in
  '' | *[!a-z0-9_]*) pilot_usage_die "protocol must be an explicit lower-case Mooncake protocol string, got '$PROTOCOL'" ;;
esac

pilot_load_common_env
pilot_validate_common
pilot_resolve_bins
pilot_require_target_revision
pilot_resolve_runner

MC_PY="vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"

# ---------------------------------------------------------------- transport, explicit
# src: vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1202-1204 reads kv_connector_extra_config["mooncake_protocol"], default "rdma";
#      vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1211-1215 passes it unvalidated to TransferEngine.initialize and raises
#      RuntimeError("Mooncake Transfer Engine initialization failed.") on a non-zero return.
case "$PROTOCOL" in
  rdma | tcp) ;;
  *)
    pilot_todo_gate_a "no launch recipe for Mooncake protocol '$PROTOCOL'" \
      "Only 'rdma' (the pin's default, src: $MC_PY:1202-1204) and 'tcp' have a recipe here." \
      "The set of strings TransferEngine.initialize accepts is NOT FOUND AT PIN (it is inside the Mooncake wheel)." \
      "For nvlink_intra the Mooncake web docs (web, not pinned: https://kvcache-ai.github.io/Mooncake/getting_started/supported-protocols.html)" \
      "name MC_INTRANODE_NVLINK=true; GPU visibility per process is unknown. Extend this script after Gate C, do not guess."
    ;;
esac
case " $MOONCAKE_PROTOCOLS_ACKNOWLEDGED " in
  *" $PROTOCOL "*) ;;
  *)
    pilot_todo_gate_a "protocol '$PROTOCOL' is not listed in MOONCAKE_PROTOCOLS_ACKNOWLEDGED" \
      "vLLM does not validate the protocol string and only logs the CONFIGURED value" \
      "('The Mooncake Transfer Engine is using %s as its protocol.', src: $MC_PY:1208-1210)." \
      "No pinned test or doc runs MooncakeConnector over tcp with CUDA KV memory (NOT FOUND AT PIN; upstream CI uses RDMA)." \
      "After checking the host (env/collect_manifest.sh: RDMA devices, Mooncake version) add '$PROTOCOL' to MOONCAKE_PROTOCOLS_ACKNOWLEDGED." \
      "The EFFECTIVE transport must then be read from Mooncake's own output in prefill.log / decode.log (format NOT FOUND AT PIN)."
    ;;
esac

RDMA_DEVICES=""
if [ -d /sys/class/infiniband ]; then
  RDMA_DEVICES="$({ ls -A /sys/class/infiniband 2>/dev/null || true; } | tr '\n' ' ')"
fi
MC_EXTRA_ENV=""
if [ -n "${MC_FORCE_TCP+x}" ]; then
  pilot_die "MC_FORCE_TCP is already set in the calling environment; unset it. This script sets it only from MOONCAKE_FORCE_TCP in common.env so the run directory records one source of truth."
fi
if [ "$PROTOCOL" = "tcp" ]; then
  if [ -n "$RDMA_DEVICES" ]; then
    case "$MOONCAKE_FORCE_TCP" in
      1) MC_EXTRA_ENV="MC_FORCE_TCP=1" ;; # src: docs/features/mooncake_ec_connector_usage.md:119-120, :128 (EC connector only)
      0) ;;
      *)
        pilot_todo_gate_a "protocol tcp on a host with RDMA device(s) [$RDMA_DEVICES] and MOONCAKE_FORCE_TCP undecided" \
          "The pin says, for the EC connector only: 'With TCP, also export MC_FORCE_TCP=1' so the engine 'does not auto-select RDMA when an HCA is present'" \
          "(src: docs/features/mooncake_ec_connector_usage.md:119-120, :128). Whether it affects MooncakeConnector is NOT FOUND AT PIN." \
          "Set MOONCAKE_FORCE_TCP to 1 or 0 in common.env and record which transport Mooncake reports."
        ;;
    esac
  elif [ "$MOONCAKE_FORCE_TCP" = "1" ]; then
    MC_EXTRA_ENV="MC_FORCE_TCP=1" # explicit choice in common.env; src: docs/features/mooncake_ec_connector_usage.md:128 (EC connector only)
  fi
elif [ "$PROTOCOL" = "rdma" ] && [ -z "$RDMA_DEVICES" ] && ! pilot_is_dry_run; then
  pilot_todo_gate_a "protocol rdma requested but no RDMA device is visible under /sys/class/infiniband" \
    "What Mooncake does in this case is NOT FOUND AT PIN. The Mooncake web docs (web, not pinned) describe an automatic TCP fallback," \
    "while vLLM would still log 'using rdma as its protocol' (src: $MC_PY:1208-1210): a silent default transport." \
    "Request 'tcp' explicitly instead, or expose the RDMA device to this container."
fi

# ---------------------------------------------------------------- environment guards
# Any KV connector + PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True raises ValueError at
# startup unless the cumem allocator is on. src: vllm/config/vllm.py:1194-1232
case "${PYTORCH_CUDA_ALLOC_CONF:-}" in
  *expandable_segments:True*)
    pilot_die "PYTORCH_CUDA_ALLOC_CONF contains expandable_segments:True; vLLM rejects it with a KV connector (vllm/config/vllm.py:1217-1232). Unset it (provider templates sometimes set it)."
    ;;
esac
if [ -n "${OPENAI_API_KEY:-}" ]; then
  pilot_warn "OPENAI_API_KEY is set in the calling environment; the proxy forwards it as 'Authorization: Bearer ...' to both local workers (src: examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:267, :291). Unset it unless that is intended."
fi
[ "$PD_PREFILL_GPU" != "$PD_DECODE_GPU" ] || pilot_die "PD_PREFILL_GPU and PD_DECODE_GPU must differ"

# The proxy file is not part of the installed vllm package.
if pilot_is_todo "$PROXY_SCRIPT"; then
  pilot_todo_gate_a "PROXY_SCRIPT is not set" \
    "Point it at examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py from commit $VLLM_COMMIT" \
    "(env/install.md step 6). Whether the pilot image ships the examples/ directory is untested until GPU."
else
  [ -r "$PROXY_SCRIPT" ] || pilot_die "PROXY_SCRIPT is not readable: $PROXY_SCRIPT"
  PROXY_SHA="$(pilot_sha256 "$PROXY_SCRIPT")"
  [ "$PROXY_SHA" = "$PROXY_SCRIPT_SHA256" ] ||
    pilot_die "PROXY_SCRIPT sha256 is $PROXY_SHA, expected the pinned $PROXY_SCRIPT_SHA256. If this is a deliberately patched copy, change PROXY_SCRIPT_SHA256 in common.env and say so in the report."
fi

if ! pilot_is_dry_run; then
  # src: vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:79-87 (import), :1178-1180 ("Mooncake is not available"); upstream canary
  #      tests/v1/kv_connector/mooncake_integration/test_mooncake_imports.py:22
  "$PILOT_PYTHON_BIN_RESOLVED" -c 'import mooncake.engine' ||
    pilot_die "'import mooncake.engine' failed in $PILOT_PYTHON_BIN_RESOLVED. Missing wheel or CUDA-major mismatch (docs/features/mooncake_connector_usage.md:13-15); see env/install.md step 4."
  # src: examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:14-16, :370
  "$PILOT_PYTHON_BIN_RESOLVED" -c 'import httpx, fastapi, uvicorn' ||
    pilot_die "the proxy needs httpx, fastapi and uvicorn in $PILOT_PYTHON_BIN_RESOLVED (env/install.md step 6)"
fi

pilot_plan_run_dir "$RUN_ID_ARG" "$CONFIG"
pilot_require_unused_name prefill
pilot_require_unused_name decode
pilot_require_unused_name proxy

pilot_check_gpu "$PD_PREFILL_GPU"
pilot_check_gpu "$PD_DECODE_GPU"
pilot_check_port_free "$BIND_HOST" "$PD_PREFILL_PORT" "prefill"
pilot_check_port_free "$BIND_HOST" "$PD_DECODE_PORT" "decode"
pilot_check_port_free "$BIND_HOST" "$PD_PROXY_PORT" "proxy"
pilot_check_port_free "127.0.0.1" "$PD_BOOTSTRAP_PORT" "Mooncake bootstrap"
pilot_check_snapshot "$MODEL_ID" "$TARGET_REVISION" "target"
if [ "$CONFIG" = "M4" ]; then
  pilot_check_snapshot "$DRAFT_MODEL_ID" "$DRAFT_REVISION" "draft"
fi

# Every refusal is above this line; from here on the run directory is written.
pilot_create_run_dir "$CONFIG" "pd"
printf 'mooncake_protocol_configured=%s\n' "$PROTOCOL" >>"$RUN_DIR/deployment.txt"
printf 'rdma_devices_visible=%s\n' "${RDMA_DEVICES:-none}" >>"$RUN_DIR/deployment.txt"

pilot_notice "Transport: configured mooncake_protocol='$PROTOCOL' on both workers. vLLM logs the configured string only; the effective transport is not established by these scripts (pilot-plan.md: 'Do not infer loopback TCP, RDMA, or NVLink from the phrase same host')."
pilot_notice "Exposure: P's embedded bootstrap HTTP server binds 0.0.0.0:$PD_BOOTSTRAP_PORT regardless of --host (src: $MC_PY:1283-1287) and the ZMQ side channel binds a random port on the address from get_ip() (src: $MC_PY:1443-1449). Check the host firewall on a machine with a public address."

# Keys of --kv-transfer-config (unknown top-level keys are rejected, src: vllm/config/utils.py:70-71):
#   kv_connector               src: vllm/config/kv_transfer.py:60; registered name at vllm/distributed/kv_transfer/kv_connector/factory.py:225-229
#   kv_role                    src: vllm/config/kv_transfer.py:71-73, :114-124
#   kv_load_failure_policy     src: vllm/config/kv_transfer.py:88-91 (decode worker)
#   kv_connector_extra_config  src: vllm/config/kv_transfer.py:78-79 (free dict: a misspelled key is silent)
#     mooncake_protocol        src: vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1202-1204
# engine_id is left unset on purpose (fresh uuid per process, src: vllm/config/kv_transfer.py:111-112).
KV_JSON_P="$(printf '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake_protocol":"%s"}}' "$PROTOCOL")"
KV_JSON_D="$(printf '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_load_failure_policy":"%s","kv_connector_extra_config":{"mooncake_protocol":"%s"}}' "$PD_KV_LOAD_FAILURE_POLICY" "$PROTOCOL")"
pilot_json_check "prefill kv-transfer-config" "$KV_JSON_P"
pilot_json_check "decode kv-transfer-config" "$KV_JSON_D"

# pd_worker ROLE_NAME GPU PORT KV_JSON
# P and D get identical arguments apart from GPU, port, kv_role (+ failure policy on D)
# and the bootstrap port on P (interface/mooncake-pd.md section 6.1).
pd_worker() {
  local wname="$1" gpu="$2" port="$3" kvjson="$4"
  pilot_common_proc_env "$gpu" "$LOG_LEVEL_PD"
  PROC_ENV+=("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=$PD_ABORT_REQUEST_TIMEOUT_S") # src: vllm/envs.py:268, :1913-1915; docs/features/mooncake_connector_usage.md:66-68
  if [ "$wname" = "prefill" ]; then
    PROC_ENV+=("VLLM_MOONCAKE_BOOTSTRAP_PORT=$PD_BOOTSTRAP_PORT") # src: vllm/envs.py:242, :1783-1785; docs/features/mooncake_connector_usage.md:46-50
  fi
  if [ -n "$PD_HOST_IP" ]; then
    PROC_ENV+=("VLLM_HOST_IP=$PD_HOST_IP")    # src: vllm/envs.py:15, :722; vllm/utils/network_utils.py:52-63
  fi
  if [ -n "$MC_EXTRA_ENV" ]; then
    PROC_ENV+=("$MC_EXTRA_ENV")               # src: docs/features/mooncake_ec_connector_usage.md:119-120, :128 (EC connector only; effect on MooncakeConnector NOT FOUND AT PIN)
  fi
  pilot_build_serve_cmd "$port"
  pilot_add_scheduler_args chunked "$PD_MAX_NUM_BATCHED_TOKENS" "$PD_LONG_PREFILL_TOKEN_THRESHOLD"
  if [ "$CONFIG" = "M4" ]; then
    pilot_add_speculation_args
  fi
  PROC_CMD+=(--kv-transfer-config "$kvjson")  # src: vllm/engine/arg_utils.py:1842-1844; docs/features/mooncake_connector_usage.md:24, :30
}

pd_fail() {
  pilot_warn "$1"
  pilot_warn "The P/D deployment is incomplete. Processes already started are recorded in $RUN_DIR/procs; stop them with: launch/stop_all.sh $RUN_ID"
  exit 1
}

pd_worker prefill "$PD_PREFILL_GPU" "$PD_PREFILL_PORT" "$KV_JSON_P"
pilot_launch prefill worker "$BIND_HOST" "$PD_PREFILL_PORT" \
  "config=$CONFIG" \
  "gpu=$PD_PREFILL_GPU" \
  "kv_role=kv_producer" \
  "health_url=http://$BIND_HOST:$PD_PREFILL_PORT/health" \
  "bootstrap_url=http://127.0.0.1:$PD_BOOTSTRAP_PORT/query"

pd_worker decode "$PD_DECODE_GPU" "$PD_DECODE_PORT" "$KV_JSON_D"
pilot_launch decode worker "$BIND_HOST" "$PD_DECODE_PORT" \
  "config=$CONFIG" \
  "gpu=$PD_DECODE_GPU" \
  "kv_role=kv_consumer" \
  "health_url=http://$BIND_HOST:$PD_DECODE_PORT/health"

if ! pilot_is_dry_run; then
  # P and D may start in parallel: D starts no server and does not contact P at startup
  # (src: vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:2186-2188). The proxy is started only after both are healthy.
  pilot_wait_all_ready "$WORKER_READY_TIMEOUT_S" "$RUN_DIR/procs/prefill.proc" "$RUN_DIR/procs/decode.proc" ||
    pd_fail "prefill/decode workers did not become ready"
fi

# Proxy command line. src: examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py
#   --host / --port                 :139-141
#   --prefill URL [BOOTSTRAP_PORT]  :144-157, parsed at :177-214; bootstrap address = host of
#                                   the --prefill URL + this port (:76-77, :89)
#   --decode URL                    :160-167
# Upstream invocation: docs/features/mooncake_connector_usage.md:36;
#                      examples/disaggregated/mooncake_connector/run_mooncake_connector.sh:164, :182, :190
# PYTHONUNBUFFERED is a CPython variable, not a vLLM one: the proxy reports readiness with
# print() (:60, :63), which would otherwise stay in a block buffer when stdout is a file.
PROC_ENV=("PYTHONUNBUFFERED=1")
PROC_CMD=(
  "$PILOT_PYTHON_BIN_RESOLVED" "$PROXY_SCRIPT"
  --host "$BIND_HOST"
  --port "$PD_PROXY_PORT"
  --prefill "http://$BIND_HOST:$PD_PREFILL_PORT" "$PD_BOOTSTRAP_PORT"
  --decode "http://$BIND_HOST:$PD_DECODE_PORT"
)
pilot_launch proxy proxy "$BIND_HOST" "$PD_PROXY_PORT" \
  "config=$CONFIG" \
  "ready_log_line=All prefiller instances are ready."

if pilot_is_dry_run; then
  if [ "${#PILOT_UNRESOLVED[@]}" -gt 0 ]; then
    pilot_info "DRY RUN finished with ${#PILOT_UNRESOLVED[@]} unresolved TODO(GATE-A) item(s); the recorded commands are not launchable."
  fi
  pilot_info "run directory: $RUN_DIR"
  exit 0
fi

pilot_wait_all_ready "$PROXY_READY_TIMEOUT_S" "$RUN_DIR/procs/proxy.proc" ||
  pd_fail "the proxy did not report 'All prefiller instances are ready.'"

pilot_info "run directory: $RUN_DIR"
pilot_info "client base URL (proxy): http://$BIND_HOST:$PD_PROXY_PORT    /tokenize and /metrics: worker ports $PD_PREFILL_PORT (P), $PD_DECODE_PORT (D)"
pilot_info "after ANY restart of the prefill worker, restart the proxy and the decode worker too (fresh engine_id per process, src: vllm/config/kv_transfer.py:111-112; proxy reads it once, mooncake_connector_proxy.py:38-63)"
exec bash "$PILOT_LAUNCH_DIR/wait_ready.sh" "$RUN_DIR"
