#!/usr/bin/env bash
# launch/serve_colocated.sh -- start ONE colocated replica for configuration B0, M1 or M3.
# Call it twice (two GPUs, two ports, the SAME run_id) for the two-replica deployments.
#
#   launch/serve_colocated.sh <B0|M1|M3> <gpu_id> <port> <run_id> [replica_name]
#
#   B0  continuous batching, ordinary decode   (chunked prefill off; see B0_MODE)
#   M1  chunked prefill, ordinary decode
#   M3  chunked prefill + EAGLE-3 speculation, K = NUM_SPECULATIVE_TOKENS
#
# Status: flag names and defaults are verified in the pinned source (vLLM v0.32.0, commit
# 5df63a7203cdb9328d824a27b682e77c7b9928be; "# src:" comments here and in _lib.sh). The
# composed command is untested until GPU. This script cannot be executed on the Mac it
# was written on, except with PILOT_DRY_RUN=1, which starts nothing.
#
# Writes <RUN_ROOT>/<run_id>/<replica_name>.{cmd.sh,argv.txt,env,log,notices.txt} and
# procs/<replica_name>.proc. It never deletes or overwrites anything, never downloads a
# model without saying so, and returns as soon as the process is started: run
# launch/wait_ready.sh <run_id> next.
set -euo pipefail

# shellcheck source=launch/_lib.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_lib.sh"

usage() {
  sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

[ "$#" -ge 4 ] && [ "$#" -le 5 ] || usage
CONFIG="$1"
GPU_ID="$2"
PORT="$3"
RUN_ID_ARG="$4"
NAME="${5:-replica-gpu$GPU_ID}"

case "$CONFIG" in
  B0 | M1 | M3) ;;
  M2 | M4) pilot_usage_die "$CONFIG is a prefill/decode configuration; use launch/serve_pd.sh" ;;
  *) pilot_usage_die "configuration must be B0, M1 or M3, got '$CONFIG'" ;;
esac

pilot_load_common_env
pilot_validate_common
pilot_resolve_bins
pilot_require_target_revision
pilot_resolve_runner

if ! { [ "$GPU_ID" = "$REPLICA_A_GPU" ] && [ "$PORT" = "$REPLICA_A_PORT" ]; } &&
  ! { [ "$GPU_ID" = "$REPLICA_B_GPU" ] && [ "$PORT" = "$REPLICA_B_PORT" ]; }; then
  pilot_warn "GPU $GPU_ID / port $PORT is not one of the declared replica pairs in common.env ($REPLICA_A_GPU:$REPLICA_A_PORT, $REPLICA_B_GPU:$REPLICA_B_PORT)"
fi

pilot_plan_run_dir "$RUN_ID_ARG" "$CONFIG"
pilot_require_unused_name "$NAME"

pilot_check_gpu "$GPU_ID"
pilot_check_port_free "$BIND_HOST" "$PORT" "replica"
pilot_check_snapshot "$MODEL_ID" "$TARGET_REVISION" "target"
if [ "$CONFIG" = "M3" ]; then
  pilot_check_snapshot "$DRAFT_MODEL_ID" "$DRAFT_REVISION" "draft"
fi

# Every refusal is above this line; from here on the run directory is written.
pilot_create_run_dir "$CONFIG" "colocated"

pilot_common_proc_env "$GPU_ID" "$LOG_LEVEL_COLOCATED"
pilot_build_serve_cmd "$PORT"

case "$CONFIG" in
  B0)
    if [ "$B0_MODE" = "no_chunked_prefill" ]; then
      pilot_notice "B0 runs with --no-enable-chunked-prefill. The pin logs: 'This model does not officially support disabling chunked prefill. Disabling this manually may cause the engine to crash or produce incorrect outputs.' (src: vllm/engine/arg_utils.py:3000-3009). B0 needs its own correctness smoke test at Gate B."
      pilot_add_scheduler_args no_chunk "$B0_MAX_NUM_BATCHED_TOKENS" "$B0_LONG_PREFILL_TOKEN_THRESHOLD"
    else
      pilot_notice "B0 FALLBACK in use: chunked prefill ON with a full-context token budget. This is NOT 'no chunking' (a prompt can still be split, src: vllm/v1/core/sched/scheduler.py:1169); report it under that name (docs/configuration/optimization.md:67)."
      pilot_add_scheduler_args chunked "$B0_MAX_NUM_BATCHED_TOKENS" "$B0_LONG_PREFILL_TOKEN_THRESHOLD"
    fi
    ;;
  M1)
    pilot_add_scheduler_args chunked "$CHUNKED_MAX_NUM_BATCHED_TOKENS" "$CHUNKED_LONG_PREFILL_TOKEN_THRESHOLD"
    ;;
  M3)
    pilot_add_scheduler_args chunked "$CHUNKED_MAX_NUM_BATCHED_TOKENS" "$CHUNKED_LONG_PREFILL_TOKEN_THRESHOLD"
    pilot_add_speculation_args
    ;;
esac

pilot_launch "$NAME" worker "$BIND_HOST" "$PORT" \
  "config=$CONFIG" \
  "gpu=$GPU_ID" \
  "health_url=http://$BIND_HOST:$PORT/health"

if [ "${#PILOT_UNRESOLVED[@]}" -gt 0 ]; then
  pilot_info "DRY RUN finished with ${#PILOT_UNRESOLVED[@]} unresolved TODO(GATE-A) item(s); the recorded command is not launchable."
fi
pilot_info "run directory: $RUN_DIR"
pilot_info "next: launch/wait_ready.sh $RUN_ID    (stop with: launch/stop_all.sh $RUN_ID)"
