#!/usr/bin/env bash
# launch/_lib.sh -- shared helpers for the pilot launch scripts. Sourced, never executed.
#
# Status: the vLLM flags, keys and env vars composed here are "verified in pinned source"
# (vLLM v0.32.0, commit 5df63a7203cdb9328d824a27b682e77c7b9928be) for NAME and DEFAULT;
# each carries "# src: path:line" (source-relative). The composed commands are
# "untested until GPU". The process plumbing (run directory, pid records, readiness wait,
# stop) is "tested locally" against stub executables only; see launch/README.md.
#
# Written for bash >= 3.2 (macOS /bin/bash) and bash 5 (Linux): no associative arrays,
# no mapfile, no ${var,,}.

PILOT_UNRESOLVED=()          # TODO(GATE-A) items hit during a dry run
PILOT_NOTICES=()             # notices copied into the run directory

pilot_die()       { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
pilot_usage_die() { printf 'USAGE ERROR: %s\n' "$*" >&2; exit 2; }
pilot_warn()      { printf 'WARNING: %s\n' "$*" >&2; }
pilot_info()      { printf '%s\n' "$*" >&2; }
pilot_notice()    { PILOT_NOTICES+=("$*"); printf 'NOTICE: %s\n' "$*" >&2; }
pilot_utc()       { date -u +%Y-%m-%dT%H:%M:%SZ; }
pilot_is_dry_run() { [ "${PILOT_DRY_RUN:-0}" = "1" ]; }

# pilot_todo_gate_a TITLE [EXPLANATION LINE...]
# A real launch exits with status 3. A dry run (PILOT_DRY_RUN=1) starts nothing, so it
# records the item and continues in order to show the composed command.
pilot_todo_gate_a() {
  local title="$1" line
  shift
  printf 'TODO(GATE-A) unresolved: %s\n' "$title" >&2
  for line in "$@"; do printf '    %s\n' "$line" >&2; done
  if pilot_is_dry_run; then
    PILOT_UNRESOLVED+=("$title")
    return 0
  fi
  printf 'Refusing to launch. Resolve it in %s (see launch/README.md).\n' \
    "${PILOT_COMMON_ENV:-launch/common.env}" >&2
  exit 3
}

pilot_is_todo() { case "${1:-}" in TODO_GATE_A*) return 0 ;; esac; return 1; }

pilot_is_sha40() {
  case "${1:-}" in '' | *[!0-9a-f]*) return 1 ;; esac
  [ "${#1}" -eq 40 ]
}

pilot_is_uint() { case "${1:-}" in '' | *[!0-9]*) return 1 ;; esac; return 0; }

pilot_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    pilot_die "neither sha256sum nor shasum is available"
  fi
}

# Single-quote a word for display in a re-runnable shell record.
pilot_shq() {
  case "$1" in
    '' | *[!A-Za-z0-9_@%+=:,./-]*)
      printf "'"
      printf '%s' "$1" | sed "s/'/'\\\\''/g"
      printf "'"
      ;;
    *) printf '%s' "$1" ;;
  esac
}

# ---------------------------------------------------------------- common.env
pilot_load_common_env() {
  PILOT_LAUNCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  PILOT_COMMON_ENV="${PILOT_COMMON_ENV:-$PILOT_LAUNCH_DIR/common.env}"
  [ -r "$PILOT_COMMON_ENV" ] || pilot_die "cannot read common env file: $PILOT_COMMON_ENV"
  # shellcheck source=/dev/null
  . "$PILOT_COMMON_ENV"
  local v
  for v in VLLM_VERSION VLLM_COMMIT MODEL_ID TARGET_REVISION DRAFT_MODEL_ID DRAFT_REVISION \
    SPEC_METHOD NUM_SPECULATIVE_TOKENS DRAFT_TENSOR_PARALLEL_SIZE MAX_MODEL_LEN \
    SERVED_MODEL_NAME DTYPE SEED TENSOR_PARALLEL_SIZE VLLM_BIN PYTHON_BIN PROXY_SCRIPT \
    PROXY_SCRIPT_SHA256 BIND_HOST REPLICA_A_GPU REPLICA_A_PORT REPLICA_B_GPU REPLICA_B_PORT \
    PD_PREFILL_GPU PD_DECODE_GPU PD_PREFILL_PORT PD_DECODE_PORT PD_PROXY_PORT \
    PD_BOOTSTRAP_PORT GPU_MEMORY_UTILIZATION KV_CACHE_MEMORY_BYTES ATTENTION_BACKEND \
    PREFIX_CACHING MAX_NUM_SEQS GENERATION_CONFIG DEFAULT_CHAT_TEMPLATE_KWARGS \
    STREAM_INTERVAL B0_MODE B0_MAX_NUM_BATCHED_TOKENS B0_LONG_PREFILL_TOKEN_THRESHOLD \
    CHUNKED_MAX_NUM_BATCHED_TOKENS CHUNKED_LONG_PREFILL_TOKEN_THRESHOLD \
    PD_MAX_NUM_BATCHED_TOKENS PD_LONG_PREFILL_TOKEN_THRESHOLD ENABLE_PER_REQUEST_METRICS \
    ENABLE_PROMPT_TOKENS_DETAILS ENABLE_FORCE_INCLUDE_USAGE SPEC_DECODE_METRICS \
    GATE_LOGGING SERVER_DEV_MODE LOG_LEVEL_COLOCATED LOG_LEVEL_PD LOG_STATS_INTERVAL_S \
    RUNNER_GENERATION PD_KV_LOAD_FAILURE_POLICY PD_ABORT_REQUEST_TIMEOUT_S \
    MOONCAKE_PROTOCOLS_ACKNOWLEDGED MOONCAKE_FORCE_TCP PD_HOST_IP RUN_ROOT \
    HF_HUB_CACHE_DIR ALLOW_MODEL_DOWNLOAD WORKER_READY_TIMEOUT_S PROXY_READY_TIMEOUT_S \
    STOP_GRACE_S; do
    if [ "${!v-__PILOT_UNSET__}" = "__PILOT_UNSET__" ]; then
      pilot_die "$PILOT_COMMON_ENV does not define $v"
    fi
  done
}

pilot_validate_common() {
  local v
  for v in NUM_SPECULATIVE_TOKENS DRAFT_TENSOR_PARALLEL_SIZE MAX_MODEL_LEN SEED \
    TENSOR_PARALLEL_SIZE PD_PREFILL_PORT PD_DECODE_PORT PD_PROXY_PORT PD_BOOTSTRAP_PORT \
    MAX_NUM_SEQS STREAM_INTERVAL B0_MAX_NUM_BATCHED_TOKENS B0_LONG_PREFILL_TOKEN_THRESHOLD \
    CHUNKED_MAX_NUM_BATCHED_TOKENS CHUNKED_LONG_PREFILL_TOKEN_THRESHOLD \
    PD_MAX_NUM_BATCHED_TOKENS PD_LONG_PREFILL_TOKEN_THRESHOLD PD_ABORT_REQUEST_TIMEOUT_S \
    WORKER_READY_TIMEOUT_S PROXY_READY_TIMEOUT_S STOP_GRACE_S; do
    pilot_is_uint "${!v}" || pilot_die "$v must be a non-negative integer, got '${!v}'"
  done
  [ -z "$KV_CACHE_MEMORY_BYTES" ] || pilot_is_uint "$KV_CACHE_MEMORY_BYTES" ||
    pilot_die "KV_CACHE_MEMORY_BYTES must be empty or an integer"
  pilot_is_sha40 "$DRAFT_REVISION" ||
    pilot_die "DRAFT_REVISION must be a 40-hex commit, got '$DRAFT_REVISION'"
  [ "$TENSOR_PARALLEL_SIZE" = "1" ] ||
    pilot_die "the pilot is TP1 (pilot-plan.md); TENSOR_PARALLEL_SIZE=$TENSOR_PARALLEL_SIZE"
  case "$PREFIX_CACHING" in on | off) ;; *) pilot_die "PREFIX_CACHING must be on or off" ;; esac
  case "$SPEC_DECODE_METRICS" in none | summary | detailed) ;; *)
    pilot_die "SPEC_DECODE_METRICS must be none, summary or detailed" ;;
  esac
  case "$B0_MODE" in no_chunked_prefill | chunked_full_budget_fallback) ;; *)
    pilot_die "B0_MODE must be no_chunked_prefill or chunked_full_budget_fallback" ;;
  esac
  case "$PD_KV_LOAD_FAILURE_POLICY" in fail | recompute) ;; *)
    pilot_die "PD_KV_LOAD_FAILURE_POLICY must be fail or recompute" ;;
  esac
  case "$RUN_ROOT" in /?*) ;; *) pilot_die "RUN_ROOT must be an absolute path, got '$RUN_ROOT'" ;; esac
  # Dev mode registers /server_info and POST /reset_prefix_cache; keep it on loopback.
  # src: vllm/entrypoints/serve/__init__.py:43-47 (SECURITY WARNING log line)
  if [ "$SERVER_DEV_MODE" = "1" ]; then
    case "$BIND_HOST" in 127.0.0.1 | localhost | ::1) ;; *)
      pilot_die "SERVER_DEV_MODE=1 requires a loopback BIND_HOST, got '$BIND_HOST'" ;;
    esac
  fi
}

pilot_require_target_revision() {
  if ! pilot_is_sha40 "$TARGET_REVISION"; then
    pilot_todo_gate_a "TARGET_REVISION is not a frozen 40-hex commit (value: $TARGET_REVISION)" \
      "pilot-plan.md: 'Freeze the target/tokenizer revisions ... before downloading weights for experiments.'" \
      "Look up the commit of $MODEL_ID you intend to use, write it to TARGET_REVISION, and record it in the manifest." \
      "It is passed as --revision and --tokenizer-revision (src: vllm/engine/arg_utils.py:961, :963-965)."
  fi
}

# Sets PILOT_RUNNER_ENV to "" or "VLLM_USE_V2_MODEL_RUNNER=<0|1>".
pilot_resolve_runner() {
  PILOT_RUNNER_ENV=""
  case "$RUNNER_GENERATION" in
    default)
      # Unset -> V2 unless Triton is missing or an unsupported feature is configured.
      # src: vllm/config/vllm.py:720-739
      if [ -n "${VLLM_USE_V2_MODEL_RUNNER+x}" ]; then
        pilot_die "RUNNER_GENERATION=default but VLLM_USE_V2_MODEL_RUNNER is already set in the calling environment; unset it or choose v1/v2"
      fi
      ;;
    v1) PILOT_RUNNER_ENV="VLLM_USE_V2_MODEL_RUNNER=0" ;; # src: vllm/envs.py:2151-2153 (bool(int(value)) at vllm/envs.py:358-361)
    v2) PILOT_RUNNER_ENV="VLLM_USE_V2_MODEL_RUNNER=1" ;; # src: vllm/envs.py:2151-2153
    *)
      pilot_todo_gate_a "RUNNER_GENERATION is undecided (value: $RUNNER_GENERATION)" \
        "At the pin Model Runner V2 runs by default (src: vllm/config/vllm.py:702-739), while m4-source-audit.md traced the V1 files." \
        "Set RUNNER_GENERATION to default, v1 or v2 and keep the same value for all five configurations." \
        "Read-back after start: the INFO line 'Using V2 Model Runner' (src: vllm/v1/worker/gpu_worker.py:517-518); absent means V1."
      ;;
  esac
}

# ---------------------------------------------------------------- run directory
# pilot_plan_run_dir RUN_ID CONFIG
# Validates the run id and sets RUN_ID / RUN_DIR without writing anything. If the run
# directory already exists it must hold the same configuration and the same common.env.
pilot_plan_run_dir() {
  RUN_ID="$1"
  local config="$2" old
  case "$RUN_ID" in
    '' | .* | *[!A-Za-z0-9._-]*) pilot_usage_die "run_id must match [A-Za-z0-9._-]+ and not start with a dot, got '$RUN_ID'" ;;
  esac
  RUN_DIR="$RUN_ROOT/$RUN_ID"
  PILOT_COMMON_ENV_SHA="$(pilot_sha256 "$PILOT_COMMON_ENV")"
  if [ -e "$RUN_DIR/deployment.txt" ]; then
    old="$(sed -n 's/^config=//p' "$RUN_DIR/deployment.txt" | head -n 1)"
    [ "$old" = "$config" ] ||
      pilot_die "run directory $RUN_DIR already holds configuration '$old'; use a new run_id for '$config'"
    old="$(sed -n 's/^common_env_sha256=//p' "$RUN_DIR/deployment.txt" | head -n 1)"
    [ "$old" = "$PILOT_COMMON_ENV_SHA" ] ||
      pilot_die "common.env changed since run '$RUN_ID' was created (sha256 $old -> $PILOT_COMMON_ENV_SHA); use a new run_id"
  fi
}

# pilot_create_run_dir CONFIG KIND -> creates RUN_DIR and its records if they do not exist.
# Called after every refusal check, so a refused launch leaves no directory behind.
pilot_create_run_dir() {
  local config="$1" kind="$2"
  mkdir -p "$RUN_DIR/procs"
  if [ ! -e "$RUN_DIR/deployment.txt" ]; then
    cp "$PILOT_COMMON_ENV" "$RUN_DIR/common.env.snapshot"
    {
      printf 'config=%s\n' "$config"
      printf 'kind=%s\n' "$kind"
      printf 'run_id=%s\n' "$RUN_ID"
      printf 'created_utc=%s\n' "$(pilot_utc)"
      printf 'common_env=%s\n' "$PILOT_COMMON_ENV"
      printf 'common_env_sha256=%s\n' "$PILOT_COMMON_ENV_SHA"
      printf 'vllm_version_pin=%s\n' "$VLLM_VERSION"
      printf 'vllm_commit_pin=%s\n' "$VLLM_COMMIT"
      printf 'dry_run=%s\n' "${PILOT_DRY_RUN:-0}"
      printf 'status=launch record only; this file does not show that the configuration started, loaded a model or produced a result\n'
    } >"$RUN_DIR/deployment.txt"
  fi
}

# ---------------------------------------------------------------- host probes
# All host probes are skipped in a dry run.

pilot_resolve_bins() {
  PILOT_VLLM_BIN_RESOLVED="$(command -v "$VLLM_BIN" 2>/dev/null || true)"
  PILOT_PYTHON_BIN_RESOLVED="$(command -v "$PYTHON_BIN" 2>/dev/null || true)"
  if [ -z "$PILOT_PYTHON_BIN_RESOLVED" ]; then
    pilot_die "PYTHON_BIN='$PYTHON_BIN' not found on PATH"
  fi
  if [ -z "$PILOT_VLLM_BIN_RESOLVED" ]; then
    if pilot_is_dry_run; then
      PILOT_VLLM_BIN_RESOLVED="$VLLM_BIN"
      pilot_warn "dry run: '$VLLM_BIN' not found on PATH; the record shows the unresolved name"
    else
      pilot_die "VLLM_BIN='$VLLM_BIN' not found on PATH (activate the pinned environment, env/install.md)"
    fi
  fi
}

pilot_json_check() { # LABEL JSON
  printf '%s' "$2" | "$PILOT_PYTHON_BIN_RESOLVED" -c 'import json,sys; json.loads(sys.stdin.read())' ||
    pilot_die "$1 is not valid JSON: $2"
}

pilot_check_gpu() { # GPU_ID
  pilot_is_uint "$1" || pilot_usage_die "gpu id must be an integer index, got '$1'"
  pilot_is_dry_run && return 0
  command -v nvidia-smi >/dev/null 2>&1 || pilot_die "nvidia-smi not found; this script starts GPU workers"
  nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -Fx "$1" >/dev/null ||
    pilot_die "GPU index $1 not reported by nvidia-smi"
  local busy
  busy="$(nvidia-smi -i "$1" --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || true)"
  [ -z "$busy" ] || pilot_warn "GPU $1 already has compute processes: $(printf '%s' "$busy" | tr '\n' ';')"
}

pilot_check_port_free() { # HOST PORT LABEL
  pilot_is_uint "$2" || pilot_usage_die "$3 port must be an integer, got '$2'"
  pilot_is_dry_run && return 0
  if (exec 3<>"/dev/tcp/$1/$2") 2>/dev/null; then
    pilot_die "$3 port $1:$2 already accepts connections; a previous process is still running (launch/stop_all.sh <run>) or the port is taken"
  fi
}

pilot_hub_dir() {
  if [ -n "$HF_HUB_CACHE_DIR" ]; then
    printf '%s' "$HF_HUB_CACHE_DIR"
  elif [ -n "${HF_HUB_CACHE:-}" ]; then
    printf '%s' "$HF_HUB_CACHE"
  elif [ -n "${HF_HOME:-}" ]; then
    printf '%s' "$HF_HOME/hub"
  else
    printf '%s' "$HOME/.cache/huggingface/hub"
  fi
}

# pilot_check_snapshot REPO REVISION LABEL
# "Nothing downloads models implicitly without saying so": refuse to start a worker whose
# pinned snapshot is not in the Hugging Face cache, unless ALLOW_MODEL_DOWNLOAD=1, in
# which case say that `vllm serve` will download it. The cache layout
# (models--ORG--NAME/snapshots/<commit>/) is the huggingface_hub convention; it is NOT
# read from the pinned vLLM source. A present directory does not prove completeness.
pilot_check_snapshot() {
  local repo="$1" rev="$2" label="$3" hub dir found
  pilot_is_dry_run && return 0
  pilot_is_sha40 "$rev" || return 0 # unresolved revision already reported
  hub="$(pilot_hub_dir)"
  dir="$hub/models--$(printf '%s' "$repo" | sed 's#/#--#g')/snapshots/$rev"
  found=""
  if [ -e "$dir/config.json" ]; then
    found="$(find -L "$dir" -type f \( -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' \) 2>/dev/null | head -n 1)"
  fi
  if [ -n "$found" ]; then
    pilot_info "$label snapshot present in cache: $dir"
    return 0
  fi
  if [ "$ALLOW_MODEL_DOWNLOAD" = "1" ]; then
    pilot_notice "MODEL DOWNLOAD: $label $repo@$rev is not in $hub; 'vllm serve' WILL DOWNLOAD it during startup (ALLOW_MODEL_DOWNLOAD=1)."
    return 0
  fi
  pilot_die "$label $repo@$rev is not in the Hugging Face cache ($dir has no config.json plus weight file). Download it explicitly first (env/install.md step 7), set HF_HUB_CACHE_DIR if the cache is elsewhere, or set ALLOW_MODEL_DOWNLOAD=1 to let 'vllm serve' download it."
}

pilot_http_code() { # URL -> prints HTTP status, 000 on connection failure
  if command -v curl >/dev/null 2>&1; then
    curl -s -o /dev/null -m 5 -w '%{http_code}' "$1" 2>/dev/null || printf '000'
  else
    "$PYTHON_BIN" - "$1" <<'PY' 2>/dev/null || printf '000'
import sys, urllib.request, urllib.error
try:
    with urllib.request.urlopen(sys.argv[1], timeout=5) as r:
        sys.stdout.write(str(r.status))
except urllib.error.HTTPError as e:
    sys.stdout.write(str(e.code))
PY
  fi
}

pilot_http_get() { # URL OUTFILE -> 0 on HTTP 200
  if command -v curl >/dev/null 2>&1; then
    [ "$(curl -s -m 10 -o "$2" -w '%{http_code}' "$1" 2>/dev/null || true)" = "200" ]
  else
    "$PYTHON_BIN" - "$1" "$2" <<'PY' 2>/dev/null
import sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=10) as r:
    data = r.read()
    if r.status != 200:
        sys.exit(1)
open(sys.argv[2], "wb").write(data)
PY
  fi
}

# pilot_env_dump PYTHON [ALLOW_REGEX]
# Prints the environment of the calling process (run it under `env KEY=VAL ...` to see a
# child's environment), sorted, one variable per line. Python reads the variables itself,
# so a multi-line value cannot leak past the redaction; newlines are shown as \n.
# Redaction is best effort: by variable name, by common token shapes, and for credentials
# embedded in URLs. Python may add LC_CTYPE through its C-locale coercion.
PILOT_ENV_DUMP_PY='
import os, re, sys
allow = re.compile(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else None
name_pat = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|API_?KEY|ACCESS_KEY|PRIVATE_KEY|AUTH|COOKIE|SESSION", re.I)
value_pat = re.compile(r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
url_cred = re.compile(r"(://)[^/\s:@]+:[^/\s@]+@")
print("# secret-looking values are redacted (best effort); newlines in values are shown as \\n")
for k in sorted(os.environ):
    if allow and not allow.search(k):
        continue
    v = os.environ[k]
    if k != "PILOT_LAUNCH_TOKEN" and (name_pat.search(k) or value_pat.search(v)):
        print("%s=<redacted, %d chars>" % (k, len(v)))
        continue
    v = url_cred.sub(r"\1<redacted>@", v)
    print(k + "=" + v.replace("\\", "\\\\").replace("\n", "\\n"))
'
pilot_env_dump() {
  local py="$1"
  shift
  "$py" -c "$PILOT_ENV_DUMP_PY" "$@"
}

# ---------------------------------------------------------------- command composition
pilot_speculative_json() {
  # Final phase (2026-12-13): PILOT_SPEC_JSON_OVERRIDE, when set, replaces the whole JSON
  # (used for the load-aware draft-length schedule and the n-gram cell; recorded in argv).
  if [ -n "${PILOT_SPEC_JSON_OVERRIDE:-}" ]; then printf '%s' "$PILOT_SPEC_JSON_OVERRIDE"; return 0; fi
  # Keys: method (src: vllm/config/speculative.py:399-406), model (:396-398),
  # revision (:434-437, applied to the draft at :1303), num_speculative_tokens (:393-395),
  # draft_tensor_parallel_size (:407-409, :1735-1742).
  # Deliberately omitted so K stays fixed: num_speculative_tokens_per_batch_size
  # (src: vllm/config/speculative.py:491-496, :1960-1961).
  printf '{"method":"%s","model":"%s","revision":"%s","num_speculative_tokens":%s,"draft_tensor_parallel_size":%s}' \
    "$SPEC_METHOD" "$DRAFT_MODEL_ID" "$DRAFT_REVISION" "$NUM_SPECULATIVE_TOKENS" "$DRAFT_TENSOR_PARALLEL_SIZE"
}

# pilot_build_serve_cmd PORT -> fills PROC_CMD with the arguments shared by all five cells.
pilot_build_serve_cmd() {
  local port="$1"
  PROC_CMD=(
    "$PILOT_VLLM_BIN_RESOLVED" serve          # src: vllm/entrypoints/cli/serve.py:48-57
    "$MODEL_ID"                               # positional model_tag; src: vllm/entrypoints/launchers/cli_args.py:428-433
    --revision "$TARGET_REVISION"             # src: vllm/engine/arg_utils.py:961
    --tokenizer-revision "$TARGET_REVISION"   # src: vllm/engine/arg_utils.py:963-965
    --served-model-name "$SERVED_MODEL_NAME"  # src: vllm/engine/arg_utils.py:1005-1007
    --dtype "$DTYPE"                          # src: vllm/engine/arg_utils.py:952; vllm/config/model.py:99
    --max-model-len "$MAX_MODEL_LEN"          # src: vllm/engine/arg_utils.py:966
    --seed "$SEED"                            # src: vllm/engine/arg_utils.py:953
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" # src: vllm/engine/arg_utils.py:1176-1178
    --host "$BIND_HOST"                       # src: vllm/entrypoints/launchers/cli_args.py:283-284
    --port "$port"                            # src: vllm/entrypoints/launchers/cli_args.py:285-286
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" # src: vllm/engine/arg_utils.py:1356-1361; vllm/config/cache.py:102
    --max-num-seqs "$MAX_NUM_SEQS"            # src: vllm/engine/arg_utils.py:1716-1722
    --generation-config "$GENERATION_CONFIG"  # src: vllm/engine/arg_utils.py:1015-1017; vllm/config/model.py:354-360
    --default-chat-template-kwargs "$DEFAULT_CHAT_TEMPLATE_KWARGS" # src: vllm/entrypoints/launchers/cli_args.py:104-109, :237-238
    --stream-interval "$STREAM_INTERVAL"      # src: vllm/engine/arg_utils.py:1776-1778
  )
  if [ -n "$KV_CACHE_MEMORY_BYTES" ]; then
    PROC_CMD+=(--kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES") # src: vllm/engine/arg_utils.py:1362-1364; vllm/config/cache.py:257-264
  else
    pilot_notice "KV budget: --kv-cache-memory-bytes is not set; at equal --gpu-memory-utilization the speculative cells get a smaller KV pool than the non-speculative ones (interface/serving.md B note 2). Acceptable for the integration gates, not for the comparison runs."
  fi
  if [ "$ATTENTION_BACKEND" != "auto" ]; then
    PROC_CMD+=(--attention-backend "$ATTENTION_BACKEND") # src: vllm/engine/arg_utils.py:1085-1087; invalid choice raises, vllm/platforms/cuda.py:428-444
  fi
  if [ "$PREFIX_CACHING" = "off" ]; then
    PROC_CMD+=(--no-enable-prefix-caching)    # src: vllm/engine/arg_utils.py:1369-1375; --no- form at :378-380
  else
    PROC_CMD+=(--enable-prefix-caching)       # src: vllm/engine/arg_utils.py:1369-1375
  fi
  if [ "$ENABLE_PER_REQUEST_METRICS" = "1" ]; then
    PROC_CMD+=(--enable-per-request-metrics)  # src: vllm/entrypoints/launchers/cli_args.py:150-151; docs/features/per_request_metrics.md:10-14
  fi
  if [ "$ENABLE_PROMPT_TOKENS_DETAILS" = "1" ]; then
    PROC_CMD+=(--enable-prompt-tokens-details) # src: vllm/entrypoints/launchers/cli_args.py:148-149
  fi
  if [ "$ENABLE_FORCE_INCLUDE_USAGE" = "1" ]; then
    PROC_CMD+=(--enable-force-include-usage)  # src: vllm/entrypoints/launchers/cli_args.py:154-155
  fi
  if [ "$GATE_LOGGING" = "1" ]; then
    PROC_CMD+=(--enable-logging-iteration-details) # src: vllm/engine/arg_utils.py:1683-1686; vllm/config/observability.py:99-103
    PROC_CMD+=(--enable-log-requests)         # src: vllm/engine/arg_utils.py:3205-3213
  fi
  pilot_json_check "DEFAULT_CHAT_TEMPLATE_KWARGS" "$DEFAULT_CHAT_TEMPLATE_KWARGS"
}

# pilot_add_scheduler_args MODE BUDGET THRESHOLD   (MODE: chunked | no_chunk)
pilot_add_scheduler_args() {
  if [ "$1" = "no_chunk" ]; then
    # With chunking off, max_num_batched_tokens < max_model_len raises ValueError.
    # src: vllm/config/scheduler.py:314-326
    [ "$2" -ge "$MAX_MODEL_LEN" ] ||
      pilot_die "chunked prefill off requires --max-num-batched-tokens ($2) >= --max-model-len ($MAX_MODEL_LEN)"
    PROC_CMD+=(--no-enable-chunked-prefill)   # src: vllm/engine/arg_utils.py:1747-1753; honoured at vllm/v1/core/sched/scheduler.py:1160-1167
  else
    PROC_CMD+=(--enable-chunked-prefill)      # src: vllm/engine/arg_utils.py:1747-1753
  fi
  PROC_CMD+=(--max-num-batched-tokens "$2")   # src: vllm/engine/arg_utils.py:1702-1708
  PROC_CMD+=(--long-prefill-token-threshold "$3") # src: vllm/engine/arg_utils.py:1734-1737; vllm/config/scheduler.py:79-84
}

pilot_add_speculation_args() {
  local sj
  sj="$(pilot_speculative_json)"
  pilot_json_check "speculative config" "$sj"
  PROC_CMD+=(--speculative-config "$sj")      # src: vllm/engine/arg_utils.py:1827-1829
  if [ "$SPEC_DECODE_METRICS" != "none" ]; then
    # Raises unless speculation is enabled. src: vllm/config/vllm.py:1659-1666
    PROC_CMD+=(--per-request-spec-decode-metrics "$SPEC_DECODE_METRICS") # src: vllm/engine/arg_utils.py:1656-1659
  fi
}

# pilot_common_proc_env GPU_ID LOG_LEVEL -> fills PROC_ENV
pilot_common_proc_env() {
  PROC_ENV=(
    "CUDA_VISIBLE_DEVICES=$1"                 # src: examples/disaggregated/mooncake_connector/run_mooncake_connector.sh:159, :177
    "VLLM_LOGGING_LEVEL=$2"                   # src: vllm/envs.py:41, :852
    "VLLM_LOG_STATS_INTERVAL=$LOG_STATS_INTERVAL_S" # src: vllm/envs.py:48, :864-870
  )
  if [ "$SERVER_DEV_MODE" = "1" ]; then
    PROC_ENV+=("VLLM_SERVER_DEV_MODE=1")      # src: vllm/envs.py:1487; vllm/entrypoints/launchers/api_server/routers.py:40-43
  fi
  if [ -n "$PILOT_RUNNER_ENV" ]; then
    PROC_ENV+=("$PILOT_RUNNER_ENV")           # src: vllm/envs.py:311, :2151-2153; vllm/config/vllm.py:720-722
  fi
}

# ---------------------------------------------------------------- process start
# pilot_require_unused_name NAME -> refuse to reuse a process name inside one run directory
pilot_require_unused_name() {
  case "$1" in '' | *[!a-z0-9-]*) pilot_usage_die "process name must match [a-z0-9-]+, got '$1'" ;; esac
  if [ -e "$RUN_DIR/$1.log" ] || [ -e "$RUN_DIR/procs/$1.proc" ] || [ -e "$RUN_DIR/$1.cmd.sh" ]; then
    pilot_die "'$1' was already launched in $RUN_DIR; nothing is overwritten. Use a new run_id."
  fi
}

# pilot_launch NAME ROLE HOST PORT [EXTRA_KEY=VALUE ...]
# Uses the global arrays PROC_ENV (KEY=VALUE) and PROC_CMD (argv). Writes into $RUN_DIR:
#   NAME.cmd.sh     the fully resolved command with its added environment (re-runnable record)
#   NAME.argv.txt   one argument per line
#   NAME.env        the complete child environment, secret-looking values redacted
#   NAME.log        stdout and stderr of the process, interleaved
#   NAME.notices.txt
#   procs/NAME.proc pid record used by wait_ready.sh and stop_all.sh
pilot_launch() {
  local name="$1" role="$2" host="$3" port="$4"
  shift 4
  local base="$RUN_DIR/$name" proc="$RUN_DIR/procs/$name.proc" token pid a kv
  pilot_require_unused_name "$name"
  token="pilot.$RUN_ID.$name.$$.$RANDOM$RANDOM"

  for a in "${PROC_CMD[@]}"; do printf '%s\n' "$a"; done >"$base.argv.txt"

  {
    printf '#!/usr/bin/env bash\n'
    printf '# Record of the exact command started by the pilot launch scripts.\n'
    printf '# run_id=%s name=%s role=%s written_utc=%s dry_run=%s\n' \
      "$RUN_ID" "$name" "$role" "$(pilot_utc)" "${PILOT_DRY_RUN:-0}"
    printf '# This is a record of what was (or, in a dry run, would be) executed. It is not evidence that the command worked.\n'
    if [ "${#PILOT_UNRESOLVED[@]}" -gt 0 ]; then
      printf '# NOT LAUNCHABLE: unresolved TODO(GATE-A) items in this dry run:\n'
      for a in "${PILOT_UNRESOLVED[@]}"; do printf '#   - %s\n' "$a"; done
    fi
    printf '# Environment added on top of the caller environment (full dump: %s.env):\n' "$name"
    printf 'exec env'
    for kv in "${PROC_ENV[@]}"; do
      printf ' \\\n  '
      pilot_shq "$kv"
    done
    # One line per flag, with its value(s) on the same line. NAME.argv.txt holds the
    # unambiguous one-argument-per-line form.
    local first=1
    for a in "${PROC_CMD[@]}"; do
      if [ "$first" = "1" ]; then
        printf ' \\\n  '
        first=0
      else
        case "$a" in
          -*) printf ' \\\n    ' ;;
          *) printf ' ' ;;
        esac
      fi
      pilot_shq "$a"
    done
    printf '\n'
  } >"$base.cmd.sh"

  env "${PROC_ENV[@]}" "PILOT_LAUNCH_TOKEN=$token" \
    "$PILOT_PYTHON_BIN_RESOLVED" -c "$PILOT_ENV_DUMP_PY" >"$base.env"

  : >"$base.notices.txt"
  if [ "${#PILOT_NOTICES[@]}" -gt 0 ]; then
    for a in "${PILOT_NOTICES[@]}"; do printf '%s\n' "$a"; done >>"$base.notices.txt"
  fi

  if pilot_is_dry_run; then
    pilot_info "DRY RUN: '$name' not started. Record: $base.cmd.sh"
    return 0
  fi

  # The shim makes the child a session and process-group leader (pid == pgid), so it
  # survives the launching shell and can be stopped as a unit. The pid of the shim is the
  # pid of the server because it exec()s in place.
  env "${PROC_ENV[@]}" "PILOT_LAUNCH_TOKEN=$token" \
    "$PILOT_PYTHON_BIN_RESOLVED" -c 'import os, sys
os.setsid()
os.execvp(sys.argv[1], sys.argv[1:])' \
    "${PROC_CMD[@]}" >>"$base.log" 2>&1 </dev/null &
  pid=$!

  {
    printf 'name=%s\n' "$name"
    printf 'role=%s\n' "$role"
    printf 'pid=%s\n' "$pid"
    printf 'pgid=%s\n' "$pid"
    printf 'token=%s\n' "$token"
    printf 'host=%s\n' "$host"
    printf 'port=%s\n' "$port"
    printf 'log=%s\n' "$base.log"
    printf 'started_utc=%s\n' "$(pilot_utc)"
    for kv in "$@"; do printf '%s\n' "$kv"; done
  } >"$proc"

  sleep 1
  if ! pilot_pid_running "$pid"; then
    pilot_warn "'$name' (pid $pid) exited within one second. Last log lines:"
    tail -n 30 "$base.log" >&2 || true
    pilot_die "'$name' failed to start; see $base.log"
  fi
  pilot_info "started '$name' pid=$pid log=$base.log"
}

# pilot_pid_running PID -> 0 if the pid exists and is not a zombie.
# In a container whose PID 1 does not reap orphans, an exited worker stays a zombie and
# still answers signal 0; on Linux its state is read from /proc/<pid>/stat.
pilot_pid_running() {
  local stat rest
  kill -0 "$1" 2>/dev/null || return 1
  if [ -r "/proc/$1/stat" ]; then
    stat="$({ cat "/proc/$1/stat"; } 2>/dev/null || true)"
    [ -n "$stat" ] || return 1
    rest="${stat##*) }"
    [ "${rest%% *}" != "Z" ] || return 1
  fi
  return 0
}

pilot_proc_get() { sed -n "s/^$2=//p" "$1" | head -n 1; }

# ---------------------------------------------------------------- readiness
# pilot_proc_check PROCFILE -> 0 ready, 1 not ready yet, 2 process is gone
pilot_proc_check() {
  local proc="$1" name role pid log health boot line code out
  name="$(pilot_proc_get "$proc" name)"
  role="$(pilot_proc_get "$proc" role)"
  pid="$(pilot_proc_get "$proc" pid)"
  log="$(pilot_proc_get "$proc" log)"
  if ! pilot_pid_running "$pid"; then
    return 2
  fi
  if [ "$role" = "proxy" ]; then
    # The proxy has no health route; readiness is its own stdout line.
    # src: examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:62-63, :311-313, :356-363
    line="$(pilot_proc_get "$proc" ready_log_line)"
    grep -Fq "$line" "$log" 2>/dev/null && return 0
    return 1
  fi
  # src: vllm/entrypoints/serve/instrumentator/health.py:22-33 (200 when the engine is healthy)
  health="$(pilot_proc_get "$proc" health_url)"
  code="$(pilot_http_code "$health")"
  [ "$code" = "200" ] || return 1
  boot="$(pilot_proc_get "$proc" bootstrap_url)"
  [ -n "$boot" ] || return 0
  # Producer only: the embedded bootstrap server answers GET /query with the registered
  # engines. src: vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_utils.py:56, :177-178
  out="$(dirname "$log")/$name.bootstrap_query.json"
  if pilot_http_get "$boot" "$out" && [ "$(tr -d ' \n' <"$out")" != "{}" ]; then
    return 0
  fi
  return 1
}

# pilot_wait_all_ready TIMEOUT_S PROCFILE... -> 0 all ready, 1 one died or timed out
pilot_wait_all_ready() {
  local timeout="$1" start=$SECONDS pending proc name rc ready_list=" "
  shift
  pilot_info "waiting up to ${timeout}s for: $(for proc in "$@"; do printf '%s ' "$(pilot_proc_get "$proc" name)"; done)"
  while :; do
    pending=0
    for proc in "$@"; do
      name="$(pilot_proc_get "$proc" name)"
      case "$ready_list" in *" $name "*) continue ;; esac
      rc=0
      pilot_proc_check "$proc" || rc=$?
      if [ "$rc" -eq 0 ]; then
        ready_list="$ready_list$name "
        pilot_info "'$name' ready after $((SECONDS - start))s"
      elif [ "$rc" -eq 2 ]; then
        pilot_warn "'$name' (pid $(pilot_proc_get "$proc" pid)) is not running. Last log lines:"
        tail -n 40 "$(pilot_proc_get "$proc" log)" >&2 || true
        return 1
      else
        pending=$((pending + 1))
      fi
    done
    [ "$pending" -eq 0 ] && return 0
    if [ $((SECONDS - start)) -ge "$timeout" ]; then
      for proc in "$@"; do
        name="$(pilot_proc_get "$proc" name)"
        case "$ready_list" in *" $name "*) continue ;; esac
        pilot_warn "'$name' not ready after ${timeout}s. Last log lines:"
        tail -n 40 "$(pilot_proc_get "$proc" log)" >&2 || true
      done
      return 1
    fi
    sleep 2
  done
}

# ---------------------------------------------------------------- process ownership
# (grep without -q on purpose: with `set -o pipefail`, an early grep exit could turn a
# match into a pipeline failure through SIGPIPE.)
pilot_pid_has_token() { # PID TOKEN
  if [ -r "/proc/$1/environ" ]; then
    { tr '\0' '\n' <"/proc/$1/environ"; } 2>/dev/null | grep -Fx "PILOT_LAUNCH_TOKEN=$2" >/dev/null
  elif [ -d /proc/self ]; then
    return 1 # /proc exists but this process is not readable: cannot verify, do not signal
  else
    ps eww -o command= -p "$1" 2>/dev/null | grep -F "PILOT_LAUNCH_TOKEN=$2" >/dev/null
  fi
}

# pilot_owned_pids TOKEN PGID -> prints the pids that carry TOKEN in their environment.
# Linux: every readable process is checked, so children that left the process group are
# found too. Without /proc (macOS, local tests): members of the recorded process group.
pilot_owned_pids() {
  local token="$1" pgid="$2" d pid
  if [ -d /proc/self ]; then
    for d in /proc/[0-9]*; do
      pid="${d#/proc/}"
      if pilot_pid_has_token "$pid" "$token"; then printf '%s\n' "$pid"; fi
    done
  else
    for pid in $(ps -A -o pid= -o pgid= | awk -v g="$pgid" '$2 == g {print $1}'); do
      if pilot_pid_has_token "$pid" "$token"; then printf '%s\n' "$pid"; fi
    done
  fi
}

# pilot_resolve_run_dir ARG -> sets RUN_DIR from a run id or a directory path
pilot_resolve_run_dir() {
  case "$1" in
    */*) RUN_DIR="$1" ;;
    *) RUN_DIR="$RUN_ROOT/$1" ;;
  esac
  [ -d "$RUN_DIR/procs" ] || pilot_die "no run directory with process records at $RUN_DIR"
  RUN_DIR="$(cd "$RUN_DIR" && pwd)"
}
