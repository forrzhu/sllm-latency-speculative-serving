# Serving interface notes: vLLM v0.32.0 (pin `5df63a7203cdb9328d824a27b682e77c7b9928be`)

Prepared 2026-11-17 on a Mac with no GPU. Purpose: fix the `vllm serve` surface for B0/M1/M2/M3/M4 before any paid GPU time.

## How to read this file

Every interface statement carries a `path:line` relative to the root of the pinned checkout. Three statuses are kept apart throughout:

| Status | Meaning |
|---|---|
| **verified in pinned source** | The flag, key, default, log line or metric name was read at the cited line of the pinned checkout. It says nothing about runtime behaviour. |
| **tested locally against the mock** | Exercised on this Mac against the fake OpenAI-compatible server. **No statement in this file has this status**: this file covers the server side, which the mock does not implement. |
| **untested until GPU** | Composed commands, expected log lines, expected backend choice, memory behaviour, and anything that needs CUDA. **Everything executable in this file is untested until GPU.** |

Nothing here has run on a GPU. Nothing from the pinned checkout was executed, imported or installed; it was read only.

Facts taken from the web are marked "web, not pinned" with the URL. Items that could not be found are marked **NOT FOUND AT PIN** and repeated in the last section.

Project documents quoted (not reinterpreted): `Execution-2026-10-30/pilot-plan.md`, `Execution-2026-10-30/m4-source-audit.md`, `Execution-2026-10-30/experiment-review.md`.

---

## A. Install and environment

### A.1 Supported install routes for this release (verified in pinned source)

| Route | Exact text at pin | Source |
|---|---|---|
| Wheel, uv | `uv pip install vllm --torch-backend=auto` then `vllm download-kernels` | `docs/getting_started/installation/gpu.cuda.inc.md:24-27` |
| Wheel, pip | `pip install vllm --extra-index-url https://download.pytorch.org/whl/cu129` then `vllm download-kernels` | `docs/getting_started/installation/gpu.cuda.inc.md:29-34` |
| Wheel, explicit CUDA variant | `uv pip install "https://github.com/vllm-project/vllm/releases/download/v${VLLM_VERSION}/vllm-${VLLM_VERSION}+cu${CUDA_VERSION}-cp38-abi3-manylinux_2_28_${CPU_ARCH}.whl" --extra-index-url "https://download.pytorch.org/whl/cu${CUDA_VERSION}"` | `docs/getting_started/installation/gpu.cuda.inc.md:55-61` |
| Docker, prebuilt | `docker run --runtime nvidia --gpus all -v ~/.cache/huggingface:/root/.cache/huggingface --env "HF_TOKEN=$HF_TOKEN" -p 8000:8000 --ipc=host vllm/vllm-openai:latest --model Qwen/Qwen3-0.6B` (image entrypoint is `vllm serve`) | `docs/getting_started/installation/gpu.cuda.inc.md:281-289`; `docker/Dockerfile:1332` |
| Docker, build from source | `DOCKER_BUILDKIT=1 docker build . --target vllm-openai --tag vllm/vllm-openai --file docker/Dockerfile` | `docs/getting_started/installation/gpu.cuda.inc.md:360-366` |
| Source, Python-only | `VLLM_USE_PRECOMPILED=1 uv pip install --editable . --torch-backend=auto` then `vllm download-kernels` | `docs/getting_started/installation/gpu.cuda.inc.md:107-112` |
| Source, full build | `uv pip install -e . --torch-backend=auto`; needs GCC/G++ >= 13 | `docs/getting_started/installation/gpu.cuda.inc.md:160-170` |

Recommended environment creation: `uv venv --python 3.12 --seed --managed-python` (`docs/getting_started/installation/python_env_setup.inc.md:5`). The docs ask for a fresh environment because the compiled kernels are tied to one CUDA and one PyTorch build (`docs/getting_started/installation/gpu.cuda.inc.md:17-19`).

Release image tags built by the release pipeline (verified in pinned source; whether these tags exist on Docker Hub for v0.32.0 is **not checked**):

- `vllm/vllm-openai:v${RELEASE_VERSION}` and `:latest` are the CUDA 13.0 build (`.buildkite/scripts/publish-release-images.sh:42-63`; build args `CUDA_VERSION=13.0.2`, `INSTALL_KV_CONNECTORS=true` at `.buildkite/release-pipeline.yaml:221-236`).
- `vllm/vllm-openai:v${RELEASE_VERSION}-cu129` is the CUDA 12.9 build (`.buildkite/scripts/publish-release-images.sh:73-94`; `CUDA_VERSION=12.9.1`, `INSTALL_KV_CONNECTORS=true` at `.buildkite/release-pipeline.yaml:270-286`).
- `-ubuntu2404` and `-cu129-ubuntu2404` variants also exist in the pipeline (`.buildkite/scripts/publish-release-images.sh:97-119`; `.buildkite/release-pipeline.yaml:386-403`, `438-456`).
- A plain `docker build` of `docker/Dockerfile` does **not** install KV connectors: `ARG INSTALL_KV_CONNECTORS=false` (`docker/Dockerfile:93`). Mooncake is installed only when that arg is `true` (`docker/Dockerfile:1205-1232`).

### A.2 Pins (verified in pinned source)

| Item | Value | Source |
|---|---|---|
| Python range | `>=3.11,<3.15` | `pyproject.toml:34`; docs say 3.11 -- 3.14 at `docs/getting_started/installation/gpu.md:28` |
| torch (build and runtime) | `torch==2.13.0` | `pyproject.toml:10`; `requirements/cuda.txt:7`; `requirements/build/cuda.txt:8` |
| torchaudio / torchvision | `2.11.0` / `0.28.0` | `requirements/cuda.txt:8`, `requirements/cuda.txt:10` |
| FlashInfer | `flashinfer-python==0.7.0.post1` | `requirements/cuda.txt:13` |
| Default CUDA of the code base | `13.0` (`VLLM_MAIN_CUDA_VERSION`) | `vllm/envs.py:92`, `vllm/envs.py:623-625` |
| Dockerfile defaults | `CUDA_VERSION=13.0.3`, `PYTHON_VERSION=3.12`, `UBUNTU_VERSION=24.04` | `docker/Dockerfile:25-27`; mirrored in `docker/versions.json:4-12` |
| Hosted wheel variants | `{12: "cu129", 13: "cu130"}` | `setup.py:608` |
| Compiled CUDA archs (release) | x86 list includes `8.6` for both CUDA 13.0 and 12.9 builds | `.buildkite/release-pipeline.yaml:10`, `.buildkite/release-pipeline.yaml:17`; Dockerfile default list also includes `8.6` at `docker/Dockerfile:273` |
| Minimum GPU | compute capability 7.5 or higher | `docs/getting_started/installation/gpu.cuda.inc.md:9` |
| Mooncake (CUDA 13) | `mooncake-transfer-engine >= 0.3.12`, swapped for `mooncake-transfer-engine-cuda13` of the same version on CUDA 13 images | `requirements/kv_connectors.txt:6-8`; `docker/Dockerfile:1223-1230` |
| Mooncake (CUDA 12) | `mooncake-transfer-engine >= 0.3.12` | `requirements/kv_connectors_cu12.txt:5` |
| NIXL | `nixl == 1.5.0` (CUDA 13) / `nixl == 1.4.1` (CUDA 12) | `requirements/kv_connectors.txt:5`; `requirements/kv_connectors_cu12.txt:4` |

Driver constraint that decides which image to rent against (verified in pinned source, untested until GPU): "CUDA 13 requires an R580 or newer driver. Compatibility mode supports R535 and R570 host drivers" and is enabled with `VLLM_ENABLE_CUDA_COMPATIBILITY=1`; it "only supports select professional and datacenter NVIDIA GPUs" (`docs/getting_started/installation/gpu.cuda.inc.md:338-351`). Record `nvidia-smi` driver version before choosing between the default (CUDA 13.0) and `-cu129` image.

Mooncake must match the CUDA major: "vLLM defaults to CUDA 13. On a CUDA 12 environment install `mooncake-transfer-engine` instead ... the wrong one fails to import with `libcudart.so.<major>: cannot open shared object file`" (`docs/features/mooncake_connector_usage.md:13-15`).

Environment manifest command: `vllm collect-env` exists as a CLI subcommand (`vllm/entrypoints/cli/collect_env.py:19-33`).

### A.3 Attention backends on Ampere (A40 / RTX A6000, compute capability 8.6)

Verified in pinned source:

- Priority list for standard (non-MLA) attention on any CUDA device whose major capability is not 10: `FLASH_ATTN`, `FLASHINFER`, `TRITON_ATTN`, `FLEX_ATTENTION`, `TURBOQUANT` (`vllm/platforms/cuda.py:167-179`). The first backend that validates is selected (`vllm/platforms/cuda.py:477-483`; documented at `docs/design/attention_backends.md:125-133`).
- Capability gates: `FLASH_ATTN` requires `>= 8.0` (`vllm/v1/attention/backends/flash_attn.py:453-454`); `FLASHINFER` requires `8.0 <= cap <= 12.1` (`vllm/v1/attention/backends/flashinfer.py:571-579`); `TRITON_ATTN` accepts any (`vllm/v1/attention/backends/triton_attn.py:381-382`).
- FlashAttention version: FA3 only when major == 9, FA4 only when major == 10, otherwise FA2 (`vllm/v1/attention/backends/fa_utils.py:98-107`). `--attention-config.flash_attn_version` can override (`vllm/config/attention.py:57-59`; `vllm/v1/attention/backends/fa_utils.py:112-117`).
- `FLASH_ATTN` supports model dtypes fp16 and bf16 and KV dtypes `auto`, `float16`, `bfloat16`, `fp8`, `fp8_e4m3` (`vllm/v1/attention/backends/flash_attn.py:287-294`).

Expected on SM 8.6 (inference from the lines above, **untested until GPU**): automatic selection resolves to `FLASH_ATTN` with FlashAttention version 2.

Forcing the backend (verified in pinned source):

- `--attention-backend FLASH_ATTN` (`vllm/engine/arg_utils.py:1085-1087`; `docs/design/attention_backends.md:14-18`), or `--attention-config.backend FLASH_ATTN` / `-ac.backend FLASH_ATTN` / `--attention-config '{"backend": "FLASH_ATTN"}'` (`docs/design/attention_backends.md:20-30`). The two forms are mutually exclusive (`docs/design/attention_backends.md:32-33`).
- A forced backend that fails validation raises `ValueError: Selected backend ... is not valid for this configuration. Reason: [...]` instead of silently falling back (`vllm/platforms/cuda.py:428-444`).
- Draft model: `speculative_config.attention_backend` overrides the draft's backend; when unset the draft keeps what the target config carries (`vllm/config/speculative.py:375-383`, `vllm/config/speculative.py:424-427`, `vllm/config/speculative.py:1790-1800`). Whether the draft actually resolves to the same backend as the target on SM 8.6 is **untested until GPU**.

Printing the resolved backend at startup (verified in pinned source; default log level is `INFO`, `vllm/envs.py:41`):

| Log line template | When | Source |
|---|---|---|
| `Using %s backend.` | backend was forced and validated; the argument is an `AttentionBackendEnum` member, a plain `Enum` without `__str__` (`vllm/v1/attention/backends/registry.py:34`), so the line should read `Using AttentionBackendEnum.FLASH_ATTN backend.` (Python `Enum` formatting; untested until GPU). `launch/wait_ready.sh` accepts the form with or without the prefix | `vllm/platforms/cuda.py:446` |
| `Using %s attention backend out of potential backends: %s.` | automatic selection | `vllm/platforms/cuda.py:506-514` |
| `Using FlashAttention version %s` | FlashAttention impl constructed | `vllm/v1/attention/backends/flash_attn.py:1117-1120` |
| `--block-size %d precluded higher-priority backend(s) %s. Using %s instead ...` | `--block-size` pinned and it excluded a better backend | `vllm/platforms/cuda.py:496-504` |
| `Using V2 Model Runner` | V2 runner active (see G.1) | `vllm/v1/worker/gpu_worker.py:517-518` |

Rejected backends and their reasons are logged at DEBUG only (`vllm/platforms/cuda.py:465-468`); set `VLLM_LOGGING_LEVEL=DEBUG` (`vllm/envs.py:852`) for Gate A if the selected backend is not the expected one.

`vllm download-kernels`: the FlashInfer missing-kernel warning is emitted only on capability >= 9.0 (`vllm/utils/flashinfer.py:123-131`), so it is not expected to fire on Ampere. Running `vllm download-kernels` after install is still what the docs prescribe (`docs/getting_started/installation/gpu.cuda.inc.md:36-46`).

---

## B. `vllm serve` arguments needed by all five configurations

All rows are **verified in pinned source** for name and default. Boolean dataclass fields get `--<name>` and `--no-<name>` forms (`vllm/engine/arg_utils.py:378-380`). Unknown keys in JSON configs are rejected (`vllm/config/utils.py:70-71`).

| Purpose | Flag | Default at pin | Source |
|---|---|---|---|
| Model | positional `model_tag` (preferred) or `--model` | `Qwen/Qwen3-0.6B` | `vllm/entrypoints/launchers/cli_args.py:428-433`; `vllm/entrypoints/cli/serve.py:56-57`; `vllm/engine/arg_utils.py:944`; `vllm/config/model.py:154` |
| Target revision | `--revision` | `None` | `vllm/engine/arg_utils.py:961`; `vllm/config/model.py:234-236` |
| Tokenizer revision | `--tokenizer-revision` | `None` | `vllm/engine/arg_utils.py:963-965`; `vllm/config/model.py:241-244` |
| Model dtype | `--dtype` | `auto` ("BF16 precision for BF16 models") | `vllm/engine/arg_utils.py:952`; `vllm/config/model.py:196-205` |
| Context length | `--max-model-len` | derived from model config; `1K` means 1024, `1k` means 1000 | `vllm/engine/arg_utils.py:966`; `vllm/config/model.py:245-257` |
| GPU memory fraction | `--gpu-memory-utilization` (alias `--device-memory-utilization`) | `0.92` | `vllm/engine/arg_utils.py:1356-1361`; `vllm/config/cache.py:102-111` |
| Fixed KV budget | `--kv-cache-memory-bytes` | `None`; when set it "ignores gpu_memory_utilization" | `vllm/engine/arg_utils.py:1362-1364`; `vllm/config/cache.py:257-264` |
| KV block count override | `--num-gpu-blocks-override` | `None` | `vllm/engine/arg_utils.py:1366-1368`; `vllm/config/cache.py:135-137` |
| Max sequences | `--max-num-seqs` | CLI default `None`, resolved to 256 for an OpenAI server on a GPU under 70 GiB | `vllm/engine/arg_utils.py:1716-1722`; `vllm/engine/arg_utils.py:2943-2952`; `vllm/engine/arg_utils.py:3123-3127` |
| Token budget per step | `--max-num-batched-tokens` | CLI default `None`, resolved to 2048 for an OpenAI server on a GPU under 70 GiB; raised to `max(max_model_len, default)` when chunked prefill is off | `vllm/engine/arg_utils.py:1702-1708`; `vllm/engine/arg_utils.py:2943-2948`; `vllm/engine/arg_utils.py:3112-3121`; `vllm/engine/arg_utils.py:3140-3145` |
| Scheduler-issued tokens | `--max-num-scheduled-tokens` | `None` (falls back to `max_num_batched_tokens`) | `vllm/engine/arg_utils.py:1709-1715`; `vllm/config/scheduler.py:55-60`; `vllm/v1/core/sched/scheduler.py:137-141` |
| Seed | `--seed` | `0` | `vllm/engine/arg_utils.py:953`; `vllm/config/model.py:206-211` |
| Served name | `--served-model-name` | `None` (same as model); also the `model_name` metrics label | `vllm/engine/arg_utils.py:1005-1007`; `vllm/config/model.py:325-332` |
| Host / port | `--host`, `--port` | `None`, `8000` | `vllm/entrypoints/launchers/cli_args.py:283-286` |
| Tensor parallel | `--tensor-parallel-size` / `-tp` | 1 | `vllm/engine/arg_utils.py:1176-1178`; `vllm/config/parallel.py:141` |
| Request logging | `--enable-log-requests` / `--no-enable-log-requests` | `False`; INFO logs request id and params, DEBUG logs prompt and token IDs | `vllm/engine/arg_utils.py:3193`, `vllm/engine/arg_utils.py:3205-3213`; `vllm/entrypoints/serve/utils/request_logger.py:46-70` |
| Output logging | `--enable-log-outputs` (requires `--enable-log-requests`) | `False` | `vllm/entrypoints/launchers/cli_args.py:166-169`, `vllm/entrypoints/launchers/cli_args.py:525-526` |
| Log truncation | `--max-log-len` | `None` (unlimited) | `vllm/entrypoints/launchers/cli_args.py:145-147` |
| Engine stats logging | `--disable-log-stats` | not set (stats on) | `vllm/engine/arg_utils.py:1880-1884` |
| Access log | `--disable-uvicorn-access-log` | `False` | `vllm/entrypoints/launchers/cli_args.py:309-310` |
| Prefix caching | `--enable-prefix-caching` / `--no-enable-prefix-caching` | CLI default `None`, resolved to `model_config.is_prefix_caching_supported`; dataclass default `True` | `vllm/engine/arg_utils.py:1369-1375`; `vllm/engine/arg_utils.py:3021-3027`; `vllm/config/cache.py:141-142` |
| KV cache dtype | `--kv-cache-dtype` | `auto` ("will use model data type") | `vllm/engine/arg_utils.py:1365`; `vllm/config/cache.py:122-131` |
| KV block size | `--block-size` | `None`; class default is 16 (`DEFAULT_BLOCK_SIZE`), and a backend may advertise another size when the flag is unset; pinning it can exclude backends. Read the resolved value from `/server_info`. | `vllm/engine/arg_utils.py:1355`; `vllm/config/cache.py:72-76`, `vllm/config/cache.py:341-345`; `vllm/platforms/cuda.py:485-504` |
| Eager mode | `--enforce-eager` | `False`; "disables both `torch.compile` and CUDA graphs, and is equivalent to setting `-cc.mode=none -cc.cudagraph_mode=none`" | `vllm/engine/arg_utils.py:975`; `vllm/config/model.py:272-279` |
| Optimization level | `--optimization-level N` or `-O<N>` | `O2` = compilation plus `FULL_AND_PIECEWISE` CUDA graphs; `O0` = none | `vllm/engine/arg_utils.py:1871-1873`; `vllm/utils/argparse_utils.py:358-369`; `vllm/config/vllm.py:124-136`, `vllm/config/vllm.py:289-309`, `vllm/config/vllm.py:427-431` |
| Compilation config | `--compilation-config` / `-cc` | compile mode default `None` -> `VLLM_COMPILE` (3); `cudagraph_mode` default `None` -> level default | `vllm/engine/arg_utils.py:1853`; `vllm/config/compilation.py:432-445`, `vllm/config/compilation.py:610-618` |
| CUDA graph sizes | `--cudagraph-capture-sizes`, `--max-cudagraph-capture-size` | inferred; max capped at 512 by default | `vllm/engine/arg_utils.py:1786-1792`; `vllm/config/compilation.py:651-654`, `vllm/config/compilation.py:695-711` |
| Performance mode | `--performance-mode` | `balanced`; `throughput` doubles default `max_num_batched_tokens` and `max_num_seqs` | `vllm/engine/arg_utils.py:1874`; `vllm/config/vllm.py:433-438`; `vllm/engine/arg_utils.py:3129-3134` |
| Sampling defaults | `--generation-config` | `auto` (loads the model repo's generation config); `vllm` loads none | `vllm/engine/arg_utils.py:1015-1017`; `vllm/config/model.py:354-360` |
| Async scheduling | `--async-scheduling` / `--no-async-scheduling` | `None`, resolved to `True` for a generate model with EAGLE-type or no speculation | `vllm/engine/arg_utils.py:1773-1775`; `vllm/config/vllm.py:1585-1644` |
| Stream interval | `--stream-interval` | `1` | `vllm/engine/arg_utils.py:1776-1778`; `vllm/config/scheduler.py:213-217` |
| Admission limits | `--max-num-queued-reqs`, `--max-num-queued-tokens` | `None` (no limit); when set, excess requests get HTTP 503 | `vllm/engine/arg_utils.py:1727-1733`; `vllm/config/scheduler.py:92-132` |
| KV transfer (M2/M4) | `--kv-transfer-config '<json>'` | `None` | `vllm/engine/arg_utils.py:1842-1844` |
| Speculation (M3/M4) | `--speculative-config '<json>'` / `-sc`; or `--spec-method`, `--spec-model`, `--spec-tokens` | `None` | `vllm/engine/arg_utils.py:1827-1835` |

Notes that affect cross-cell fairness (verified in pinned source, consequence untested until GPU):

1. `gpu_memory_utilization` default is **0.92**, not 0.9 (`vllm/config/cache.py:102`). Set it explicitly in every cell.
2. KV cache memory is `requested_memory - non_kv_cache_memory - cudagraph estimate` (`vllm/v1/worker/gpu_worker.py:740-744`), and draft weights are counted inside model memory (see D.5). M3/M4 therefore get a smaller KV pool than M1/M2 at the same `--gpu-memory-utilization`. `pilot-plan.md` asks to "Pin target/KV dtypes, cache budgets, block sizes, compilation mode, and prefix-cache policy across applicable cells"; the knob that pins the KV budget directly is `--kv-cache-memory-bytes`. Startup log lines to record: `Model loading took %s GiB memory and %.6f seconds` (`vllm/v1/worker/gpu/model_runner.py:424-428`), `Available KV cache memory: %s GiB` (`vllm/v1/worker/gpu_worker.py:759-762`), `%s KV cache size: %s tokens, Maximum concurrency for %s tokens per request: %.2fx` (`vllm/v1/core/kv_cache_utils.py:2327-2334`).
3. `--generation-config` default `auto` pulls sampling defaults from the model repo. To keep sampling identical across cells, either pass `--generation-config vllm` or send explicit sampling parameters on every request.
4. Scheduler hash factors include `max_num_batched_tokens` and `max_num_seqs` (`vllm/config/scheduler.py:266-284`), so changing either changes the compile cache key and costs a recompile.
5. `--no-enable-prefix-caching` does not, by the scheduler comment, block external KV import: "This will cache the blocks iff caching is enabled." (`vllm/v1/core/sched/scheduler.py:3155-3157`). Whether Mooncake P/D works with prefix caching off is **untested until GPU**.

---

## C. Chunked prefill at this pin

### C.1 Enable/disable and default (verified in pinned source)

- Flag: `--enable-chunked-prefill` / `--no-enable-chunked-prefill`; CLI default `None` (`vllm/engine/arg_utils.py:1747-1753`; `vllm/engine/arg_utils.py:695`).
- Resolution of `None`: set to `model_config.is_chunked_prefill_supported` (`vllm/engine/arg_utils.py:2990-2999`). For a decoder-only generate model this is enabled; docs: "chunked prefill is enabled by default whenever possible" (`docs/configuration/optimization.md:53`; `docs/usage/v1_guide.md:39`).
- Dataclass default: `enable_chunked_prefill: bool = True` (`vllm/config/scheduler.py:134-140`).
- When enabled, the config logs `Chunked prefill is enabled with max_num_batched_tokens=%d.` (`vllm/config/scheduler.py:306-310`).

### C.2 Tuning knobs (verified in pinned source)

| Knob | Default | Meaning at pin | Source |
|---|---|---|---|
| `--max-num-batched-tokens` | 2048 (resolved, see B) | Token budget per step. A prefill is cut to the remaining budget: `num_new_tokens = min(num_new_tokens, request_token_budget)` | `vllm/config/scheduler.py:48-53`; `vllm/v1/core/sched/scheduler.py:611-614`, `vllm/v1/core/sched/scheduler.py:1118`, `vllm/v1/core/sched/scheduler.py:1169` |
| `--max-num-scheduled-tokens` | `None` -> `max_num_batched_tokens` | "can be smaller in cases when the model might append tokens into the batch (such as speculative decoding)" | `vllm/config/scheduler.py:55-60`; `vllm/v1/core/sched/scheduler.py:137-141` |
| `--long-prefill-token-threshold` | `0` (cap disabled) | Per-request cap on tokens scheduled per step; "not applied when the request is the only one in the batch" | `vllm/config/scheduler.py:79-84`; `vllm/v1/core/sched/scheduler.py:640-649`, `vllm/v1/core/sched/scheduler.py:708-709`, `vllm/v1/core/sched/scheduler.py:1155-1156` |
| `--long-prefill-token-threshold-adaptive` | `False` | Floors the cap at `max_num_batched_tokens // (running + waiting)`; only when the threshold is nonzero | `vllm/config/scheduler.py:86-90`; `vllm/v1/core/sched/scheduler.py:650-655` |
| `--max-num-seqs` | 256 (resolved) | Runner slot count and default admission limit | `vllm/config/scheduler.py:62-67`; `vllm/v1/core/sched/scheduler.py:129` |
| `--max-num-active-seqs` | `None` | Lowers admission into RUNNING without shrinking runner capacity; must be `<= max_num_seqs` | `vllm/config/scheduler.py:69-77`; `vllm/v1/core/sched/scheduler.py:130-136` |
| `--scheduler-reserve-full-isl` | `True` | Admit only if the full input fits in KV cache, not just the first chunk | `vllm/config/scheduler.py:190-194` |
| `--watermark` | `0.0` | Fraction of KV blocks kept free at admission | `vllm/config/scheduler.py:196-201` |
| `--scheduling-policy` | `fcfs` | `fcfs` or `priority` | `vllm/config/scheduler.py:159-165` |
| `--prefill-schedule-interval` | `1` | Data-parallel only | `vllm/config/scheduler.py:203-206` |
| `--stream-interval` | `1` | Output buffering in tokens | `vllm/config/scheduler.py:213-217` |

**NOT FOUND AT PIN:** `max_num_partial_prefills`, `max_long_partial_prefills` and any `--max-num-partial-prefills` / `--max-long-partial-prefills` flag. They are absent from `vllm/config/scheduler.py` (whole file read, lines 1-359) and from the scheduler group in `vllm/engine/arg_utils.py:1696-1778`. Do not pass them.

Documented scheduling behaviour with chunking on: decodes are batched first, then prefills use the remaining `max_num_batched_tokens` budget (`docs/configuration/optimization.md:53`). In code, RUNNING requests are scheduled before WAITING ones (`vllm/v1/core/sched/scheduler.py:657-659`).

Speculation changes the budget arithmetic: each decoding request is scheduled for `num_tokens_with_spec + num_output_placeholders - num_computed_tokens` tokens (`vllm/v1/core/sched/scheduler.py:703-707`), and new decode requests are padded to `1 + num_spec_tokens` (`vllm/v1/core/sched/scheduler.py:1131-1153`). With K=3 a decode request can consume up to 4 budget tokens per step, so the same `--max-num-batched-tokens` leaves less prefill budget in M3 than in M1. This is a fair-tuning input, not a bug (verified in pinned source; magnitude untested until GPU).

### C.3 Can chunked prefill be turned OFF so that B0 differs from M1?

**Yes in the pinned source; untested until GPU.** Evidence:

1. The flag is accepted and passed through unchanged to `SchedulerConfig` (`vllm/engine/arg_utils.py:2611-2626`).
2. The scheduler honours it. With chunking off, a waiting request whose remaining tokens exceed the remaining budget is not split; scheduling of waiting requests stops for that step:
   `if (not self.scheduler_config.enable_chunked_prefill and num_new_tokens > request_token_budget and not self.is_mm_encoder_only): break` (`vllm/v1/core/sched/scheduler.py:1158-1167`).
3. Nothing in `vllm/` re-enables it. The only other writes set it to `False` (`vllm/v1/engine/core.py:166-168`, `vllm/v1/engine/core.py:281-285`, `vllm/platforms/cpu.py:525`).
4. Constraint: with chunking off, `max_num_batched_tokens < max_model_len` raises `ValueError` (`vllm/config/scheduler.py:314-326`; `docs/configuration/optimization.md:69-71`). If `--max-num-batched-tokens` is left unset it is raised automatically to `max(max_model_len, default)` (`vllm/engine/arg_utils.py:3140-3145`).

Caveats that must be recorded with B0:

- Disabling it on a generate model logs: `This model does not officially support disabling chunked prefill. Disabling this manually may cause the engine to crash or produce incorrect outputs.` (`vllm/engine/arg_utils.py:3000-3009`). B0 therefore needs its own correctness smoke test at Gate B before any curve is drawn from it.
- The `break` at `vllm/v1/core/sched/scheduler.py:1167` is head-of-line blocking: later waiting requests are not considered in that step.
- `--long-prefill-token-threshold` is applied regardless of `enable_chunked_prefill` (`vllm/v1/core/sched/scheduler.py:1155-1156` precedes the check at `1158-1167`). Keep it `0` in B0.
- B0 and M1 will also differ in `max_num_batched_tokens` unless it is set explicitly in both.

B0 as specified (untested until GPU): `--no-enable-chunked-prefill --max-num-batched-tokens 8192 --long-prefill-token-threshold 0` with `--max-model-len 8192`.

Nearest B0 if disabling fails at Gate B (untested until GPU): `--enable-chunked-prefill --max-num-batched-tokens 8192 --long-prefill-token-threshold 0`. The docs describe this as "almost the equivalent to the V0 default scheduling policy (except that it still prioritizes decodes)" (`docs/configuration/optimization.md:67`). It is not identical to B0: a prompt can still be split when running decodes have already consumed part of the step budget (`vllm/v1/core/sched/scheduler.py:1169`). If this fallback is used, the report must name it as chunked prefill with a full-context budget, not as "no chunking".

### C.4 Reading back the EFFECTIVE scheduler configuration at runtime

`pilot-plan.md`: "Report the effective scheduling configuration instead of assuming a runtime default implements the desired baseline." Available read-backs, all verified in pinned source and untested until GPU:

| Read-back | Contains | Source |
|---|---|---|
| Startup log `non-default args: %s` | Every CLI arg that differs from its default (as passed, before resolution) | `vllm/entrypoints/serve/utils/api_utils.py:284-286`; `vllm/entrypoints/launchers/launcher.py:381` |
| Startup log `Initializing a V1 LLM engine (v%s) with config: %s` | `model`, `speculative_config`, `revision`, `tokenizer_revision`, `dtype`, `max_seq_len`, `tensor_parallel_size`, `enforce_eager`, `kv_cache_dtype`, `seed`, `served_model_name`, `enable_prefix_caching`, `enable_chunked_prefill`, `compilation_config`, `observability_config`. It does **not** print `max_num_batched_tokens`, `max_num_seqs` or `long_prefill_token_threshold`. | `vllm/v1/engine/core.py:133-137`; `vllm/config/vllm.py:2703-2738` |
| Startup log `Chunked prefill is enabled with max_num_batched_tokens=%d.` | Resolved token budget, only when chunking is on | `vllm/config/scheduler.py:306-310` |
| `GET /server_info?config_format=json` | Full resolved `VllmConfig` (including `scheduler_config`), `vllm_env`, `system_env`. Requires `VLLM_SERVER_DEV_MODE=1`. | `vllm/entrypoints/serve/dev/server_info/api_router.py:43-59`; gate at `vllm/entrypoints/launchers/api_server/routers.py:40-43`; env at `vllm/envs.py:1487` |
| `SpeculativeConfig` repr in the engine log | `SpeculativeConfig(method=..., model=..., num_spec_tokens=...)` | `vllm/config/speculative.py:1990-2004` |

`/server_info` is the only read-back that exposes every resolved scheduler field. Dev mode also registers `POST /reset_prefix_cache` (`vllm/entrypoints/serve/dev/cache/api_router.py:20-44`) and logs `SECURITY WARNING: Development endpoints are enabled!` (`vllm/entrypoints/serve/__init__.py:43-47`). Bind to localhost when dev mode is on. Because the same env var changes `log_error_stack` (`vllm/entrypoints/launchers/cli_args.py:200`), set it identically in every cell.

---

## D. Speculative decoding (EAGLE-3, speculators-format checkpoint)

### D.1 Two enable routes exist in code (verified in pinned source)

**Route 1: serve the speculator repo directly.** Before the model config is built, `maybe_override_with_speculators` reads the repo's `config.json`; if it has a `speculators_config` key, vLLM builds the speculative config from it, sets `model` and `tokenizer` to `speculators_config.verifier.name_or_path`, and locks `method` and `model` (`vllm/engine/arg_utils.py:2223-2238`; `vllm/transformers_utils/config.py:754-813`). `num_speculative_tokens` comes from `speculators_config.proposal_methods[0].speculative_tokens` (`vllm/transformers_utils/configs/speculators/base.py:113-132`). A user `--speculative-config` dict is merged on top, except `method` and `model` (`vllm/transformers_utils/config.py:801-807`).

**Route 2: serve the target and pass `--speculative-config` JSON.** The draft `ModelConfig` is built from the JSON `model` (`vllm/config/speculative.py:1289-1313`); a repo whose `config.json` has no `model_type` but has `speculators_config` is loaded as `SpeculatorsConfig` (`vllm/transformers_utils/config.py:315-321`, `vllm/transformers_utils/config.py:370-378`), and the EAGLE-3 adapter maps `transformer_layer_config.model_type` `llama` -> `Eagle3LlamaForCausalLM`, `qwen3` -> `Eagle3Qwen3ForCausalLM` (`vllm/transformers_utils/configs/speculators/algos.py:15-50`; registry at `vllm/model_executor/models/registry.py:660`, `vllm/model_executor/models/registry.py:665`). The target class `Qwen3ForCausalLM` implements `SupportsEagle3` (`vllm/model_executor/models/qwen3.py:280-281`).

**Use Route 2 for this project.** Reason, verified in pinned source: Route 1 cannot pin target and draft revisions independently. `--revision` is used to fetch the speculator repo's config (`vllm/engine/arg_utils.py:2229-2237`; `vllm/transformers_utils/config.py:781-786`), and then the same `self.revision` is passed to the *target* `ModelConfig` after `model` has been replaced by the verifier name (`vllm/engine/arg_utils.py:1955-1973`). The draft's weights take `revision` only from the speculative config (`vllm/config/speculative.py:1303`). Passing the draft hash as `--revision` in Route 1 would therefore request `Qwen/Qwen3-8B` at a draft-repo commit. This is a reading of the code path, untested until GPU.

### D.2 Documented invocations at the pin

**NOT FOUND AT PIN:** a documented `vllm serve <speculators-repo>` command anywhere under `docs/features/speculative_decoding/`. `speculators.md` (lines 1-32) has no command. The directory documents EAGLE-3 as follows (verified in pinned source):

- Python, `docs/features/speculative_decoding/eagle.md:40-49`:
  ```python
  llm = LLM(
      model="meta-llama/Meta-Llama-3-8B-Instruct",
      tensor_parallel_size=2,
      speculative_config={
          "model": "RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3",
          "draft_tensor_parallel_size": 2,
          "num_speculative_tokens": 2,
          "method": "eagle3",
      },
  )
  ```
- CLI schema, `docs/features/speculative_decoding/README.md:62-69`:
  ```bash
  vllm serve <target-model> \
    --speculative-config '{
      "method": "draft_model",
      "model": "<draft-model>",
      "num_speculative_tokens": 5
    }'
  ```
- CLI with EAGLE-3, `docs/benchmarking/cli.md:413-416`:
  ```bash
  vllm serve meta-llama/Llama-3.3-70B-Instruct \
      --speculative-config $'{"method": "eagle3",
      "num_speculative_tokens": 3,
      "model": "nvidia/Llama-3.3-70B-Instruct-Eagle3"}'
  ```

Web, not pinned (https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3, model card, read 2026-11-17 through a summarising fetch; re-read by eye before relying on it): the card's "Use with vLLM" block is `vllm serve Qwen/Qwen3-8B -tp 1 --speculative-config '{"model": "RedHatAI/Qwen3-8B-speculator.eagle3", "num_speculative_tokens": 3, "method": "eagle3"}'`; it also lists `vllm serve "RedHatAI/Qwen3-8B-speculator.eagle3"`; it states "The model was trained with thinking turned disabled."; its benchmark section lists vLLM version 0.11.0.

Web, not pinned (https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3/raw/08610ffa01dd9f16731fe8f627b85905b6aa51c4/config.json, same caveat): no top-level `model_type`; `speculators_model_type: "eagle3"`; `speculators_config.proposal_methods[0].speculative_tokens: 3`; `speculators_config.verifier.name_or_path: "Qwen/Qwen3-8B"`; `transformer_layer_config.model_type: "llama"`, `num_hidden_layers: 1`, `num_key_value_heads: 8`, `head_dim: 128`, `hidden_size: 4096`, `max_position_embeddings: 40960`; `torch_dtype: "bfloat16"`; `draft_vocab_size: 32000`; no `eagle_aux_hidden_state_layer_ids` key. Combined with the pinned loader lines in D.1 this implies the `SpeculatorsConfig` path and the `Eagle3LlamaForCausalLM` class, which agrees with `m4-source-audit.md` ("vLLM maps this speculator type to `Eagle3LlamaForCausalLM`").

### D.3 Keys (verified in pinned source)

| Key in `--speculative-config` | Default | Meaning | Source |
|---|---|---|---|
| `method` | `None` (auto-detected; name containing `eagle3` -> `eagle3`) | Use `"eagle3"` explicitly | `vllm/config/speculative.py:399-406`, `vllm/config/speculative.py:1326-1337` |
| `model` | `None` | Draft repo or path | `vllm/config/speculative.py:396-398` |
| `num_speculative_tokens` | `None`; required unless the draft config has `n_predict` | **K** | `vllm/config/speculative.py:393-395`, `vllm/config/speculative.py:1503-1507`, `vllm/config/speculative.py:1819-1830` |
| `revision` | `None` | **Draft revision pin** | `vllm/config/speculative.py:434-437`, `vllm/config/speculative.py:1303` |
| `code_revision` | `None` | Draft remote-code revision | `vllm/config/speculative.py:438-441` |
| `draft_tensor_parallel_size` | `None` -> target TP | "Can only be 1 or the same as the target model's tensor parallel size" | `vllm/config/speculative.py:407-409`, `vllm/config/speculative.py:1712-1743` |
| `attention_backend` | `None` | Draft attention backend override | `vllm/config/speculative.py:424-427` |
| `kv_cache_dtype` | `None` -> inherits target `--kv-cache-dtype` | Draft KV dtype | `vllm/config/speculative.py:428-430` |
| `max_model_len` | `None` -> `min(draft, target)` | Draft context length | `vllm/config/speculative.py:431-433`, `vllm/config/speculative.py:1633-1674` |
| `num_speculative_tokens_per_batch_size` | `None` (dynamic K off) | Dynamic K schedule | `vllm/config/speculative.py:491-496` |
| `parallel_drafting` | `False` | P-EAGLE style drafting | `vllm/config/speculative.py:478-482` |
| `rejection_sample_method` | `standard` | `standard`, `synthetic`, `block` | `vllm/config/speculative.py:529-535` |
| `draft_sample_method` | `greedy` | `probabilistic` costs extra GPU memory | `vllm/config/speculative.py:600-606` |
| `enable_adaptive_verification` | `False` | "Currently only supported for method=\"dspark\"" | `vllm/config/speculative.py:551-553` |
| `disable_padded_drafter_batch` | `False` | Unpadded EAGLE batches; incompatible with async scheduling | `vllm/config/speculative.py:447-451`; `vllm/config/vllm.py:1576-1580` |
| `disable_eagle_block_drop` | `False` | Experimental; keep default | `vllm/config/speculative.py:452-456` |
| `tensor_parallel_size` | n/a | **Invalid key**; raises and points to `draft_tensor_parallel_size` | `vllm/config/speculative.py:410-412`, `vllm/config/speculative.py:1813-1817` |

CLI shortcuts `--spec-method`, `--spec-model`, `--spec-tokens` exist and are mutually exclusive with the same key in the JSON (`vllm/engine/arg_utils.py:2068-2081`). There is no shortcut for the draft `revision`, so the JSON form is required here. JSON keys are normalised `-` -> `_` (`vllm/engine/arg_utils.py:2086-2088`).

Draft constraints (verified in pinned source):

- **dtype**: the draft is built with `dtype=self.target_model_config.dtype` (`vllm/config/speculative.py:1301`). There is no separate draft dtype key.
- **Tokenizer**: the draft uses the target's tokenizer and `tokenizer_revision` (`vllm/config/speculative.py:1292-1296`, `vllm/config/speculative.py:1305`).
- **Seed, enforce_eager, max_logprobs**: inherited from the target (`vllm/config/speculative.py:1302`, `vllm/config/speculative.py:1309-1310`).
- **TP**: 1 or equal to the target TP (`vllm/config/speculative.py:1735-1742`). At TP1 this is 1.
- **Position range**: for `eagle`/`eagle3` the draft's `max_position_embeddings` is raised to the target `max_model_len` when smaller (`vllm/config/speculative.py:1393-1400`).

### D.4 Dynamic K and how to keep it off (verified in pinned source)

- The only dynamic-K mechanism for EAGLE-3 is `num_speculative_tokens_per_batch_size`, a list of `[start_bs, end_bs, K]` (`docs/features/speculative_decoding/dynamic_speculative_decoding.md:12-33`). Default `None`; `uses_dynamic_speculative_decoding()` is true only when it is set (`vllm/config/speculative.py:1960-1961`), and the scheduler builds its lookup only then (`vllm/v1/core/sched/scheduler.py:307-314`).
- **To keep K fixed at 3: do not include `num_speculative_tokens_per_batch_size` in the JSON.**
- Adaptive verification is dspark-only (`vllm/config/speculative.py:551-553`); leave unset.
- The scheduler pads new decode requests to a uniform `1 + K` only when dynamic K is off (`vllm/v1/core/sched/scheduler.py:1134-1153`).

### D.5 Draft memory accounting (verified in pinned source; magnitudes untested until GPU)

- **Weights**: the draft is loaded inside the same `DeviceMemoryProfiler` context as the target, so `Model loading took %s GiB memory` includes it (`vllm/v1/worker/gpu/model_runner.py:390-428`). That figure feeds the KV budget computation (`vllm/v1/worker/gpu_worker.py:676-682`, `vllm/v1/worker/gpu_worker.py:740-744`).
- **KV cache**: the KV spec is collected from every attention layer in the forward context, draft layers included ("Speculator draft layers register after the target model's layers", `vllm/v1/worker/gpu/attn_utils.py:139-154`, `vllm/v1/worker/gpu/attn_utils.py:177-178`). Draft KV is therefore part of the same KV cache configuration and block budget, not a separate allowance. `uses_draft_kv_cache()` is true for EAGLE methods (`vllm/config/speculative.py:1966-1971`).
- **Lookahead slots**: each request reserves `num_speculative_tokens` extra KV slots for EAGLE (`vllm/config/vllm.py:614-641`).
- **Extra query slots per request**: 0 for non-parallel `eagle3` (`vllm/config/speculative.py:1888-1926`).
- **Draft logits**: `draft_sample_method: "probabilistic"` "comes at the cost of additional GPU memory usage"; default is `greedy` (`vllm/config/speculative.py:600-606`).
- There is no draft-specific memory flag. To hold the KV budget constant across M1/M3 and M2/M4 use `--kv-cache-memory-bytes` (see B, note 2).

Gate B log evidence available natively (verified in pinned source): `Using Eagle3 auxiliary layers from config: %s` or `Using Eagle3 auxiliary layers from model: %s` (`vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:25-30`); the web-read config has no `eagle_aux_hidden_state_layer_ids`, so the "from model" line is the expected one (untested until GPU).

### D.6 Composed command for M3 (untested until GPU)

```bash
vllm serve Qwen/Qwen3-8B \
  --revision "$TARGET_SHA" --tokenizer-revision "$TARGET_SHA" \
  --served-model-name qwen3-8b \
  --dtype bfloat16 --max-model-len 8192 --seed 0 \
  --speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","revision":"08610ffa01dd9f16731fe8f627b85905b6aa51c4","num_speculative_tokens":3,"draft_tensor_parallel_size":1}' \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --per-request-spec-decode-metrics detailed
```

`$TARGET_SHA` is not yet frozen (`pilot-plan.md`: "Freeze the target/tokenizer revisions ... before downloading weights for experiments"). M4 adds `--kv-transfer-config` on both workers with the same speculative JSON; that side is covered in the Mooncake notes, not here.

---

## E. Qwen3 thinking mode

Verified in pinned source:

- Qwen3 thinking is on by default: "The reasoning feature for the Qwen3 series is enabled by default. To disable it, you must pass `enable_thinking=False` in your `chat_template_kwargs`." (`docs/features/reasoning_outputs.md:37`).
- **Per request**: `chat_template_kwargs: {"enable_thinking": false}` in the chat completion body (`vllm/entrypoints/openai/chat_completion/protocol.py:366-372`; example at `docs/features/reasoning_outputs.md:73-74`).
- **Server-wide default**: `--default-chat-template-kwargs '{"enable_thinking": false}'` (`vllm/entrypoints/launchers/cli_args.py:104-109`; parsed as JSON at `vllm/entrypoints/launchers/cli_args.py:237-238`). The documented example uses this exact model:
  ```bash
  vllm serve Qwen/Qwen3-8B \
      --reasoning-parser qwen3 \
      --default-chat-template-kwargs '{"enable_thinking": false}'
  ```
  (`docs/features/reasoning_outputs.md:221-227`).
- **Precedence**: "Request-level `chat_template_kwargs` always take priority over server defaults" (`docs/features/reasoning_outputs.md:241`); merge order in code is defaults first, request second (`vllm/renderers/params.py:104-123`).
- `reasoning_effort` also touches this: if a request sets `reasoning_effort` and does not set `enable_thinking`, vLLM injects `enable_thinking = (reasoning_effort != "none")` (`vllm/entrypoints/openai/chat_completion/protocol.py:633-639`; `docs/features/reasoning_outputs.md:328-337`). The pilot client must not send `reasoning_effort`.
- `--reasoning-parser qwen3` is the parser name for the Qwen3 series (`docs/features/reasoning_outputs.md:30`; flag at `vllm/engine/arg_utils.py:1115`). It controls how output is split into reasoning and content; it does not itself disable thinking.

Recommendation (untested until GPU): do both. Set the server default on every worker (both replicas; P and D for M2/M4) **and** send `chat_template_kwargs: {"enable_thinking": false}` on every request, so that a missing server flag cannot silently re-enable thinking. Verify by reading back prompt token IDs (`return_token_ids`, see F.3) for one request per cell and comparing them across cells. Whether to run with or without `--reasoning-parser qwen3` must be the same in all five cells; with thinking disabled the choice should not change content, but that is untested until GPU.

For the native Mooncake proxy the same request body reaches P and D; the prompt rendered on P and on D must be token-identical for the transferred KV to be valid. The server default therefore has to be identical on P and D (inference from E; untested until GPU).

---

## F. Native observability

### F.1 Prometheus metrics at `/metrics` (verified in pinned source)

Endpoint: `/metrics` (`vllm/entrypoints/serve/instrumentator/metrics.py:76-80`). Base labels on engine metrics: `model_name`, `engine` (`vllm/v1/metrics/loggers.py:499-505`). Names below are as passed to the Prometheus client; counters are exposed with a `_total` suffix and histograms with `_bucket` / `_sum` / `_count` by the client library (library behaviour, not read from the pin; the pin's own docstring refers to `vllm:spec_decode_num_accepted_tokens_total`, `vllm/v1/spec_decode/metrics.py:182-195`).

**Speculative decoding** (created only when a speculative config is present, `vllm/v1/spec_decode/metrics.py:211-213`):

| Metric | Type | Extra labels | Source |
|---|---|---|---|
| `vllm:spec_decode_num_drafts` | Counter | | `vllm/v1/spec_decode/metrics.py:229` |
| `vllm:spec_decode_num_draft_tokens` | Counter | | `vllm/v1/spec_decode/metrics.py:230` |
| `vllm:spec_decode_num_accepted_tokens` | Counter | | `vllm/v1/spec_decode/metrics.py:231` |
| `vllm:spec_decode_num_accepted_tokens_per_pos` | Counter | `position` (0..K-1) | `vllm/v1/spec_decode/metrics.py:253-264` |

Derived quantities documented in the pin: acceptance rate = accepted / draft tokens; mean acceptance length = 1 + accepted / drafts; per-position rate = accepted_per_pos / drafts (`vllm/v1/spec_decode/metrics.py:180-195`). **NOT FOUND AT PIN:** a Prometheus counter for *drafted* tokens per position. `num_draft_tokens_per_pos` exists in `SpecDecodingStats` (`vllm/v1/spec_decode/metrics.py:31`, `vllm/v1/spec_decode/metrics.py:48-49`) but is not exported.

**Prompt tokens by source** (the native evidence for "transferred vs recomputed"):

| Metric | Type | Extra labels and values | Source |
|---|---|---|---|
| `vllm:prompt_tokens` | Counter | | `vllm/v1/metrics/loggers.py:747-751` |
| `vllm:prompt_tokens_by_source` | Counter | `source` in `local_compute`, `local_cache_hit`, `external_kv_transfer` | `vllm/v1/metrics/loggers.py:757-769`; values at `vllm/v1/metrics/stats.py:441-445` |
| `vllm:prompt_tokens_cached` | Counter | | `vllm/v1/metrics/loggers.py:772-776` |
| `vllm:prompt_tokens_cached_by_source` | Counter | `source` in `device`, `host`, `p2p`, `disk`, `external_unspecified` | `vllm/v1/metrics/loggers.py:781-796`; values at `vllm/v1/metrics/cache_hit_source.py:18-24` |
| `vllm:prefix_cache_queries`, `vllm:prefix_cache_hits` | Counter | | `vllm/v1/metrics/loggers.py:661-679` |
| `vllm:external_prefix_cache_queries`, `vllm:external_prefix_cache_hits` | Counter | | `vllm/v1/metrics/loggers.py:685-707` |
| `vllm:request_prefill_kv_computed_tokens` | Histogram | "new KV tokens computed during prefill (excluding cached tokens)" | `vllm/v1/metrics/loggers.py:1020-1027` |

Stated invariant: `computed + local_cache_hit + external_kv_transfer = total` (`vllm/v1/metrics/stats.py:436-438`). For Gate C/D this gives a D-side check without custom instrumentation: after a successful import, D's `external_kv_transfer` should grow by about the prompt length and `local_compute` by about one token per request (expectation derived from `m4-source-audit.md` section 3; untested until GPU). Which `source` label a Mooncake P/D import lands under in `vllm:prompt_tokens_cached_by_source` (`p2p` or `external_unspecified`) was **not traced**.

**Latency histograms:**

| Metric | Definition at pin | Source |
|---|---|---|
| `vllm:time_to_first_token_seconds` | iteration timestamp minus request `arrival_time` at the first output | `vllm/v1/metrics/loggers.py:930-934`; `vllm/v1/metrics/stats.py:517-523` |
| `vllm:inter_token_latency_seconds` | one observation per engine output after the first: `engine_core_timestamp - last_token_ts`. This is a gap between output *events*, not between tokens; a speculative step that emits several tokens yields one observation. | `vllm/v1/metrics/loggers.py:940-944`; `vllm/v1/metrics/stats.py:548-554` |
| `vllm:request_time_per_output_token_seconds` | `decode_time / (num_generation_tokens - 1)`, 0 for one-token outputs | `vllm/v1/metrics/loggers.py:950-954`; `vllm/v1/metrics/stats.py:607-612` |
| `vllm:e2e_request_latency_seconds` | finish iteration timestamp minus `arrival_time` | `vllm/v1/metrics/loggers.py:960-964`; `vllm/v1/metrics/stats.py:590` |
| `vllm:request_queue_time_seconds` | first QUEUED to first SCHEDULED | `vllm/v1/metrics/loggers.py:970-974`; `vllm/v1/metrics/stats.py:592-593` |
| `vllm:request_prefill_time_seconds` | first SCHEDULED to first new token | `vllm/v1/metrics/loggers.py:990-994`; `vllm/v1/metrics/stats.py:595-597` |
| `vllm:request_decode_time_seconds` | first to last new token | `vllm/v1/metrics/loggers.py:1000-1004`; `vllm/v1/metrics/stats.py:599-601` |
| `vllm:request_inference_time_seconds` | first SCHEDULED to last new token | `vllm/v1/metrics/loggers.py:980-984`; `vllm/v1/metrics/stats.py:603-605` |

The server's per-request mean TPOT uses the same `(last - first) / (n - 1)` convention as the project's measurement contract, measured at the engine rather than at the client. The server ITL histogram is an event-gap measure, which matches the contract's instruction to "Call them token gaps only if per-token emission timestamps were actually obtained."

**Token and scheduler state:**

| Metric | Type | Source |
|---|---|---|
| `vllm:generation_tokens` | Counter | `vllm/v1/metrics/loggers.py:798-802` |
| `vllm:iteration_tokens_total` | Histogram ("number of tokens per engine_step") | `vllm/v1/metrics/loggers.py:887-891` |
| `vllm:request_prompt_tokens`, `vllm:request_generation_tokens` | Histogram | `vllm/v1/metrics/loggers.py:864-878` |
| `vllm:request_params_max_tokens`, `vllm:request_max_num_generation_tokens`, `vllm:request_params_n` | Histogram | `vllm/v1/metrics/loggers.py:897-921` |
| `vllm:num_requests_running`, `vllm:num_requests_waiting` | Gauge | `vllm/v1/metrics/loggers.py:527-545` |
| `vllm:num_requests_waiting_by_reason` | Gauge, `reason` in `capacity`, `deferred` (deferred covers KV transfer) | `vllm/v1/metrics/loggers.py:547-567` |
| `vllm:num_requests_kv_fetch_by_stage` | Gauge, `stage` in `waiting_to_start`, `in_progress`, `completed_waiting`; **only on a KV consumer** | `vllm/v1/metrics/loggers.py:569-591` |
| `vllm:kv_cache_usage_perc` | Gauge (1 = 100%) | `vllm/v1/metrics/loggers.py:619-627` |
| `vllm:num_preemptions` | Counter | `vllm/v1/metrics/loggers.py:738-745` |
| `vllm:request_num_preemptions` | Histogram | `vllm/v1/metrics/loggers.py:1010-1014` |
| `vllm:request_success` | Counter, `finished_reason` in `stop`, `length`, `abort`, `error`, `repetition` | `vllm/v1/metrics/loggers.py:807-819`; values at `vllm/v1/engine/__init__.py:36`, `vllm/v1/engine/__init__.py:48-66` |
| `vllm:admission_rejections` | Counter, labels `model_name`, `reason` | `vllm/v1/metrics/loggers.py:847-859` |
| `vllm:cache_config_info` | Info-style gauge | `vllm/v1/metrics/loggers.py:1114-1136` |
| `vllm:kv_block_lifetime_seconds`, `vllm:kv_block_idle_before_evict_seconds`, `vllm:kv_block_reuse_gap_seconds` | Histogram; only with `--kv-cache-metrics` (sampled, default 1%) | `vllm/v1/metrics/loggers.py:1036-1076`; `vllm/config/observability.py:62-68` |

`vllm:request_success` with `finished_reason="error"` is defined as "retryable request-level internal error (e.g., KV load failure)" (`vllm/v1/engine/__init__.py:56-57`); it is a native signal for the deliberate-failure control in `m4-source-audit.md` item 5 (untested until GPU).

**Mooncake P/D transfer metrics: NOT FOUND AT PIN as Prometheus metrics.** The Mooncake connector's stats module carries `TODO(mooncake-stats): add MooncakePromMetrics (mirror NixlPromMetrics)` (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/stats.py:15-16`). The `vllm:mooncake_store_*` metrics belong to the separate Mooncake *store* connector (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/metrics.py:116-153`), not to `MooncakeConnector`. Transfer stats reach only the periodic log (F.2).

Histogram buckets can be overridden per family with `--custom-histogram-buckets`; known families include `time_to_first_token`, `inter_token_latency`, `request_latency`, `iteration_tokens` (`vllm/config/observability.py:70-80`).

### F.2 Periodic stats log (verified in pinned source)

- Interval: `VLLM_LOG_STATS_INTERVAL`, default 10 seconds (`vllm/envs.py:48`, `vllm/envs.py:864-870`). Disabled entirely by `--disable-log-stats` (`vllm/engine/arg_utils.py:1880-1884`).
- Main line, logged at INFO when active and DEBUG when idle (`vllm/v1/metrics/loggers.py:276-338`):
  `Engine NNN: Avg prompt throughput: %.1f tokens/s, Avg generation throughput: %.1f tokens/s, Running: %d reqs, Waiting: %d reqs[, Deferred: %d reqs][, KV fetch: %d waiting to start, %d in progress, %d completed waiting][, Preemptions: %d], GPU KV cache usage: %.1f%%[, Prefix cache hit rate: %.1f%%][, External prefix cache hit rate: %.1f%%]`
  Prefix is `Engine {:03d}: ` (`vllm/v1/metrics/loggers.py:176-178`). Prompt throughput counts *computed* tokens only, "excludes cached/transferred" (`vllm/v1/metrics/loggers.py:161-164`).
- Speculative line (`vllm/v1/spec_decode/metrics.py:120-136`):
  `SpecDecoding metrics: Mean acceptance length: %.2f, Accepted throughput: %.2f tokens/s, Drafted throughput: %.2f tokens/s, Accepted: %d tokens, Drafted: %d tokens, Per-position acceptance rate: %s, Avg Draft acceptance rate: %.1f%%`
- KV transfer line (`vllm/distributed/kv_transfer/kv_connector/v1/metrics.py:93-106`): `KV Transfer metrics: k=v, ...` with Mooncake keys `Num successful transfers`, `Avg xfer time (ms)`, `P90 xfer time (ms)`, `Avg MB per transfer`, `Throughput (MB/s)`, `Avg number of descriptors`, `Num failed transfers`, `Num failed recvs`, `Num KV expired reqs` (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/stats.py:101-142`). These are interval aggregates, not per-request and not per layer/group.
- Per-iteration line, only with `--enable-logging-iteration-details` (`vllm/config/observability.py:99-103`; `vllm/engine/arg_utils.py:1683-1686`):
  `Engine NNN: Iteration(%d): %d context requests, %d context tokens, %d generation requests, %d generation tokens, iteration elapsed time: %.2f ms, GPU KV cache usage: %.1f%%` (`vllm/v1/metrics/loggers.py:199-215`). A "context request" is one whose output tokens are still 0 (`vllm/v1/utils.py:835-862`). On D this is a native per-step count of target tokens scheduled before first output, usable for the "D scheduled-token counts" evidence in Gate C/D. It logs every engine step, so use it for the gate checks, not for load runs.

### F.3 Per-request stats (verified in pinned source)

| What | How to switch on | Returned where | Source |
|---|---|---|---|
| Timing: `time_to_first_token_ms`, `generation_time_ms`, `queue_time_ms`, `mean_itl_ms`, `tokens_per_second` | server flag `--enable-per-request-metrics` (rejected together with `--disable-log-stats`) | top-level `metrics` object; in streaming, on the final usage chunk | `docs/features/per_request_metrics.md:8-14`, `docs/features/per_request_metrics.md:39-58`, `docs/features/per_request_metrics.md:91-96`; `vllm/entrypoints/launchers/cli_args.py:150-151`, `vllm/entrypoints/launchers/cli_args.py:535-541`; `vllm/entrypoints/generate/base/protocol.py:122-129` |
| Speculative acceptance: `mean_acceptance_length`, `draft_acceptance_rate`, `acceptance_histogram`, `num_spec_steps`, `num_accepted_draft_tokens`, `num_draft_tokens`, `num_spec_tokens`; with `detailed` also `per_step_accepted`, `per_step_drafted` | server flag `--per-request-spec-decode-metrics summary` or `detailed` (default `none`); raises if speculation is not enabled | `metrics.speculative_decoding`; `n == 1` only; marked experimental | `docs/features/speculative_decoding/acceptance_metrics.md:15-28`, `docs/features/speculative_decoding/acceptance_metrics.md:42-79`; `vllm/config/observability.py:50-60`; `vllm/config/vllm.py:1659-1666` |
| Usage on the stream | request `stream_options: {"include_usage": true}` or server `--enable-force-include-usage` | final usage chunk; required for either `metrics` block to appear in streaming | `docs/features/per_request_metrics.md:91-96`; `docs/features/speculative_decoding/acceptance_metrics.md:83-86`; `vllm/entrypoints/launchers/cli_args.py:154-155` |
| Cached prompt tokens | server flag `--enable-prompt-tokens-details` | `usage.prompt_tokens_details.cached_tokens` | `vllm/entrypoints/launchers/cli_args.py:148-149`; `vllm/entrypoints/serve/engine/protocol.py:121-140` |
| Token IDs | request `return_token_ids: true` | `prompt_token_ids` on the first chunk only; `choices[].token_ids` holds the delta tokens of each chunk | `vllm/entrypoints/openai/chat_completion/protocol.py:423-432`, `vllm/entrypoints/openai/chat_completion/protocol.py:169-170`, `vllm/entrypoints/openai/chat_completion/protocol.py:183-184` |
| Stable request id | request `request_id` | used through the inference process and returned | `vllm/entrypoints/openai/chat_completion/protocol.py:398-405` |
| Request log | server `--enable-log-requests` (+ `--enable-log-outputs`) | server log: `Received request %s: params: %s, lora_request: %s.` at INFO; prompt and token IDs at DEBUG | `vllm/entrypoints/serve/utils/request_logger.py:46-70` |

Two definitions to keep apart when reconciling with the client:

- The per-request `time_to_first_token_ms` is documented as "from when the request was scheduled until the first output token" (`docs/features/per_request_metrics.md:51`), while the Prometheus TTFT histogram is measured from frontend arrival (`vllm/v1/metrics/stats.py:521-523`). Neither equals the project's client-side `f_i - a_i`.
- `return_token_ids` gives per-chunk token counts, which is what the measurement contract needs to "preserve token counts per chunk" without re-tokenising text fragments. Whether the native Mooncake proxy passes this field and the `metrics` block through from D is **not traced here**.

The sum of per-request `num_spec_steps` / `num_draft_tokens` / `num_accepted_draft_tokens` reconciles with `vllm:spec_decode_num_drafts_total` / `..._num_draft_tokens_total` / `..._num_accepted_tokens_total` for all-`n == 1` workloads (`docs/features/speculative_decoding/acceptance_metrics.md:88-100`). This is a cheap cross-check for Gate B.

Per-request metrics add CPU overhead "at high concurrency" (`docs/features/per_request_metrics.md:19-22`). Enable them identically in every cell or the overhead becomes a confound.

---

## G. Where the pinned source contradicts or qualifies the project documents

Each item is verified in pinned source; consequences are untested until GPU.

**G.1 The runner that executes by default is Model Runner V2, not the file the M4 audit traced.**
`m4-source-audit.md` sections 1-3 cite `vllm/v1/worker/gpu_model_runner.py` (lines 4946-5018, 6979-7021, 7100-7120, 4175-4205, 4505-4509) and `vllm/v1/spec_decode/llm_base_proposer.py`. At the pin, `use_v2_model_runner` returns `True` unless `VLLM_USE_V2_MODEL_RUNNER` is set, Triton is missing, or an unsupported feature is present (`vllm/config/vllm.py:702-739`; env default `None` at `vllm/envs.py:311`, `vllm/envs.py:2151-2152`). The unsupported list does not include `eagle3` without parallel drafting, nor KV connectors (`vllm/config/vllm.py:2914-2953`). The V1 file identifies itself with `use_v2_model_runner=False` (`vllm/v1/worker/gpu_model_runner.py:6855`), the V2 runner is `vllm/v1/worker/gpu/model_runner.py` (`use_v2_model_runner=True` at line 739), and the V2 EAGLE speculator is under `vllm/v1/worker/gpu/spec_decode/eagle/` (`vllm/v1/worker/gpu/spec_decode/__init__.py:67-68`). A code comment calls the V1 runner deprecated (`vllm/config/vllm.py:2966`). The pin's own dynamic-SD examples prefix `VLLM_USE_V2_MODEL_RUNNER=0` (`docs/features/speculative_decoding/dynamic_speculative_decoding.md:40`, `docs/features/speculative_decoding/dynamic_speculative_decoding.md:56`).
Consequence: with default settings all five cells run V2, and the audited V1 line references describe a path that is not executed. The V2 path does build its connector from a KV dict that is initialised over target and speculator attention groups (`vllm/v1/worker/gpu/model_runner.py:775-798`), which is consistent with the audit's conclusion, but the V2 dataflow has **not** been traced line by line. Decision (revised 2026-12-02 after review): the gates run Model Runner V2 only (`RUNNER_GENERATION` `default` or `v2`). The trace patch emits `draft_step` from the V2 speculator only (`instrumentation/README.md` risk 7), so under V1 the draft forward counts of Gates B and D cannot exist; `gates/check_gate.py` fails `CFG.frozen.model_runner_v2` at every gate unless every worker read back `Using V2 Model Runner`. Setting `VLLM_USE_V2_MODEL_RUNNER=0` is therefore not a gate option; if V2 cannot run on the rented stack, stop and ask the user (`gates/RUNBOOK.md`). The V2 dataflow still has not been traced line by line: that is what Gates B and D measure. The audit already lists "runner generation" in its freeze-and-inventory item; the startup line `Using V2 Model Runner` (`vllm/v1/worker/gpu_worker.py:517-518`) is the read-back.

**G.2 "CUDA 12.9" in the install docs is not the default of this code base.**
The install page says "vLLM contains pre-compiled C++ and CUDA (12.9) binaries" and "binaries are compiled with CUDA 12.9 ... by default" (`docs/getting_started/installation/gpu.cuda.inc.md:4`, `docs/getting_started/installation/gpu.cuda.inc.md:53`). The code default is CUDA 13.0 (`vllm/envs.py:623-625`), the Dockerfile default is 13.0.3 (`docker/Dockerfile:25`), the release pipeline's first wheel group is "Build CUDA 13.0 Python wheels" (`.buildkite/release-pipeline.yaml:27`), only wheels without a `+` local tag go to PyPI (`.buildkite/scripts/upload-release-wheels-pypi.sh:71-72`), and the Mooncake page says "vLLM defaults to CUDA 13" (`docs/features/mooncake_connector_usage.md:15`). `m4-source-audit.md` says "The release supplies CUDA 13.0 and CUDA 12.9 container variants; the Mooncake package must match the CUDA major", which agrees with the pipeline. Treat the pip command at `docs/getting_started/installation/gpu.cuda.inc.md:29-34` (`--extra-index-url .../cu129`) as internally inconsistent with the rest of the pin; confirm the CUDA build of the installed wheel with `vllm collect-env` at Gate A. Which CUDA build `pip install vllm==0.32.0` actually yields was **not verified** (PyPI not consulted).

**G.3 "B0 = continuous batching, no chunking" requires an explicitly unsupported-flagged setting.**
Chunked prefill is on by default and the off switch logs a warning that it "may cause the engine to crash or produce incorrect outputs" (`vllm/engine/arg_utils.py:3000-3009`). `pilot-plan.md` already says "Establish native B0/M1 behavior from resolved configurations"; C.3 gives the exact flags and the fallback.

**G.4 The tuning knobs for M1 are fewer than the plan's wording suggests.**
`pilot-plan.md`: "Tune chunking, concurrency, token budgets, and speculation length". At the pin the chunking knobs are `--max-num-batched-tokens`, `--max-num-scheduled-tokens`, `--long-prefill-token-threshold`, `--long-prefill-token-threshold-adaptive`, plus admission via `--max-num-seqs` / `--max-num-active-seqs`. Partial-prefill concurrency limits are NOT FOUND AT PIN (C.2).

**G.5 Prefix caching is ON by default.**
`m4-source-audit.md` item 1: "disable cross-request prefix reuse consistently". The default resolves to enabled (`vllm/config/cache.py:141-142`; `vllm/engine/arg_utils.py:3021-3027`), so every cell needs an explicit `--no-enable-prefix-caching`, or unique prompts plus an explicit declared policy. With EAGLE methods, prefix-cache hits additionally drop back a block (`vllm/config/speculative.py:452-456`; `vllm/v1/core/kv_cache_coordinator.py:65-86`), so a prefix-cache-on comparison between M1 and M3 would not reuse the same number of tokens.

**G.6 `gpu_memory_utilization` default is 0.92 and draft memory comes out of the same budget.**
See B notes 1-2 and D.5. "Include all draft computation, draft weights/cache ... in accounting" (`pilot-plan.md`) is supported by native log lines, but equal `--gpu-memory-utilization` does not give equal KV budgets across speculative and non-speculative cells.

**G.7 Native observability does not cover the per-layer/per-group transfer evidence the gates require.**
`pilot-plan.md` Gate D asks for "Target **and draft** layer/group mappings, bytes, source/destination block counts". Natively, Mooncake P/D exposes only interval-aggregated log fields (F.2) and no Prometheus metrics (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/stats.py:15-16`). Per-request, per-group bytes need added instrumentation. What is native and sufficient for the coarse check: `vllm:prompt_tokens_by_source{source="external_kv_transfer"}` versus `{source="local_compute"}` on D, `vllm:request_prefill_kv_computed_tokens`, and the iteration-detail log (F.1, F.2).

**G.8 Server "inter-token latency" is an event gap.**
`vllm:inter_token_latency_seconds` records one value per engine output, not per token (`vllm/v1/metrics/stats.py:548-554`). This agrees with `experiment-review.md` ("They need not be individual-token ITLs") and means the server histogram must not be reported as a token-gap distribution for M3/M4.

**G.9 Async scheduling is on by default.**
`async_scheduling` resolves to `True` (`vllm/config/vllm.py:1585-1644`) and selects `AsyncScheduler` (`vllm/config/scheduler.py:228-236`). The project documents do not mention it. It should be recorded in the manifest and held equal across cells.

**G.10 Draft revision pinning has no top-level flag.**
`pilot-plan.md` asks to freeze "actual resolved draft configuration". The only place to pin the draft revision is the `revision` key inside `--speculative-config` (D.3), and the direct-serve route cannot pin target and draft separately (D.1).

**G.11 The draft model card's benchmark vLLM version is far older than the pin.**
Web, not pinned (model card, same URL and caveat as D.2): benchmarks used vLLM 0.11.0. The card's invocation is consistent with Route 2 at the pin, but nothing on the card qualifies v0.32.0. This agrees with `m4-source-audit.md` ("it does not certify Mooncake P/D on A40/A6000").

No contradiction was found for: the candidate commit, the `Eagle3LlamaForCausalLM` mapping, the `num_tokens - 1` resumption at `vllm/v1/core/sched/scheduler.py:3154-3173` (lines re-read; text matches the audit's description), the Mooncake `mooncake_protocol` default `rdma` (`docs/features/mooncake_connector_usage.md:81`), or the thinking-disabled requirement.

---

## Flag/key table

Status column: **V** = verified in pinned source (name and default). All values are **untested until GPU**. None is tested locally against the mock.

| Flag/key | value to use | source path:line | status |
|---|---|---|---|
| positional model | `Qwen/Qwen3-8B` | `vllm/entrypoints/launchers/cli_args.py:428-433` | V; untested until GPU |
| `--revision` | `$TARGET_SHA` (not yet frozen) | `vllm/engine/arg_utils.py:961` | V; value open |
| `--tokenizer-revision` | `$TARGET_SHA` | `vllm/engine/arg_utils.py:963-965` | V; value open |
| `--served-model-name` | `qwen3-8b` (same in all cells) | `vllm/engine/arg_utils.py:1005-1007` | V; untested until GPU |
| `--dtype` | `bfloat16` | `vllm/config/model.py:196-205` | V; untested until GPU |
| `--max-model-len` | `8192` (16K only after 8K passes) | `vllm/config/model.py:245-257` | V; untested until GPU |
| `--seed` | `0` | `vllm/config/model.py:206` | V; untested until GPU |
| `--tensor-parallel-size` | `1` | `vllm/engine/arg_utils.py:1176-1178` | V; untested until GPU |
| `--host` / `--port` | `127.0.0.1` / one port per worker | `vllm/entrypoints/launchers/cli_args.py:283-286` | V; untested until GPU |
| `--gpu-memory-utilization` | explicit, same in all cells (default is 0.92) | `vllm/config/cache.py:102` | V; value open |
| `--kv-cache-memory-bytes` | set after Gate A if KV budgets must match across cells | `vllm/config/cache.py:257-264` | V; value open |
| `--kv-cache-dtype` | `auto` (follows bf16) | `vllm/config/cache.py:122-131` | V; untested until GPU |
| `--block-size` | leave unset | `vllm/platforms/cuda.py:485-504` | V; untested until GPU |
| `--attention-backend` | `FLASH_ATTN` | `vllm/engine/arg_utils.py:1085-1087`; `vllm/platforms/cuda.py:167-179` | V; choice untested until GPU |
| `--enable-prefix-caching` | `--no-enable-prefix-caching` in all cells | `vllm/engine/arg_utils.py:1369-1375`; `vllm/config/cache.py:141` | V; P/D interaction untested until GPU |
| `--enable-chunked-prefill` | B0: `--no-enable-chunked-prefill`; M1-M4: `--enable-chunked-prefill` | `vllm/engine/arg_utils.py:1747-1753`; `vllm/v1/core/sched/scheduler.py:1158-1167` | V; B0 flagged "not officially supported", untested until GPU |
| `--max-num-batched-tokens` | B0: `8192`; M1/M3: tuned, declared; P/D: declared | `vllm/engine/arg_utils.py:1702-1708`; `vllm/config/scheduler.py:314-326` | V; value open |
| `--long-prefill-token-threshold` | B0: `0`; M1/M3: tuned, declared | `vllm/config/scheduler.py:79-84` | V; value open |
| `--long-prefill-token-threshold-adaptive` | leave `False` unless tuned and declared | `vllm/config/scheduler.py:86-90` | V; untested until GPU |
| `--max-num-seqs` | explicit, same in comparable cells (default resolves to 256) | `vllm/engine/arg_utils.py:2943-2952` | V; value open |
| `--max-num-queued-reqs`, `--max-num-queued-tokens` | leave unset (no 503 admission rejection) | `vllm/config/scheduler.py:92-132` | V; untested until GPU |
| `--async-scheduling` | leave default; record resolved value | `vllm/config/vllm.py:1585-1644` | V; untested until GPU |
| `--stream-interval` | `1` | `vllm/config/scheduler.py:213-217` | V; untested until GPU |
| `--optimization-level` | default `2`; same in all cells | `vllm/config/vllm.py:427-431` | V; untested until GPU |
| `--enforce-eager` | do not set | `vllm/config/model.py:272-279` | V; untested until GPU |
| `--generation-config` | `vllm`, and send explicit sampling params per request | `vllm/config/model.py:354-360` | V; untested until GPU |
| `--default-chat-template-kwargs` | `'{"enable_thinking": false}'` on every worker | `vllm/entrypoints/launchers/cli_args.py:104-109`; `docs/features/reasoning_outputs.md:221-227` | V; untested until GPU |
| request `chat_template_kwargs` | `{"enable_thinking": false}` on every request | `vllm/entrypoints/openai/chat_completion/protocol.py:366-372` | V; untested until GPU |
| request `reasoning_effort` | never send | `vllm/entrypoints/openai/chat_completion/protocol.py:633-639` | V; untested until GPU |
| `--speculative-config` `method` | `"eagle3"` (M3, M4 both workers) | `vllm/config/speculative.py:399-406` | V; untested until GPU |
| `--speculative-config` `model` | `"RedHatAI/Qwen3-8B-speculator.eagle3"` | `vllm/config/speculative.py:396-398` | V; untested until GPU |
| `--speculative-config` `revision` | `"08610ffa01dd9f16731fe8f627b85905b6aa51c4"` | `vllm/config/speculative.py:434-437`, `vllm/config/speculative.py:1303` | V; untested until GPU |
| `--speculative-config` `num_speculative_tokens` | `3` | `vllm/config/speculative.py:393-395` | V; untested until GPU |
| `--speculative-config` `draft_tensor_parallel_size` | `1` | `vllm/config/speculative.py:407-409`, `vllm/config/speculative.py:1735-1742` | V; untested until GPU |
| `--speculative-config` `num_speculative_tokens_per_batch_size` | omit (dynamic K off) | `vllm/config/speculative.py:491-496`, `vllm/config/speculative.py:1960-1961` | V; untested until GPU |
| `--speculative-config` `draft_sample_method` | omit (default `greedy`) | `vllm/config/speculative.py:600-606` | V; untested until GPU |
| `--speculative-config` `rejection_sample_method` | omit (default `standard`) | `vllm/config/speculative.py:529-535` | V; untested until GPU |
| `--speculative-config` `tensor_parallel_size` | never (invalid key) | `vllm/config/speculative.py:1813-1817` | V |
| `--per-request-spec-decode-metrics` | `detailed` for gates, `summary` for load (M3/M4 only; raises without speculation) | `vllm/config/observability.py:50-60`; `vllm/config/vllm.py:1659-1666` | V; untested until GPU |
| `--enable-per-request-metrics` | set in all cells | `vllm/entrypoints/launchers/cli_args.py:150-151` | V; untested until GPU |
| `--enable-prompt-tokens-details` | set in all cells | `vllm/entrypoints/launchers/cli_args.py:148-149` | V; untested until GPU |
| `--enable-force-include-usage` | set in all cells | `vllm/entrypoints/launchers/cli_args.py:154-155` | V; untested until GPU |
| request `stream_options.include_usage` | `true` | `docs/features/per_request_metrics.md:91-96` | V; untested until GPU |
| request `return_token_ids` | `true` | `vllm/entrypoints/openai/chat_completion/protocol.py:423-432` | V; proxy pass-through not traced |
| `--enable-logging-iteration-details` | gates only | `vllm/config/observability.py:99-103` | V; untested until GPU |
| `--enable-log-requests` | gates only | `vllm/engine/arg_utils.py:3205-3213` | V; untested until GPU |
| `--disable-log-stats` | never (breaks per-request metrics and periodic log) | `vllm/entrypoints/launchers/cli_args.py:535-541` | V |
| env `VLLM_LOG_STATS_INTERVAL` | default `10`; shorter for gates if needed | `vllm/envs.py:864-870` | V; untested until GPU |
| env `VLLM_SERVER_DEV_MODE` | `1`, localhost only, same in all cells (for `/server_info`) | `vllm/envs.py:1487`; `vllm/entrypoints/launchers/api_server/routers.py:40-43` | V; untested until GPU |
| env `VLLM_USE_V2_MODEL_RUNNER` | unset or `1` only (G.1: V2 for the gates); same value in all five cells | `vllm/config/vllm.py:702-739`; `vllm/envs.py:2151-2152` | V; decision open |
| env `VLLM_LOGGING_LEVEL` | `INFO`; `DEBUG` for Gate A backend diagnosis | `vllm/envs.py:852` | V; untested until GPU |
| env `VLLM_ENABLE_CUDA_COMPATIBILITY` | `1` only if host driver is older than the image's CUDA requires | `docs/getting_started/installation/gpu.cuda.inc.md:338-351` | V; untested until GPU |
| `--max-num-partial-prefills`, `--max-long-partial-prefills` | do not use | NOT FOUND AT PIN (`vllm/config/scheduler.py:1-359`) | not present |

---

## Unverified items and gaps

1. **NOT FOUND AT PIN**: `max_num_partial_prefills` / `max_long_partial_prefills` (config fields and flags).
2. **NOT FOUND AT PIN**: a documented `vllm serve <speculators-repo>` invocation under `docs/features/speculative_decoding/`. The code path exists (D.1); the only written form of that command is on the model card (web, not pinned).
3. **NOT FOUND AT PIN**: Prometheus metrics for Mooncake P/D transfers (explicit TODO in source).
4. **NOT FOUND AT PIN**: a Prometheus counter of drafted tokens per position.
5. Not traced: the Model Runner V2 dataflow for draft KV build, connector registration and D-side resumption (G.1). Only the entry points were read.
6. Not traced: which `source` label a Mooncake import receives in `vllm:prompt_tokens_cached_by_source`; whether waiting for remote KV is counted in `vllm:request_queue_time_seconds`; whether the EAGLE prefix-block drop touches externally loaded KV.
7. Not traced: whether the native Mooncake proxy forwards `return_token_ids`, `stream_options`, and the `metrics` block.
8. Not verified: which CUDA build the PyPI wheel `vllm==0.32.0` carries, and whether the Docker Hub tags `v0.32.0` / `v0.32.0-cu129` exist (neither PyPI nor Docker Hub was consulted).
9. Not verified: the `_total` / `_bucket` exposition suffixes (Prometheus client behaviour, not read from the pin).
10. Web-derived facts in D.2 came through a summarising fetch tool; the model card text and `config.json` should be re-read directly before they are copied into a manifest.
11. Target revision `$TARGET_SHA` for `Qwen/Qwen3-8B` is not frozen.
12. Everything executable: attention backend actually selected on SM 8.6 for target and draft, B0 with chunked prefill disabled, P/D with prefix caching off, KV budget equality, and every log line listed as "expected".
