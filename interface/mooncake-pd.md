# Mooncake prefill/decode (P/D) interface notes at the pin (vLLM v0.32.0, commit 5df63a7203cdb9328d824a27b682e77c7b9928be)

Prepared 2026-11-17 on a Mac with no GPU, by reading the pinned checkout. Purpose: let Gates C (M2) and D (M4) start on a rented two-GPU host without spending paid time on wrong flags or on evidence that turns out not to exist.

## Status legend (kept distinct throughout)

- **[SRC]** verified in pinned source: read in the checkout at the commit above, cited as source-relative `path:line`. A statement about code, not about runtime behaviour.
- **[MOCK]** tested locally against the mock. **Nothing in this document is [MOCK].** The local mock is an OpenAI-compatible HTTP stub; it has no Mooncake engine, no KV cache and no scheduler, so it cannot test anything below except the client-visible proxy shape, which is covered in `interface/client-api.md`.
- **[GPU]** untested until GPU: no command, flag combination, log line or number in this document has been executed on a GPU, on Linux, or against a real Mooncake wheel.
- **[WEB]** from a public web page, not from the pinned source. URL given at the point of use. Mooncake is a separate project with its own release line; these facts can differ from the wheel that gets installed.
- **NOT FOUND AT PIN** means I looked in the checkout and could not find it. These are collected in section 9.

Every sentence that describes what a process "does" at run time is a reading of the source ([SRC]) and is [GPU]-unverified.

Path aliases:

| Alias | Source-relative path |
|---|---|
| `MC` | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py` |
| `MU` | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_utils.py` |
| `MS` | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/stats.py` |
| `KM` | `vllm/distributed/kv_transfer/kv_connector/v1/metrics.py` |
| `KB` | `vllm/distributed/kv_transfer/kv_connector/v1/base.py` |
| `KT` | `vllm/config/kv_transfer.py` |
| `VC` | `vllm/config/vllm.py` |
| `ENV` | `vllm/envs.py` |
| `SCH` | `vllm/v1/core/sched/scheduler.py` |
| `LG` | `vllm/v1/metrics/loggers.py` |
| `ST` | `vllm/v1/metrics/stats.py` |
| `R1` | `vllm/v1/worker/gpu_model_runner.py` (Model Runner V1) |
| `R2` | `vllm/v1/worker/gpu/model_runner.py` (Model Runner V2) |
| `R2K` | `vllm/v1/worker/gpu/kv_connector.py` |
| `PX` | `examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py` |
| `RUN` | `examples/disaggregated/mooncake_connector/run_mooncake_connector.sh` |
| `DOC` | `docs/features/mooncake_connector_usage.md` |
| `AU` | `vllm/engine/arg_utils.py` |
| `CLI` | `vllm/entrypoints/launchers/cli_args.py` |
| `CH` | `vllm/entrypoints/openai/chat_completion/serving.py` |

---

## 0. Eight findings that change what to do on the machine

1. **Model Runner V2 is the default at this pin, and the audit traced V1.** `use_v2_model_runner` returns `True` when `VLLM_USE_V2_MODEL_RUNNER` is unset, Triton is importable and no unsupported feature is configured (`VC:702-739`). The unsupported list does not contain EAGLE-3 or KV connectors (`VC:2914-2953`). The worker logs `Using V2 Model Runner` (`vllm/v1/worker/gpu_worker.py:517-518`) and builds `vllm/v1/worker/gpu/model_runner.py` (`vllm/v1/worker/gpu_worker.py:563-579`). A comment calls V1 deprecated (`VC:2966`). The audit's runner and proposer line references (`R1`, `vllm/v1/spec_decode/llm_base_proposer.py`) all match the checkout (section 7) but describe the path taken only with `VLLM_USE_V2_MODEL_RUNNER=0`. Any instrumentation patch must target the runner that the log says is in use. The V2 equivalents are in section 6.
2. **MooncakeConnector exports no Prometheus metrics.** `MS:15-16` is a TODO; the base `build_prom_metrics` returns `None` (`KB:764-776`). Transfer bytes and duration exist only as a periodic INFO log line, and only on P (`MC:851-856`).
3. **The native proxy discards the client's request id.** It generates `uuid4` (`PX:317`) and sends that as `X-Request-Id` to both workers (`PX:266-270`, `PX:290-293`). The join key the client can see is the `id` of the streamed chunks (section 3.4).
4. **A prefill worker that lacks the drafter is not rejected by the transfer.** Region alignment iterates the producer's regions and looks each up on the consumer; consumer regions with no producer counterpart are never checked (`MC:396-411`). If the draft layer shares a KV group with the target, group counts also match (`MC:1766-1776`). D's draft cache would then simply receive no bytes. "Missing draft registration" must be detected from the registration log (evidence item 1), not expected as an error.
5. **Typos inside `kv_connector_extra_config` are silent.** Top-level keys of `--kv-transfer-config` are validated (`vllm/config/utils.py:70-71`, extra fields forbidden), but `kv_connector_extra_config` is a free dict (`KT:78-79`) read with `.get(key, default)` (`MC:1195-1207`). A misspelled `mooncake_protocol` silently selects `rdma`. Confirm against the log line at `MC:1208-1210`.
6. **Default timeouts hide a failure for eight to nine minutes.** P waits `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` (480 s, `ENV:268`, `ENV:1913-1915`) for the prefill to become ready (`MC:1587-1607`); D's socket waits that plus 60 s (`MC:2350-2352`). Lower it for the gates (section 5.3).
7. **vLLM log timestamps have one-second resolution by default** (`vllm/logger.py:33`, `_DATE_FORMAT = "%m-%d %H:%M:%S"`). DEBUG lines give ordering and coarse timing, not handoff latency.
8. **Restarting P requires restarting the proxy.** P's `engine_id` defaults to a fresh `uuid4` per process (`KT:111-112`); the proxy reads it once at startup (`PX:38-63`) and D caches the producer's side-channel address per engine id (`MC:2470-2480`, `MC:2553-2559`).

---

## 1. (A) Launch recipe: one prefill worker on GPU 0, one decode worker on GPU 1, same host, plus the proxy

Status of this whole section: flags and keys are [SRC]; the combination is [GPU].

### 1.1 What upstream itself runs

| Source | Command shape |
|---|---|
| `DOC:24` | `vllm serve <model> --port 8010 --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}'` |
| `DOC:30` | `vllm serve <model> --port 8020 --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer"}'` |
| `DOC:36` | `python examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py --prefill http://<P>:8010 --decode http://<D>:8020` |
| `RUN:159-162` | P: `VLLM_MOONCAKE_BOOTSTRAP_PORT=$bootstrap_port CUDA_VISIBLE_DEVICES=$gpu_id vllm serve "$MODEL" --port "$port" --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}'` |
| `RUN:177-180` | D: `CUDA_VISIBLE_DEVICES=$gpu_id vllm serve "$MODEL" --port "$port" --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer"}'` |
| `RUN:164`, `RUN:182`, `RUN:190` | proxy: `--prefill "http://0.0.0.0:${port}" "$bootstrap_port" --decode "http://0.0.0.0:${port}" --port "$PROXY_PORT"` |
| `tests/v1/kv_connector/mooncake_integration/run_accuracy_test.sh:144-152`, `:184-191` | CI adds `--enforce-eager --block-size 128 --gpu-memory-utilization … --tensor-parallel-size …` and passes `"kv_connector_extra_config":{"device_name":"…"}` (`:38-41`); it uses the default protocol (RDMA) on a pool with a RoCE port (`:31-37`). |

The upstream CI for this connector runs over RDMA. I found no pinned test that runs `MooncakeConnector` over TCP on CUDA (see 2.1).

### 1.2 `--kv-transfer-config` keys (`KVTransferConfig`, `KT:56-91`)

The flag exists at `AU:1843`. Unknown top-level keys are rejected (`vllm/config/utils.py:70-71`).

| Key | Default | Meaning at the pin | Citation |
|---|---|---|---|
| `kv_connector` | `None` | Must be the registered name `MooncakeConnector` | `KT:60`; `vllm/distributed/kv_transfer/kv_connector/factory.py:225-229` |
| `kv_role` | `None` (required once a connector is set) | `kv_producer`, `kv_consumer` or `kv_both` | `KT:11-13`, `KT:71-73`, `KT:114-124`; `DOC:74-76` |
| `engine_id` | fresh `uuid4` string | Identity the proxy passes to D as `remote_engine_id`. Leave unset (finding 8) | `KT:64-65`, `KT:111-112` |
| `kv_load_failure_policy` | `"fail"` | `"fail"` or `"recompute"`; section 5 | `KT:88-91` |
| `kv_connector_extra_config` | `{}` | Free dict; Mooncake keys below | `KT:78-79` |
| `kv_buffer_device` | platform device type | Not read by `MC` (no occurrence in the file) | `KT:67-69` |
| `kv_port` | `14579` | Not read by `MC` (no occurrence in the file) | `KT:75-76` |
| `kv_connector_module_path` | `None` | Not needed; connector is in-tree | `KT:81-83` |
| `enable_permute_local_kv` | `False` | Not read by `MC` | `KT:85-86` |

`kv_connector_extra_config` keys read by `MooncakeConnector`:

| Key | Default | Citation |
|---|---|---|
| `mooncake_protocol` | `"rdma"` | `MC:1202-1204`; `DOC:81` |
| `device_name` | `""` (discover every device); comma-separated RDMA device whitelist | `MC:1205-1207`; `DOC:82` |
| `num_workers` | `10` sender threads on a producer | `MC:1195-1197`; `DOC:80` |
| `bootstrap_server_address` | unset (embedded server on the producer) | `MC:2853-2857`, `MC:2880-2890`; `DOC:83` |

`preferred_segment` and `MOONCAKE_REQUESTER_LOCAL_HOSTNAME` in `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/rdma_utils.py:21-46` are used by the Mooncake **store** connector and the EC connector (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py:1421-1424`), not by `MC`.

### 1.3 Environment variables

| Variable | Default | Who reads it | Citation |
|---|---|---|---|
| `CUDA_VISIBLE_DEVICES` | — | selects the GPU per process | `RUN:159`, `RUN:177` |
| `VLLM_MOONCAKE_BOOTSTRAP_PORT` | `8998` | P only: port of the embedded bootstrap HTTP server; must be unique per producer on a host | `ENV:242`, `ENV:1783-1785`; `DOC:46-50`; `MC:1284-1287` |
| `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` | `480` (integer seconds) | P: wait for prefill-ready and block-expiry timer. D: socket receive timeout is this + 60 s | `ENV:268`, `ENV:1913-1915`; `MC:1590`, `MC:2228-2244`, `MC:2350-2352`, `MC:2568-2570`; `DOC:66-68` |
| `VLLM_MOONCAKE_CONNECTOR_TIMEOUT` | `30.0` s | HTTP calls to the bootstrap server (registration, 3 attempts with backoff; query, 3 attempts 0.1 s apart) | `ENV:269`, `ENV:1779-1781`; `MC:1400-1437`, `MC:2443-2468`; `DOC:52-58` |
| `VLLM_HOST_IP` | `""` → address of the default-route interface, else `0.0.0.0` with a warning | hostname given to the Transfer Engine, ZMQ side-channel bind address, address registered with bootstrap | `ENV:15`, `ENV:722`; `vllm/utils/network_utils.py:52-91`; `MC:1190`, `MC:1211-1213`, `MC:1392`, `MC:1444` |
| `WITH_NVIDIA_PEERMEM` | `1` (read by Mooncake, not vLLM) | RDMA only: `1` needs the `nvidia-peermem` kernel module; `0` uses DMA-BUF | `DOC:60-64`; `docker/Dockerfile:1234-1237` |
| `PYTORCH_CUDA_ALLOC_CONF` | — | **Must not contain `expandable_segments:True`** with any KV connector unless the cumem allocator is enabled; startup raises `ValueError` | `VC:1194-1232` |
| `VLLM_USE_V2_MODEL_RUNNER` | unset → V2 unless unsupported | selects the runner (finding 1). Use the same value on P and D and record it | `ENV:311`, `ENV:2151-2153`; `VC:702-739` |
| `VLLM_LOGGING_LEVEL` | `INFO` | `DEBUG` exposes the connector lines in section 4 | `ENV:41`, `ENV:852` |
| `VLLM_LOG_STATS_INTERVAL` | `10.0` s | period of the stats log that carries `KV Transfer metrics:` | `ENV:48`, `ENV:866-868` |
| `OPENAI_API_KEY` | — | proxy only; forwarded as `Authorization: Bearer …` (literally `Bearer None` if unset) | `PX:267`, `PX:291` |
| `MC_FORCE_TCP` | — (read by Mooncake) | Pinned evidence is for the **EC** connector only: "With TCP, also export `MC_FORCE_TCP=1`" so the engine does not auto-select RDMA when an HCA is present | `docs/features/mooncake_ec_connector_usage.md:119-120`, `:128`, `:157`; `tests/v1/ec_connector/integration/run_epd_mooncake_ec_full_pipeline.sh:65-70` |

`VLLM_KV_CACHE_LAYOUT` does not need to be set for Mooncake: the connector itself requires layout `LBHNC` for non-MLA models and logs `MooncakeConnector setting KV cache layout to LBHNC for heterogeneous TP-safe KV transfer.` (`MC:732-748`).

### 1.4 Ports

| Port | Owner | Bound where | Fixed? | Citation |
|---|---|---|---|---|
| P HTTP (example 8010) | P API server | `--host`/`--port` | chosen by you | `CLI:283-285`; `RUN:27` |
| D HTTP (example 8020) | D API server | `--host`/`--port` | chosen by you | `RUN:29` |
| Proxy HTTP | proxy | `--host` default `127.0.0.1`, `--port` default `8000` | chosen by you | `PX:139-141` |
| Bootstrap HTTP | P engine process (TP rank 0, PP rank 0) | `0.0.0.0:$VLLM_MOONCAKE_BOOTSTRAP_PORT`; routes `POST /register`, `GET /query` | default 8998 | `MC:1283-1287`, `MC:2853-2872`; `MU:53-56`, `MU:77-79`, `MU:108` |
| ZMQ side channel | P engine process | `tcp://<get_ip()>:<random port>` (ROUTER, `bind_to_random_port`); registered with bootstrap | **random** | `MC:1443-1449`, `MC:1389-1399` |
| Transfer Engine RPC/handshake | P and D engine processes | chosen by Mooncake; read back with `engine.get_rpc_port()` | **chosen by Mooncake** | `MC:1211-1223`; D advertises it at `MC:2314-2316` |
| Transfer data path | Mooncake | NOT FOUND AT PIN (inside the Mooncake wheel) | unknown | — |

Consequence for a container: two random/engine-chosen ports mean P, D and the proxy should share one network namespace (one container, or host networking). Publishing only 8010/8020/8998 is not sufficient if the processes are in different containers. [GPU]

`get_mooncake_side_channel_port` (`MC:2839-2845`) exists but nothing in `MC` calls it; the side channel is the random port above.

### 1.5 Recipe

Values in angle brackets are owned by the frozen environment manifest, not by this note. `<PROTO>` is discussed in section 2; set it explicitly on both sides rather than relying on the default.

```bash
# Common to both workers (same values on P and D; see section 6 for why)
MODEL=Qwen/Qwen3-8B
COMMON_ARGS=(
  --revision <target-revision>            # AU:961
  --dtype <dtype>                         # AU:952
  --max-model-len <8192 or frozen value>  # AU:966
  --block-size <frozen value>             # AU:1355
  --attention-backend <frozen backend>    # AU:1086
  --default-chat-template-kwargs '{"enable_thinking": false}'   # CLI:104-109
  --enable-prompt-tokens-details          # CLI:148-149 (evidence item 4)
  --enable-per-request-metrics            # CLI:150-151 (docs/features/per_request_metrics.md:10-14)
)
export VLLM_LOGGING_LEVEL=DEBUG                 # gates only; ENV:41
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=30   # gates only; ENV:268 (section 5.3)
# do NOT export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   (VC:1194-1232)

# 1) Prefill worker, GPU 0
CUDA_VISIBLE_DEVICES=0 VLLM_MOONCAKE_BOOTSTRAP_PORT=8998 \
vllm serve "$MODEL" --host 127.0.0.1 --port 8010 "${COMMON_ARGS[@]}" \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake_protocol":"<PROTO>"}}' \
  > prefill.log 2>&1 &

# 2) Decode worker, GPU 1
CUDA_VISIBLE_DEVICES=1 \
vllm serve "$MODEL" --host 127.0.0.1 --port 8020 "${COMMON_ARGS[@]}" \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"mooncake_protocol":"<PROTO>"}}' \
  > decode.log 2>&1 &

# 3) Proxy (after both /health checks pass; see 1.6)
python3 mooncake_connector_proxy.py --host 127.0.0.1 --port 8000 \
  --prefill http://127.0.0.1:8010 8998 --decode http://127.0.0.1:8020 > proxy.log 2>&1 &
```

M4 adds the same drafter to **both** workers (pilot plan: "the same drafter on both workers and K=3 on both"):

```bash
  --speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","revision":"08610ffa01dd9f16731fe8f627b85905b6aa51c4","num_speculative_tokens":3}'
```

Citations for that flag: `--speculative-config` at `AU:1828`; keys `num_speculative_tokens` (`vllm/config/speculative.py:393`), `model` (`:396`), `method` (`:399`), `revision` (`:434`); the upstream NIXL P/D + EAGLE-3 script passes `method`, `model`, `num_speculative_tokens`, `max_model_len` in this JSON on both workers (`tests/v1/kv_connector/nixl_integration/spec_decode_acceptance_test.sh:42-43`, `:265`, `:304`). The speculation flag surface itself belongs to the speculation interface note; only its P/D interaction is covered here (section 6).

Notes on the recipe:

- The proxy file is in `examples/`, which is outside the `vllm` Python package. Whether the image contains it is unknown; plan to fetch that single file at the pinned commit. Its imports are `httpx`, `fastapi`, `uvicorn` and the standard library (`PX:4-16`). [GPU]
- The proxy derives the bootstrap address it gives to D from the **host part of the `--prefill` URL** and the bootstrap port argument, default 8998 (`PX:76-77`, `PX:89`). `http://127.0.0.1:8010 8998` yields `http://127.0.0.1:8998`, which D then queries (`MC:2443-2453`). Upstream's script uses `http://0.0.0.0:…` (`RUN:164`).
- `--prefill` takes `URL [BOOTSTRAP_PORT]` (`PX:144-157`, `PX:177-214`); `--decode` takes one URL (`PX:160-167`).
- `--enable-prompt-tokens-details` and `--enable-per-request-metrics` are optional observability flags, not Mooncake requirements. The documentation warns that per-request metrics can add CPU overhead at high concurrency (`docs/features/per_request_metrics.md:19-22`) and that it is rejected together with `--disable-log-stats` (`docs/features/per_request_metrics.md:67-69`). Use them identically in every cell or not at all.
- `VLLM_LOGGING_LEVEL=DEBUG` and the 30 s abort timeout are for the integration gates. Both change behaviour under load; freeze the values used for measured runs separately.

### 1.6 Startup order and readiness

| Step | Check | Citation |
|---|---|---|
| P and D may start in parallel | D starts no server and does not contact P at startup ("No need to launch server for D node") | `MC:2186-2188` |
| P registration | Happens inside `register_kv_caches` during engine init: bind side channel, `POST /register` to bootstrap, then ready. Failure raises instead of hanging | `MC:2190-2212`, `MC:1439-1459`, `MC:1389-1437` |
| Worker HTTP ready | `GET /health` returns 200 | `vllm/entrypoints/serve/instrumentator/health.py:22-33` |
| Upstream scripts' probe | `curl -s localhost:${port}/v1/completions` succeeding at the TCP/HTTP level | `RUN:99-120` |
| Bootstrap populated | `GET http://127.0.0.1:8998/query` returns a JSON object keyed by dp rank with `engine_id` and `worker_addr` (`{tp_rank: {pp_rank: "tcp://host:port"}}`) | `MU:28-32`, `MU:56`, `MU:177-178` |
| Proxy ready | The proxy polls P `/health` every second, then `GET <bootstrap>/query`, then prints `Inited prefiller <url> with dp_size=<n>` and `All prefiller instances are ready.`; until then every POST returns 503 | `PX:38-63`, `PX:311-313` |
| Proxy has no health route | Only `POST /v1/completions` and `POST /v1/chat/completions` | `PX:356-363` |

Startup log lines worth grepping (level in brackets):

| Line | Meaning | Citation |
|---|---|---|
| `Using V2 Model Runner` [INFO] | runner generation (finding 1); absent means V1 | `vllm/v1/worker/gpu_worker.py:517-518` |
| `Initializing Mooncake Transfer Engine worker %s` [INFO] | engine id of this worker | `MC:1181` |
| `The Mooncake Transfer Engine is using %s as its protocol.` [INFO] | the **configured** protocol string, not the effective transport | `MC:1208-1210` |
| `Mooncake Transfer Engine initialized at %s:%d` [DEBUG] | hostname and RPC port given to/returned by Mooncake | `MC:1219-1223` |
| `MooncakeConnector setting KV cache layout to LBHNC …` [INFO] | layout forced by the connector | `MC:744-748` |
| `Registering KV_Caches. use_mla: %s` [INFO] | registration started | `MC:1979` |
| `Mooncake register view layer=%s shape=%s stride=%s …` [DEBUG] | one line per registered layer (evidence item 1) | `MC:2804-2819` |
| `registered block_lens=%s kv_block_lens=%s` [DEBUG] | bytes per block per region | `MC:2180-2184` |
| `Mooncake Bootstrap Server started at %s:%d` [INFO] | P only | `MU:108` |
| `Mooncake sender starting listening on path: tcp://%s:%d` [DEBUG] | P side-channel address | `MC:1445-1449` |
| `User-specified logical block size (%s) does not match physical kernel block size (%s). Using the latter.` [INFO] | connector changed its block size (section 6) | `MC:1357-1363` |

Fatal startup errors and their source:

| Message | Cause | Citation |
|---|---|---|
| `Please install mooncake …` then `RuntimeError("Mooncake is not available")` | `from mooncake.engine import TransferEngine` failed (missing wheel or CUDA-major mismatch) | `MC:79-87`, `MC:1178-1180` |
| `RuntimeError("Mooncake Transfer Engine initialization failed.")` | `engine.initialize(hostname, "P2PHANDSHAKE", protocol, device_name)` returned non-zero | `MC:1211-1215` |
| `RuntimeError("Mooncake batch memory registration failed.")` | `engine.batch_register_memory` returned non-zero | `MC:2175-2177` |
| `RuntimeError("No KV cache tensors were registered with Mooncake.")` | nothing to register | `MC:2160-2161` |
| `ValueError(… incompatible with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True …)` | allocator setting | `VC:1217-1232` |
| `Failed to register {payload} with the Mooncake bootstrap server …` | bootstrap unreachable after 3 attempts | `MC:1434-1437` |

After any restart of P: restart the proxy, and preferably D (finding 8).

---

## 2. (B) Transport

### 2.1 What the pinned source says about the protocol setting

| Fact | Status | Citation |
|---|---|---|
| The setting is `kv_connector_extra_config["mooncake_protocol"]`, default `"rdma"` | [SRC] | `MC:1202-1204` |
| It is passed unmodified as the third argument of `TransferEngine.initialize(hostname, "P2PHANDSHAKE", protocol, device_name)` | [SRC] | `MC:1211-1213` |
| vLLM does not validate the string, does not probe hardware and has no fallback of its own; the only vLLM-side outcome of a bad transport is the init or registration `RuntimeError` | [SRC] | `MC:1211-1215`, `MC:2175-2177` |
| The log line prints the configured string | [SRC] | `MC:1208-1210` |
| Values that appear anywhere in the pinned tree for this key: `rdma` (default), `hip` (ROCm test), and `tcp` for the separate EC connector | [SRC] | `MC:1203`; `tests/v1/kv_connector/rocm_pd_accuracy_utils.py:122`; `vllm/distributed/ec_transfer/ec_connector/mooncake/config.py:129`; `tests/v1/ec_connector/integration/run_epd_mooncake_ec_full_pipeline.sh:87` |
| The complete list of strings accepted by `TransferEngine.initialize` | **NOT FOUND AT PIN** (it is inside the Mooncake wheel) | — |
| A pinned test or doc that runs `MooncakeConnector` (KV, GPU memory) over `tcp` | **NOT FOUND AT PIN** | — |
| P and D must use the same protocol | [SRC] for the EC connector only ("Producer and consumer must use the same `mooncake_protocol`"); assumed for `MC` | `docs/features/mooncake_ec_connector_usage.md:124` |

### 2.2 What the Mooncake documentation says ([WEB], not pinned)

Source: https://kvcache-ai.github.io/Mooncake/getting_started/supported-protocols.html (read 2026-11-17; web, not pinned; the page names no version except "the 0.3.14 wheel" in one benchmark).

| Protocol string | Requirement per that page | Relevance to two A40/A6000 on one host |
|---|---|---|
| `tcp` | ordinary network | Candidate first transport. The page says the TCP fallback "stages every GPU buffer through host memory and a TCP socket". |
| `rdma` | RDMA-capable NIC (InfiniBand, RoCE, eRDMA) | Only if the host exposes an RDMA device to the container. |
| `nvlink_intra` | same-host GPU-to-GPU copies through CUDA IPC, "NVLink when present, otherwise PCIe P2P"; enabled with `MC_INTRANODE_NVLINK=true`; check `nvidia-smi topo -p2p r` (pair must report `OK`); "enabled in the prebuilt `x86_64` CUDA wheels" | Candidate second transport for the sensitivity run. Unknown interaction with one-GPU-per-process `CUDA_VISIBLE_DEVICES`. |
| `shm` | same-host POSIX shared memory for DRAM buffers from the engine's own allocator; opt-in | Not applicable: `MC` registers the GPU KV tensors' own storage (`MC:2015-2020`, `MC:2175`). |
| `nvlink` | multi-node NVLink (MNNVL) hardware | Not applicable. |
| `efa`, `nvmeof`, `hip`, `barex`, `cxl`, `ascend`, `musa`, `hylink`, `tpu`, `xpu`, `mpcomm`, `flagcx` | vendor- or build-specific | Not applicable. |

Same page, on a host with no RDMA device: with `rdma` configured, "the Transfer Engine will automatically fall back to TCP protocol for compatibility." [WEB]

### 2.3 Therefore, on a host with no RDMA device

- With the default (`rdma`): per [WEB] the engine falls back to TCP inside Mooncake; per [SRC] vLLM would still log `… is using rdma as its protocol.` (`MC:1208-1210`). The vLLM log cannot tell the two apart. If instead `initialize` returns non-zero, the worker dies at startup with `Mooncake Transfer Engine initialization failed.` (`MC:1214-1215`). Which of the two happens with the installed wheel is [GPU].
- Recommendation for the first qualification: set `"mooncake_protocol":"tcp"` explicitly on both workers so the manifest records an intended transport instead of a fallback. Export `MC_FORCE_TCP=1` as well **if** `ibv_devices` or `/sys/class/infiniband` shows any device; the pinned evidence for that variable is for the EC connector only (section 1.3). [GPU]
- The pilot plan's rule stands: "Do not infer loopback TCP, RDMA, or NVLink from the phrase 'same host.'" The effective transport must come from Mooncake's own startup output in `prefill.log`/`decode.log` plus a transfer microbenchmark.

### 2.4 Package, version, CUDA variant

| Fact | Status | Citation |
|---|---|---|
| Requirement: `mooncake-transfer-engine >= 0.3.12` (lower bound only; no upper pin) | [SRC] | `requirements/kv_connectors.txt:8`; `requirements/kv_connectors_cu12.txt:5` |
| On CUDA 13 the package is `mooncake-transfer-engine-cuda13` at the same version; on CUDA 12 it is `mooncake-transfer-engine`. Both provide the `mooncake` module; the wrong one fails to import with `libcudart.so.<major>: cannot open shared object file` | [SRC] | `DOC:13-15`; `.buildkite/scripts/install-kv-connectors.sh:63-71`; `docker/Dockerfile:1223-1230` |
| Dockerfile default is `INSTALL_KV_CONNECTORS=false`; the release pipeline passes `INSTALL_KV_CONNECTORS=true` | [SRC] | `docker/Dockerfile:93`, `docker/Dockerfile:1175`; `.buildkite/release-pipeline.yaml:236` |
| Import canary used by upstream | [SRC] | `tests/v1/kv_connector/mooncake_integration/test_mooncake_imports.py:8-22`; `RUN:127` |
| Whether the specific image pulled for the pilot contains Mooncake, and which version | [GPU] | — |

Gate A check (no vLLM start needed): `python3 -c "import mooncake.engine"` and `pip list | grep -i mooncake`, plus `python3 -c "import torch; print(torch.version.cuda)"` to confirm the CUDA major matches the wheel. Record the exact Mooncake version; the requirement does not pin one.

### 2.5 What in a container is likely to matter

| Item | Why | Status |
|---|---|---|
| One network namespace for P, D, proxy | random ZMQ port and Mooncake-chosen RPC port (section 1.4) | [SRC] for the ports; [GPU] for the consequence |
| `VLLM_HOST_IP` / default route | `get_ip()` falls back to `0.0.0.0` with a warning when there is no route; that string becomes the engine hostname and the registered side-channel address (`vllm/utils/network_utils.py:65-91`, `MC:1190`, `MC:1392`). If the container has no usable default route, set `VLLM_HOST_IP` explicitly on both workers | [SRC] for the mechanism; the right value is [GPU] |
| `--ipc=host` or a large `/dev/shm` | upstream's Docker example uses `--ipc=host` (`docs/deployment/docker.md:26`); general vLLM requirement, not Mooncake-specific | [SRC] for the example |
| RDMA only: device passthrough, memlock limit, `nvidia-peermem` on the **host** kernel or `WITH_NVIDIA_PEERMEM=0` | symptom without it: `Failed to register memory <addr>: Bad address [14]` (`DOC:60-64`). Memlock/`IPC_LOCK` is general RDMA practice, not stated in the pinned source | [SRC] for peermem; rest is general practice |
| `nvlink_intra` only: both processes probably need CUDA access to both GPUs for CUDA IPC | not stated anywhere I read; the connector records the device index before engine init because "MNNVL's NVLink allocator may change the current CUDA device" (`MC:1184-1187`) | [GPU] |
| `PYTORCH_CUDA_ALLOC_CONF` in the image or provider template | must not enable `expandable_segments` (`VC:1217-1232`) | [SRC] |

### 2.6 What can only be learned on the machine

1. Whether any RDMA device exists and is visible in the container.
2. Which transport Mooncake actually installs for the configured string (its own log output; format NOT FOUND AT PIN).
3. Whether the installed wheel's TCP path accepts registered CUDA memory at all, and its throughput (one 512-token transfer, then 7K).
4. `nvidia-smi topo -p2p r` result for the GPU pair, and whether `nvlink_intra` can be used with separate processes.
5. What `get_ip()` resolves to, and the two dynamic ports.
6. The installed Mooncake version and CUDA variant.

---

## 3. (C) Request flow through the native proxy

All rows [SRC]; end-to-end behaviour [GPU]. Client-side consequences are also in `interface/client-api.md`.

### 3.1 Sequence

1. Client `POST /v1/completions` or `/v1/chat/completions` to the proxy (`PX:356-363`). If the prefiller info is not loaded yet: 503 (`PX:311-313`).
2. Proxy parses the JSON body and makes `request_id = str(uuid.uuid4())` (`PX:316-317`). Nothing from the client's headers is read.
3. Proxy picks P and D round-robin (`PX:230-247`, `PX:320`, `PX:329`).
4. Proxy starts the P request as a **background task** and does not await it (`PX:322-327`). Body = shallow copy of the client body with (`PX:254-265`):
   - `kv_transfer_params = {"do_remote_decode": true, "do_remote_prefill": false, "transfer_id": "xfer-<uuid>"}`
   - `stream = false`, `max_tokens = 1`, `max_completion_tokens = 1` only if the client sent that key, `stream_options` removed.
   Headers: `Authorization`, `X-Request-Id: <uuid>`, `X-data-parallel-rank: <dp rank>` (`PX:266-270`). The response body is closed unread (`PX:272-278`).
5. Proxy immediately opens the D request and streams it (`PX:331-343`). Body = the client's body (its `stream`, `stream_options`, `max_tokens` unchanged) plus (`PX:295-301`):
   - `kv_transfer_params = {"do_remote_decode": false, "do_remote_prefill": true, "remote_bootstrap_addr": "http://<P host>:<bootstrap port>", "remote_engine_id": "<P engine id>", "transfer_id": "xfer-<uuid>"}`
   Headers: `Authorization`, `X-Request-Id: <uuid>` (`PX:290-293`).
6. Proxy relays D's bytes as they arrive with `aiter_bytes()` in a `StreamingResponse(media_type="application/json")` (`PX:303-308`, `PX:343`).

P and D requests are therefore dispatched concurrently; D waits inside the engine for P.

### 3.2 What happens inside P and D

| Step | Where | Citation |
|---|---|---|
| Request body field `kv_transfer_params` is accepted and passed to the engine via `extra_args` | both | `vllm/entrypoints/openai/chat_completion/protocol.py:499-502`, `:747-749`; `vllm/entrypoints/openai/completion/protocol.py:238-241`, `:380-382` |
| P runs the whole prompt and one output token. When the request finishes with status `FINISHED_LENGTH_CAPPED`, its blocks are held (`delay_free_blocks`) and queued to send. Any other finish status drops the transfer and frees the blocks | P scheduler | `MC:1114-1166` (status test at `MC:1150-1154`) |
| Blocks handed to the connector are those covering **computed** tokens | P scheduler | `SCH:3033-3036` |
| "Source ready": the worker stores the block ids, sets `expire_time` and calls `send_meta.ready.set()` | P worker | `MC:2561-2571` |
| D admission: the connector reports the whole prompt as externally available and asynchronous (`count, True`) | D scheduler | `MC:992-1031`, `MC:946-953` |
| D allocates blocks with speculative lookahead suppressed during the load, marks the request `WAITING_FOR_REMOTE_KVS` | D scheduler | `SCH:1221-1227`, `SCH:1320-1341` |
| D worker resolves the producer through `GET <remote_bootstrap_addr>/query` (first time per engine id), then sends its registered layout and block ids to P's ZMQ side channel | D worker | `MC:2527-2559`, `MC:2443-2491`, `MC:2308-2353` |
| P validates and aligns layouts, waits for "source ready", builds `(src, dst, length)` lists and **pushes** with `engine.batch_transfer_sync_write` to D's `hostname:rpc_port`, then replies `ok_reqs`/`err_reqs` | P worker | `MC:1498-1696`, `MC:1744-1938`, `MC:1946-1975` |
| D marks the request finished receiving; the scheduler caches the blocks, sets `num_computed_tokens = num_tokens - 1`, and moves it back to `WAITING` | D | `MC:2417-2441`; `SCH:3222-3228`, `SCH:3123-3173`, `SCH:3175-3189` |
| D then schedules the remaining token(s), samples, and streams | D | `SCH:1085-1092` |

### 3.3 Correlation identifiers

| Identifier | Value | Seen where | Citation |
|---|---|---|---|
| proxy uuid | `uuid4` string | not logged by the proxy | `PX:317` |
| transfer id | `xfer-<uuid>` | `kv_transfer_params.transfer_id` on both legs; P keys its send table by it; DEBUG lines that print `kv_transfer_params` | `PX:258`, `PX:300`; `MC:689`, `MC:1258`, `MC:1010-1015`, `MC:1037-1043`, `MC:1123-1129` |
| API request id on each worker | `chatcmpl-<uuid>` or `cmpl-<uuid>` (header `X-Request-Id` wins over the body field `request_id`) | streamed chunk `id` | `vllm/entrypoints/serve/engine/serving.py:132-142`; `CH:314-316`, `CH:562`; `vllm/entrypoints/openai/completion/serving.py:141` |
| engine request id | API request id + `-` + 8 random characters, different on P and D | connector and scheduler log lines (`d_req_id`, `p_req_id`) | `vllm/v1/engine/input_processor.py:353-371` |
| P engine id | P's `KVTransferConfig.engine_id` | `kv_transfer_params.remote_engine_id`; bootstrap `/query` | `PX:56-57`, `PX:299`; `MU:127-175` |

### 3.4 Which header or field lets a client supply its own request id

- Directly against a vLLM worker (B0, M1, M3): the request header `X-Request-Id`, else the body field `request_id` (`vllm/entrypoints/serve/engine/serving.py:132-142`; `vllm/entrypoints/openai/chat_completion/protocol.py:398-405`; `vllm/entrypoints/openai/completion/protocol.py:146-153`). `--enable-request-id-headers` only echoes it in the response (`CLI:357-358`; `vllm/entrypoints/serve/middleware/x_request_id.py:26-34`).
- Through the unmodified native proxy (M2, M4): **none.** The proxy overwrites the header on both legs (`PX:266-270`, `PX:290-293`) and the header takes precedence over the body field on the worker. The client's body `request_id` is forwarded but ignored.
- Patch-free join: read the `id` of any streamed chunk (`chatcmpl-<uuid>`); the role-only first chunk already carries it (`CH:537-573`). Strip the prefix to get `<uuid>`; then `xfer-<uuid>` is the transfer id and `chatcmpl-<uuid>-xxxxxxxx` prefixes the engine ids in both worker logs.
- If the client's own id must appear in server logs, the proxy needs a one-line change at `PX:317` (use the incoming `X-Request-Id` when present). That is a patch to a copy of the example file, not to vLLM. [GPU]

### 3.5 Streaming behaviour and what client-side TTFT includes

| Fact | Citation |
|---|---|
| The proxy returns HTTP 200 and `Content-Type: application/json` even when the body is SSE | `PX:343` |
| Chunk boundaries are whatever `httpx.aiter_bytes()` yields; an SSE event can be split or several can be coalesced | `PX:307-308` |
| D's first SSE event is a role-only chunk (`content: ""`) emitted when the first engine output arrives, not at request acceptance | `CH:527-573` |
| A D-side HTTP error is raised inside the generator after the 200 has been sent | `PX:303-306` |
| A P-side HTTP error is raised inside an un-awaited task; nobody observes it, and D keeps waiting until the abort timeout | `PX:272-275`, `PX:322-327`; `MC:1587-1607` |
| Under `kv_load_failure_policy: "fail"`, a failed load reaches a streaming client as HTTP 200, an SSE `data:` event carrying an error object, then `data: [DONE]` | `SCH:2306-2326`; `vllm/entrypoints/generate/base/serving.py:200-207`; `CH:926-933` |

Client-side TTFT through this proxy therefore includes, in order: proxy JSON parse and dispatch; **P's queueing, the full prompt prefill on P and P's one sampled token** (plus P's draft pass in M4); P's scheduler step that marks the blocks ready; D's own tokenization/templating and queueing, which overlap with P; the bootstrap query on the first request for an engine id; the ZMQ round trip; the Mooncake transfer; the D scheduler step that notices completion; D's recomputation of the last prompt token and first sampling step; and the proxy relay. This matches the measurement contract's statement that "its client TTFT already includes handoff" and that "First-to-second-token delay is not an independent handoff timer for this proxy". Splitting TTFT into those parts needs the server-side events of section 4.

Three hazards that follow from the flow ([SRC] reading, [GPU]):

1. **P's single token is a stop token.** The transfer is sent only for `FINISHED_LENGTH_CAPPED` (`MC:1150-1154`). If P's one token ends the request for another reason, P drops the transfer id (`MC:2584-2587`) and D's pull waits for the abort timeout before failing (`MC:1587-1607`).
2. **P and D tokenize independently.** Both stages render and tokenize the prompt themselves (`docs/features/disagg_prefill.md:57`); the native proxy does not use the documented `prompt_token_ids` hand-over (`docs/features/disagg_prefill.md:59-62`). The connector compares block counts, not token ids (`MC:1808-1825`). Identical model revision, chat template and template kwargs on both workers are required for the transferred KV to mean anything.
3. **P has more blocks than D.** If P holds more blocks than D asks for, P sends its **last** `n_remote` blocks ("Partial prefix cache hit", `MC:1821-1823`). That is correct only when the difference is a local prefix-cache hit on D. Cold, unique prompts (the pilot's core workload) avoid the case; keep prefix-cache policy identical and record it.

---

## 4. (D) What the connector records natively

### 4.1 Stats object (`MooncakeKVConnectorStats`, `MS:19-146`)

| Field | Recorded when | On which worker | Citation |
|---|---|---|---|
| `transfer_duration` (s), `bytes_transferred`, `num_descriptors` | one row per **successful `batch_transfer_sync_write` call** | P only | `MS:55-59`; `MC:1953-1964` |
| `num_failed_transfers` | the call returned non-zero | P | `MS:63-65`; `MC:1965-1974` |
| `num_failed_recvs` | a pull failed for a request | D | `MS:67-69`; `MC:2387` |
| `num_kv_expired_reqs` | P freed blocks that were never pulled within the abort timeout | P | `MS:71-73`; `MC:2226-2241` |

"P records successful transfer latency, bytes, and descriptor counts, while D only records failures" (`MC:851-856`). One call can serve several requests that became ready in the same wait round (`MC:1615-1662`), so a row is per batch, not per request.

### 4.2 How the stats leave the process

- Periodic INFO log on the worker that has data, every `VLLM_LOG_STATS_INTERVAL` (10 s): `KV Transfer metrics: Num successful transfers=…, Avg xfer time (ms)=…, P90 xfer time (ms)=…, Avg MB per transfer=…, Throughput (MB/s)=…, Avg number of descriptors=…, Num failed transfers=…, Num failed recvs=…, Num KV expired reqs=…` (`KM:93-106`; `MS:101-142`; `LG:340-341`). Emitted only when the interval has data (`KM:95-98`; `MS:85-91`).
- **Prometheus: none for this connector** (`MS:15-16`; `KB:764-776`; `KM:147-172` only calls a connector-provided class).

### 4.3 Connector and scheduler log lines

| Line | Level | Worker | Citation |
|---|---|---|---|
| `MooncakeConnector get_num_new_matched_tokens: num_computed_tokens=%s, kv_transfer_params=%s` | DEBUG | D | `MC:1010-1015` |
| `MooncakeConnector update_state_after_alloc: req_id=%s num_external_tokens=%s, kv_transfer_params=%s` | DEBUG | P, D | `MC:1037-1043` |
| `MooncakeConnector request_finished, req_id=%s, request_status=%s, kv_transfer_params=%s` | DEBUG | P, D | `MC:1123-1129` |
| `Size of encoded MooncakeXferMetadata: %d bytes` / `Sending kv transfer request for %s on path: %s` | DEBUG | D (pull start) | `MC:2337-2342` |
| `Mooncake request %s will be served by %d consumer workers: TP ranks=%s` | DEBUG | P | `MC:1710-1715` |
| `Mooncake packed coalesce: %s aligned regions -> %s transfer regions.` | INFO | P, once per peer layout | `MC:2718-2722` |
| `Sending kv_caches for request %s (%d blocks) to %s` | DEBUG | P, per D request id | `MC:1931-1936` |
| `Sending to %s done, took %s` | DEBUG | P, per batch | `MC:1964` |
| `Sending to %s failed (ret=%s) after %s (%d descriptors, %d bytes)` | WARNING | P | `MC:1967-1974` |
| `pulling kv_caches for %s finished` | DEBUG | D (receive complete, worker) | `MC:2435-2436` |
| `pulling kv_caches for %s failed: %s` | ERROR | D | `MC:2404-2405` |
| `Finished recving KV transfer for request %s` | DEBUG | D scheduler | `SCH:3222-3223` |
| `Finished sending KV transfer for request %s` | DEBUG | P scheduler (blocks freed next) | `SCH:3232-3235` |
| `%s is still in WAITING_FOR_REMOTE_KVS state.` | DEBUG | D scheduler | `SCH:3181-3183` |
| `Timeout waiting for P side ready: %s` | WARNING | P | `MC:1598-1600` |
| `Request %s timed out after %d seconds without being sent. Freeing its blocks on the producer side.` | WARNING | P | `MC:2233-2238` |
| `req %s: KV group count mismatch: local=%d, remote=%d` | ERROR | P | `MC:1767-1772` |
| `req %s: local blocks(%d) < remote blocks(%d) in a KV cache group (is_mamba_group=%s)` | ERROR | P | `MC:1811-1818` |
| `Failing %d request(s) due to KV load failure (failure_policy=fail, %d tokens affected). Request IDs: %s` | ERROR | D scheduler (single-group path) | `SCH:3415-3424` |
| `Recovered from KV load failure: %d request(s) rescheduled (%d tokens affected).` | WARNING | D scheduler (single-group path) | `SCH:3426-3431` |

Timestamps on all of these have one-second resolution by default (`vllm/logger.py:28-33`). A logging `dictConfig` file can replace the formatter without touching source (`--logging-config`, `vllm/config/logging.py:15-50`, `AU:1618`; loaded at `vllm/logger.py:255-277`); whether the engine-core process picks it up identically is [GPU].

### 4.4 Core Prometheus metrics that involve external KV (label names `model_name`, `engine` at `LG:499`)

| Metric | Extra label | Meaning | Citation |
|---|---|---|---|
| `vllm:external_prefix_cache_queries` | — | tokens queried from the connector, counted at admission | `LG:685-695`, `LG:1181-1183`; `SCH:1039-1041`, `SCH:1294-1312` |
| `vllm:external_prefix_cache_hits` | — | tokens the connector reported available, counted at admission | `LG:697-707`, `LG:1184-1186`; `SCH:1042` |
| `vllm:prompt_tokens_cached_by_source` | `source` ∈ `device`, `host`, `p2p`, `disk`, `external_unspecified` | Mooncake hits land in `p2p` (`MC:704`); "Counted at admission" | `LG:781-796`, `LG:1187-1190`; `vllm/v1/metrics/cache_hit_source.py:10-24`; `KB:535-551` |
| `vllm:prompt_tokens_by_source` | `source` ∈ `local_compute`, `local_cache_hit`, `external_kv_transfer` | from `PrefillStats`, emitted with the request's first output | `LG:757-769`, `LG:1264-1268`; `ST:426-470`, `ST:518-519`; `SCH:2207-2212` |
| `vllm:prompt_tokens_cached` | — | local + external cached tokens | `LG:772-779`, `LG:1269` |
| `vllm:request_prefill_kv_computed_tokens` (histogram) | — | per finished request: `num_prompt_tokens - num_cached_tokens` | `LG:1020-1031`, `LG:1311-1317` |
| `vllm:num_requests_kv_fetch_by_stage` (gauge; consumer only) | `stage` ∈ `waiting_to_start`, `in_progress`, `completed_waiting` | instantaneous counts | `LG:569-591`, `LG:1161-1164`; `ST:212-219` |
| `vllm:kv_cache_usage_perc` (gauge) | — | pool usage, 1 = 100 % | `LG:619-624`, `LG:1165` |

Also in the periodic stats log: `KV fetch: %d waiting to start, %d in progress, %d completed waiting` (`LG:303-308`), `External prefix cache hit rate: %.1f%%` (`LG:328-330`), `KV cache usage: %.1f%%` (`LG:314-320`).

Per request, client-visible: with `--enable-prompt-tokens-details`, the final usage carries `prompt_tokens_details.cached_tokens` = the request's `PrefillStats.num_cached_tokens` on D (`CLI:148-149`; `CH:90-106`, `CH:537-539`, `CH:853-855`; `vllm/v1/engine/output_processor.py:733-742`; `SCH:1075-1081`). In streaming it arrives in the usage chunk, which requires `stream_options.include_usage` or `--enable-force-include-usage` (`docs/features/per_request_metrics.md:91-96`; `CLI:154`).

**Caveat that matters for Gate C/D scoring.** `external_prefix_cache_hits` and `prompt_tokens_cached_by_source{source="p2p"}` are incremented at admission (`SCH:1294-1312`), before the request enters `WAITING_FOR_REMOTE_KVS` (`SCH:1320-1341`) and before any byte moves. They prove that D *asked*, not that the load *succeeded*. `PrefillStats` is written again when a failed request is re-admitted with `num_computed_tokens == 0` (`SCH:960`, `SCH:1075-1081`), so `prompt_tokens_by_source` and the per-request `cached_tokens` should reflect the final admission; that reading is [GPU].

### 4.5 The six Gate C/D evidence items: available without patching, or not

| # | Evidence item | Available without patching | Not available without patching |
|---|---|---|---|
| 1 | Registered layer names and transfer-group membership, target vs draft | **Layer names: yes, at DEBUG**, one line per layer on each worker (`MC:2013`, `MC:2804-2819`), plus bytes per block per region (`MC:2180-2184`). Draft layers are recognisable by index: the EAGLE-3 llama drafter names its layers `layers.{layer_idx + start_layer_id}` with `start_layer_id` = the target's layer count (`vllm/model_executor/models/llama_eagle3.py:202`, `:317-325`). Count of aligned regions at INFO on P (`MC:2718-2722`). | **Group membership: no.** `registered_group_indices` is kept in memory (`MC:1235`, `MC:2014`, `MC:2107`, `MC:2152`) and sent to P (`MC:2329`) but never logged. `KVCacheGroupSpec.is_eagle_group` exists (`vllm/v1/kv_cache_interface.py:1448-1449`) but its annotation rules do not cover a drafter whose spec equals the target's (`vllm/v1/core/kv_cache_utils.py:2040-2054`, `:2065-2084`). NEEDS PATCH: one log line after `MC:2157`. |
| 2 | Bytes moved per request and per group | **Per transfer batch, on P only**: `Avg MB per transfer` etc. in the periodic log (4.2). Equals per-request bytes only when requests are isolated (one per stats interval, concurrency 1). Block count per D request at DEBUG (`MC:1931-1936`). | **Per request under concurrency: no. Per group or per layer: no** (lengths are summed, `MC:1961`). NEEDS PATCH in `_build_transfer_params` (`MC:1843-1929`). |
| 3 | Source-ready and receive-complete times | Transfer duration per batch on P (stats, and DEBUG `MC:1964`). Receive-complete as a DEBUG line on D (`MC:2435-2436`, `SCH:3222-3223`). Pull-start DEBUG on D (`MC:2340-2342`). All with 1 s log timestamps. | **Source-ready (`MC:2571`) is not logged at all. Sub-second times: no.** NEEDS PATCH (monotonic timestamps at `MC:2571`, `MC:1953`, `MC:2433`, `SCH:3227`), or a logging config with finer timestamps for the lines that do exist. |
| 4 | D-side prompt tokens treated as already computed; target tokens actually scheduled after import | **Treated as computed: yes.** Per request via `usage.prompt_tokens_details.cached_tokens`; aggregate via `vllm:prompt_tokens_by_source{source="external_kv_transfer"}` and the admission counters (4.4). DEBUG `update_state_after_alloc … num_external_tokens=%s` per request (`MC:1037-1043`). | **Tokens actually scheduled after import: no.** The expected value is 1 (`SCH:3171-3172`), but a full external hit reports `num_computed_tokens = 0` in `PrefillStats` (`ST:337`), so the recomputed boundary token is invisible and a full replay after a silent fallback is only visible indirectly. NEEDS PATCH: log `num_scheduled_tokens[req_id]` on the first step after `_update_waiting_for_remote_kv` (`SCH:3123-3173`). |
| 5 | Draft preparation work on D | Nothing specific. Speculation counters on D's `/metrics` show that drafting happens after import (the upstream acceptance test scrapes `vllm:spec_decode_num_drafts_total`, `vllm:spec_decode_num_accepted_tokens_total`, `spec_decode_num_accepted_tokens_per_pos_total`, `vllm:spec_decode_num_draft_tokens_total` from the decode server: `tests/v1/kv_connector/nixl_integration/test_spec_decode_acceptance.py:112-135`, `:171-172`, `:215`). | **Draft prefill token count and time on D: no.** NEEDS PATCH at the draft call site of the runner in use: V2 `R2:2239-2254` → `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:276-294`; V1 `R1:5006-5018`. |
| 6 | Block reclamation after finish or cancellation | Pool level: `vllm:kv_cache_usage_perc` and the `KV cache usage` log on both workers. P: DEBUG `Finished sending KV transfer for request %s` (`SCH:3232-3235`), WARNING on expiry (`MC:2233-2238`), `Num KV expired reqs` in the stats log. D: DEBUG `request_finished … request_status=%s` (`MC:1123-1129`). | **Per-request freed-block counts: no.** NEEDS PATCH at `SCH:2746-2749` if exact counts are required. |

A patch-free cross-check for the draft bytes in item 2, to be validated on the machine: send the same tokenized prompt, isolated, through M2 and through M4 and compare `Avg MB per transfer`. The difference should equal the draft region's bytes per block (from the `kv_block_lens` DEBUG line) times the number of blocks. The audit gives the drafter as 8 KV heads × head dimension 128 in BF16, i.e. 2 × 8 × 128 × 2 = 4096 bytes per token for one layer if K and V are both stored unpadded; the real per-block figure must be read from the log, not assumed. [GPU]

---

## 5. (E) Failure behaviour

### 5.1 What D does when the transfer fails or times out

Every failure on D funnels into `_handle_failed_recv` (`MC:2373-2405`): mark the pull failed, `record_failed_recv()`, log `pulling kv_caches for … failed: <reason>` at ERROR, and report either

- the request's block ids as invalid (single KV cache group: `MC:2400-2401`, drained at `MC:2407-2415`), or
- the request id as failed (more than one KV cache group: `MC:1301-1304`, `MC:2398-2399`, returned at `MC:2279-2299`),

and in both cases mark the request finished receiving (`MC:2402`). Unit tests cover both shapes (`tests/v1/kv_connector/unit/test_mooncake_connector_hma.py:530-555`).

Triggers:

| Trigger | Reason string | Citation |
|---|---|---|
| P replied `ERROR` (pairing, PP/layout, alignment or length validation, exception while processing) | P's `err_msg` | `MC:2357-2363`; P side `MC:1503-1563`, `MC:1483-1490` |
| P replied with `err_reqs` (group count mismatch, P has fewer blocks, Transfer Engine returned non-zero, timeout waiting for P ready) | `KV group count mismatch` / `P num blocks less than D` / `Mooncake transfer engine returned <n>` / `Timeout waiting for P side ready.` | `MC:2438-2441`; P side `MC:1766-1776`, `MC:1827-1831`, `MC:1664-1675`, `MC:1594-1607` |
| ZMQ receive timed out or socket error | `transfer failed: <exception>` | `MC:2350-2352`, `MC:2369-2371` |
| Engine id not found after querying bootstrap, or bootstrap unreachable | `remote engine_id … not found from bootstrap server …` (preceded by `Failed to connect to bootstrap server …` when unreachable) | `MC:2539-2546`, `MC:2481-2491` |

### 5.2 Policy key and what the scheduler then does

Key: `kv_load_failure_policy` in `--kv-transfer-config`, values `"fail"` (default) and `"recompute"` (`KT:88-91`); read at `SCH:183-184`.

| Policy | Single KV cache group (invalid block ids) | More than one group (failed request ids) | Client sees |
|---|---|---|---|
| `fail` | `_handle_invalid_blocks` returns the request ids and logs `Failing %d request(s) due to KV load failure (failure_policy=fail, …)` (`SCH:3376-3424`) | `_handle_failed_recving` returns the ids (`SCH:3341-3354`) | request finished with `FINISHED_ERROR` (`SCH:2306-2326`); streaming: SSE error event then `[DONE]` (`CH:926-933`) |
| `recompute` | `num_computed_tokens` truncated at the first failed block (`SCH:3314-3315`), log `Recovered from KV load failure: … rescheduled …` (`SCH:3426-3431`), request re-queued (`SCH:3132-3153`) | `num_computed_tokens = 0`, **no scheduler log line** (`SCH:3351-3353`) | a normal successful response after a full local prefill on D |

Policy behaviour is unit-tested upstream (`tests/v1/kv_connector/unit/test_kv_load_failure_recovery.py:38-41`), not with Mooncake end to end.

Recommendation: set `"kv_load_failure_policy":"fail"` explicitly on D for every gate and every measured cell, so that a failed transfer is a failed request and can never be counted as state reuse. Use `"recompute"` only in the dedicated control below, to record what a silent fallback looks like in the counters.

### 5.3 Timeouts

| Situation | Bound | Citation |
|---|---|---|
| P never becomes ready for a transfer id D asked for | `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` on **P** (default 480 s), then `FINISH` with `err_reqs` | `MC:1587-1607` |
| P is unreachable on the side channel | (`VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` on **D** + 60) s | `MC:2350-2352` |
| D never pulls (e.g. D request rejected or lost) | P frees the blocks after the abort timeout once the request has finished and nothing is being sent | `MC:2219-2246`, `MC:2568-2570`; `DOC:66-68` |
| Bootstrap query | 3 attempts, 0.1 s apart, each with `VLLM_MOONCAKE_CONNECTOR_TIMEOUT` | `MC:2443-2468` |

For the integration gates set `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` to a small integer (the recipe uses 30) on both workers so a hang surfaces in about 30–90 s. The same number is also the time P keeps a finished prefill's blocks waiting for D, so under load it must exceed D's worst queueing delay; choose and freeze the value for measured runs separately.

### 5.4 A safe controlled failure for exactly one request

Requirement from the audit: "make transport fail in a controlled way and confirm the logs/counters identify the failure or local recomputation … Do not corrupt shared buffers."

**Method A (preferred): decode-only request with an engine id that does not exist.** Send one request **directly to D's port**, bypassing the proxy and never contacting P's API:

```json
"kv_transfer_params": {
  "do_remote_prefill": true,
  "do_remote_decode": false,
  "remote_bootstrap_addr": "http://127.0.0.1:8998",
  "remote_engine_id": "does-not-exist",
  "transfer_id": "xfer-fail-control-1"
}
```

Code path: admission reports the prompt as remote (`MC:1020-1028`); all three required keys are present so a receive is queued (`MC:1048-1064`); the worker does not know the engine id (`MC:2553-2557`), queries the real bootstrap (`MC:2532-2535`, `MC:2443-2480`), still does not find it, and calls `_handle_failed_recv` with `remote engine_id does-not-exist not found from bootstrap server …` (`MC:2539-2546`). No ZMQ message goes to P, `batch_transfer_sync_write` is never called, and no registered buffer is written. D then follows 5.2.

Expected evidence ([GPU]): ERROR `pulling kv_caches for ['chatcmpl-…'] failed: remote engine_id …` in `decode.log`; `Num failed recvs=1` in D's next `KV Transfer metrics:` line; with `fail`, the scheduler ERROR line and an SSE error to the client; with `recompute`, a successful response, `prompt_tokens_details.cached_tokens` expected 0, and the WARNING `Recovered …` only if the configuration has a single KV cache group. On P the only activity is the bootstrap server answering one `GET /query`; P's connector logs, stats line and `kv_cache_usage_perc` should not move.

**Method B: unreachable bootstrap.** Same request with `"remote_bootstrap_addr": "http://127.0.0.1:1"` (a closed port). Path: three failed queries (`MC:2451-2468`), ERROR `Failed to connect to bootstrap server …` (`MC:2481-2487`), then the same `_handle_failed_recv` (`MC:2539-2546`). Also touches nothing on P.

**Method C: exercise P's ready-timeout.** Same request with the **real** `remote_engine_id` (read it from `GET :8998/query`) and a transfer id P has never seen. Path: D sends the pull (`MC:2308-2353`); P creates a placeholder (`MC:1564-1574`), waits the abort timeout, logs `Timeout waiting for P side ready` and returns `err_reqs` (`MC:1594-1607`); D fails the request (`MC:2438-2441`). No bytes move. Side effect: the placeholder entry stays in P's `reqs_need_send` because the expiry sweep skips entries with an empty `p_req_id` (`MC:2227-2232`); it is a few bytes of Python state, not KV blocks.

**Do not use a missing key as the failure.** If `do_remote_prefill` is true but `remote_engine_id`, `remote_bootstrap_addr` or `transfer_id` is absent, the connector logs `Got invalid KVTransferParams` and queues nothing (`MC:1050-1070`), yet admission has already declared the load asynchronous (`MC:1020-1028`) and the request is parked in `WAITING_FOR_REMOTE_KVS` (`SCH:1320-1341`). I found nothing that would complete it. Treat as a hang. [GPU]

Do not use `kill`, network drops mid-transfer, or changed block sizes as the control: those can leave a transfer half-written or change every other request.

---

## 6. (F) Speculative decoding with P/D

### 6.1 What must match on P and D

| Property | Why | Enforcement at the pin | Citation |
|---|---|---|---|
| Registered layer names (and their order of occurrence) | regions are aligned by `(layer_name, occurrence)` | P layer missing on D → `Mooncake producer registered layer has no matching consumer occurrence`. **D layer missing on P → no error** (finding 4) | `MC:366-411` |
| Layer index per layer name | | `Mooncake registered layer index mismatch for …` | `MC:412-422` |
| Transfer-group index per layer | block ids are per group | `Mooncake registered group index mismatch for …` | `MC:423-433` |
| Number of KV groups per request | | `KV group count mismatch` | `MC:1766-1776` |
| Bytes per block per region (follows from dtype, KV-cache dtype, head count, head size, block size, layout) | homogeneous TP requires equal `kv_block_len` | `Mooncake KV region length mismatch for homogeneous TP at region …` | `MC:321-344`, `MC:1545-1563` |
| Block size | block ids are exchanged, not token offsets | via the length check above and the block-count check `P num blocks less than D` | `MC:1808-1831` |
| Attention backend for target and for drafter | the connector derives a common kernel block size from the backends of **both** models | none explicit; a difference shows up as a length or count mismatch, or not at all | `MC:1347-1368` |
| Target model, tokenizer, chat template and template kwargs | D reuses P's KV for tokens it tokenized itself | **none** | `docs/features/disagg_prefill.md:57`; `MC:1808-1825` |
| Drafter checkpoint and revision | draft KV written by P's drafter is read by D's drafter | **none** beyond the layout checks | — |
| Prefix-cache policy | changes which blocks D asks for | none | `MC:1054-1062`, `MC:1821-1823` |
| `num_speculative_tokens` (K) | not compared anywhere in `MC`; upstream's NIXL test runs P K=1, D K=3 | none | `tests/v1/kv_connector/nixl_integration/spec_decode_acceptance_test.sh:42-43` |

Practical rule for M4: give P and D byte-identical `COMMON_ARGS` and `--speculative-config`, differing only in GPU, port and `kv_role`. K=3 on both first, as the pilot plan says.

### 6.2 Code that special-cases the drafter on the P/D path

| Where | What | Citation |
|---|---|---|
| Connector | Block-size reconciliation "When speculative decoding (e.g. Eagle) is enabled, the main model and draft model may use different attention backends with different physical block sizes. Pick the common (smallest) block size"; logical block ids are expanded to kernel block ids for transfer | `MC:1347-1368`, `MC:1717-1742`, `MC:1836-1841` |
| Connector | No filter on target vs draft: every layer in `kv_caches` that has a spec in a transfer group is registered; layers without a spec are skipped with DEBUG `Skipping layer %s because no KV cache spec is present.` | `MC:1322-1330`, `MC:2002-2010` |
| KV config | Every group is transferable unless `enable_kv_transfer=False`, which only the HiSparse layout sets | `vllm/v1/kv_cache_interface.py:1452-1455`, `:1495-1502`; `vllm/v1/hisparse/layout.py:183`, `:194` |
| Scheduler (D) | During an async load, speculative lookahead slots are **not** allocated, "to avoid mismatching local and remote block counts"; admission reserves blocks for the later speculative step | `SCH:1221-1227`, `SCH:1242-1251` |
| Scheduler (D) | A complete-prompt hit is rewound by one token so the next token can be sampled; that one target forward is what gives the drafter its boundary hidden state | `SCH:3159-3172` |
| Scheduler (P) | Only blocks for computed tokens are handed to the connector, so P's speculative lookahead does not inflate the send | `SCH:3033-3036` |
| Runner V2 (default) | Draft attention layers are discovered as "all attention layers minus target layers" and flagged `is_draft_layer`; draft attention groups are passed when allocating and binding the KV cache; the connector is registered with the resulting dict; connector post-processing runs after `speculator.propose` in the same step | `vllm/v1/worker/gpu/spec_decode/speculator.py:220-237`; `R2:652-674`, `R2:773-790`, `R2:794-798`; `R2K:57-65`; `R2:2239-2254`, `R2:2275-2277` |
| Runner V2 (default) | The EAGLE speculator's draft "prefill" pass keeps "the size of input_ids and hidden_states the same as the target model's" and reuses the target's attention metadata and slot mappings, i.e. it covers the tokens the target ran in that step | `vllm/v1/worker/gpu/spec_decode/__init__.py:67-72`; `vllm/v1/worker/gpu/spec_decode/eagle/speculator.py:12-18`; `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:204-209`, `:276-294` |
| Runner V1 (`VLLM_USE_V2_MODEL_RUNNER=0`) | Draft attention groups added when binding the KV cache; connector finalization deferred until after the drafter ran | `R1:7015-7017`, `R1:7117-7120`, `R1:4177-4179`, `R1:4202-4205`, `R1:4505-4509` |
| KV group annotation | `is_eagle_group` drives the "EAGLE last-block drop" for local prefix-cache hits; when no group is flagged, all groups are treated as EAGLE groups | `vllm/v1/core/kv_cache_coordinator.py:127-133` |

The V2 rows were read to locate the hooks; I did not trace V2 line by line to the depth the audit traced V1. Treat "V2 writes prompt draft KV on P before the send becomes ready" as the hypothesis Gate D tests, not as established. [GPU]

Consequence on D for evidence item 5: after a successful import D's target runs one token, so the drafter's first pass also sees one token; the draft KV for the rest of the prompt has to be the transferred bytes. If P did not write them, nothing in this path raises.

---

## 7. (G) Spot-check of `m4-source-audit.md` line references

Nineteen references checked against the checkout. All line ranges contain what the audit says they contain. One range is offset by a few lines. The caveat is about applicability, not accuracy: items 1–3, 6, 7 and 11 are Model Runner V1 code (finding 1).

| # | Audit reference | Result | What the lines contain |
|---|---|---|---|
| 1 | `vllm/v1/worker/gpu_model_runner.py:4946-5018` | MATCH (V1 path) | aux hidden states concatenated over `[:num_scheduled_tokens]` (`:4950-4956`) and `self.drafter.propose(…)` (`:5006-5018`) |
| 2 | `vllm/v1/spec_decode/llm_base_proposer.py:834-854` | MATCH (V1 path) | "Shift the input ids by one token" (`:842-844`), next token written at sample indices (`:847`), hidden states copied (`:852`) |
| 3 | `vllm/v1/spec_decode/llm_base_proposer.py:536-625` | MATCH (V1 path) | `eagle3` branch (`:536-553`), draft model forward (`:600`), K=0 early return after the forward (`:617-626`) |
| 4 | `vllm/transformers_utils/configs/speculators/algos.py:15-50` | MATCH | `update_eagle3`; arch map `{"qwen3": "Eagle3Qwen3ForCausalLM", "llama": "Eagle3LlamaForCausalLM"}` (`:39-46`). Note the map also has a `qwen3` entry; which one applies depends on the checkpoint's `model_type` |
| 5 | `vllm/model_executor/models/llama_eagle3.py:67-151` | MATCH | `LlamaDecoderLayer`: first layer takes `2 * hidden_size` (`:82`), concatenates embeds and hidden states (`:131-135`), ordinary `self_attn` (`:141-144`) |
| 6 | `vllm/v1/worker/gpu_model_runner.py:6979-7021` | MATCH (V1 path) | `initialize_kv_cache_tensors`; draft attention groups appended (`:7016-7017`); `bind_kv_cache` (`:7018-7025`) |
| 7 | `vllm/v1/worker/gpu_model_runner.py:7100-7120` | MATCH (V1 path) | KV tensors initialised (`:7102-7106`); `kv_transfer_group.register_kv_caches(kv_caches)` (`:7117-7119`) |
| 8 | `MC:1976-2030` | MATCH | `register_kv_caches` starts at `:1977`; layer index (`:2003`), spec lookup (`:2004`), transfer-group index (`:2014`) |
| 9 | `MC:1744-1862` | MATCH | `_build_transfer_params`; group-count check (`:1766-1776`); block ids per region's group (`:1843-1857`) |
| 10 | `tests/v1/kv_connector/unit/test_mooncake_connector.py:1819-1845` | MATCH | `test_register_kv_caches_supports_mixed_mla_and_eagle_shapes`, mocked tensors |
| 11 | `vllm/v1/worker/gpu_model_runner.py:4175-4205` and `:4505-4509` | MATCH (V1 path) | `defer_kv_connector_finalize = self.speculative_config is not None` (`:4179`); `finalize_kv_connector()` after the drafter (`:4505-4509`) |
| 12 | `MC:831-846` | MATCH | `wait_for_layer_load`, `save_kv_layer`, `wait_for_save` are all `pass` |
| 13 | `MC:2561-2571` | MATCH | `record_send_reqs`: block ids stored, `expire_time` set, `send_meta.ready.set()` |
| 14 | `MC:946-953` | MATCH | `_get_remote_prefill_token_count`: `N-1` only for Mamba/bounded replay, else `N` |
| 15 | `SCH:3154-3173` | MATCH | `cache_blocks` on success (`:3157`); `num_computed_tokens = num_tokens - 1` for a complete hit (`:3171-3172`) |
| 16 | `PX:250-307` | MATCH | P body with `stream=False`, `max_tokens=1` (`:254-265`), response closed unread (`:272-278`), D streamed (`:303-308`) |
| 17 | `MC:362-449` | MATCH, range offset | `_align_transfer_regions` is `:366-452`; `:362-363` are the tail of the previous function. Layer-index, group-index and shared-group checks are at `:412-448` |
| 18 | `tests/v1/kv_connector/nixl_integration/spec_decode_acceptance_test.sh:34-43` | MATCH | P `num_speculative_tokens` 1 (`:42`), D `${NUM_SPEC_TOKENS}` default 3 (`:39`, `:43`); NixlConnector, not Mooncake |
| 19 | `MC:1202` | MATCH | `kv_connector_extra_config.get("mooncake_protocol", "rdma")` (`:1202-1204`) |

No MISMATCH found.

---

## 8. Evidence table

| Evidence item | Native source (path:line) or NEEDS PATCH | How to read it |
|---|---|---|
| Runner generation in use | `vllm/v1/worker/gpu_worker.py:517-518` | grep `Using V2 Model Runner` in each worker log; absence means V1. Record `VLLM_USE_V2_MODEL_RUNNER`. |
| Configured protocol | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1208-1210` | grep `is using … as its protocol` on P and D. Configured string only. |
| Effective transport | NOT FOUND AT PIN (Mooncake's own output) | Read the non-vLLM lines around engine init in each log; confirm with a timed transfer. |
| Engine hostname and RPC port | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1219-1223` (DEBUG) | `Mooncake Transfer Engine initialized at host:port`. |
| P engine id and side-channel address | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_utils.py:56`, `:177-178` | `curl http://127.0.0.1:8998/query`. |
| (1) Registered layer names, target vs draft | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:2804-2819` (DEBUG) | One `Mooncake register view layer=…` line per layer on P and on D. Draft = index ≥ target layer count (`vllm/model_executor/models/llama_eagle3.py:202`, `:317-325`). Compare P's list with D's list by hand; a missing draft layer on P raises no error. |
| (1) Bytes per block per region | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:2180-2184` (DEBUG) | `registered block_lens=[…] kv_block_lens=[…]`; list order = registration order. |
| (1) Aligned region count | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:2718-2722` (INFO, P, first transfer per peer layout) | `Mooncake packed coalesce: N aligned regions -> M transfer regions.` N for M4 should exceed N for M2 by the draft regions. |
| (1) Transfer-group membership per layer | NEEDS PATCH (log `registered_layer_names`, `registered_layer_indices`, `registered_group_indices` after `MC:2157`) | — |
| (2) Bytes per transfer batch | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1953-1963`; `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/stats.py:101-142`; `vllm/distributed/kv_transfer/kv_connector/v1/metrics.py:93-106` | P log, every 10 s when non-empty: `KV Transfer metrics: … Avg MB per transfer=…`. Per-request only if one request per interval. |
| (2) Blocks per D request | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1931-1936` (DEBUG, P) | `Sending kv_caches for request <d_req_id> (<n> blocks) to host:port`. |
| (2) Bytes per request under concurrency; bytes per group/layer | NEEDS PATCH in `_build_transfer_params` (`MC:1843-1929`) | Patch-free approximation for the draft share: isolated M4 bytes minus isolated M2 bytes for the same tokens. |
| (3) Transfer duration | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1953-1964` | `Avg xfer time (ms)` / `P90 xfer time (ms)` in the stats line; DEBUG `Sending to … done, took <s>` per batch. |
| (3) Source-ready time | NEEDS PATCH at `MC:2571` | — |
| (3) Receive-complete time | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:2435-2436` and `vllm/v1/core/sched/scheduler.py:3222-3223` (DEBUG, 1 s timestamps: `vllm/logger.py:33`) | grep by D engine request id. Sub-second: NEEDS PATCH or a custom logging config. |
| (3) Requests in each fetch stage | `vllm/v1/metrics/loggers.py:569-591`, `:303-308` | D `/metrics` `vllm:num_requests_kv_fetch_by_stage{stage=…}`; counts, not times. |
| (4) Prompt tokens treated as computed, per request | `vllm/v1/core/sched/scheduler.py:1075-1081`; `vllm/entrypoints/openai/chat_completion/serving.py:853-855`; `vllm/entrypoints/launchers/cli_args.py:148-149` | `usage.prompt_tokens_details.cached_tokens` in the final usage chunk from D (needs `--enable-prompt-tokens-details` and usage in the stream). Expect = prompt tokens on success, 0 after a recompute fallback. |
| (4) Same, aggregate | `vllm/v1/metrics/loggers.py:757-769`, `:1264-1268` | D `/metrics` delta of `vllm:prompt_tokens_by_source{source="external_kv_transfer"}` vs `{source="local_compute"}` around one request. |
| (4) Admission-time hits (not proof of success) | `vllm/v1/metrics/loggers.py:685-707`, `:781-796`; `vllm/v1/core/sched/scheduler.py:1294-1312` | `vllm:external_prefix_cache_hits`, `vllm:prompt_tokens_cached_by_source{source="p2p"}`. |
| (4) Target tokens actually scheduled after import | NEEDS PATCH near `vllm/v1/core/sched/scheduler.py:3123-3173` | Expected 1 per `SCH:3171-3172`. |
| (5) Drafting active on D | `tests/v1/kv_connector/nixl_integration/test_spec_decode_acceptance.py:112-135`, `:171-172` (metric names as scraped upstream) | D `/metrics` deltas of the `vllm:spec_decode_*` counters; compare with M3 on the same requests. |
| (5) Draft preparation tokens/time on D | NEEDS PATCH at `vllm/v1/worker/gpu/model_runner.py:2239-2254` (V2) or `vllm/v1/worker/gpu_model_runner.py:5006-5018` (V1) | — |
| (6) P blocks released after send | `vllm/v1/core/sched/scheduler.py:3232-3235` (DEBUG) | `Finished sending KV transfer for request <p_req_id>`. |
| (6) P blocks released by expiry | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:2226-2241` | WARNING `Request … timed out after … seconds without being sent`; `Num KV expired reqs` in the stats line. |
| (6) Pool returns to baseline | `vllm/v1/metrics/loggers.py:619-624`, `:1165`, `:314-320` | `vllm:kv_cache_usage_perc` on P and D before and after; how cached-but-free blocks count is unverified. |
| (6) Per-request freed block counts | NEEDS PATCH at `vllm/v1/core/sched/scheduler.py:2746-2749` | — |
| Transfer failure on D | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:2373-2405` | ERROR `pulling kv_caches for … failed: <reason>`; `Num failed recvs` in D's stats line. |
| Failure outcome, policy `fail` | `vllm/v1/core/sched/scheduler.py:3415-3424`, `:2306-2326` | ERROR `Failing … (failure_policy=fail …)` (single-group path only); client gets an SSE error event. |
| Failure outcome, policy `recompute` | `vllm/v1/core/sched/scheduler.py:3426-3431`, `:3341-3354` | WARNING `Recovered from KV load failure …` (single-group path only; the multi-group path logs nothing). |
| Transfer failure on P | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1965-1974`, `:1598-1600` | WARNING `Sending to … failed (ret=…)`; WARNING `Timeout waiting for P side ready`; `Num failed transfers`. |
| Client ↔ server join key | `examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:317`; `vllm/entrypoints/openai/chat_completion/serving.py:562` | chunk `id` = `chatcmpl-<uuid>`; transfer id = `xfer-<uuid>`; engine ids = `chatcmpl-<uuid>-<8 chars>`. |

---

## 9. Open items

### NOT FOUND AT PIN

1. The set of protocol strings `TransferEngine.initialize` accepts, and its behaviour for `rdma` on a host with no RDMA device (answered only from [WEB]).
2. Any pinned test or document running `MooncakeConnector` over `tcp` with CUDA KV memory.
3. Whether `MC_FORCE_TCP` affects `MooncakeConnector` (pinned evidence is for the EC connector).
4. The ports and log format of the Mooncake data path.
5. A native log or metric of layer-to-transfer-group membership.
6. A native per-request record of D's scheduled target tokens after import, or of draft prefill tokens/time.
7. A code path that completes a request parked by "invalid KVTransferParams" (5.4).

### Source readings that need a GPU run before anyone relies on them

1. V2 runner + EAGLE-3 + Mooncake: that P writes prompt draft KV before the send is ready, and that the draft layer is in the registered set.
2. Whether the draft layer shares the target's KV group for this checkpoint (decides which failure-reporting path and which log lines apply).
3. That `prompt_tokens_details.cached_tokens` reads 0 after a recompute fallback.
4. The stall when P's single token is a stop token (3.5).
5. That the DEBUG lines appear from the engine-core process with the env var alone, and that a custom logging config reaches it.
6. All numbers: none are given here because none were measured.
