# Install steps for the pilot environment (vLLM v0.32.0 + matching Mooncake)

Prepared 2026-11-17 on a Mac with no GPU. Nothing below has been executed. No GPU has been rented.

Pin: vLLM `v0.32.0`, commit `5df63a7203cdb9328d824a27b682e77c7b9928be` (`pilot-plan.md`, "Candidate environment and pinning").

## Status legend

| Status | Meaning here |
|---|---|
| **verified in pinned source** | The command, package name, version bound or file path was read at the cited `path:line` of the pinned checkout. It says the text exists, not that the command works on the rented host. |
| **tested locally against the mock** | Does not apply to this file. No install step can be tested on this Mac. |
| **untested until GPU** | Every command in this file as a whole. The first run on the rented machine is the test. |

Web-derived facts are marked "web, not pinned" with the URL. Gaps are marked **NOT FOUND AT PIN** or **TODO(GATE-A)** and repeated in the last section.

These steps are for a person to run. Nothing in `launch/` or `env/` installs anything by itself.

---

## 0. Before choosing an image: read the host driver

Run `nvidia-smi` on the candidate host and write down the driver version before any install.

- "CUDA 13 requires an R580 or newer driver. Compatibility mode supports R535 and R570 host drivers" (`docs/getting_started/installation/gpu.cuda.inc.md:340`).
- Compatibility mode is switched on with `VLLM_ENABLE_CUDA_COMPATIBILITY` set to `1` or `true` and "only supports select professional and datacenter NVIDIA GPUs" (`docs/getting_started/installation/gpu.cuda.inc.md:338`, `docs/getting_started/installation/gpu.cuda.inc.md:342`). The launch scripts do not set this variable.
- This code base defaults to CUDA 13.0 (`vllm/envs.py:92`, `vllm/envs.py:623-625`), while the install page still says "CUDA (12.9) binaries" (`docs/getting_started/installation/gpu.cuda.inc.md:4`, `docs/getting_started/installation/gpu.cuda.inc.md:53`). Treat the page's wording as inconsistent with the pin and check the installed build in step 5.

| Host driver | CUDA line to use | vLLM artefact | Mooncake package |
|---|---|---|---|
| R580 or newer | CUDA 13.0 | image tag `v0.32.0`, or the `+cu130` wheel | `mooncake-transfer-engine-cuda13` |
| older than R580 | CUDA 12.9 | image tag `v0.32.0-cu129`, or the `+cu129` wheel | `mooncake-transfer-engine` |

**NOT FOUND AT PIN:** the minimum driver for the CUDA 12.9 build. The table's second row follows from the CUDA 13 requirement only.

The GPU must be compute capability 7.5 or higher (`docs/getting_started/installation/gpu.cuda.inc.md:9`); the release wheels list `8.6` among the compiled architectures (`.buildkite/release-pipeline.yaml:10`, `.buildkite/release-pipeline.yaml:17`). Whether the selected attention backend actually operates on an A40 / RTX A6000 is Gate A, untested until GPU.

---

## 1. Route A (preferred): the release container image

Verified in pinned source:

- The release pipeline tags `vllm/vllm-openai:v${RELEASE_VERSION}` for the CUDA 13.0 build (`.buildkite/scripts/publish-release-images.sh:42-63`) and `vllm/vllm-openai:v${RELEASE_VERSION}-cu129` for the CUDA 12.9 build (`.buildkite/scripts/publish-release-images.sh:73-94`).
- Both are built with `INSTALL_KV_CONNECTORS=true` (`.buildkite/release-pipeline.yaml:236`, `.buildkite/release-pipeline.yaml:286`), which installs Mooncake and swaps in the `-cuda13` variant on CUDA 13 (`docker/Dockerfile:1205-1232`).
- A plain `docker build` does not install KV connectors: `ARG INSTALL_KV_CONNECTORS=false` (`docker/Dockerfile:93`). Do not use a locally built or third-party image without step 4.
- The image entrypoint is `vllm serve` (`docker/Dockerfile:1332`). The launch scripts need a shell, so override the entrypoint the way the pinned docs do (`docs/deployment/docker.md:20-30`):

```bash
# CUDA 13.0 line; use vllm/vllm-openai:v0.32.0-cu129 for the CUDA 12.9 line.
docker run --rm -it --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    --ipc=host \
    --entrypoint /bin/bash \
    vllm/vllm-openai:v0.32.0
```

Flag sources: `--gpus all`, the cache mount, `--ipc=host` and `--entrypoint /bin/bash` are in `docs/deployment/docker.md:21-27`. No `-p` is needed: every server binds `127.0.0.1` and the client runs in the same container.

Put the prefill worker, the decode worker and the proxy in **one** container. The prefill worker's ZMQ side channel binds a random port (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1443-1449`) and the Transfer Engine chooses its own RPC port (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1211-1223`), so publishing fixed ports between containers is not enough (`interface/mooncake-pd.md` section 1.4).

If a provider template starts the image for you, set its start command so that you get a shell instead of `vllm serve`, and check that the template does not export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: with a KV connector that raises `ValueError` at startup (`vllm/config/vllm.py:1217-1232`). `launch/serve_pd.sh` refuses to start in that case.

**TODO(GATE-A):**

- Whether the tags `v0.32.0` and `v0.32.0-cu129` exist on Docker Hub was not checked (Docker Hub not consulted). Confirm before renting.
- Record the image digest (`repo@sha256:...`) from the provider console or from `docker inspect` on the host, and export it as `PILOT_CONTAINER_IMAGE` before running `env/collect_manifest.sh`. A digest is generally not discoverable from inside the container.

---

## 2. Route B: wheel in a fresh virtual environment

Use this only if Route A is not available on the provider.

```bash
# verified in pinned source: docs/getting_started/installation/python_env_setup.inc.md:5-6
uv venv --python 3.12 --seed --managed-python
source .venv/bin/activate
```

Python must satisfy `>=3.11,<3.15` (`pyproject.toml:34`). The docs ask for a fresh environment because the compiled kernels are tied to one CUDA and one PyTorch build (`docs/getting_started/installation/gpu.cuda.inc.md:17-19`); the pinned PyTorch is `torch==2.13.0` (`requirements/cuda.txt:7`).

Install the explicit CUDA variant of the pinned release. The command shape is the pinned one (`docs/getting_started/installation/gpu.cuda.inc.md:56-60`) with the version fixed instead of "latest":

```bash
export VLLM_VERSION=0.32.0
export CUDA_VERSION=130            # 129 for the CUDA 12.9 line (step 0)
export CPU_ARCH=$(uname -m)        # x86_64 or aarch64
uv pip install "https://github.com/vllm-project/vllm/releases/download/v${VLLM_VERSION}/vllm-${VLLM_VERSION}+cu${CUDA_VERSION}-cp38-abi3-manylinux_2_28_${CPU_ARCH}.whl" \
    --extra-index-url "https://download.pytorch.org/whl/cu${CUDA_VERSION}"
vllm download-kernels              # docs/getting_started/installation/gpu.cuda.inc.md:26, :36-46
unset VLLM_VERSION CUDA_VERSION CPU_ARCH   # do not leave VLLM_* install helpers in the serving shell
```

The hosted variants are `cu129` and `cu130` (`setup.py:608`).

`VLLM_VERSION` is only an install helper here. vLLM validates `VLLM_*` variables at start-up and logs a warning, "Unknown vLLM environment variable detected", for each one it does not know (`vllm/platforms/interface.py:1446-1459`; it raises instead only when `fail_on_environ_validation` is set, default `False`, `vllm/engine/arg_utils.py:849`, `:2221`). Unset it after installing so that the serving shell does not carry it. `VLLM_PILOT_TRACE` (`instrumentation/`) is unknown to vLLM too: with the trace enabled, that warning is expected once per process and is not an error. Untested until GPU.

**TODO(GATE-A):**

- Whether the release asset `vllm-0.32.0+cu130-...whl` (or `+cu129`) exists was not checked (GitHub releases not consulted).
- The shorter form `uv pip install vllm --torch-backend=auto` (`docs/getting_started/installation/gpu.cuda.inc.md:25`) does not pin a version. Appending `==0.32.0` is ordinary pip syntax, not text from the pin, and which CUDA build the plain PyPI wheel `vllm==0.32.0` carries was not verified: only wheels without a `+` local tag are uploaded to PyPI (`.buildkite/scripts/upload-release-wheels-pypi.sh:71-72`) and the pipeline's first wheel group is CUDA 13.0 (`.buildkite/release-pipeline.yaml:27`). Prefer the explicit URL above.

---

## 3. Confirm the vLLM version

```bash
python -c "import importlib.metadata as m; print(m.version('vllm'))"   # expect 0.32.0 (a +cuNNN suffix is possible)
python -c "import torch; print(torch.__version__, torch.version.cuda)" # expect 2.13.0 and the CUDA line of step 0
vllm collect-env                                                       # vllm/entrypoints/cli/collect_env.py:19-33
```

A release wheel carries the version, not necessarily the commit: the pinned `collect-env` derives a git sha only from a dev version string (`vllm/collect_env.py:419-435`). `env/collect_manifest.sh` records `installed_commit=` from the installed `vllm/_version.py` (`commit_id`, written by setuptools-scm at build time; general setuptools-scm behaviour, not read in the pin), else from a `+g<sha>` version suffix, else from `VLLM_SOURCE_DIR` when vLLM was built from a checkout. Gate A requires it to match the pinned commit (`A.frozen.vllm_commit`); if the wheel records no commit, that criterion is not evaluable and the gate cannot pass: stop and ask the user. The tag-to-commit mapping is recorded in `m4-source-audit.md` ("Inspected revisions and candidate pin"). `env/collect_manifest.sh` writes the comparison to `vllm_pin_check.txt`.

---

## 4. Mooncake, matching the CUDA major

Verified in pinned source:

- "Install mooncake through pip: `uv pip install mooncake-transfer-engine-cuda13`." (`docs/features/mooncake_connector_usage.md:13`)
- "vLLM defaults to CUDA 13. On a CUDA 12 environment install `mooncake-transfer-engine` instead ... the wrong one fails to import with `libcudart.so.<major>: cannot open shared object file`." (`docs/features/mooncake_connector_usage.md:15`)
- Version bound: `mooncake-transfer-engine >= 0.3.12`, lower bound only, in both requirement files (`requirements/kv_connectors.txt:8`, `requirements/kv_connectors_cu12.txt:5`). On CUDA 13 the pin installs `mooncake-transfer-engine-cuda13` at the same version (`.buildkite/scripts/install-kv-connectors.sh:63-71`, `docker/Dockerfile:1223-1230`). Both packages provide the `mooncake` module, so only one may be installed.

Route A images should already contain it (step 1). Check first; install only if the import fails:

```bash
# Import canary used upstream: tests/v1/kv_connector/mooncake_integration/test_mooncake_imports.py:15-22
python -c "import mooncake.engine"
python -c "import importlib.metadata as m
for n in ('mooncake-transfer-engine', 'mooncake-transfer-engine-cuda13'):
    try: print(n, m.version(n))
    except m.PackageNotFoundError: print(n, 'not installed')"

# Only if missing. CUDA 13 line:
uv pip install "mooncake-transfer-engine-cuda13>=0.3.12"
# CUDA 12 line:
uv pip install "mooncake-transfer-engine>=0.3.12"
```

After installing, re-run the two commands of step 3: the pinned Dockerfile installs KV connectors under a constraints file so that torch and triton are not replaced (`docker/Dockerfile:1210-1214`). If torch changed, the environment is no longer the pinned one.

**TODO(GATE-A):** the requirement has no upper pin. Record the exact Mooncake version that ends up installed and freeze it for the rest of the project (`pilot-plan.md` asks for "Mooncake version/build options"). The build options of the wheel are not visible from the pinned vLLM source.

RDMA only (`docs/features/mooncake_connector_usage.md:60-64`): `WITH_NVIDIA_PEERMEM` defaults to `1` and needs the `nvidia-peermem` kernel module on the host; `0` selects the DMA-BUF path. The launch scripts do not set it.

---

## 5. Client dependencies

The measurement client needs only `aiohttp`; tests need `pytest` (`../requirements.txt`). vLLM itself requires `aiohttp >= 3.14.3` (`requirements/common.txt:18`), so the client can share the server environment:

```bash
uv pip install -r requirements.txt     # run from Pilot-2026-11-17/, inside the environment
```

Do not install into a system Python.

---

## 6. The proxy file

`launch/serve_pd.sh` runs `examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py`, the file the pin's own docs invoke (`docs/features/mooncake_connector_usage.md:36`). It is in `examples/`, outside the installed `vllm` package, so an image or a wheel install may not contain it (untested until GPU).

1. Look for it in the image first: `find / -name mooncake_connector_proxy.py -not -path '*/proc/*' 2>/dev/null`.
2. Otherwise fetch that single file at the pinned commit and verify it. The URL is GitHub's raw-file convention (web, not pinned; the URL itself was not fetched here):

```bash
curl -fsSL -o mooncake_connector_proxy.py \
  https://raw.githubusercontent.com/vllm-project/vllm/5df63a7203cdb9328d824a27b682e77c7b9928be/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py
sha256sum mooncake_connector_proxy.py
# expect c3c8c8fb96e7f805bb9c2cef36391b1b1c0dcbd296d7d3156bc4b9dd4dfe9e41
```

The expected hash was computed on 2026-11-17 from the pinned checkout (git blob `6815f420616ca043c649510627c6375d93c0b816`); the file was read, not run. Set `PROXY_SCRIPT` in `launch/common.env` to the absolute path. `serve_pd.sh` recomputes the hash and refuses a file that differs.

The proxy imports `httpx`, `fastapi` and `uvicorn` (`examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:14-16`, `examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:370`). vLLM requires `fastapi[standard]` (`requirements/common.txt:16`). **NOT FOUND AT PIN:** `httpx` and `uvicorn` as their own lines in `requirements/common.txt`; they are expected to arrive as dependencies. Check with `python -c "import httpx, fastapi, uvicorn"`; `serve_pd.sh` runs the same check before starting any worker.

---

## 7. Model and draft snapshots (explicit download, pinned revisions)

The launch scripts refuse to start a worker whose pinned snapshot is not already in the Hugging Face cache, unless `ALLOW_MODEL_DOWNLOAD=1` (then they say that `vllm serve` will download it). Download deliberately instead.

1. **Freeze the target revision first** (`pilot-plan.md`: "Freeze the target/tokenizer revisions, chat-template hash, and actual resolved draft configuration before downloading weights for experiments"). Read the commit hash of `Qwen/Qwen3-8B` from the model page's file history (web, not pinned: https://huggingface.co/Qwen/Qwen3-8B/commits/main), write it to `TARGET_REVISION` in `launch/common.env`. **TODO(GATE-A):** this value is not frozen yet; no hash is proposed here.
2. Download both repositories at their pinned revisions. The command form is the pinned one (`docs/features/initialized_snapshots.md:82-83`; `hf download` also at `docs/models/supported_models.md:246`):

```bash
hf download Qwen/Qwen3-8B --revision "$TARGET_REVISION"
hf download RedHatAI/Qwen3-8B-speculator.eagle3 --revision 08610ffa01dd9f16731fe8f627b85905b6aa51c4
```

3. To move the cache, set `HF_HOME` (`docs/models/supported_models.md:210`) and, if needed, `HF_HUB_CACHE_DIR` in `launch/common.env`.

The draft revision `08610ffa01dd9f16731fe8f627b85905b6aa51c4` is the one inspected in `m4-source-audit.md`. The draft's `config.json` fields and the model card text recorded in `interface/serving.md` D.2 came through a summarising web fetch; re-read the downloaded `config.json` directly (`env/collect_manifest.sh` copies it into the manifest) before relying on them.

If a repository needs authentication, export `HF_TOKEN` in your shell only. Never write it to `launch/common.env`; the run-directory environment dumps redact it.

Disk space needed for the two repositories is not stated anywhere in the pinned source; check `df -h` first.

---

## 8. Manifest and the remaining Gate A decisions

```bash
export PILOT_CONTAINER_IMAGE='<repo@sha256:digest from the provider console>'
env/collect_manifest.sh                       # before any launch
# ... first launches ...
env/collect_manifest.sh --run-dir <RUN_ROOT>/<run_id>   # afterwards, to attach the exact command lines and read-backs
```

Then resolve the `TODO(GATE-A)` values in `launch/common.env` in this order (each one makes the launch scripts exit with an explanation until it is set): `TARGET_REVISION`, `RUNNER_GENERATION`, `PROXY_SCRIPT`, `MOONCAKE_PROTOCOLS_ACKNOWLEDGED`, and `MOONCAKE_FORCE_TCP` if an RDMA device is visible. `launch/README.md` lists them with their sources.

---

## Gaps in this file

**NOT FOUND AT PIN**

1. Minimum host driver for the CUDA 12.9 build.
2. `httpx` and `uvicorn` as direct requirement lines (expected transitively).
3. Build options of the Mooncake wheel, and the set of protocol strings its `TransferEngine.initialize` accepts.
4. Disk space required by the model and draft repositories.

**TODO(GATE-A)** (cannot be settled from this Mac)

1. Existence of Docker Hub tags `vllm/vllm-openai:v0.32.0` and `v0.32.0-cu129`, and the digest of the one used.
2. Existence of the `+cu130` / `+cu129` release wheel assets for v0.32.0, and which CUDA build the plain PyPI wheel carries.
3. Exact Mooncake version installed (the requirement is only `>= 0.3.12`).
4. `TARGET_REVISION` for `Qwen/Qwen3-8B`.
5. Whether the image contains the proxy example file.
6. Host driver version, and therefore the CUDA line.

**Untested until GPU:** every command in this file.
