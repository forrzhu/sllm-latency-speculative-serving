# Starting the RunPod machine for Gates A–D

Prepared 2026-12-08. Nothing in this file has been executed. Steps 1–4 are done by the user in the RunPod web console; Claude cannot rent, pay, or stop machines.

## 1. Network volume (bills hourly even when no Pod runs)

- Storage → New Network Volume → pick a **Secure Cloud** data center that lists **A40** (or RTX A6000) with at least 2 available.
- Size **50 GB** (Qwen3-8B weights ≈ 16.4 GB, draft < 1 GB, logs and evidence small).
- The volume mounts at `/workspace`; `launch/runpod.env` puts the HF cache (`/workspace/hf`) and run directories (`/workspace/pilot-runs`) there.

## 2. Template (My Templates → New Template)

| Field | Value |
|---|---|
| Container image | `vllm/vllm-openai:v0.32.0-cu129` |
| Image digest seen on Docker Hub 2026-12-08 | `sha256:bc0445dac61accbf1c3b17fbb524a71eee0b1b32f55ba45952095e3be8991c3f` (multi-arch index; the running amd64 image digest is recorded at Gate A) |
| Container disk | 40 GB |
| Volume mount path | `/workspace` |
| Expose TCP ports | `22` |
| Environment variables | `PUBLIC_KEY` = the full one-line contents of the `.pub` file whose fingerprint matches the key saved in RunPod; `HF_HOME=/workspace/hf` |
| Container start command | the JSON below (the image's own ENTRYPOINT is `vllm serve`, so both entrypoint and cmd must be overridden) |

```json
{"entrypoint": ["bash", "-c"], "cmd": ["apt-get update; DEBIAN_FRONTEND=noninteractive apt-get install -y openssh-server rsync; mkdir -p ~/.ssh; chmod 700 ~/.ssh; echo \"$PUBLIC_KEY\" >> ~/.ssh/authorized_keys; chmod 600 ~/.ssh/authorized_keys; service ssh start; sleep infinity"]}
```

Why `cu129` and not the default `v0.32.0` (CUDA 13.0): CUDA 13 images need an R580+ host driver (`docs/getting_started/installation/gpu.cuda.inc.md:338-351` at the pin), and RunPod shows no driver version before deploy. Release images are built with `INSTALL_KV_CONNECTORS=true`, so the Mooncake package should be present (`interface/serving.md` A); Gate A verifies it.

Sources: RunPod docs `pods/configuration/use-ssh` (sshd command, `PUBLIC_KEY`), `pods/templates/manage-templates` (start command JSON form), `pods/manage-pods` (Additional filters → CUDA Versions), read 2026-12-08.

## 3. Deploy

- Secure Cloud, the same data center as the volume, attach the volume, choose the template.
- GPU: **2 × A40** (same model; fallback 2 × RTX A6000). Never two 1-GPU Pods: the P/D results assume one host.
- Additional filters → CUDA Versions: select **12.9 and newer** only.
- Before clicking Deploy, check: per-GPU price, host RAM ≥ 64 GB, total hourly cost. At $0.59/GPU-h two GPUs cost ≈ $1.18/h; a $20 balance lasts ≈ 15 h of Pod time minus storage.

## 4. Hand over

From the Pod's Connect tab, send Claude the **SSH over exposed TCP** line (`ssh root@<ip> -p <port> -i ...`). Do not send the private key.

## 5. What Claude does next (billing has started)

1. Open a budget-log entry (`gates/RUNBOOK.md`) with the start time and hourly cost.
2. `rsync` this folder to `/workspace/pilot` (corpus and vendored proxy included).
3. `nvidia-smi`, driver version, `ls /sys/class/infiniband`; stop and report if the GPUs differ or the driver is older than CUDA 12.9 needs.
4. `hf download` both repositories at their pinned revisions (`env/install.md` step 2).
5. Gate A onwards with `export PILOT_COMMON_ENV=launch/runpod.env`, following `gates/RUNBOOK.md`; copy evidence back to this Mac after every gate.
6. Stop and report at every stop condition, at the 12 GPU-hour cap, when the balance falls below $4, and at the end. Each report states that the Pod is still billing until you stop it.
