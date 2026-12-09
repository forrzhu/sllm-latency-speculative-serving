#!/usr/bin/env bash
# env/collect_manifest.sh -- write an environment manifest directory for the pilot.
#
#   env/collect_manifest.sh [--out DIR] [--run-dir RUN_DIR]...
#
#   --out DIR      manifest directory to create (must not exist).
#                  Default: <RUN_ROOT>/manifest-<UTC timestamp>  (RUN_ROOT from launch/common.env)
#   --run-dir DIR  a launch run directory; its recorded command lines, read-backs and
#                  /server_info snapshots are copied into the manifest. Repeatable.
#
# What it records: GPU model / UUID / topology, PCIe and NUMA placement, driver, CUDA,
# python and package versions (vllm, torch, mooncake, aiohttp, ...), the vLLM version
# against the pin, resolved model and draft snapshot revisions in the Hugging Face cache,
# tokenizer and chat-template hashes, container hints, ulimits / shm / memlock, RDMA device
# presence, network addresses, a filtered environment, and the exact command line of every
# probe (commands.tsv) and of every launch (--run-dir).
#
# It is read-only with respect to the system: it creates the manifest directory and
# nothing else, deletes nothing, downloads nothing, starts no server and does not touch
# the machine's power or billing state. Secret-looking environment values are redacted
# and only an allowlist of environment variable prefixes is recorded.
#
# Status: the only vLLM interface used is `vllm collect-env`
# (src: vllm/entrypoints/cli/collect_env.py:19-33), verified in the pinned source and
# untested until GPU. nvidia-smi / lspci / ibv_* invocations are general system tools, not
# vLLM interfaces; each probe is isolated, so a missing tool or an unknown option is
# recorded as UNAVAILABLE / non-zero exit and does not stop the script. Tested locally on
# macOS without a GPU, where almost every probe is UNAVAILABLE.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=launch/_lib.sh
. "$HERE/../launch/_lib.sh"

OUT=""
RUN_DIRS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out)
      [ "$#" -ge 2 ] || pilot_usage_die "--out needs a directory"
      OUT="$2"
      shift 2
      ;;
    --run-dir)
      [ "$#" -ge 2 ] || pilot_usage_die "--run-dir needs a directory"
      RUN_DIRS+=("$2")
      shift 2
      ;;
    -h | --help)
      sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) pilot_usage_die "unknown argument '$1'" ;;
  esac
done

pilot_load_common_env
[ -n "$OUT" ] || OUT="$RUN_ROOT/manifest-$(date -u +%Y%m%dT%H%M%SZ)"
[ ! -e "$OUT" ] || pilot_die "$OUT already exists; nothing is overwritten"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

MISSING=()
TIMEOUT_BIN=""
if command -v timeout >/dev/null 2>&1; then TIMEOUT_BIN="timeout"; fi
printf 'utc\tname\texit\tcommand\n' >"$OUT/commands.tsv"

# rec NAME CMD [ARGS...]: run one probe, keep its output and its exact command line.
rec() {
  local name="$1" out rc=0 line="" a
  shift
  out="$OUT/$name.txt"
  for a in "$@"; do line="$line$(pilot_shq "$a") "; done
  if ! command -v "$1" >/dev/null 2>&1; then
    printf 'UNAVAILABLE: command not found: %s\n' "$1" >"$out"
    rc=127
  elif [ -n "$TIMEOUT_BIN" ]; then
    { printf '$ %s\n' "$line"; "$TIMEOUT_BIN" 120 "$@"; } >"$out" 2>&1 </dev/null || rc=$?
  else
    { printf '$ %s\n' "$line"; "$@"; } >"$out" 2>&1 </dev/null || rc=$?
  fi
  printf '%s\t%s\t%s\t%s\n' "$(pilot_utc)" "$name" "$rc" "$line" >>"$OUT/commands.tsv"
  if [ "$rc" -ne 0 ]; then MISSING+=("$name (exit $rc)"); fi
  return 0
}
# rec_sh NAME 'shell snippet'
rec_sh() { rec "$1" bash -c "$2"; }

PY="$(command -v "$PYTHON_BIN" 2>/dev/null || true)"

{
  printf 'manifest_created_utc=%s\n' "$(pilot_utc)"
  printf 'purpose=environment manifest for the pilot gates (pilot-plan.md "Candidate environment and pinning"; m4-source-audit.md gate item 1)\n'
  printf 'status=records an environment only. It is not evidence that any configuration ran, loaded a model or produced a result on a GPU.\n'
  printf 'probe_timeout=%s\n' "${TIMEOUT_BIN:-none (the timeout command is not available)}${TIMEOUT_BIN:+ 120 seconds per probe}"
  printf 'vllm_version_pin=%s\n' "$VLLM_VERSION"
  printf 'vllm_commit_pin=%s\n' "$VLLM_COMMIT"
  printf 'model_id=%s\n' "$MODEL_ID"
  printf 'target_revision_configured=%s\n' "$TARGET_REVISION"
  printf 'draft_model_id=%s\n' "$DRAFT_MODEL_ID"
  printf 'draft_revision_pin=%s\n' "$DRAFT_REVISION"
  printf 'common_env=%s\n' "$PILOT_COMMON_ENV"
  printf 'common_env_sha256=%s\n' "$(pilot_sha256 "$PILOT_COMMON_ENV")"
  printf 'python_bin=%s\n' "${PY:-NOT FOUND ($PYTHON_BIN)}"
  printf 'vllm_bin=%s\n' "$(command -v "$VLLM_BIN" 2>/dev/null || printf 'NOT FOUND (%s)' "$VLLM_BIN")"
} >"$OUT/manifest.txt"
cp "$PILOT_COMMON_ENV" "$OUT/common.env.snapshot"

# ---------------------------------------------------------------- host / OS
rec host_uname uname -a
rec_sh host_os_release 'cat /etc/os-release'
rec host_lscpu lscpu
rec_sh host_memory 'free -h; echo; cat /proc/meminfo | head -n 5'
rec_sh host_cgroup_limits 'for f in /sys/fs/cgroup/cpu.max /sys/fs/cgroup/cpuset.cpus.effective /sys/fs/cgroup/memory.max /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/memory/memory.limit_in_bytes; do [ -r "$f" ] && { printf "%s: " "$f"; cat "$f"; }; done; nproc'

# ---------------------------------------------------------------- GPU identity and topology
rec gpu_nvidia_smi nvidia-smi
rec gpu_nvidia_smi_q nvidia-smi -q
# One field per query: an option name this driver does not know cannot blank the others.
for field in name uuid serial pci.bus_id memory.total memory.used driver_version vbios_version compute_cap pcie.link.gen.current pcie.link.gen.max pcie.link.width.current pcie.link.width.max; do
  rec "gpu_query_$(printf '%s' "$field" | tr '.' '_')" nvidia-smi "--query-gpu=index,$field" --format=csv
done
rec gpu_compute_apps nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid --format=csv
rec gpu_topo_matrix nvidia-smi topo -m
# Peer-to-peer capability matrices. `topo -p2p r` is the check named by the Mooncake
# protocol page for nvlink_intra (web, not pinned:
# https://kvcache-ai.github.io/Mooncake/getting_started/supported-protocols.html).
for cap in r w n a p; do
  rec "gpu_topo_p2p_$cap" nvidia-smi topo -p2p "$cap"
done
rec gpu_nvlink_status nvidia-smi nvlink --status
rec_sh gpu_driver_proc 'cat /proc/driver/nvidia/version; for f in /proc/driver/nvidia/gpus/*/information; do echo "== $f"; cat "$f"; done'

# ---------------------------------------------------------------- PCIe / NUMA
rec_sh pci_gpu_sysfs '
for d in /sys/bus/pci/devices/*; do
  [ -r "$d/vendor" ] || continue
  [ "$(cat "$d/vendor")" = "0x10de" ] || continue
  case "$(cat "$d/class" 2>/dev/null)" in 0x03*) ;; *) continue ;; esac
  echo "== $d"
  for f in numa_node local_cpulist current_link_speed current_link_width max_link_speed max_link_width device class; do
    [ -r "$d/$f" ] && printf "%s=%s\n" "$f" "$(cat "$d/$f")"
  done
  printf "resolved=%s\n" "$(readlink -f "$d")"
done'
rec pci_lspci_nvidia lspci -vvv -d 10de:
rec pci_lspci_tree lspci -tv
rec numa_hardware numactl --hardware
rec_sh numa_sysfs 'for n in /sys/devices/system/node/node*; do printf "%s cpulist=%s\n" "$n" "$(cat "$n/cpulist")"; done'

# ---------------------------------------------------------------- CUDA userland
rec cuda_nvcc nvcc --version
rec_sh cuda_libraries 'ldconfig -p | grep -E "libcudart|libcublas|libcudnn|libnvidia-ml|libibverbs|librdmacm|libnuma" || echo "none of the probed libraries are in the ldconfig cache"'

# ---------------------------------------------------------------- python and packages
if [ -n "$PY" ]; then
  cat >"$OUT/_probe_packages.py" <<'PYEOF'
"""Package versions without importing the packages (importlib.metadata only)."""
import importlib.metadata as md
import importlib.util
import json
import pathlib
import platform
import sys

NAMES = [
    "vllm", "torch", "torchvision", "torchaudio", "triton", "transformers", "tokenizers",
    "huggingface_hub", "safetensors", "numpy", "flashinfer-python", "flashinfer-cubin",
    "flashinfer-jit-cache", "xformers", "mooncake-transfer-engine",
    "mooncake-transfer-engine-cuda13", "nixl", "aiohttp", "httpx", "fastapi", "uvicorn",
    "pyzmq", "pydantic", "uvloop", "pytest",
]
out = {"python": sys.version, "executable": sys.executable,
       "platform": platform.platform(), "packages": {}}
for n in NAMES:
    try:
        out["packages"][n] = md.version(n)
    except md.PackageNotFoundError:
        out["packages"][n] = "not installed"
# vllm/_version.py is written by setuptools-scm at build time; read it as text.
try:
    spec = importlib.util.find_spec("vllm")
    if spec and spec.origin:
        vf = pathlib.Path(spec.origin).with_name("_version.py")
        out["vllm_package_dir"] = str(vf.parent)
        out["vllm__version_py"] = vf.read_text() if vf.exists() else "absent"
        direct = [d for d in md.distribution("vllm").files or [] if d.name == "direct_url.json"]
        out["vllm_direct_url"] = direct[0].read_text() if direct else "absent"
except Exception as e:  # noqa: BLE001
    out["vllm_locate_error"] = repr(e)
print(json.dumps(out, indent=2, sort_keys=True))
PYEOF
  cat >"$OUT/_probe_torch.py" <<'PYEOF'
"""Imports torch and the Mooncake engine; meaningful only in the pinned GPU environment."""
import json

out = {}
try:
    import torch
    out["torch"] = torch.__version__
    out["torch_cuda_build"] = torch.version.cuda
    out["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    out["cuda_available"] = torch.cuda.is_available()
    out["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    out["devices"] = []
    for i in range(out["device_count"]):
        p = torch.cuda.get_device_properties(i)
        dev = {"index": i, "name": p.name, "total_memory": p.total_memory,
               "capability": list(torch.cuda.get_device_capability(i))}
        try:
            dev["can_access_peer"] = {
                str(j): bool(torch.cuda.can_device_access_peer(i, j))
                for j in range(out["device_count"]) if j != i
            }
        except Exception as e:  # noqa: BLE001
            dev["can_access_peer_error"] = repr(e)
        out["devices"].append(dev)
except Exception as e:  # noqa: BLE001
    out["torch_error"] = repr(e)
# Upstream import canary for the CUDA-major match of the Mooncake wheel:
# tests/v1/kv_connector/mooncake_integration/test_mooncake_imports.py:22
try:
    import mooncake.engine  # noqa: F401
    out["mooncake_engine_import"] = "ok"
    import mooncake
    out["mooncake_module_file"] = getattr(mooncake, "__file__", None)
except Exception as e:  # noqa: BLE001
    out["mooncake_engine_import"] = "FAILED: " + repr(e)
print(json.dumps(out, indent=2, sort_keys=True))
PYEOF
  rec python_version "$PY" --version
  rec python_packages "$PY" "$OUT/_probe_packages.py"
  rec python_torch_mooncake "$PY" "$OUT/_probe_torch.py"
  rec python_pip_freeze "$PY" -m pip freeze
else
  printf 'UNAVAILABLE: PYTHON_BIN=%s not found\n' "$PYTHON_BIN" >"$OUT/python_version.txt"
  MISSING+=("python ($PYTHON_BIN not found)")
fi
rec uv_pip_freeze uv pip freeze
# src: vllm/entrypoints/cli/collect_env.py:19-33 (`vllm collect-env` subcommand)
rec vllm_collect_env "$VLLM_BIN" collect-env

# vLLM version against the pin.
{
  printf 'expected_version=%s\n' "$VLLM_VERSION"
  printf 'expected_commit=%s\n' "$VLLM_COMMIT"
  installed=""
  if [ -n "$PY" ]; then
    installed="$("$PY" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null || true)"
  fi
  printf 'installed_version=%s\n' "${installed:-NOT INSTALLED OR NOT READABLE}"
  if [ -z "$installed" ]; then
    printf 'verdict=UNKNOWN\n'
  elif [ "$installed" = "$VLLM_VERSION" ] || [ "${installed%%+*}" = "$VLLM_VERSION" ]; then
    printf 'verdict=VERSION_MATCH\n'
  else
    printf 'verdict=VERSION_MISMATCH\n'
  fi
  printf 'note=A release wheel carries the version, not necessarily the commit: the pinned collect-env derives a git sha only from a dev version string (src: vllm/collect_env.py:419-435). The tag-to-commit mapping is recorded in m4-source-audit.md. See python_packages.txt (vllm__version_py) and vllm_collect_env.txt.\n'
  # Installed commit (gates/check_gate.py A.frozen.vllm_commit), first source that has one:
  # commit_id in the installed vllm/_version.py (setuptools-scm writes it at build time;
  # general setuptools-scm behaviour, not read in the pin), a "+g<sha>" / ".g<sha>" version
  # suffix, or the head of VLLM_SOURCE_DIR. The file is read as text; vllm is not imported.
  # Untested until GPU.
  commit=""
  commit_src=""
  if [ -n "$PY" ]; then
    commit="$("$PY" - <<'PYEOF' 2>/dev/null || true
import importlib.metadata as md
import importlib.util
import pathlib
import re

try:
    spec = importlib.util.find_spec("vllm")
    vf = pathlib.Path(spec.origin).with_name("_version.py") if spec and spec.origin else None
    text = vf.read_text() if vf and vf.exists() else ""
except Exception:  # noqa: BLE001
    text = ""
m = re.search(r"commit_id\s*(?::[^=\n]*)?=\s*['\"](g?[0-9a-f]{7,40})['\"]", text)
if m:
    print("_version.py " + m.group(1))
else:
    try:
        v = md.version("vllm")
    except Exception:  # noqa: BLE001
        v = ""
    m = re.search(r"[+.]g([0-9a-f]{7,40})", v)
    if m:
        print("version_suffix " + m.group(1))
PYEOF
)"
    commit_src="${commit%% *}"
    commit="${commit#* }"
  fi
  if [ -z "$commit" ] && [ -n "${VLLM_SOURCE_DIR:-}" ] && command -v git >/dev/null 2>&1; then
    commit="$(git -C "$VLLM_SOURCE_DIR" rev-parse HEAD 2>/dev/null || true)"
    commit_src="VLLM_SOURCE_DIR"
  fi
  printf 'installed_commit=%s\n' "${commit:-NOT RECORDED (the installed wheel names no commit; Gate A cannot pass without one: stop and ask)}"
  printf 'installed_commit_source=%s\n' "${commit_src:-none}"
  if [ -n "${VLLM_SOURCE_DIR:-}" ] && command -v git >/dev/null 2>&1; then
    head_sha="$(git -C "$VLLM_SOURCE_DIR" rev-parse HEAD 2>/dev/null || true)"
    printf 'source_dir=%s\nsource_dir_head=%s\n' "$VLLM_SOURCE_DIR" "${head_sha:-NOT A GIT CHECKOUT}"
    if [ "$head_sha" = "$VLLM_COMMIT" ]; then printf 'source_dir_verdict=COMMIT_MATCH\n'; else printf 'source_dir_verdict=COMMIT_MISMATCH_OR_UNKNOWN\n'; fi
  fi
} >"$OUT/vllm_pin_check.txt"

# ---------------------------------------------------------------- model / draft snapshots
HUB="$(pilot_hub_dir)"
printf 'hf_hub_cache_dir=%s\n' "$HUB" >>"$OUT/manifest.txt"
if [ -n "$PY" ]; then
  cat >"$OUT/_probe_hf_cache.py" <<'PYEOF'
"""Describe one repository in the Hugging Face hub cache (huggingface_hub layout
convention: models--ORG--NAME/{refs,snapshots/<commit>,blobs}). Reads only; stdlib only."""
import hashlib
import json
import os
import pathlib
import sys

hub, repo, pinned, out_dir, label = sys.argv[1:6]
root = pathlib.Path(hub) / ("models--" + repo.replace("/", "--"))
SMALL = 64 * 1024 * 1024
HASH_NAMES = {
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "chat_template.jinja", "chat_template.json", "special_tokens_map.json", "vocab.json",
    "merges.txt", "added_tokens.json",
}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


rep = {"repo": repo, "cache_root": str(root), "pinned_revision": pinned,
       "cache_root_exists": root.is_dir(), "refs": {}, "snapshots": {}}
if root.is_dir():
    refs = root / "refs"
    if refs.is_dir():
        for r in sorted(p for p in refs.rglob("*") if p.is_file()):
            rep["refs"][str(r.relative_to(refs))] = r.read_text().strip()
    snaps = root / "snapshots"
    for s in sorted(snaps.iterdir()) if snaps.is_dir() else []:
        files = {}
        for f in sorted(p for p in s.rglob("*") if not p.is_dir()):
            rel = str(f.relative_to(s))
            info = {"exists": f.exists()}
            if f.is_symlink():
                # For LFS files the blob name is the file's sha256 (hub convention).
                info["blob"] = os.path.basename(os.readlink(f))
            if f.exists():
                info["size"] = f.stat().st_size
                if f.name in HASH_NAMES and info["size"] <= SMALL:
                    info["sha256"] = sha256_file(f)
            files[rel] = info
        snap = {"files": files}
        tc = s / "tokenizer_config.json"
        if tc.exists():
            try:
                ct = json.loads(tc.read_text()).get("chat_template")
                if ct is None:
                    snap["chat_template_in_tokenizer_config"] = "absent"
                else:
                    text = ct if isinstance(ct, str) else json.dumps(ct, sort_keys=True)
                    snap["chat_template_in_tokenizer_config_sha256"] = hashlib.sha256(
                        text.encode("utf-8")).hexdigest()
                    snap["chat_template_chars"] = len(text)
            except Exception as e:  # noqa: BLE001
                snap["chat_template_error"] = repr(e)
        cfg = s / "config.json"
        if cfg.exists() and cfg.stat().st_size <= 1024 * 1024:
            (pathlib.Path(out_dir) / f"hf_{label}_{s.name}_config.json").write_text(cfg.read_text())
        rep["snapshots"][s.name] = snap
is_sha = len(pinned) == 40 and all(c in "0123456789abcdef" for c in pinned)
if not is_sha:
    rep["verdict"] = "PINNED_REVISION_NOT_FROZEN (TODO(GATE-A)); snapshots present are listed, none is the pin"
elif pinned in rep["snapshots"]:
    rep["verdict"] = "PINNED_SNAPSHOT_PRESENT"
else:
    rep["verdict"] = "PINNED_SNAPSHOT_ABSENT"
rep["note"] = ("Presence of a snapshot directory does not prove the download is complete, "
               "and does not prove which revision a running server loaded: compare with the "
               "server's own startup log and /server_info.")
print(json.dumps(rep, indent=2, sort_keys=True))
PYEOF
  rec hf_cache_target "$PY" "$OUT/_probe_hf_cache.py" "$HUB" "$MODEL_ID" "$TARGET_REVISION" "$OUT" target
  rec hf_cache_draft "$PY" "$OUT/_probe_hf_cache.py" "$HUB" "$DRAFT_MODEL_ID" "$DRAFT_REVISION" "$OUT" draft
fi

# ---------------------------------------------------------------- container hints
rec_sh container_hints '
[ -e /.dockerenv ] && echo "/.dockerenv present" || echo "/.dockerenv absent"
echo "== /proc/1/cgroup"; cat /proc/1/cgroup 2>/dev/null
echo "== /proc/self/cgroup"; cat /proc/self/cgroup 2>/dev/null
echo "== overlay mounts"; grep -E " overlay | / " /proc/self/mountinfo 2>/dev/null | head -n 5
echo "== /etc/hostname"; cat /etc/hostname 2>/dev/null'
{
  printf 'operator_supplied_image=%s\n' "${PILOT_CONTAINER_IMAGE:-NOT SUPPLIED (export PILOT_CONTAINER_IMAGE=<repo@sha256:digest> before running, copied from the provider console or from docker inspect on the host)}"
  printf 'note=An image digest is generally NOT discoverable from inside a container. container_hints.txt holds what is visible; treat the operator-supplied value as the record and say who supplied it.\n'
} >"$OUT/container_image.txt"

# ---------------------------------------------------------------- limits, shm, memlock
rec_sh limits_ulimit 'ulimit -a; echo; printf "memlock (ulimit -l): "; ulimit -l; printf "nofile (ulimit -n): "; ulimit -n'
rec_sh limits_proc 'cat /proc/self/limits'
rec_sh limits_shm 'df -h /dev/shm; echo; grep -E " /dev/shm " /proc/self/mountinfo'
rec_sh limits_sysctl 'for k in kernel.shmmax kernel.shmall vm.max_map_count vm.nr_hugepages; do sysctl "$k" 2>&1; done'

# ---------------------------------------------------------------- RDMA presence
rec_sh rdma_sysfs 'ls -la /sys/class/infiniband'
rec rdma_ibv_devices ibv_devices
rec rdma_ibv_devinfo ibv_devinfo
rec rdma_link rdma link show
rec_sh rdma_dev_nodes 'ls -la /dev/infiniband'
rec_sh rdma_kernel_modules 'lsmod | grep -E "nvidia_peermem|ib_core|ib_uverbs|rdma_cm|mlx[45]_|irdma|rdma_rxe|siw" || echo "no RDMA-related kernel modules listed by lsmod"'
if [ -d /sys/class/infiniband ] && [ -n "$(ls -A /sys/class/infiniband 2>/dev/null)" ]; then
  printf 'rdma_device_present=yes (%s)\n' "$(ls -A /sys/class/infiniband | tr '\n' ' ')" >>"$OUT/manifest.txt"
else
  printf 'rdma_device_present=no (/sys/class/infiniband empty or absent in this namespace)\n' >>"$OUT/manifest.txt"
fi

# ---------------------------------------------------------------- network
rec_sh net_addresses 'ip -br addr 2>/dev/null || hostname -I'
rec_sh net_routes 'ip route'
# The address vLLM's get_ip() would return when VLLM_HOST_IP is unset is the source
# address of the default route (src: vllm/utils/network_utils.py:65-71). No packet is sent.
rec_sh net_default_source 'ip route get 8.8.8.8'

# ---------------------------------------------------------------- environment (allowlist + redaction)
if [ -n "$PY" ]; then
  pilot_env_dump "$PY" '^(VLLM_|CUDA_|NVIDIA_|HF_|HUGGINGFACE_|TRANSFORMERS_|TORCH|PYTORCH_|MC_|MOONCAKE_|WITH_NVIDIA_PEERMEM$|LD_LIBRARY_PATH$|LD_PRELOAD$|PATH$|PYTHON|VIRTUAL_ENV$|UV_|OMP_|MKL_|TOKENIZERS_|LANG$|LC_|PILOT_)' \
    >"$OUT/environment_filtered.txt" || true
else
  printf 'UNAVAILABLE: PYTHON_BIN=%s not found; the environment was not recorded\n' "$PYTHON_BIN" >"$OUT/environment_filtered.txt"
fi

# ---------------------------------------------------------------- the scripts themselves
{
  for f in "$HERE"/../launch/*.sh "$HERE"/../launch/common.env "$HERE"/*.sh; do
    [ -f "$f" ] && printf '%s  %s\n' "$(pilot_sha256 "$f")" "$(basename "$(dirname "$f")")/$(basename "$f")"
  done
} >"$OUT/pilot_scripts.sha256"

# ---------------------------------------------------------------- launch command lines
if [ "${#RUN_DIRS[@]}" -gt 0 ]; then
  for rd in "${RUN_DIRS[@]}"; do
    if [ ! -d "$rd" ]; then
      MISSING+=("run dir $rd (not a directory)")
      continue
    fi
    dest="$OUT/runs/$(basename "$rd")"
    mkdir -p "$dest"
    for f in "$rd"/deployment.txt "$rd"/common.env.snapshot "$rd"/ready.txt "$rd"/stop.log \
      "$rd"/*.cmd.sh "$rd"/*.argv.txt "$rd"/*.notices.txt "$rd"/*.readback.txt \
      "$rd"/*.server_info.json "$rd"/*.bootstrap_query.json; do
      [ -f "$f" ] && cp "$f" "$dest/"
    done
    printf 'copied launch records of %s (logs and full environment dumps stay in the run directory)\n' "$rd" >>"$OUT/manifest.txt"
  done
else
  printf 'launch_command_lines=NONE COPIED (pass --run-dir <run_dir> after a launch to include the exact vllm command lines)\n' >>"$OUT/manifest.txt"
fi

# ---------------------------------------------------------------- summary
{
  printf 'probes_total=%s\n' "$(($(wc -l <"$OUT/commands.tsv") - 1))"
  printf 'probes_unavailable_or_failed=%s\n' "${#MISSING[@]}"
  if [ "${#MISSING[@]}" -gt 0 ]; then
    for m in "${MISSING[@]}"; do printf '  - %s\n' "$m"; done
  fi
  printf 'still_to_record_by_hand=container image digest (container_image.txt); attention backend and runner generation actually selected (launch read-backs via --run-dir); effective Mooncake transport (worker logs); the two-GPU instance quote\n'
} >"$OUT/summary.txt"

(
  cd "$OUT"
  find . -type f ! -name SHA256SUMS | LC_ALL=C sort | while IFS= read -r f; do
    printf '%s  %s\n' "$(pilot_sha256 "$f")" "$f"
  done >SHA256SUMS
)

pilot_info "manifest written: $OUT"
pilot_info "probes unavailable or failed: ${#MISSING[@]} (see $OUT/summary.txt)"
