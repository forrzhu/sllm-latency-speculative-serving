"""Local tests for launch/*.sh and env/collect_manifest.sh.

What these tests are: the process plumbing of the launch scripts (argument composition,
TODO(GATE-A) refusals, run-directory records, readiness wait, token-verified stop) run
against STUB executables created in a temporary directory: a fake `vllm`, a fake
`nvidia-smi`, a fake proxy script and empty stand-in modules for the import preflight.

What they are not: no real vLLM, Mooncake, GPU, CUDA or Linux /proc path is exercised.
A pass here says nothing about whether a composed command is accepted by vLLM v0.32.0;
that is "untested until GPU". Flag names are checked against the interface notes, and
`# src:` citations against the pinned checkout when PILOT_VLLM_SRC points at one.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
LAUNCH = ROOT / "launch"
ENVDIR = ROOT / "env"
INTERFACE = ROOT / "interface"
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(BASH is None, reason="bash is not available")

TARGET_SHA = "a" * 40
DRAFT_SHA = "08610ffa01dd9f16731fe8f627b85905b6aa51c4"

STUB_VLLM = r'''#!/usr/bin/env python3
"""Stand-in for the `vllm` executable. Not vLLM: it only answers the probes."""
import http.server, json, os, signal, subprocess, sys, threading, time

args = sys.argv[1:]
if args[:1] == ["collect-env"]:
    print("stub collect-env")
    sys.exit(0)
assert args[:1] == ["serve"], args
if os.environ.get("STUB_VLLM_FAIL") == "1":
    print("stub vllm: simulated startup failure", file=sys.stderr, flush=True)
    sys.exit(7)
if os.environ.get("STUB_IGNORE_TERM") == "1":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def opt(name):
    return args[args.index(name) + 1] if name in args else None


host, port = opt("--host"), int(opt("--port"))
kv = json.loads(opt("--kv-transfer-config") or "null")
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
print(f"stub child pid={child.pid}", flush=True)
print("INFO non-default args: {stub}", flush=True)
print("INFO Using V2 Model Runner", flush=True)
# vllm/platforms/cuda.py:446 logs an AttentionBackendEnum member (a plain Enum, no __str__)
print("INFO Using AttentionBackendEnum.FLASH_ATTN backend.", flush=True)


class H(http.server.BaseHTTPRequestHandler):
    def _send(self, code, body=b"", ctype="text/plain"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200)
        elif self.path.startswith("/server_info"):
            self._send(200, json.dumps({"stub": True, "argv": args}).encode(), "application/json")
        elif self.path == "/query":
            body = {"0": {"engine_id": "stub-engine", "worker_addr": {"0": {"0": "tcp://127.0.0.1:1"}}}}
            self._send(200, json.dumps(body).encode(), "application/json")
        else:
            self._send(404)

    def log_message(self, *a):
        pass


time.sleep(float(os.environ.get("STUB_VLLM_READY_DELAY", "0")))
if kv and kv.get("kv_role") == "kv_producer":
    b = http.server.ThreadingHTTPServer(("127.0.0.1", int(os.environ["VLLM_MOONCAKE_BOOTSTRAP_PORT"])), H)
    threading.Thread(target=b.serve_forever, daemon=True).start()
http.server.ThreadingHTTPServer((host, port), H).serve_forever()
'''

STUB_NVIDIA_SMI = """#!/bin/sh
case "$*" in
  *--query-gpu=index*) printf '0\\n1\\n' ;;
  *--query-compute-apps*) : ;;
  *) echo "stub nvidia-smi: $*" ;;
esac
"""

# Deliberately prints WITHOUT flush: readiness is only visible if the launcher sets
# PYTHONUNBUFFERED, as serve_pd.sh must for the real proxy.
STUB_PROXY = """import sys, time
print("Got 1 prefill clients and 1 decode clients.")
print("All prefiller instances are ready.")
time.sleep(600)
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie still answers signal 0; ask ps for its state.
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(out.stdout.strip()) and not out.stdout.strip().startswith("Z")


def set_var(text: str, name: str, value: str) -> str:
    pat = re.compile(rf"^{name}=.*$", re.M)
    assert pat.search(text), f"{name} not found in common.env"
    return pat.sub(lambda _m: f'{name}="{value}"', text, count=1)


class Sandbox:
    def __init__(self, tmp: pathlib.Path):
        self.tmp = tmp
        self.bin = tmp / "bin"
        self.mods = tmp / "stubmods"
        self.hub = tmp / "hub"
        self.runs = tmp / "runs"
        self.bin.mkdir()
        (self.mods / "mooncake").mkdir(parents=True)
        (self.mods / "mooncake" / "__init__.py").write_text("")
        (self.mods / "mooncake" / "engine.py").write_text("")
        for m in ("httpx", "fastapi", "uvicorn"):
            (self.mods / f"{m}.py").write_text("")
        for name, body in (("vllm", STUB_VLLM), ("nvidia-smi", STUB_NVIDIA_SMI)):
            f = self.bin / name
            f.write_text(body)
            f.chmod(0o755)
        self.proxy = tmp / "stub_proxy.py"
        self.proxy.write_text(STUB_PROXY)
        for repo, sha in (("Qwen/Qwen3-8B", TARGET_SHA),
                          ("RedHatAI/Qwen3-8B-speculator.eagle3", DRAFT_SHA)):
            self.add_snapshot(repo, sha)
        self.ports = {k: free_port() for k in ("a", "b", "p", "d", "x", "boot")}
        self.values = {
            "RUN_ROOT": str(self.runs),
            "TARGET_REVISION": TARGET_SHA,
            "RUNNER_GENERATION": "default",
            "PROXY_SCRIPT": str(self.proxy),
            "PROXY_SCRIPT_SHA256": hashlib.sha256(self.proxy.read_bytes()).hexdigest(),
            "HF_HUB_CACHE_DIR": str(self.hub),
            "MOONCAKE_PROTOCOLS_ACKNOWLEDGED": "tcp",
            "REPLICA_A_PORT": str(self.ports["a"]),
            "REPLICA_B_PORT": str(self.ports["b"]),
            "PD_PREFILL_PORT": str(self.ports["p"]),
            "PD_DECODE_PORT": str(self.ports["d"]),
            "PD_PROXY_PORT": str(self.ports["x"]),
            "PD_BOOTSTRAP_PORT": str(self.ports["boot"]),
            "WORKER_READY_TIMEOUT_S": "30",
            "PROXY_READY_TIMEOUT_S": "20",
            "STOP_GRACE_S": "10",
        }
        self.common = tmp / "common.env"
        self.write_common()
        self.started: list[str] = []

    def add_snapshot(self, repo: str, sha: str) -> pathlib.Path:
        d = self.hub / ("models--" + repo.replace("/", "--")) / "snapshots" / sha
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"stub")
        (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ stub }}"}))
        return d

    def write_common(self, **override: str) -> None:
        text = (LAUNCH / "common.env").read_text()
        for k, v in {**self.values, **override}.items():
            text = set_var(text, k, v)
        self.common.write_text(text)

    def env(self, **extra: str) -> dict:
        e = dict(os.environ)
        for k in ("VLLM_USE_V2_MODEL_RUNNER", "MC_FORCE_TCP", "PYTORCH_CUDA_ALLOC_CONF",
                  "OPENAI_API_KEY", "PILOT_DRY_RUN", "HF_HUB_CACHE", "HF_HOME"):
            e.pop(k, None)
        e["PATH"] = f"{self.bin}{os.pathsep}{e['PATH']}"
        e["PYTHONPATH"] = str(self.mods)
        e["PILOT_COMMON_ENV"] = str(self.common)
        e.update(extra)
        return e

    def run(self, script: pathlib.Path, *args: str, timeout: int = 120, **extra: str):
        return subprocess.run([BASH, str(script), *args], capture_output=True, text=True,
                              timeout=timeout, env=self.env(**extra))

    def proc(self, run_id: str, name: str) -> dict:
        rec = {}
        for line in (self.runs / run_id / "procs" / f"{name}.proc").read_text().splitlines():
            k, _, v = line.partition("=")
            rec[k] = v
        return rec

    def argv(self, run_id: str, name: str) -> list[str]:
        return (self.runs / run_id / f"{name}.argv.txt").read_text().splitlines()

    def child_pid(self, run_id: str, name: str) -> int:
        log = (self.runs / run_id / f"{name}.log").read_text()
        return int(re.search(r"stub child pid=(\d+)", log).group(1))

    def cleanup(self) -> None:
        for run_id in self.started:
            pdir = self.runs / run_id / "procs"
            if not pdir.is_dir():
                continue
            self.run(LAUNCH / "stop_all.sh", run_id, "2")
            for f in pdir.glob("*.proc"):
                m = re.search(r"^pid=(\d+)$", f.read_text(), re.M)
                if m:
                    try:
                        os.killpg(int(m.group(1)), signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass


@pytest.fixture
def sb(tmp_path):
    s = Sandbox(tmp_path)
    yield s
    s.cleanup()


def flag_value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


# ------------------------------------------------------------------ static checks
SCRIPTS = sorted(LAUNCH.glob("*.sh")) + sorted(ENVDIR.glob("*.sh"))


def test_expected_files_exist():
    for rel in ("launch/common.env", "launch/serve_colocated.sh", "launch/serve_pd.sh",
                "launch/wait_ready.sh", "launch/stop_all.sh", "launch/README.md",
                "env/install.md", "env/collect_manifest.sh"):
        assert (ROOT / rel).is_file(), rel


@pytest.mark.parametrize("script", SCRIPTS + [LAUNCH / "common.env"], ids=lambda p: p.name)
def test_bash_syntax(script):
    r = subprocess.run([BASH, "-n", str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("script", [s for s in SCRIPTS if s.name != "_lib.sh"], ids=lambda p: p.name)
def test_strict_mode(script):
    assert re.search(r"^set -euo pipefail$", script.read_text(), re.M), script


def test_no_secrets_and_no_destructive_or_machine_commands():
    text = "\n".join(p.read_text() for p in SCRIPTS + [LAUNCH / "common.env"])
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    for word in ("rm ", "rmdir", "shutdown", "poweroff", "reboot", "halt", "pkill", "killall",
                 "pip install", "apt-get", "docker rm", "runpodctl", "vastai", "aws ", "gcloud "):
        assert not re.search(rf"(^|[\s;&|(]){re.escape(word)}", code), f"found {word!r}"
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}", text)
    assert not re.search(r"^(HF_TOKEN|OPENAI_API_KEY)=", (LAUNCH / "common.env").read_text(), re.M)


def _vllm_surface() -> tuple[set[str], set[str]]:
    """Flags and env vars the launch scripts hand to vllm or the proxy."""
    text = "\n".join((LAUNCH / n).read_text() for n in ("_lib.sh", "serve_colocated.sh", "serve_pd.sh"))
    code = "\n".join(line.split(" # ", 1)[0] for line in text.splitlines()
                     if not line.lstrip().startswith("#"))
    flags = set()
    for block in re.findall(r"PROC_CMD\+?=\((.*?)\)", code, re.S):
        flags |= set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]+)", block))
    envs = set()
    for block in re.findall(r"PROC_ENV\+?=\((.*?)\)", code, re.S):
        envs |= set(re.findall(r'"([A-Z][A-Z0-9_]+)=', block))
    envs |= set(re.findall(r'(?:PILOT_RUNNER_ENV|MC_EXTRA_ENV)="([A-Z][A-Z0-9_]+)=', code))
    return flags, envs


def test_every_flag_and_env_var_appears_in_the_interface_notes():
    notes = "\n".join(p.read_text() for p in INTERFACE.glob("*.md"))
    flags, envs = _vllm_surface()
    assert {"--speculative-config", "--kv-transfer-config", "--no-enable-chunked-prefill",
            "--prefill", "--decode"} <= flags, flags
    assert {"CUDA_VISIBLE_DEVICES", "VLLM_MOONCAKE_BOOTSTRAP_PORT", "MC_FORCE_TCP",
            "VLLM_USE_V2_MODEL_RUNNER"} <= envs, envs
    # PYTHONUNBUFFERED is a CPython variable for the proxy process, not a vLLM interface.
    missing = [f for f in sorted(flags) if f not in notes]
    missing += [e for e in sorted(envs - {"PYTHONUNBUFFERED"}) if e not in notes]
    assert not missing, f"not documented in interface/*.md: {missing}"


CITE = re.compile(
    r"(?P<path>(?:(?:vllm|docs|examples|tests|requirements|docker|\.buildkite)/[A-Za-z0-9_./-]+"
    r"|pyproject\.toml|setup\.py)):(?P<a>\d+)(?:-(?P<b>\d+))?"
    r"|(?<=[,;] ):(?P<c>\d+)(?:-(?P<d>\d+))?")


def test_citations_point_inside_the_pinned_checkout():
    src = os.environ.get("PILOT_VLLM_SRC")
    if not src or not pathlib.Path(src, "vllm", "envs.py").is_file():
        pytest.skip("PILOT_VLLM_SRC does not point at the pinned vLLM checkout")
    lengths: dict[str, int] = {}
    bad, total = [], 0
    files = SCRIPTS + [LAUNCH / "common.env", LAUNCH / "README.md", ENVDIR / "install.md"]
    for f in files:
        for n, line in enumerate(f.read_text().splitlines(), 1):
            last = None
            for m in CITE.finditer(line):
                if m.group("path"):
                    last = m.group("path").rstrip(".")
                    lo, hi = int(m.group("a")), int(m.group("b") or m.group("a"))
                elif last:
                    lo, hi = int(m.group("c")), int(m.group("d") or m.group("c"))
                else:
                    continue
                total += 1
                target = pathlib.Path(src, last)
                if last not in lengths:
                    lengths[last] = (len(target.read_text(errors="replace").splitlines())
                                     if target.is_file() else -1)
                if lengths[last] < 0 or not (1 <= lo <= hi <= lengths[last]):
                    bad.append(f"{f.name}:{n}: {last}:{lo}-{hi} (file has {lengths[last]} lines)")
    assert total > 100, total
    assert not bad, "\n".join(bad)


# ------------------------------------------------------------------ refusals
def test_pristine_common_env_refuses_to_launch(sb):
    text = set_var((LAUNCH / "common.env").read_text(), "RUN_ROOT", str(sb.runs))
    sb.common.write_text(text)
    r = sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", str(sb.ports["a"]), "refuse")
    assert r.returncode == 3, r.stderr
    assert "TODO(GATE-A) unresolved: TARGET_REVISION" in r.stderr
    assert not (sb.runs / "refuse").exists()

    sb.common.write_text(set_var(text, "TARGET_REVISION", TARGET_SHA))
    r = sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", str(sb.ports["a"]), "refuse")
    assert r.returncode == 3 and "RUNNER_GENERATION is undecided" in r.stderr
    assert not (sb.runs / "refuse").exists()


def test_usage_errors(sb):
    assert sb.run(LAUNCH / "serve_colocated.sh").returncode == 2
    assert sb.run(LAUNCH / "serve_colocated.sh", "M2", "0", "8001", "x").returncode == 2
    assert sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", "8001", "../x").returncode == 2
    r = sb.run(LAUNCH / "serve_pd.sh", "M2", "pd-noproto")  # protocol argument missing
    assert r.returncode == 2
    assert sb.run(LAUNCH / "serve_pd.sh", "M3", "tcp", "x").returncode == 2
    assert not sb.runs.exists() or not any(sb.runs.iterdir())


def test_pd_protocol_must_be_acknowledged_and_have_a_recipe(sb):
    sb.write_common(MOONCAKE_PROTOCOLS_ACKNOWLEDGED="")
    r = sb.run(LAUNCH / "serve_pd.sh", "M2", "tcp", "pd-unack")
    assert r.returncode == 3 and "MOONCAKE_PROTOCOLS_ACKNOWLEDGED" in r.stderr
    sb.write_common(MOONCAKE_PROTOCOLS_ACKNOWLEDGED="tcp nvlink_intra")
    r = sb.run(LAUNCH / "serve_pd.sh", "M2", "nvlink_intra", "pd-norecipe")
    assert r.returncode == 3 and "no launch recipe" in r.stderr
    assert not sb.runs.exists() or not any(sb.runs.iterdir())


def test_pd_environment_guards(sb):
    r = sb.run(LAUNCH / "serve_pd.sh", "M2", "tcp", "pd-alloc",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    assert r.returncode == 1 and "expandable_segments" in r.stderr
    r = sb.run(LAUNCH / "serve_pd.sh", "M2", "tcp", "pd-mcforce", MC_FORCE_TCP="1")
    assert r.returncode == 1 and "MC_FORCE_TCP" in r.stderr
    sb.write_common(PROXY_SCRIPT_SHA256="0" * 64)
    r = sb.run(LAUNCH / "serve_pd.sh", "M2", "tcp", "pd-sha")
    assert r.returncode == 1 and "sha256" in r.stderr
    assert not sb.runs.exists() or not any(sb.runs.iterdir())


def test_missing_snapshot_refuses_unless_download_is_allowed(sb):
    sb.write_common(TARGET_REVISION="b" * 40)
    r = sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", str(sb.ports["a"]), "nosnap")
    assert r.returncode == 1 and "not in the Hugging Face cache" in r.stderr
    assert not (sb.runs / "nosnap").exists(), "a refused launch must leave no run directory"

    sb.write_common(TARGET_REVISION="b" * 40, ALLOW_MODEL_DOWNLOAD="1")
    sb.started.append("allowdl")
    r = sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", str(sb.ports["a"]), "allowdl")
    assert r.returncode == 0, r.stderr
    assert "WILL DOWNLOAD" in r.stderr
    assert "WILL DOWNLOAD" in (sb.runs / "allowdl" / "replica-gpu0.notices.txt").read_text()


def test_busy_port_refuses(sb):
    with socket.socket() as s:
        s.bind(("127.0.0.1", sb.ports["a"]))
        s.listen(1)
        r = sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", str(sb.ports["a"]), "busy")
    assert r.returncode == 1 and "already accepts connections" in r.stderr
    assert not (sb.runs / "busy").exists(), "a refused launch must leave no run directory"


def test_runner_default_conflicts_with_inherited_variable(sb):
    r = sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", str(sb.ports["a"]), "runner",
               VLLM_USE_V2_MODEL_RUNNER="0")
    assert r.returncode == 1 and "VLLM_USE_V2_MODEL_RUNNER is already set" in r.stderr


# ------------------------------------------------------------------ composition (dry run)
def test_dry_run_composes_the_five_configurations(sb):
    for cfg in ("B0", "M1", "M3"):
        r = sb.run(LAUNCH / "serve_colocated.sh", cfg, "0", str(sb.ports["a"]), f"dry-{cfg}",
                   PILOT_DRY_RUN="1")
        assert r.returncode == 0, r.stderr
        assert not list((sb.runs / f"dry-{cfg}" / "procs").glob("*.proc"))
    for cfg in ("M2", "M4"):
        r = sb.run(LAUNCH / "serve_pd.sh", cfg, "tcp", f"dry-{cfg}", PILOT_DRY_RUN="1")
        assert r.returncode == 0, r.stderr

    b0, m1, m3 = (sb.argv(f"dry-{c}", "replica-gpu0") for c in ("B0", "M1", "M3"))
    assert b0[1:3] == ["serve", "Qwen/Qwen3-8B"]
    assert "--no-enable-chunked-prefill" in b0 and "--enable-chunked-prefill" not in b0
    assert flag_value(b0, "--max-num-batched-tokens") == "8192"
    assert "--enable-chunked-prefill" in m1 and "--no-enable-chunked-prefill" not in m1
    assert flag_value(m1, "--max-num-batched-tokens") == "2048"
    for a in (b0, m1):
        assert "--speculative-config" not in a and "--per-request-spec-decode-metrics" not in a
        assert "--kv-transfer-config" not in a
    # Everything M3 adds to M1 is the speculation pair of flags.
    assert m3[: len(m1)] == m1
    assert m3[len(m1):][0::2] == ["--speculative-config", "--per-request-spec-decode-metrics"]
    spec = json.loads(flag_value(m3, "--speculative-config"))
    assert spec == {"method": "eagle3", "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
                    "revision": DRAFT_SHA, "num_speculative_tokens": 3,
                    "draft_tensor_parallel_size": 1}
    for a in (b0, m1, m3):
        assert flag_value(a, "--revision") == TARGET_SHA == flag_value(a, "--tokenizer-revision")
        assert flag_value(a, "--max-model-len") == "8192"
        assert flag_value(a, "--host") == "127.0.0.1"
        assert "--no-enable-prefix-caching" in a
        assert json.loads(flag_value(a, "--default-chat-template-kwargs")) == {"enable_thinking": False}

    for cfg in ("M2", "M4"):
        p, d, x = (sb.argv(f"dry-{cfg}", n) for n in ("prefill", "decode", "proxy"))
        kp = json.loads(flag_value(p, "--kv-transfer-config"))
        kd = json.loads(flag_value(d, "--kv-transfer-config"))
        assert kp == {"kv_connector": "MooncakeConnector", "kv_role": "kv_producer",
                      "kv_connector_extra_config": {"mooncake_protocol": "tcp"}}
        assert kd == {"kv_connector": "MooncakeConnector", "kv_role": "kv_consumer",
                      "kv_load_failure_policy": "fail",
                      "kv_connector_extra_config": {"mooncake_protocol": "tcp"}}

        def strip(a):  # drop the two things that must differ between P and D
            a = list(a)
            for flag in ("--port", "--kv-transfer-config"):
                i = a.index(flag)
                del a[i:i + 2]
            return a

        assert strip(p) == strip(d), "P and D must be identical apart from port and kv config"
        assert ("--speculative-config" in p) == (cfg == "M4")
        if cfg == "M4":
            assert flag_value(p, "--speculative-config") == flag_value(d, "--speculative-config")
            assert json.loads(flag_value(p, "--speculative-config"))["num_speculative_tokens"] == 3
        assert x[1] == str(sb.proxy)
        assert x[2:] == ["--host", "127.0.0.1", "--port", str(sb.ports["x"]),
                         "--prefill", f"http://127.0.0.1:{sb.ports['p']}", str(sb.ports["boot"]),
                         "--decode", f"http://127.0.0.1:{sb.ports['d']}"]
        penv = (sb.runs / f"dry-{cfg}" / "prefill.env").read_text()
        denv = (sb.runs / f"dry-{cfg}" / "decode.env").read_text()
        assert "CUDA_VISIBLE_DEVICES=0\n" in penv and "CUDA_VISIBLE_DEVICES=1\n" in denv
        assert f"VLLM_MOONCAKE_BOOTSTRAP_PORT={sb.ports['boot']}\n" in penv
        assert "VLLM_MOONCAKE_BOOTSTRAP_PORT" not in denv
        assert "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=30\n" in penv + denv
        assert "MC_FORCE_TCP" not in penv  # no RDMA device visible here, not requested


def test_dry_run_with_unresolved_items_is_marked_not_launchable(sb):
    text = set_var((LAUNCH / "common.env").read_text(), "RUN_ROOT", str(sb.runs))
    sb.common.write_text(text)
    r = sb.run(LAUNCH / "serve_pd.sh", "M4", "tcp", "dry-todo", PILOT_DRY_RUN="1")
    assert r.returncode == 0, r.stderr
    rec = (sb.runs / "dry-todo" / "prefill.cmd.sh").read_text()
    assert "NOT LAUNCHABLE" in rec and "TODO_GATE_A_FREEZE_TARGET_REVISION" in rec
    assert r.stderr.count("TODO(GATE-A) unresolved") >= 4  # revision, runner, protocol, proxy


# ------------------------------------------------------------------ real start against stubs
def test_colocated_two_replicas_start_wait_stop(sb):
    decoy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    try:
        sb.started.append("m3")
        for gpu, key in (("0", "a"), ("1", "b")):
            r = sb.run(LAUNCH / "serve_colocated.sh", "M3", gpu, str(sb.ports[key]), "m3",
                       HF_TOKEN="hf_thisIsASecretValueThatMustNotLeak",
                       DEPLOY_PRIVATE_KEY="-----BEGIN PRIVATE KEY-----\nSECONDLINEOFKEY=\nthirdline",
                       PLAIN_NAME_WITH_KEY="sk-abcdefghijklmnopqrstuvwxyz012345",
                       PIP_INDEX_URL="https://alice:hunter2pw@pypi.example.org/simple",
                       HARMLESS_MULTILINE="one\ntwo")
            assert r.returncode == 0, r.stderr
        run = sb.runs / "m3"
        for name in ("replica-gpu0", "replica-gpu1"):
            for suffix in ("cmd.sh", "argv.txt", "env", "log", "notices.txt"):
                assert (run / f"{name}.{suffix}").is_file()
        envdump = (run / "replica-gpu1.env").read_text()
        assert "CUDA_VISIBLE_DEVICES=1\n" in envdump
        assert "hf_thisIsASecretValueThatMustNotLeak" not in envdump
        assert "HF_TOKEN=<redacted" in envdump
        for leaked in ("SECONDLINEOFKEY", "thirdline", "sk-abcdefghijklmnop", "hunter2pw"):
            assert leaked not in envdump, leaked
        assert "PIP_INDEX_URL=https://<redacted>@pypi.example.org/simple\n" in envdump
        assert "HARMLESS_MULTILINE=one\\ntwo\n" in envdump
        assert "VLLM_USE_V2_MODEL_RUNNER" not in envdump  # RUNNER_GENERATION=default

        r = sb.run(LAUNCH / "wait_ready.sh", "m3", "30")
        assert r.returncode == 0, r.stderr
        rb = (run / "replica-gpu0.readback.txt").read_text()
        assert "SEEN      [vllm/v1/worker/gpu_worker.py:517-518" in rb
        assert "NOT SEEN  [vllm/config/scheduler.py:306-310" in rb  # the stub never logs it
        # the forced-backend line as the pin formats it (Enum repr), review finding fidelity P2-1
        assert "SEEN      [vllm/platforms/cuda.py:446" in rb and "AttentionBackendEnum.FLASH_ATTN" in rb
        assert json.loads((run / "replica-gpu0.server_info.json").read_text())["stub"] is True

        # a second launch under the same name must not overwrite anything
        before = (run / "replica-gpu0.cmd.sh").read_text()
        r = sb.run(LAUNCH / "serve_colocated.sh", "M3", "0", str(free_port()), "m3")
        assert r.returncode == 1 and "already launched" in r.stderr
        assert (run / "replica-gpu0.cmd.sh").read_text() == before
        # and a different configuration cannot share the run directory
        r = sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", str(free_port()), "m3", "other")
        assert r.returncode == 1 and "already holds configuration" in r.stderr

        pids = [int(sb.proc("m3", n)["pid"]) for n in ("replica-gpu0", "replica-gpu1")]
        kids = [sb.child_pid("m3", n) for n in ("replica-gpu0", "replica-gpu1")]
        assert all(alive(p) for p in pids + kids)

        r = sb.run(LAUNCH / "stop_all.sh", "m3", "10")
        assert r.returncode == 0, r.stderr
        deadline = time.time() + 5
        while time.time() < deadline and any(alive(p) for p in pids + kids):
            time.sleep(0.1)
        assert not any(alive(p) for p in pids + kids), "launched processes and children must be gone"
        assert decoy.poll() is None, "a process the scripts did not start must not be touched"
        assert (run / "procs" / "replica-gpu0.stopped").is_file()
        assert (run / "replica-gpu0.log").is_file(), "stop_all must not delete logs"
        # idempotent
        r = sb.run(LAUNCH / "stop_all.sh", "m3", "2")
        assert r.returncode == 0 and "already exited" in r.stderr
    finally:
        decoy.kill()
        decoy.wait()


def test_worker_that_dies_is_reported(sb):
    sb.started.append("dies")
    r = sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", str(sb.ports["a"]), "dies",
               STUB_VLLM_FAIL="1")
    assert r.returncode == 1
    assert "failed to start" in r.stderr and "simulated startup failure" in r.stderr


def test_wait_ready_times_out_and_fails_when_not_ready(sb):
    sb.started.append("slow")
    r = sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", str(sb.ports["a"]), "slow",
               STUB_VLLM_READY_DELAY="60")
    assert r.returncode == 0, r.stderr
    r = sb.run(LAUNCH / "wait_ready.sh", "slow", "3")
    assert r.returncode == 1 and "not ready after 3s" in r.stderr
    assert not (sb.runs / "slow" / "ready.txt").exists()


def test_stop_escalates_to_sigkill_only_for_verified_pids(sb):
    sb.started.append("stubborn")
    r = sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", str(sb.ports["a"]), "stubborn",
               STUB_IGNORE_TERM="1")
    assert r.returncode == 0, r.stderr
    assert sb.run(LAUNCH / "wait_ready.sh", "stubborn", "30").returncode == 0
    pid = int(sb.proc("stubborn", "replica-gpu0")["pid"])
    r = sb.run(LAUNCH / "stop_all.sh", "stubborn", "2")
    assert r.returncode == 0, r.stderr
    assert "SIGKILL" in r.stderr
    deadline = time.time() + 5
    while time.time() < deadline and alive(pid):
        time.sleep(0.1)
    assert not alive(pid)
    assert "result=killed" in (sb.runs / "stubborn" / "procs" / "replica-gpu0.stopped").read_text()


def test_stop_refuses_a_pid_whose_token_does_not_match(sb):
    sb.started.append("forged")
    r = sb.run(LAUNCH / "serve_colocated.sh", "M1", "0", str(sb.ports["a"]), "forged")
    assert r.returncode == 0, r.stderr
    procfile = sb.runs / "forged" / "procs" / "replica-gpu0.proc"
    original = procfile.read_text()
    pid = int(sb.proc("forged", "replica-gpu0")["pid"])
    procfile.write_text(re.sub(r"^token=.*$", "token=pilot.not-the-real-token", original, flags=re.M))
    r = sb.run(LAUNCH / "stop_all.sh", "forged", "2")
    assert r.returncode == 1 and "NOT signalled" in r.stderr
    assert alive(pid), "an unverified pid must be left alone"
    procfile.write_text(original)
    assert sb.run(LAUNCH / "stop_all.sh", "forged", "5").returncode == 0


def test_pd_m4_start_wait_stop(sb):
    sb.started.append("m4")
    r = sb.run(LAUNCH / "serve_pd.sh", "M4", "tcp", "m4")
    assert r.returncode == 0, r.stderr
    run = sb.runs / "m4"
    assert {p.stem for p in (run / "procs").glob("*.proc")} == {"prefill", "decode", "proxy"}
    dep = (run / "deployment.txt").read_text()
    assert "config=M4\n" in dep and "mooncake_protocol_configured=tcp\n" in dep
    assert json.loads((run / "prefill.bootstrap_query.json").read_text())["0"]["engine_id"] == "stub-engine"
    assert "All prefiller instances are ready." in (run / "proxy.log").read_text()
    assert "PYTHONUNBUFFERED=1\n" in (run / "proxy.env").read_text()
    assert (run / "ready.txt").is_file()
    assert "TODO(GATE-A) effective transport" in (run / "decode.readback.txt").read_text()
    pids = [int(sb.proc("m4", n)["pid"]) for n in ("prefill", "decode", "proxy")]
    assert all(alive(p) for p in pids)

    r = sb.run(LAUNCH / "stop_all.sh", "m4", "10")
    assert r.returncode == 0, r.stderr
    order = [line.split()[1].rstrip(":") for line in (run / "stop.log").read_text().splitlines()
             if "SIGTERM to verified" in line]
    assert order[0] == "proxy" and set(order) == {"proxy", "prefill", "decode"}
    deadline = time.time() + 5
    while time.time() < deadline and any(alive(p) for p in pids):
        time.sleep(0.1)
    assert not any(alive(p) for p in pids)


def test_pd_reports_incomplete_deployment_when_a_worker_dies(sb):
    sb.started.append("pdfail")
    r = sb.run(LAUNCH / "serve_pd.sh", "M2", "tcp", "pdfail", STUB_VLLM_FAIL="1")
    assert r.returncode == 1
    assert "failed to start" in r.stderr
    assert not (sb.runs / "pdfail" / "procs" / "proxy.proc").exists()


# ------------------------------------------------------------------ manifest
def test_collect_manifest_without_gpu(sb):
    sb.started.append("mf")
    assert sb.run(LAUNCH / "serve_colocated.sh", "M3", "0", str(sb.ports["a"]), "mf",
                  PILOT_DRY_RUN="1").returncode == 0
    out = sb.tmp / "manifest"
    r = sb.run(ENVDIR / "collect_manifest.sh", "--out", str(out), "--run-dir", str(sb.runs / "mf"),
               HF_TOKEN="hf_thisIsASecretValueThatMustNotLeak", PILOT_CONTAINER_IMAGE="example@sha256:00")
    assert r.returncode == 0, r.stderr
    for name in ("manifest.txt", "commands.tsv", "summary.txt", "SHA256SUMS", "vllm_pin_check.txt",
                 "hf_cache_target.txt", "hf_cache_draft.txt", "python_packages.txt",
                 "container_image.txt", "limits_ulimit.txt", "rdma_sysfs.txt",
                 "environment_filtered.txt", "pilot_scripts.sha256", "common.env.snapshot",
                 "runs/mf/replica-gpu0.cmd.sh", "runs/mf/replica-gpu0.argv.txt"):
        assert (out / name).is_file(), name
    blob = "\n".join(p.read_text(errors="replace") for p in out.rglob("*") if p.is_file())
    assert "hf_thisIsASecretValueThatMustNotLeak" not in blob
    target = json.loads((out / "hf_cache_target.txt").read_text().split("\n", 1)[1])
    assert target["verdict"] == "PINNED_SNAPSHOT_PRESENT"
    snap = target["snapshots"][TARGET_SHA]
    assert snap["chat_template_in_tokenizer_config_sha256"] == hashlib.sha256(b"{{ stub }}").hexdigest()
    assert snap["files"]["tokenizer_config.json"]["sha256"]
    draft = json.loads((out / "hf_cache_draft.txt").read_text().split("\n", 1)[1])
    assert draft["verdict"] == "PINNED_SNAPSHOT_PRESENT" and DRAFT_SHA in draft["snapshots"]
    rows = (out / "commands.tsv").read_text().splitlines()
    assert rows[0] == "utc\tname\texit\tcommand" and len(rows) > 40
    assert any("\tgpu_topo_p2p_r\t" in row and "nvidia-smi topo -p2p r" in row for row in rows)
    assert "example@sha256:00" in (out / "container_image.txt").read_text()
    assert "status=records an environment only" in (out / "manifest.txt").read_text()
    # refuses to overwrite an existing manifest directory
    r = sb.run(ENVDIR / "collect_manifest.sh", "--out", str(out))
    assert r.returncode == 1 and "already exists" in r.stderr
