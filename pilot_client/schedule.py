"""Deterministic arrival schedules over a fixed arrival window.

A schedule is a JSONL file, one request per line, in arrival order:

    {"arrival_s": 0.412345, "class": "prefill_heavy", "index": 0,
     "max_tokens": 64, "prompt_id": "p7k-0000", "request_id": "r000000"}

plus a sidecar ``<file>.meta.json`` (inputs and the sha256 of the JSONL) and
``<file>.sha256``. The same seed and inputs give a byte-identical JSONL.

Differences from the pinned native benchmark, on purpose:
  * arrivals are sampled over a fixed window [0, T) and are NOT rescaled to
    end at N/rate (the native tool rescales: vllm/benchmarks/serve.py:484-497);
  * the generator is self-contained and seeded (the native tool draws from
    np.random.gamma: vllm/benchmarks/serve.py:474-479).
The gamma parameterisation is the same: shape = 1/CV^2, scale = CV^2/rate,
i.e. native ``burstiness`` = 1/CV^2.

Reproducibility scope: the only stdlib randomness used is
``random.Random.random()`` (Mersenne Twister, reproducible by documentation);
the transforms use math.log/sqrt/cos. Arrival times are rounded to 1e-6 s.
On one platform the output is byte-identical. Across platforms a last-ulp
libm difference could in principle flip a rounding, so the schedule file and
its sha256 are the artefact to carry to the GPU host, not the seed alone.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any

from . import __version__
from .util import (
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_bytes_atomic,
    write_json,
    write_jsonl_bytes,
)

ROUND_DIGITS = 6
PROCESSES = ("poisson", "gamma")


def _stream(seed: int, name: str) -> random.Random:
    """Independent, named RNG stream derived from the integer seed."""
    digest = hashlib.sha256(f"pilot-schedule:{int(seed)}:{name}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _u(rng: random.Random) -> float:
    """Uniform on (0, 1), never 0."""
    while True:
        u = rng.random()
        if u > 0.0:
            return u


def _normal(rng: random.Random) -> float:
    return math.sqrt(-2.0 * math.log(_u(rng))) * math.cos(2.0 * math.pi * _u(rng))


def _gamma(rng: random.Random, shape: float, scale: float) -> float:
    """Marsaglia-Tsang (2000). Mean shape*scale, variance shape*scale^2."""
    if shape < 1.0:
        # Boost: Gamma(k) = Gamma(k+1) * U^(1/k)
        return _gamma(rng, shape + 1.0, scale) * (_u(rng) ** (1.0 / shape))
    d = shape - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        x = _normal(rng)
        v = 1.0 + c * x
        if v <= 0.0:
            continue
        v = v * v * v
        u = _u(rng)
        if math.log(u) < 0.5 * x * x + d - d * v + d * math.log(v):
            return d * v * scale


def interarrival(rng: random.Random, rate: float, process: str, cv2: float) -> float:
    if process == "poisson":
        return -math.log(_u(rng)) / rate
    if process == "gamma":
        return _gamma(rng, 1.0 / cv2, cv2 / rate)
    raise ValueError(f"unknown process {process!r}; expected one of {PROCESSES}")


def generate_arrivals(
    rate: float, window_s: float, process: str, cv2: float, seed: int
) -> list[float]:
    """Arrival offsets in [0, window_s), ascending, rounded to 1e-6 s."""
    if not (rate > 0 and math.isfinite(rate)):
        raise ValueError(f"rate must be positive and finite, got {rate}")
    if not (window_s > 0 and math.isfinite(window_s)):
        raise ValueError(f"window_s must be positive and finite, got {window_s}")
    if process not in PROCESSES:
        raise ValueError(f"unknown process {process!r}; expected one of {PROCESSES}")
    if process == "poisson" and cv2 != 1.0:
        raise ValueError("poisson has CV^2 = 1; use process='gamma' for other CV^2")
    if not (cv2 > 0 and math.isfinite(cv2)):
        raise ValueError(f"cv2 must be positive and finite, got {cv2}")
    rng = _stream(seed, "arrival")
    out: list[float] = []
    t = 0.0
    while True:
        t += interarrival(rng, rate, process, cv2)
        a = round(t, ROUND_DIGITS)
        if a >= window_s:
            break
        out.append(a)
    return out


def _validate_classes(classes: dict[str, dict]) -> list[tuple[str, float, str, int]]:
    if not classes:
        raise ValueError("at least one class is required")
    out = []
    for name in sorted(classes):
        spec = classes[name]
        w = float(spec.get("weight", 1.0))
        if not (w > 0 and math.isfinite(w)):
            raise ValueError(f"class {name!r}: weight must be positive")
        if "max_tokens" not in spec:
            raise ValueError(f"class {name!r}: max_tokens is required")
        mt = int(spec["max_tokens"])
        if mt < 1:
            raise ValueError(f"class {name!r}: max_tokens must be >= 1")
        out.append((name, w, str(spec.get("prompt_class", name)), mt))
    return out


def build_schedule(
    *,
    rate: float,
    window_s: float,
    seed: int,
    classes: dict[str, dict],
    prompts_by_class: dict[str, list[str]],
    process: str = "poisson",
    cv2: float = 1.0,
    allow_prompt_reuse: bool = False,
    id_prefix: str = "r",
) -> tuple[list[dict], dict]:
    """Return (rows, meta). Rows are in arrival order.

    classes: {name: {"weight": w, "prompt_class": pc, "max_tokens": n}}.
    prompts_by_class: {prompt_class: [prompt_id, ...]} in a fixed order.
    Every request gets its own prompt unless allow_prompt_reuse is set, in
    which case reuse is recorded per row and counted in the meta.
    """
    spec = _validate_classes(classes)
    arrivals = generate_arrivals(rate, window_s, process, cv2, seed)
    rng_class = _stream(seed, "class")
    total_w = sum(w for _, w, _, _ in spec)
    cursor = {pc: 0 for _, _, pc, _ in spec}
    rows: list[dict] = []
    reused = 0
    per_class: dict[str, int] = {name: 0 for name, _, _, _ in spec}
    for i, a in enumerate(arrivals):
        x = rng_class.random() * total_w
        acc = 0.0
        chosen = spec[-1]
        for item in spec:
            acc += item[1]
            if x < acc:
                chosen = item
                break
        name, _, pc, max_tokens = chosen
        pool = prompts_by_class.get(pc)
        if not pool:
            raise ValueError(f"no prompts for prompt_class {pc!r} (class {name!r})")
        k = cursor[pc]
        row: dict[str, Any] = {
            "index": i,
            "request_id": f"{id_prefix}{i:06d}",
            "arrival_s": a,
            "class": name,
            "max_tokens": max_tokens,
        }
        if k >= len(pool):
            if not allow_prompt_reuse:
                raise ValueError(
                    f"prompt_class {pc!r} has {len(pool)} prompts but the schedule "
                    f"needs more (request index {i}). Build more prompts, lower "
                    f"rate*T, or pass allow_prompt_reuse (breaks the cold/"
                    f"no-shared-prefix assumption)."
                )
            row["prompt_reused"] = True
            reused += 1
        row["prompt_id"] = pool[k % len(pool)]
        cursor[pc] = k + 1
        per_class[name] += 1
        rows.append(row)
    meta = {
        "generator": f"pilot_client.schedule {__version__}",
        "rate": rate,
        "window_s": window_s,
        "process": process,
        "cv2": cv2,
        "seed": seed,
        "classes": {
            n: {"weight": w, "prompt_class": pc, "max_tokens": mt}
            for n, w, pc, mt in spec
        },
        "allow_prompt_reuse": allow_prompt_reuse,
        "id_prefix": id_prefix,
        "n_requests": len(rows),
        "n_per_class": per_class,
        "n_prompt_reused": reused,
        "realized_rate": len(rows) / window_s,
        "round_digits": ROUND_DIGITS,
    }
    return rows, meta


def schedule_bytes(rows: list[dict]) -> bytes:
    return write_jsonl_bytes(rows)


def write_schedule(path: str, rows: list[dict], meta: dict) -> str:
    """Write JSONL + sidecars; return the sha256 of the JSONL bytes."""
    data = schedule_bytes(rows)
    digest = sha256_bytes(data)
    write_bytes_atomic(path, data)
    write_bytes_atomic(path + ".sha256", (digest + "\n").encode("ascii"))
    write_json(path + ".meta.json", dict(meta, sha256=digest))
    return digest


def load_schedule(path: str, expect_sha256: str | None = None) -> tuple[list[dict], str]:
    """Load a schedule and verify its hash and basic invariants."""
    digest = sha256_file(path)
    if expect_sha256 is not None and digest != expect_sha256:
        raise ValueError(
            f"schedule hash mismatch for {path}: file {digest}, expected {expect_sha256}"
        )
    rows = read_jsonl(path)
    seen: set[str] = set()
    prev = -1.0
    for i, r in enumerate(rows):
        for key in ("request_id", "arrival_s", "class", "prompt_id", "max_tokens"):
            if key not in r:
                raise ValueError(f"{path}: row {i} lacks {key!r}")
        if r["request_id"] in seen:
            raise ValueError(f"{path}: duplicate request_id {r['request_id']!r}")
        seen.add(r["request_id"])
        if r["arrival_s"] < prev:
            raise ValueError(f"{path}: arrivals not sorted at row {i}")
        prev = r["arrival_s"]
    return rows, digest


def load_schedule_meta(path: str) -> dict | None:
    try:
        return read_json(path + ".meta.json")
    except FileNotFoundError:
        return None


def prompts_by_class_from_rows(prompt_rows: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in prompt_rows:
        out.setdefault(r["class"], []).append(r["prompt_id"])
    return out
