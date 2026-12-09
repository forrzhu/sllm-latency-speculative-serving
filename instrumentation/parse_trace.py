#!/usr/bin/env python3
"""Join PILOT_TRACE lines from prefill (P) and decode (D) worker logs into
per-request JSONL records.

Input: log files written by vLLM workers that were started with
VLLM_PILOT_TRACE=1 after applying instrumentation/gate_trace.patch.
Output: one "registration" record, then one "request" record per transfer id
(or per request id when a request carried no kv_transfer_params).

Standard library only. Runs on Python 3.11+.

Status: tested locally against synthetic log lines only. The patch that emits
these lines has been syntax-checked and has never run; no line of real trace
output has been parsed by this file. See instrumentation/README.md.

Usage:
    python3 parse_trace.py --prefill prefill.log --decode decode.log --out pd.jsonl
    python3 parse_trace.py --log m3_replica0.log --out m3.jsonl   # colocated cell
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
import sys
from collections import defaultdict
from typing import Any, Iterable

PREFIX = "PILOT_TRACE "
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_DECODER = json.JSONDecoder()

# Native (unpatched) lines at the pin that the parser also reads when present.
#   mooncake_connector.py:2404-2405  logger.error("pulling kv_caches for %s failed: %s", failed, reason)
#   mooncake_connector.py:1208-1210  "The Mooncake Transfer Engine is using %s as its protocol."
#   vllm/v1/worker/gpu_worker.py:517-518  "Using V2 Model Runner"
_NATIVE_RECV_FAILED = re.compile(r"pulling kv_caches for (\[.*?\]) failed: (.*)$")
_NATIVE_PROTOCOL = re.compile(r"The Mooncake Transfer Engine is using (\S+) as its protocol\.")
_NATIVE_V2 = "Using V2 Model Runner"

# Flags that mean "do not score this request as successful state reuse".
CRITICAL_FLAGS = frozenset(
    {
        "recompute_after_claimed_success",
        "recompute_after_failed_load",
        "load_failed",
        "transfer_failed",
        "no_import_event",
        "no_transfer_plan",
        "bytes_zero",
        "bytes_inconsistent",
        "block_count_mismatch",
        "prompt_token_mismatch",
        "draft_layers_missing_on_p",
        "draft_layers_missing_on_d",
        "draft_layers_absent",
        "draft_bytes_zero",
        "draft_class_unknown",
        "no_draft_step_on_d",
        "replay_tokens_nonzero",
    }
)


# --------------------------------------------------------------------------
# Line level
# --------------------------------------------------------------------------


def parse_line(line: str) -> tuple[str, Any]:
    """Classify one log line.

    Returns ("trace", event_dict), ("malformed", text), ("native", (kind, value))
    or ("other", None). A line that carries the prefix but no parseable JSON
    object is "malformed": it is counted, never silently dropped.
    """
    idx = line.find(PREFIX)
    if idx < 0:
        m = _NATIVE_RECV_FAILED.search(line)
        if m:
            try:
                req_ids = list(ast.literal_eval(m.group(1)))
            except (ValueError, SyntaxError):
                req_ids = []
            return "native", ("recv_failed", (req_ids, _ANSI.sub("", m.group(2)).strip()))
        m = _NATIVE_PROTOCOL.search(line)
        if m:
            return "native", ("protocol", m.group(1))
        if _NATIVE_V2 in line:
            return "native", ("v2_runner_line", True)
        return "other", None

    rest = line[idx + len(PREFIX) :]
    start = rest.find("{")
    candidates = []
    if start >= 0:
        candidates.append(rest[start:])
        # A JSON log formatter escapes the payload inside a string value.
        candidates.append(rest[start:].replace('\\"', '"').replace("\\\\", "\\"))
    for text in candidates:
        try:
            obj, _ = _DECODER.raw_decode(text)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("ev"), str):
            return "trace", obj
    return "malformed", line.rstrip("\n")[:300]


class SideLog:
    """All trace events of one role ("p", "d" or "local")."""

    def __init__(self, role: str):
        self.role = role
        self.paths: list[str] = []
        self.events: dict[str, list[dict]] = defaultdict(list)
        self.n_lines = 0
        self.n_trace = 0
        self.malformed: list[str] = []
        self.native: dict[str, Any] = {}
        self.native_recv_failed: dict[str, str] = {}

    def feed(self, lines: Iterable[str], path: str = "<memory>") -> "SideLog":
        self.paths.append(path)
        for line in lines:
            self.n_lines += 1
            kind, value = parse_line(line)
            if kind == "trace":
                self.n_trace += 1
                self.events[value["ev"]].append(value)
            elif kind == "malformed":
                self.malformed.append(value)
            elif kind == "native":
                name, payload = value
                if name == "recv_failed":
                    for req_id in payload[0]:
                        self.native_recv_failed[str(req_id)] = payload[1]
                else:
                    self.native[name] = payload
        return self

    def load(self, path: str) -> "SideLog":
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return self.feed(fh, path)

    def clock_offset(self) -> float | None:
        """Median of (wall - mono) over this side's events, or None."""
        diffs = [
            float(e["wall"]) - float(e["mono"])
            for evs in self.events.values()
            for e in evs
            if _is_num(e.get("wall")) and _is_num(e.get("mono"))
        ]
        return statistics.median(diffs) if diffs else None


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _int(value: Any) -> int | None:
    """json.dumps(default=str) can turn a numpy integer into a string."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value == int(value):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _ints(values: Any) -> list[int | None]:
    return [_int(v) for v in values] if isinstance(values, list) else []


# --------------------------------------------------------------------------
# Registration (layers, groups, target or draft)
# --------------------------------------------------------------------------


def layer_class(layer: dict, target_layers: int | None) -> str:
    """Return "target", "draft" or "unknown".

    The trace copies AttentionLayerBase.is_draft_layer, which only the V2
    runner's speculator sets (vllm/v1/worker/gpu/spec_decode/speculator.py:235-237;
    default False at vllm/model_executor/layers/attention_layer_base.py:25).
    Under the V1 runner the flag is never set, so False is not evidence there;
    --target-layers N then classifies by layer index instead.
    """
    if layer.get("is_draft") is True:
        return "draft"
    if layer.get("is_draft") is False and layer.get("v2_runner") is True:
        return "target"
    index = _int(layer.get("layer_index"))
    if target_layers is not None and index is not None:
        return "draft" if index >= target_layers else "target"
    return "unknown"


def side_registration(side: SideLog, target_layers: int | None) -> dict | None:
    events = side.events.get("kv_layer", [])
    if not events:
        return None
    pids = []
    for e in events:
        if e.get("pid") not in pids:
            pids.append(e.get("pid"))
    last_pid = events[-1].get("pid")
    layers: dict[str, dict] = {}
    for e in events:
        if e.get("pid") != last_pid:
            continue  # an earlier process that wrote to the same log file
        layers[str(e.get("layer"))] = {
            "layer": e.get("layer"),
            "layer_index": _int(e.get("layer_index")),
            "group": _int(e.get("group")),
            "shape": e.get("shape"),
            "dtype": e.get("dtype"),
            "spec": e.get("spec"),
            "page_bytes": _int(e.get("page_bytes")),
            "is_draft_flag": e.get("is_draft"),
            "class": layer_class(e, target_layers),
        }
    by_group: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    counts = {"target": 0, "draft": 0, "unknown": 0}
    for layer in layers.values():
        counts[layer["class"]] += 1
        by_group[str(layer["group"])][layer["class"]] += 1
    first = events[-1]
    return {
        "engine_id": first.get("engine_id"),
        "producer": first.get("producer"),
        "v2_runner": first.get("v2_runner"),
        "pid": last_pid,
        "pids_seen": pids,
        "n_layers": len(layers),
        "n_target": counts["target"],
        "n_draft": counts["draft"],
        "n_unknown": counts["unknown"],
        "groups": {g: dict(c) for g, c in sorted(by_group.items())},
        "layers": sorted(
            layers.values(),
            key=lambda item: (item["layer_index"] is None, item["layer_index"], str(item["layer"])),
        ),
    }


def _regions(rows: Any) -> list[dict]:
    out = []
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, list) and len(row) >= 6:
            out.append(
                {
                    "layer": row[0],
                    "layer_index": _int(row[1]),
                    "group": _int(row[2]),
                    "base": _int(row[3]),
                    "kv_block_len": _int(row[4]),
                    "block_len": _int(row[5]),
                }
            )
    return out


def layout_summary(p_side: SideLog | None) -> tuple[dict | None, list[dict]]:
    """Summary of the last xfer_layout event on P and its local region list."""
    if p_side is None or not p_side.events.get("xfer_layout"):
        return None, []
    e = p_side.events["xfer_layout"][-1]
    local, remote, final = _regions(e.get("local")), _regions(e.get("remote")), _regions(e.get("final"))
    local_names = {r["layer"] for r in local}
    remote_names = {r["layer"] for r in remote}
    summary = {
        "peer": e.get("peer"),
        "n_layout_events": len(p_side.events["xfer_layout"]),
        "n_local_regions": len(local),
        "n_remote_regions": len(remote),
        "n_final_regions": len(final),
        "coalesced": len(final) < min(len(local), len(remote)) if local and remote else None,
        # mooncake_connector.py:396-411 aligns producer regions against the consumer's;
        # consumer-only layers raise no error and receive no bytes.
        "local_only_layers": sorted(str(n) for n in local_names - remote_names),
        "remote_only_layers": sorted(str(n) for n in remote_names - local_names),
        "local_groups": sorted({r["group"] for r in local if r["group"] is not None}),
        "remote_groups": sorted({r["group"] for r in remote if r["group"] is not None}),
    }
    return summary, local


def registration_record(
    sides: dict[str, SideLog], target_layers: int | None, expect_draft: bool | None
) -> tuple[dict, dict[str, dict | None], list[dict], bool]:
    regs = {role: side_registration(side, target_layers) for role, side in sides.items()}
    layout, layout_local = layout_summary(sides.get("p"))
    flags: list[str] = []
    checks: dict[str, Any] = {}

    p_reg, d_reg = regs.get("p"), regs.get("d")
    any_draft = any(r and r["n_draft"] > 0 for r in regs.values())
    draft_expected = any_draft if expect_draft is None else expect_draft
    # With --no-expect-draft (M2) an unclassifiable layer cannot be a draft layer.
    classify_required = expect_draft is not False

    if p_reg and d_reg:
        p_layers = {x["layer"]: x for x in p_reg["layers"]}
        d_layers = {x["layer"]: x for x in d_reg["layers"]}
        missing_on_p = sorted(str(n) for n in d_layers.keys() - p_layers.keys())
        missing_on_d = sorted(str(n) for n in p_layers.keys() - d_layers.keys())
        common = sorted(p_layers.keys() & d_layers.keys(), key=str)
        checks = {
            "missing_on_p": missing_on_p,
            "missing_on_d": missing_on_d,
            "group_mismatch": [n for n in common if p_layers[n]["group"] != d_layers[n]["group"]],
            "shape_mismatch": [n for n in common if p_layers[n]["shape"][1:] != d_layers[n]["shape"][1:]]
            if all(isinstance(p_layers[n]["shape"], list) and isinstance(d_layers[n]["shape"], list) for n in common)
            else None,
            "dtype_mismatch": [n for n in common if p_layers[n]["dtype"] != d_layers[n]["dtype"]],
            "class_mismatch": [n for n in common if p_layers[n]["class"] != d_layers[n]["class"]],
            "draft_missing_on_p": [n for n in missing_on_p if d_layers[n]["class"] == "draft"],
            "draft_missing_on_d": [n for n in missing_on_d if p_layers[n]["class"] == "draft"],
        }
        if checks["draft_missing_on_p"] or (d_reg["n_draft"] > 0 and p_reg["n_draft"] == 0):
            flags.append("draft_layers_missing_on_p")
        if checks["draft_missing_on_d"] or (p_reg["n_draft"] > 0 and d_reg["n_draft"] == 0):
            flags.append("draft_layers_missing_on_d")
        if missing_on_p or missing_on_d:
            flags.append("layer_sets_differ")
        for key in ("group_mismatch", "dtype_mismatch", "class_mismatch"):
            if checks[key]:
                flags.append(key)
        if checks["shape_mismatch"]:
            flags.append("shape_mismatch")
    for role, reg in regs.items():
        if reg is None:
            flags.append(f"no_registration_events_{role}")
        elif reg["n_unknown"] > 0 and classify_required:
            flags.append("draft_class_unknown")
    if draft_expected and any(regs.values()) and not any_draft and "draft_class_unknown" not in flags:
        flags.append("draft_layers_absent")
    if layout and layout["remote_only_layers"]:
        flags.append("layout_remote_only_layers")

    offsets = {role: side.clock_offset() for role, side in sides.items()}
    known = [v for v in offsets.values() if v is not None]
    mono_comparable = len(known) < 2 or (max(known) - min(known)) <= 0.05
    if not mono_comparable:
        flags.append("mono_not_comparable")

    trace = {
        role: {
            "paths": side.paths,
            "lines": side.n_lines,
            "trace_lines": side.n_trace,
            "malformed": len(side.malformed),
            "malformed_samples": side.malformed[:3],
            "trace_errors": [
                {"at": e.get("at"), "err": e.get("err")} for e in side.events.get("trace_error", [])
            ],
            "wall_minus_mono": offsets[role],
            "native": side.native,
        }
        for role, side in sides.items()
    }
    for role, side in sides.items():
        if side.n_trace == 0:
            # Patch not applied, VLLM_PILOT_TRACE unset, log level above INFO, or wrong file.
            flags.append(f"no_trace_lines_{role}")
    if any(t["malformed"] for t in trace.values()):
        flags.append("malformed_trace_lines")
    if any(t["trace_errors"] for t in trace.values()):
        flags.append("trace_errors")

    record = {
        "record": "registration",
        "sides": regs,
        "layout": layout,
        "checks": checks,
        "draft_expected": draft_expected,
        "classify_required": classify_required,
        "mono_comparable": mono_comparable,
        "trace": trace,
        "flags": sorted(set(flags)),
    }
    return record, regs, layout_local, mono_comparable


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------


def _first(events: list[dict]) -> dict | None:
    return events[0] if events else None


def _steps(events: list[dict]) -> list[dict]:
    """First occurrence of each step number n, ordered by n."""
    seen: dict[int, dict] = {}
    for e in events:
        n = _int(e.get("n"))
        if n is not None and n not in seen:
            seen[n] = e
    return [seen[n] for n in sorted(seen)]


def _sched_step_view(e: dict) -> dict:
    target = _int(e.get("target_tokens")) or 0
    spec = _int(e.get("spec_tokens")) or 0
    return {
        "n": _int(e.get("n")),
        "sched_step": _int(e.get("sched_step")),
        "mono": e.get("mono"),
        "target_tokens": target,
        "spec_tokens": spec,
        # tokens that are new work for the target, excluding draft tokens under verification
        "new_target_tokens": target - spec,
        "computed_before": _int(e.get("computed_before")),
        "prompt_tokens": _int(e.get("prompt_tokens")),
    }


def _draft_step_view(e: dict) -> dict:
    return {
        "n": _int(e.get("n")),
        "mono": e.get("mono"),
        "k": _int(e.get("k")),
        "draft_pass_tokens": _int(e.get("draft_pass_tokens")),
        "computed_before": _int(e.get("computed_before")),
        "verified_draft_tokens": _int(e.get("verified_draft_tokens")),
        "batch_reqs": _int(e.get("batch_reqs")),
        "batch_tokens": _int(e.get("batch_tokens")),
        "batch_run": _int(e.get("batch_run")),
    }


def _free_view(e: dict | None) -> dict | None:
    if e is None:
        return None
    return {
        "mono": e.get("mono"),
        "status": e.get("status"),
        "blocks_by_group": _ints(e.get("blocks_by_group")),
        "pool_free_before": _int(e.get("pool_free")),
    }


def classify_resume(imp: dict | None, steps: list[dict], prompt_tokens: int | None) -> str:
    """How the decode side resumed, from its first two scheduled steps (audit gate
    item 4: "Inspect the first two iterations after import").

    boundary_only      the first step starts at prompt_tokens - 1 and computes exactly one
                       new target token (scheduler.py:3171-3172), and the second step, if
                       there is one, starts at or after prompt_tokens and also computes one
                       new target token
    full_recompute     the first (or second) step starts from zero computed tokens
    partial_recompute  anything else
    no_step            the request never reached a scheduled step
    no_import          the request has steps but no sched_import event

    sched_import.replay_tokens is deliberately NOT used to widen the boundary. At the pin
    a non-zero replay window exists only for a KV cache spec with bounded replay
    (SlidingWindowMLASpec, DeepSeek-V4.1: vllm/v1/kv_cache_interface.py:972-974); every
    other spec returns 0 (vllm/v1/kv_cache_interface.py:200-203). The pilot's target is
    full attention, so a non-zero replay is itself a critical flag (see build_records),
    and a replay of the whole prompt is a full recompute, not a boundary resume.
    """
    if not steps:
        return "no_step"
    if imp is None:
        return "no_import"
    first = steps[0]
    before = first["computed_before"]
    new = first["new_target_tokens"]
    if before == 0:
        return "full_recompute"
    if prompt_tokens is None or before != prompt_tokens - 1 or new != 1:
        return "partial_recompute"
    if len(steps) > 1:
        second = steps[1]
        before2 = second["computed_before"]
        if before2 == 0:
            return "full_recompute"
        if before2 is None or before2 < prompt_tokens or second["new_target_tokens"] != 1:
            return "partial_recompute"
    return "boundary_only"


def attribute_bytes(
    plan: dict, layout_local: list[dict], p_layers: dict[str, dict]
) -> dict:
    """Split one request's transferred bytes by group, by layer and by class.

    A plan region is [layer_name, group, base_addr, n_blocks, transfer_len]
    (gate_trace.patch, _build_transfer_params). Its bytes are n_blocks * transfer_len:
    the builder appends transfer_len once per block, or transfer_len * run_length once
    per contiguous run (mooncake_connector.py:1900-1929).

    A coalesced region spans several registered layers (mooncake_connector.py:455-552).
    Members are found by address containment in the P-side xfer_layout "local" list;
    bytes inside the span that belong to no member are reported as padding.
    """
    by_group: dict[str, int] = defaultdict(int)
    by_layer: dict[str, int] = defaultdict(int)
    by_class = {"target": 0, "draft": 0, "unknown": 0, "padding": 0}
    regions_out = []
    total = 0
    for row in plan.get("regions") or []:
        if not (isinstance(row, list) and len(row) >= 5):
            continue
        name, group, base, n_blocks, length = row[0], _int(row[1]), _int(row[2]), _int(row[3]), _int(row[4])
        if n_blocks is None or length is None:
            continue
        region_bytes = n_blocks * length
        total += region_bytes
        by_group[str(group)] += region_bytes
        members = [
            r
            for r in layout_local
            if base is not None
            and r["base"] is not None
            and r["kv_block_len"] is not None
            and r["group"] == group
            and base <= r["base"]
            and r["base"] + r["kv_block_len"] <= base + length
        ]
        if not members:
            members = [{"layer": name, "kv_block_len": length}]
        used = 0
        for member in members:
            member_bytes = n_blocks * member["kv_block_len"]
            used += member_bytes
            by_layer[str(member["layer"])] += member_bytes
            cls = p_layers.get(str(member["layer"]), {}).get("class", "unknown")
            by_class[cls] += member_bytes
        by_class["padding"] += region_bytes - used
        regions_out.append(
            {
                "layer": name,
                "group": group,
                "n_blocks": n_blocks,
                "transfer_len": length,
                "bytes": region_bytes,
                "member_layers": [str(m["layer"]) for m in members],
            }
        )
    return {
        "bytes_from_regions": total,
        "bytes_by_group": dict(sorted(by_group.items())),
        "bytes_by_layer": dict(by_layer),
        "bytes_target": by_class["target"],
        "bytes_draft": by_class["draft"],
        "bytes_unknown_class": by_class["unknown"],
        "bytes_padding": by_class["padding"],
        "n_regions": len(regions_out),
        "regions": regions_out,
    }


def _by(events: list[dict], key: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        if e.get(key) is not None:
            out[str(e[key])].append(e)
    return out


def _req_to_transfer(side: SideLog) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for name in ("sched_admit", "sched_step", "sched_import", "blocks_free"):
        for e in side.events.get(name, []):
            if e.get("req_id") is not None and e.get("transfer_id"):
                mapping[str(e["req_id"])] = str(e["transfer_id"])
    for e in side.events.get("recv_done", []):
        if e.get("d_req_id") is not None and e.get("transfer_id"):
            mapping[str(e["d_req_id"])] = str(e["transfer_id"])
    for e in side.events.get("src_ready", []) + side.events.get("xfer_plan", []):
        if e.get("p_req_id") and e.get("transfer_id"):
            mapping[str(e["p_req_id"])] = str(e["transfer_id"])
    return mapping


def _side_view(side: SideLog, req_id: str) -> dict:
    admits = _by(side.events.get("sched_admit", []), "req_id").get(req_id, [])
    steps = [_sched_step_view(e) for e in _steps(_by(side.events.get("sched_step", []), "req_id").get(req_id, []))]
    drafts = [_draft_step_view(e) for e in _steps(_by(side.events.get("draft_step", []), "req_id").get(req_id, []))]
    free = _first(_by(side.events.get("blocks_free", []), "req_id").get(req_id, []))
    prompt = None
    for source in admits + steps:
        if _int(source.get("prompt_tokens")) is not None:
            prompt = _int(source.get("prompt_tokens"))
            break
    return {
        "req_id": req_id,
        "prompt_tokens": prompt,
        "admits": [
            {
                "mono": e.get("mono"),
                "load_kv_async": e.get("load_kv_async"),
                "ext_tokens": _int(e.get("ext_tokens")),
                "local_cached_tokens": _int(e.get("local_cached_tokens")),
                "computed_tokens": _int(e.get("computed_tokens")),
                "new_tokens": _int(e.get("new_tokens")),
            }
            for e in admits
        ],
        "steps": steps,
        "draft_steps": drafts,
        "free": _free_view(free),
    }


def _delta(later: Any, earlier: Any) -> float | None:
    if _is_num(later) and _is_num(earlier):
        return round(float(later) - float(earlier), 6)
    return None


def build_records(
    sides: dict[str, SideLog],
    target_layers: int | None = None,
    expect_draft: bool | None = None,
) -> list[dict]:
    """Return [registration_record, request_record, ...]."""
    registration, regs, layout_local, mono_comparable = registration_record(sides, target_layers, expect_draft)
    records: list[dict] = [registration]
    reg_flags = set(registration["flags"])
    draft_expected = registration["draft_expected"]
    classify_required = registration["classify_required"]
    p_layers = {str(x["layer"]): x for x in (regs.get("p") or {}).get("layers", [])} if regs.get("p") else {}

    # Colocated cell: one record per request id.
    local = sides.get("local")
    if local is not None:
        req_ids: list[str] = []
        for name in ("sched_step", "draft_step", "blocks_free", "sched_admit"):
            for e in local.events.get(name, []):
                if e.get("req_id") is not None and str(e["req_id"]) not in req_ids:
                    req_ids.append(str(e["req_id"]))
        for req_id in req_ids:
            view = _side_view(local, req_id)
            flags = []
            if view["free"] is None:
                flags.append("no_free_event_local")
            if draft_expected and not view["draft_steps"]:
                flags.append("no_draft_step_local")
            records.append({"record": "request", "transfer_id": None, "local": view, "flags": flags})

    p, d = sides.get("p"), sides.get("d")
    if p is None and d is None:
        return records

    p_map = _req_to_transfer(p) if p else {}
    d_map = _req_to_transfer(d) if d else {}
    p_req_of = {t: r for r, t in p_map.items()}
    d_req_of = {t: r for r, t in d_map.items()}
    transfer_ids: list[str] = []
    for side, mapping in ((p, p_map), (d, d_map)):
        if side is None:
            continue
        for name in ("sched_admit", "src_ready", "xfer_plan", "recv_done", "sched_import", "sched_step"):
            for e in side.events.get(name, []):
                tid = e.get("transfer_id")
                if tid and str(tid) not in transfer_ids:
                    transfer_ids.append(str(tid))

    src_ready = _by(p.events.get("src_ready", []), "transfer_id") if p else {}
    plans = _by(p.events.get("xfer_plan", []), "transfer_id") if p else {}
    recv_done = _by(d.events.get("recv_done", []), "transfer_id") if d else {}
    imports = _by(d.events.get("sched_import", []), "transfer_id") if d else {}

    for tid in transfer_ids:
        flags: list[str] = []
        p_req, d_req = p_req_of.get(tid), d_req_of.get(tid)
        p_view = _side_view(p, p_req) if (p and p_req) else None
        d_view = _side_view(d, d_req) if (d and d_req) else None

        # ---- transfer (P side plan, D side completion)
        ready = _first(src_ready.get(tid, []))
        plan = _first(plans.get(tid, []))
        done_events = recv_done.get(tid, [])
        done = next((e for e in done_events if _int(e.get("pending_pulls")) == 0), None)
        transfer: dict[str, Any] = {
            "src_ready_mono": ready.get("mono") if ready else None,
            "src_blocks_by_group_logical": _ints(ready.get("src_blocks_by_group")) if ready else None,
            "plan_mono": plan.get("mono") if plan else None,
            "n_plans": len(plans.get(tid, [])),
            "recv_done_mono": done.get("mono") if done else None,
            "dst_blocks_by_group_logical": _ints(done.get("dst_blocks_by_group")) if done else None,
            "recv_marked_failed": bool(done.get("failed")) if done else None,
        }
        if plan:
            attributed = attribute_bytes(plan, layout_local, p_layers)
            transfer.update(
                {
                    "peer": plan.get("peer"),
                    "bytes": _int(plan.get("bytes")),
                    "n_desc": _int(plan.get("n_desc")),
                    "src_blocks_held_by_group_logical": _ints(plan.get("src_blocks_held")),
                    "src_blocks_by_group_kernel": _ints(plan.get("src_blocks_by_group")),
                    "dst_blocks_by_group_kernel": _ints(plan.get("dst_blocks_by_group")),
                    **attributed,
                }
            )
            if transfer["bytes"] != attributed["bytes_from_regions"]:
                flags.append("bytes_inconsistent")
            if not transfer["bytes"]:
                flags.append("bytes_zero")
            if transfer["src_blocks_by_group_kernel"] != transfer["dst_blocks_by_group_kernel"]:
                flags.append("block_count_mismatch")
            if not layout_local:
                flags.append("no_layout_event")
            if attributed["bytes_unknown_class"] and classify_required:
                flags.append("draft_class_unknown")
            if draft_expected and attributed["bytes_draft"] == 0 and not attributed["bytes_unknown_class"]:
                flags.append("draft_bytes_zero")
        elif p is not None:
            flags.append("no_transfer_plan")
        if ready is None and p is not None:
            flags.append("no_src_ready_event")
        if done is None and d is not None:
            flags.append("no_recv_done_event")
        if (
            ready
            and done
            and transfer["src_blocks_by_group_logical"] != transfer["dst_blocks_by_group_logical"]
        ):
            flags.append("src_dst_logical_blocks_differ")

        # ---- decode side
        imp = _first(imports.get(tid, []))
        resume = None
        decode: dict[str, Any] | None = None
        if d is not None:
            decode = dict(d_view) if d_view else {"req_id": d_req}
            failure = d.native_recv_failed.get(d_req) if d_req else None
            first_admit = d_view["admits"][0] if d_view and d_view["admits"] else None
            decode["ext_tokens_reported"] = first_admit["ext_tokens"] if first_admit else None
            decode["import"] = (
                {
                    "mono": imp.get("mono"),
                    "load_failed": imp.get("load_failed"),
                    "computed_tokens_after_import": _int(imp.get("computed_tokens")),
                    "num_tokens": _int(imp.get("num_tokens")),
                    "replay_tokens": _int(imp.get("replay_tokens")),
                    "prompt_tokens": _int(imp.get("prompt_tokens")),
                }
                if imp
                else None
            )
            decode["recv_failed_reason"] = failure
            prompt = (d_view or {}).get("prompt_tokens")
            if prompt is None and imp is not None:
                prompt = _int(imp.get("prompt_tokens"))
            steps = d_view["steps"] if d_view else []
            resume = classify_resume(imp, steps, prompt)
            decode["resume"] = resume
            decode["target_tokens_first_two_steps"] = [s["target_tokens"] for s in steps[:2]]
            decode["new_target_tokens_first_two_steps"] = [s["new_target_tokens"] for s in steps[:2]]
            drafts = d_view["draft_steps"] if d_view else []
            decode["draft_pass_tokens_first_two_steps"] = [s["draft_pass_tokens"] for s in drafts[:2]]

            if failure is not None or (done is not None and done.get("failed")):
                flags.append("transfer_failed")
            if imp is None:
                flags.append("no_import_event")
            elif imp.get("load_failed"):
                flags.append("load_failed")
            if imp is not None and (_int(imp.get("replay_tokens")) or 0) != 0:
                # Full-attention target: no replay window exists at the pin (classify_resume).
                flags.append("replay_tokens_nonzero")
            if imp is not None and resume in ("full_recompute", "partial_recompute"):
                flags.append(
                    "recompute_after_failed_load" if imp.get("load_failed") else "recompute_after_claimed_success"
                )
            if draft_expected and steps and not drafts:
                flags.append("no_draft_step_on_d")
            if d_view and d_view["free"] is None:
                flags.append("no_free_event_d")
        if p is not None:
            if p_view is None:
                flags.append("no_p_request_events")
            elif p_view["free"] is None:
                flags.append("no_free_event_p")

        p_prompt = p_view["prompt_tokens"] if p_view else None
        d_prompt = decode.get("prompt_tokens") if decode else None
        if p_prompt is not None and d_prompt is not None and p_prompt != d_prompt:
            # P and D tokenize independently (docs/features/disagg_prefill.md:57).
            flags.append("prompt_token_mismatch")

        for flag in ("draft_layers_missing_on_p", "draft_layers_missing_on_d", "draft_layers_absent"):
            if flag in reg_flags:
                flags.append(flag)

        # ---- timing. Cross-process intervals use the monotonic clock only when the
        # two processes agree on (wall - mono); otherwise they are left null.
        d_admit = decode["admits"][0]["mono"] if decode and decode.get("admits") else None
        d_step1 = decode["steps"][0]["mono"] if decode and decode.get("steps") else None
        p_step1 = p_view["steps"][0]["mono"] if p_view and p_view["steps"] else None
        cross = mono_comparable
        timing = {
            "p_first_step_to_src_ready_s": _delta(transfer["src_ready_mono"], p_step1),
            "src_ready_to_plan_s": _delta(transfer["plan_mono"], transfer["src_ready_mono"]),
            "d_admit_to_recv_done_s": _delta(transfer["recv_done_mono"], d_admit),
            "recv_done_to_import_s": _delta(imp.get("mono") if imp else None, transfer["recv_done_mono"]),
            "import_to_d_first_step_s": _delta(d_step1, imp.get("mono") if imp else None),
            "src_ready_to_recv_done_s": _delta(transfer["recv_done_mono"], transfer["src_ready_mono"]) if cross else None,
            "plan_to_recv_done_s": _delta(transfer["recv_done_mono"], transfer["plan_mono"]) if cross else None,
            "cross_process_clock": "monotonic" if cross else "not_comparable",
        }

        flags = sorted(set(flags))
        records.append(
            {
                "record": "request",
                "transfer_id": tid,
                "p_req_id": p_req,
                "d_req_id": d_req,
                "prompt_tokens": {"p": p_prompt, "d": d_prompt},
                "prefill": p_view,
                "transfer": transfer,
                "decode": decode,
                "timing": timing,
                # True only with both logs, a boundary-only resume and no critical flag.
                "state_reuse_ok": (
                    p is not None
                    and d is not None
                    and resume == "boundary_only"
                    and not (set(flags) & CRITICAL_FLAGS)
                ),
                "flags": flags,
            }
        )
    return records


def summarize(records: list[dict]) -> dict:
    requests = [r for r in records if r.get("record") == "request"]
    flag_counts: dict[str, int] = defaultdict(int)
    resume_counts: dict[str, int] = defaultdict(int)
    for r in requests:
        for flag in r.get("flags", []):
            flag_counts[flag] += 1
        if r.get("decode"):
            resume_counts[str(r["decode"].get("resume"))] += 1
    registration = records[0] if records and records[0].get("record") == "registration" else {}
    registration_flags = set(registration.get("flags", []))
    critical = (set(flag_counts) | registration_flags) & (CRITICAL_FLAGS | {"malformed_trace_lines", "trace_errors"})
    # Absence of evidence must not pass a strict check.
    critical |= {flag for flag in registration_flags if flag.startswith("no_trace_lines_")}
    if not requests:
        critical.add("no_request_records")
    return {
        "n_requests": len(requests),
        "n_state_reuse_ok": sum(1 for r in requests if r.get("state_reuse_ok")),
        "resume": dict(sorted(resume_counts.items())),
        "request_flags": dict(sorted(flag_counts.items())),
        "registration_flags": registration.get("flags", []),
        "critical": sorted(critical),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefill", action="append", default=[], help="prefill worker log (repeatable)")
    ap.add_argument("--decode", action="append", default=[], help="decode worker log (repeatable)")
    ap.add_argument("--log", action="append", default=[], help="colocated worker log, no P/D (repeatable)")
    ap.add_argument("--out", default="-", help="output JSONL path, default stdout")
    ap.add_argument("--target-layers", type=int, default=None,
                    help="number of target decoder layers; classifies draft layers by index when the "
                         "is_draft flag is unavailable (V1 runner)")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--expect-draft", dest="expect_draft", action="store_true", default=None,
                       help="the cell uses a draft model (M4, M3): missing draft evidence is flagged")
    group.add_argument("--no-expect-draft", dest="expect_draft", action="store_false", default=None,
                       help="the cell has no draft model (M2)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 when any critical flag, malformed trace line or trace_error is present, "
                         "when a log has no trace line at all, or when there is no request record")
    args = ap.parse_args(argv)

    sides: dict[str, SideLog] = {}
    for role, paths in (("p", args.prefill), ("d", args.decode), ("local", args.log)):
        if paths:
            side = SideLog(role)
            for path in paths:
                side.load(path)
            sides[role] = side
    if not sides:
        ap.error("give at least one of --prefill, --decode, --log")

    records = build_records(sides, args.target_layers, args.expect_draft)
    out = sys.stdout if args.out == "-" else open(args.out, "w", encoding="utf-8")
    try:
        for record in records:
            out.write(json.dumps(record, sort_keys=True) + "\n")
    finally:
        if out is not sys.stdout:
            out.close()
    summary = summarize(records)
    print(json.dumps({"summary": summary}, sort_keys=True), file=sys.stderr)
    if args.strict and summary["critical"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
