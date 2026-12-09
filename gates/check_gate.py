#!/usr/bin/env python3
"""Automated checks for the pilot integration gates A, B, C and D.

    python3 gates/check_gate.py a --manifest DIR --m1-smoke R.jsonl --m3-smoke R0.jsonl --m3-smoke R1.jsonl ...
    python3 gates/check_gate.py b --manifest DIR --gate-a-verdict A.json --prompts P.jsonl --m1-records ... --m3-records ...
    python3 gates/check_gate.py c --manifest DIR --gate-b-verdict B.json --prompts P.jsonl --m2-records ... --trace ...
    python3 gates/check_gate.py d --manifest DIR --gate-b-verdict B.json --gate-c-verdict C.json --m4-records ... (see --help)

Inputs (all written by other tools of this package, none by this file):
  manifest directory        env/collect_manifest.sh --run-dir ... (every gate: launch argv, read-backs, common.env)
  client per-request JSONL  python -m pilot_client smoke | cancel-test  (<prefix>.jsonl + <prefix>.manifest.json)
  prompts JSONL             python -m pilot_client workload             (+ .manifest.json)
  Prometheus diffs          python -m pilot_client scrape --before A --after B --all --out DIFF
  parsed trace JSONL        instrumentation/parse_trace.py
  budget log                JSON kept by the operator (gates/RUNBOOK.md, "Budget log")
  earlier verdicts          the --out file of this tool for the earlier gate(s)

Output: one JSON verdict on stdout (and in --out). Every criterion of gates/thresholds.json
that applies to the gate appears once with result pass, fail or not_evaluable, the measured
value and the evidence files. Rules:

  * A criterion without evidence is not_evaluable. It is never pass.
  * Criteria with status "frozen" or "frozen reading - needs user confirmation" decide
    frozen.verdict and the exit code. The second status marks a number this package read
    into a frozen text that states none; the verdict lists those ids under
    readings_needing_user_confirmation.
  * Criteria with status "provisional - needs user decision" come from an unadopted
    revision. They are reported in their own block and never change frozen.verdict or
    the exit code.
  * The thresholds file must be byte-identical to the canonical one (its sha256 is
    CANONICAL_THRESHOLDS_SHA256 below). Any other file gives frozen.verdict
    "non_canonical", which is never a pass.
  * An earlier gate's evidence (Gate B's M1/M3 runs, Gate C's M2 run) is accepted only
    together with that gate's passing, canonical verdict whose recorded sha256 matches
    the file supplied now.
  * Items this tool cannot evaluate are listed under manual_evidence_required. The tool
    never decides a gate: frozen.verdict "pass" makes the gate a pass CANDIDATE, which
    only the user can accept (gates/RUNBOOK.md, "How a gate is decided").

Exit status: 0 frozen verdict pass (a pass candidate), 1 fail, 2 not_evaluable,
3 non-canonical thresholds file, 64 unusable input or thresholds.

Standard library only. Python 3.11+.

Status: tested locally on synthetic fixtures only (tests/test_check_gate.py). This file has
never read output produced by a GPU, by vLLM or by Mooncake. Field names of the inputs are
those written by the tools above; interface facts are cited as path:line in the pinned
vLLM checkout (v0.32.0, commit 5df63a7203cdb9328d824a27b682e77c7b9928be) and their
run-time behaviour is untested until GPU.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import sys
from typing import Any, Iterable

PASS, FAIL, NE = "pass", "fail", "not_evaluable"
NON_CANONICAL = "non_canonical"
FROZEN = "frozen"
READING = "frozen reading - needs user confirmation"
PROVISIONAL = "provisional - needs user decision"
DECIDING = (FROZEN, READING)
AUTO, MANUAL, NOTIMPL, PARAM = "check_gate.py", "manual", "not implemented", "parameter"
FROZEN_SOURCES = ("pilot-plan.md", "m4-source-audit.md")
PROVISIONAL_SOURCE = "final.md"
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_THRESHOLDS = os.path.join(HERE, "thresholds.json")
CHECKER_PATH = os.path.abspath(__file__)
# sha256 of the shipped gates/thresholds.json. A different file (an edited copy passed
# with --thresholds, or an edit in place) makes every verdict "non_canonical".
CANONICAL_THRESHOLDS_SHA256 = "4f4f76d8a0ee70b4ac550b9b98d4591c50ee009eafa592285d75703c50c2e4da"
EXIT_CODES = {PASS: 0, FAIL: 1, NE: 2, NON_CANONICAL: 3}
# Which launch configurations each gate's manifest must hold (gates/RUNBOOK.md).
GATE_CONFIGS = {"A": {"M1", "M3"}, "B": {"M1", "M3"}, "C": {"M2"}, "D": {"M4"}}
SPEC_CONFIGS = {"M3", "M4"}
# common.env keys that are set once, after the Gate A check and before Gate B
# (gates/RUNBOOK.md Gate A step 13); every other key must equal its Gate A value.
PD_SETUP_KEYS = {"PROXY_SCRIPT", "MOONCAKE_PROTOCOLS_ACKNOWLEDGED", "MOONCAKE_FORCE_TCP", "PD_HOST_IP"}
# Worker flags that must hold one value across every worker of a gate (pilot-plan.md:
# "Pin target/KV dtypes, cache budgets, block sizes, compilation mode, and prefix-cache
# policy across applicable cells"). Flag names: interface/serving.md, launch/README.md.
BUDGET_FLAGS = ("--max-num-batched-tokens", "--max-num-seqs", "--gpu-memory-utilization", "--kv-cache-memory-bytes",
                "--block-size", "--compilation-config", "-O", "--long-prefill-token-threshold", "--dtype",
                "--kv-cache-dtype", "--attention-backend", "--max-model-len")

# Per-request speculative metrics: vllm/entrypoints/generate/base/protocol.py:100-118
# (num_draft_tokens, num_accepted_draft_tokens, num_spec_tokens), returned as
# metrics.speculative_decoding and stored by pilot_client as server_metrics.
# Aggregate counters: vllm/v1/spec_decode/metrics.py:229-231, :255.
M_ACCEPTED = "vllm:spec_decode_num_accepted_tokens"
M_ACCEPTED_POS = "vllm:spec_decode_num_accepted_tokens_per_pos"
# vllm/v1/metrics/loggers.py:698 and :620
M_EXT_HITS = "vllm:external_prefix_cache_hits"
M_KV_USAGE = "vllm:kv_cache_usage_perc"
# Flags of instrumentation/parse_trace.py that say a transfer failed or was recovered.
FAILURE_FLAGS = ("transfer_failed", "load_failed", "recompute_after_failed_load")


class InputError(Exception):
    """Unusable thresholds file or command line; exit 64."""


class Missing(Exception):
    """Evidence is absent or unreadable; the criteria that need it are not_evaluable."""

    def __init__(self, reason: str, path: str | None = None):
        super().__init__(reason)
        self.reason = reason
        self.path = path


# --------------------------------------------------------------------------
# Thresholds
# --------------------------------------------------------------------------


class Thresholds:
    def __init__(self, path: str):
        self.path = path
        try:
            with open(path, "rb") as fh:
                raw = fh.read()
            doc = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError) as e:
            raise InputError(f"cannot read thresholds file {path}: {e}") from e
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.canonical = self.sha256 == CANONICAL_THRESHOLDS_SHA256
        self.by_id: dict[str, dict] = {}
        for c in doc.get("criteria", []):
            cid = c.get("id")
            if not cid or cid in self.by_id:
                raise InputError(f"thresholds: missing or duplicate id {cid!r}")
            for key in ("gates", "status", "comparator", "value", "source", "evaluated_by", "title"):
                if key not in c:
                    raise InputError(f"thresholds: {cid} has no {key!r}")
            if c["status"] not in (FROZEN, READING, PROVISIONAL):
                raise InputError(f"thresholds: {cid} has unknown status {c['status']!r}")
            files = [os.path.basename(s.get("file", "")) for s in c["source"]]
            if not files or not all(s.get("quote") and s.get("section") for s in c["source"]):
                raise InputError(f"thresholds: {cid} needs a source with file, section and quote")
            # A number that exists only in the unadopted revision can never be frozen,
            # and a frozen number must come from the two adopted documents.
            if c["status"] in DECIDING and not all(f in FROZEN_SOURCES for f in files):
                raise InputError(f"thresholds: {cid} is frozen but cites {files}")
            if c["status"] == READING and not str(c.get("reading", "")).strip():
                raise InputError(f"thresholds: {cid} is a reading that needs confirmation but says no reading")
            if c["status"] == PROVISIONAL and not all(f == PROVISIONAL_SOURCE for f in files):
                raise InputError(f"thresholds: {cid} is provisional but cites {files}")
            self.by_id[cid] = c
        if not self.by_id:
            raise InputError("thresholds: no criteria")

    def for_gate(self, gate: str) -> list[dict]:
        return [c for c in self.by_id.values() if gate in c["gates"]]

    def value(self, cid: str) -> Any:
        return self.by_id[cid]["value"]

    def param(self, cid: str, name: str) -> Any:
        try:
            return self.by_id[cid]["parameters"][name]
        except (KeyError, TypeError) as e:
            raise InputError(f"thresholds: {cid} has no parameter {name!r}") from e


def _eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    return a == b


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def compare(measured: Any, comparator: str, value: Any) -> bool:
    """True only when the comparison holds. Unknown shapes are False (fail closed)."""
    if comparator == "==":
        return _eq(measured, value)
    if comparator in ("<=", ">=", "<", ">"):
        if not (_num(measured) and _num(value)):
            return False
        return {
            "<=": measured <= value,
            ">=": measured >= value,
            "<": measured < value,
            ">": measured > value,
        }[comparator]
    if comparator == "superset_of":
        return isinstance(measured, list) and set(value) <= set(measured)
    if comparator == "name_contains_any":
        return (
            isinstance(measured, list)
            and bool(measured)
            and all(isinstance(m, str) and any(v in m for v in value) for m in measured)
        )
    if comparator == "evidence_present":
        return measured is True
    raise InputError(f"unknown comparator {comparator!r}")


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


class Report:
    def __init__(self, gate: str, th: Thresholds):
        self.gate = gate
        self.th = th
        self.results: dict[str, dict] = {}
        self.attention: list[str] = []
        self.inputs: dict[str, Any] = {}
        self.runs: list[Run] = []  # every client run read for this verdict (budget coverage, degenerate output)

    def _crit(self, cid: str) -> dict:
        c = self.th.by_id.get(cid)
        if c is None:
            raise InputError(f"criterion {cid} is not in {self.th.path}")
        if self.gate not in c["gates"] or c["evaluated_by"] != AUTO:
            raise InputError(f"criterion {cid} is not an automated criterion of gate {self.gate}")
        return c

    def put(self, cid: str, result: str, measured: Any, evidence: Iterable[str | None], detail: str = "") -> None:
        self._crit(cid)
        if cid in self.results:
            raise InputError(f"criterion {cid} evaluated twice")
        files = sorted({e for e in evidence if e})
        if result == PASS and not files:
            # The rule of this tool: nothing passes without an evidence file behind it.
            result, detail = NE, "no evidence file was named for this result"
        self.results[cid] = {"result": result, "measured": measured, "evidence": files, "detail": detail}

    def cmp(self, cid: str, measured: Any, evidence: Iterable[str | None], detail: str = "") -> None:
        c = self._crit(cid)
        ok = compare(measured, c["comparator"], c["value"])
        self.put(cid, PASS if ok else FAIL, measured, evidence, detail)

    def present(self, cid: str, measured: Any, evidence: Iterable[str | None], detail: str = "") -> None:
        """An 'evidence_present' criterion that the evidence satisfies."""
        self.put(cid, PASS, measured, evidence, detail)

    def ne(self, cid: str, reason: str, evidence: Iterable[str | None] = ()) -> None:
        if cid not in self.results:
            self.put(cid, NE, None, evidence, reason)

    def ne_many(self, cids: Iterable[str], reason: str, evidence: Iterable[str | None] = ()) -> None:
        for cid in cids:
            self.ne(cid, reason, evidence)

    def note(self, text: str) -> None:
        self.attention.append(text)

    def build(self) -> dict:
        blocks: dict[str, list[dict]] = {FROZEN: [], PROVISIONAL: []}
        manual, readings = [], []
        for c in self.th.for_gate(self.gate):
            base = {
                "id": c["id"],
                "title": c["title"],
                "status": c["status"],
                "comparator": c["comparator"],
                "threshold": c["value"],
                "unit": c.get("unit"),
                "source": c["source"],
            }
            how = c["evaluated_by"]
            if how == PARAM:
                continue
            if how == MANUAL:
                manual.append(dict(base, result=NE, why_manual=c.get("reading", "")))
                continue
            if how == NOTIMPL:
                r = {"result": NE, "measured": None, "evidence": [],
                     "detail": "no tooling in this package evaluates this criterion: " + c.get("reading", "")}
            else:
                r = self.results.get(c["id"]) or {
                    "result": NE, "measured": None, "evidence": [],
                    "detail": "no evidence was supplied for this criterion"}
            block = FROZEN if c["status"] in DECIDING else PROVISIONAL
            if c["status"] == READING:
                base["reading"] = c.get("reading", "")
                readings.append(c["id"])
            blocks[block].append(dict(base, **r))

        def verdict(rows: list[dict]) -> str:
            if any(r["result"] == FAIL for r in rows):
                return FAIL
            if not rows or any(r["result"] == NE for r in rows):
                return NE
            return PASS

        def counts(rows: list[dict]) -> dict:
            return {k: sum(1 for r in rows if r["result"] == k) for k in (PASS, FAIL, NE)}

        fv = verdict(blocks[FROZEN])
        shown = fv if self.th.canonical else NON_CANONICAL
        if not self.th.canonical:
            self.note(f"The thresholds file {self.th.path} (sha256 {self.th.sha256}) is not the canonical "
                      f"gates/thresholds.json (sha256 {CANONICAL_THRESHOLDS_SHA256}); this verdict is "
                      f"non_canonical and is never a pass (it would have been {fv!r}).")
        out = {
            "tool": "gates/check_gate.py",
            "gate": self.gate,
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "caveat": "This verdict covers the supplied evidence files only. The checker has been tested on "
                      "synthetic fixtures; it does not prove that the files came from a GPU run. A 'pass' "
                      "makes the gate a pass candidate; only the user decides that a gate is passed.",
            "checker_file": CHECKER_PATH,
            "checker_sha256": sha256_file(CHECKER_PATH),
            "thresholds_file": self.th.path,
            "thresholds_sha256": self.th.sha256,
            "thresholds_canonical": self.th.canonical,
            "canonical_thresholds_sha256": CANONICAL_THRESHOLDS_SHA256,
            "inputs": self.inputs,
            "frozen": {"verdict": shown, "verdict_if_canonical": fv, "counts": counts(blocks[FROZEN]),
                       "criteria": blocks[FROZEN]},
            "readings_needing_user_confirmation": readings,
            "provisional": {
                "label": PROVISIONAL,
                "note": "From the unadopted revision (final.md section 12). Reported for the user's decision; "
                        "these results do not change frozen.verdict or the exit code.",
                "verdict": verdict(blocks[PROVISIONAL]) if blocks[PROVISIONAL] else None,
                "counts": counts(blocks[PROVISIONAL]),
                "criteria": blocks[PROVISIONAL],
            },
            "manual_evidence_required": manual,
            "attention": self.attention,
            "gate_decision_rule": "frozen.verdict 'pass' makes the gate a pass candidate, nothing more. The gate "
                                  "is passed only when the user, in writing, accepts the candidate after every "
                                  "item under manual_evidence_required is answered with evidence in the gate "
                                  "decision record (an item answered 'not collected' is not passed unless the "
                                  "user waives it in writing), every 'attention' entry is addressed there, every "
                                  "id under readings_needing_user_confirmation is confirmed, and no stop "
                                  "condition of gates/RUNBOOK.md applies.",
            "exit_code": EXIT_CODES[shown],
        }
        return out


# --------------------------------------------------------------------------
# Evidence loading
# --------------------------------------------------------------------------


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError as e:
        raise Missing(f"cannot read {path}: {e.strerror or e}", path) from e


def sha256_file(path: str) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def load_json(path: str) -> Any:
    text = _read_text(path)
    try:
        return json.loads(text)
    except ValueError as e:
        raise Missing(f"{path} is not valid JSON: {e}", path) from e


def load_jsonl(path: str) -> list[dict]:
    rows = []
    for n, line in enumerate(_read_text(path).splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError as e:
            raise Missing(f"{path}:{n} is not valid JSON: {e}", path) from e
        if not isinstance(obj, dict):
            raise Missing(f"{path}:{n} is not a JSON object", path)
        rows.append(obj)
    return rows


class Run:
    """One pilot_client run: <prefix>.jsonl and, if present, <prefix>.manifest.json."""

    def __init__(self, path: str):
        self.path = path
        self.key: str | None = None  # the command-line role this run was supplied for
        self.records = load_jsonl(path)
        for r in self.records:
            if "status" not in r or "request_id" not in r:
                raise Missing(f"{path}: a line is not a pilot_client request record", path)
        mpath = path[: -len(".jsonl")] + ".manifest.json" if path.endswith(".jsonl") else path + ".manifest.json"
        self.manifest_path = mpath if os.path.isfile(mpath) else None
        self.manifest: dict | None = None
        if self.manifest_path:
            m = load_json(self.manifest_path)
            self.manifest = m if isinstance(m, dict) else None

    @property
    def files(self) -> list[str]:
        return [self.path] + ([self.manifest_path] if self.manifest_path else [])

    def temperature(self) -> Any:
        try:
            return self.manifest["config"]["payload_template"]["temperature"]  # type: ignore[index]
        except (KeyError, TypeError):
            return None

    def concurrency(self) -> Any:
        return (self.manifest or {}).get("concurrency")

    def endpoint(self) -> Any:
        return (self.manifest or {}).get("endpoint")

    def port(self) -> int | None:
        ep = self.endpoint()
        m = re.match(r"^[a-z]+://[^/:]+:(\d+)(?:/|$)", ep) if isinstance(ep, str) else None
        return int(m.group(1)) if m else None

    def start_wall_time(self) -> float | None:
        t = (self.manifest or {}).get("start_wall_time")
        return float(t) if _num(t) else None

    def request_timeout_s(self) -> Any:
        try:
            return self.manifest["config"]["request_timeout_s"]  # type: ignore[index]
        except (KeyError, TypeError):
            return None


def opt_run(rep: Report, key: str, path: str | None) -> Run | None:
    if not path:
        return None
    rep.inputs.setdefault(key, []).append({"path": path, "sha256": sha256_file(path)})
    try:
        run = Run(path)
    except Missing as e:
        rep.note(f"{key}: {e.reason}")
        return None
    run.key = key
    rep.runs.append(run)
    return run


def opt_load(rep: Report, key: str, path: str | None, loader) -> Any:
    if not path:
        return None
    rep.inputs.setdefault(key, []).append({"path": path, "sha256": sha256_file(path)})
    try:
        return loader(path)
    except Missing as e:
        rep.note(f"{key}: {e.reason}")
        return None


def valid_output(rec: dict) -> bool:
    """Success with a finite, non-empty output inside the requested cap.
    pilot-plan.md "Measurement contract": zero-token completions are invalid."""
    n, cap = rec.get("n_out"), rec.get("max_tokens_requested")
    return (
        rec.get("status") == "success"
        and isinstance(n, int)
        and not isinstance(n, bool)
        and isinstance(cap, int)
        and 1 <= n <= cap
        and rec.get("token_count_mismatch") is not True
    )


def spec_block(rec: dict) -> dict | None:
    m = rec.get("server_metrics")
    sd = m.get("speculative_decoding") if isinstance(m, dict) else None
    return sd if isinstance(sd, dict) else None


def spec_totals(records: list[dict]) -> dict:
    """Sum the per-request speculative counts over successful requests."""
    out = {"drafted": 0, "accepted": 0, "missing": 0, "n": 0, "k": set(), "by_class": {}}
    for r in records:
        if r.get("status") != "success":
            continue
        out["n"] += 1
        sd = spec_block(r)
        d = sd.get("num_draft_tokens") if sd else None
        a = sd.get("num_accepted_draft_tokens") if sd else None
        if not (_num(d) and _num(a)):
            out["missing"] += 1
            continue
        out["drafted"] += d
        out["accepted"] += a
        if _num(sd.get("num_spec_tokens")):
            out["k"].add(sd["num_spec_tokens"])
        c = out["by_class"].setdefault(str(r.get("class")), {"drafted": 0, "accepted": 0})
        c["drafted"] += d
        c["accepted"] += a
    return out


def prompt_signature(records: list[dict]) -> dict[str, list]:
    sig: dict[str, list] = {}
    for r in records:
        sig.setdefault(str(r.get("prompt_id")), []).append(r.get("prompt_tokens_expected"))
    return sig


def prompt_set_differences(a: list[dict], b: list[dict]) -> int:
    """Prompts that are not sent exactly once with the same token count in both runs."""
    sa, sb = prompt_signature(a), prompt_signature(b)
    n = len(set(sa) ^ set(sb))
    for pid in set(sa) & set(sb):
        if len(sa[pid]) != 1 or len(sb[pid]) != 1 or sa[pid][0] is None or sa[pid] != sb[pid]:
            n += 1
    return n


def compare_outputs(a: list[dict], b: list[dict]) -> dict:
    """Greedy outputs of two runs, joined on prompt_id. Diagnostic (pilot-plan.md)."""
    ia = {str(r.get("prompt_id")): r for r in a}
    ib = {str(r.get("prompt_id")): r for r in b}
    common = sorted(set(ia) & set(ib))
    out = {"n_a": len(ia), "n_b": len(ib), "n_common": len(common), "n_comparable": 0,
           "n_exact": 0, "units": set(), "mismatches": []}
    for pid in common:
        ra, rb = ia[pid], ib[pid]
        if ra.get("status") != "success" or rb.get("status") != "success":
            continue
        ta, tb = ra.get("output_token_ids"), rb.get("output_token_ids")
        if isinstance(ta, list) and isinstance(tb, list):
            unit, xa, xb = "token_ids", ta, tb
        else:
            unit, xa, xb = "text_chars", ra.get("output_text") or "", rb.get("output_text") or ""
        out["n_comparable"] += 1
        out["units"].add(unit)
        if xa == xb:
            out["n_exact"] += 1
        else:
            first = next((i for i, (p, q) in enumerate(zip(xa, xb)) if p != q), min(len(xa), len(xb)))
            out["mismatches"].append({"prompt_id": pid, "unit": unit, "first_divergence": first,
                                      "len_a": len(xa), "len_b": len(xb)})
    out["units"] = sorted(out["units"])
    return out


# ---------------------------------------------------------------- Prometheus diffs

_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def _name(key: str) -> str:
    return key.split("{", 1)[0]


def _labels(key: str) -> dict[str, str]:
    i = key.find("{")
    return dict(_LABEL.findall(key[i:])) if i >= 0 else {}


def load_prom(path: str) -> dict:
    d = load_json(path)
    if not isinstance(d, dict) or not isinstance(d.get("counters"), dict):
        raise Missing(f"{path} is not a pilot_client scrape diff (no 'counters' object)", path)
    d["_path"] = path
    return d


def counter_series(diff: dict, base: str) -> dict[str, float]:
    """Deltas of every series of one counter. The '_total' suffix is added by the
    Prometheus client library (not read from the pin), so both spellings are accepted.
    A missing metric is Missing, never zero."""
    names = {base, base + "_total"}
    found = {k: e for k, e in diff["counters"].items() if _name(k) in names}
    if not found:
        raise Missing(f"{base} is not in {diff['_path']} (make the diff with 'scrape ... --all', and check "
                      "that the worker exports this metric)", diff["_path"])
    out = {}
    for k, e in found.items():
        if not isinstance(e, dict) or e.get("reset") or not _num(e.get("delta")):
            raise Missing(f"{k} has no usable delta in {diff['_path']} (reset or missing after)", diff["_path"])
        out[k] = e["delta"]
    return out


def gauge_series(diff: dict, name: str) -> dict[str, dict]:
    other = diff.get("other")
    if not isinstance(other, dict):
        raise Missing(f"{diff['_path']} has no gauges (make the diff with 'scrape ... --all')", diff["_path"])
    found = {k: e for k, e in other.items() if _name(k) == name}
    if not found:
        raise Missing(f"{name} is not in {diff['_path']}", diff["_path"])
    return found


def kv_usage_excess(main: dict, idles: list[dict]) -> tuple[float, list[dict]]:
    """Largest (usage after idle - usage before the run) over series and idle diffs.
    Each idle diff must cover a later interval of the same worker."""
    base = gauge_series(main, M_KV_USAGE)
    rows, worst = [], None
    if not idles:
        raise Missing("no post-to-idle diff was supplied for this worker")
    for idle in idles:
        after = gauge_series(idle, M_KV_USAGE)
        for key, e in base.items():
            b, a = e.get("before"), (after.get(key) or {}).get("after")
            if not (_num(b) and _num(a)):
                raise Missing(f"{key}: no before/after value in {main['_path']} / {idle['_path']}", idle["_path"])
            rows.append({"series": key, "baseline": b, "after_idle": a, "elapsed_wall_s": idle.get("elapsed_wall_s"),
                         "idle_diff": idle["_path"]})
            worst = a - b if worst is None else max(worst, a - b)
    assert worst is not None
    return worst, rows


# ---------------------------------------------------------------- trace


class Trace:
    def __init__(self, path: str):
        self.path = path
        rows = load_jsonl(path)
        regs = [r for r in rows if r.get("record") == "registration"]
        if len(regs) != 1:
            raise Missing(f"{path}: expected exactly one registration record, found {len(regs)} "
                          "(is this the output of instrumentation/parse_trace.py?)", path)
        self.reg = regs[0]
        self.requests = [r for r in rows if r.get("record") == "request"]


def transfer_id_for(rec: dict) -> str | None:
    """Client chunk id -> transfer id. The native proxy gives both workers its own uuid
    as X-Request-Id and uses 'xfer-<uuid>' as transfer id
    (examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:258, :266-270,
    :290-300, :317); a worker's chunk id is 'cmpl-<uuid>' or 'chatcmpl-<uuid>'
    (vllm/entrypoints/openai/completion/serving.py:141). Untested until GPU."""
    sid = rec.get("server_id")
    m = re.match(r"^(?:chatcmpl|cmpl)-(.+)$", sid) if isinstance(sid, str) else None
    return "xfer-" + m.group(1) if m else None


def local_record_for(rec: dict, trace: Trace) -> dict | None:
    """Colocated cell: the engine request id starts with the API request id
    (vllm/v1/engine/input_processor.py:353-371; interface/mooncake-pd.md 3.3)."""
    sid = rec.get("server_id")
    if not isinstance(sid, str):
        return None
    for t in trace.requests:
        rid = (t.get("local") or {}).get("req_id")
        if isinstance(rid, str) and (rid == sid or rid.startswith(sid + "-")):
            return t
    return None


def _layers(reg: dict, role: str) -> list[dict] | None:
    side = (reg.get("sides") or {}).get(role)
    return side.get("layers") if isinstance(side, dict) else None


def class_ledger(d_layers: list[dict], blocks: list, cls: str) -> tuple[int, int]:
    """(expected bytes, bytes of one block) for one class of layers registered on D.
    Expected = sum over layers of blocks requested for the layer's transfer group
    times the layer's page bytes (kv_layer event, instrumentation/README.md section 4)."""
    total = one = 0
    for layer in d_layers:
        if layer.get("class") != cls:
            continue
        g, page = layer.get("group"), layer.get("page_bytes")
        if not (isinstance(g, int) and 0 <= g < len(blocks) and _num(blocks[g]) and _num(page)):
            raise Missing(f"layer {layer.get('layer')}: no group, block count or page size to build the ledger")
        total += blocks[g] * page
        one += page
    return total, one


def ledger_row(t: dict, d_layers: list[dict]) -> dict:
    tr = t.get("transfer") or {}
    logical = tr.get("dst_blocks_by_group_logical")
    kernel = tr.get("dst_blocks_by_group_kernel")
    row: dict[str, Any] = {"transfer_id": t.get("transfer_id"), "measured_target": tr.get("bytes_target"),
                           "measured_draft": tr.get("bytes_draft")}
    if not isinstance(logical, list) or not logical:
        row["problem"] = "no destination block counts from D (recv_done)"
        return row
    if isinstance(kernel, list) and kernel != logical:
        # The connector may run a smaller kernel block size than the scheduler
        # (vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1347-1368);
        # page_bytes is per scheduler block.
        row["unsupported"] = "kernel and logical block counts differ; this ledger needs the kernel page size"
        return row
    row["expected_target"], row["one_block_target"] = class_ledger(d_layers, logical, "target")
    row["expected_draft"], row["one_block_draft"] = class_ledger(d_layers, logical, "draft")
    return row


# ---------------------------------------------------------------- manifest directory


class ManifestDir:
    def __init__(self, path: str):
        if not os.path.isdir(path):
            raise Missing(f"{path} is not a directory", path)
        self.path = path
        self.exit: dict[str, str] = {}
        tsv = os.path.join(path, "commands.tsv")
        if os.path.isfile(tsv):
            for line in _read_text(tsv).splitlines()[1:]:
                parts = line.split("\t")
                if len(parts) >= 3:
                    self.exit[parts[1]] = parts[2]

    def file(self, name: str) -> str:
        return os.path.join(self.path, name)

    def probe_lines(self, name: str) -> tuple[list[str], str]:
        """Output lines of one probe written by env/collect_manifest.sh `rec`."""
        path = self.file(name + ".txt")
        text = _read_text(path)
        if text.startswith("UNAVAILABLE"):
            raise Missing(f"probe {name}: {text.strip().splitlines()[0]}", path)
        rc = self.exit.get(name)
        if rc is None:
            raise Missing(f"probe {name} is not listed in commands.tsv", path)
        if rc != "0":
            raise Missing(f"probe {name} exited with status {rc}", path)
        lines = text.splitlines()
        if lines and lines[0].startswith("$ "):
            lines = lines[1:]
        return lines, path

    def probe_json(self, name: str) -> tuple[dict, str]:
        lines, path = self.probe_lines(name)
        start = next((i for i, ln in enumerate(lines) if ln.startswith("{")), None)
        if start is None:
            raise Missing(f"probe {name}: no JSON object in the output", path)
        try:
            obj, _ = json.JSONDecoder().raw_decode("\n".join(lines[start:]))
        except ValueError as e:
            raise Missing(f"probe {name}: invalid JSON: {e}", path) from e
        if not isinstance(obj, dict):
            raise Missing(f"probe {name}: JSON is not an object", path)
        return obj, path

    def kv(self, name: str) -> tuple[dict[str, str], str]:
        path = self.file(name)
        out = {}
        for line in _read_text(path).splitlines():
            if "=" in line and not line.startswith(" "):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
        return out, path

    def csv_rows(self, field: str) -> tuple[list[list[str]], str]:
        """`nvidia-smi --query-gpu=index,<field> --format=csv`: a header line, then one
        row per GPU. General nvidia-smi behaviour, not a vLLM interface; untested until GPU."""
        lines, path = self.probe_lines("gpu_query_" + field.replace(".", "_"))
        rows = [[c.strip() for c in ln.split(",", 1)] for ln in lines if ln.strip()]
        rows = [r for r in rows if len(r) == 2 and r[0].isdigit()]
        if not rows:
            raise Missing(f"probe gpu_query_{field}: no GPU rows", path)
        return rows, path

    def run_files(self, suffix: str, extra_dirs: list[str]) -> list[str]:
        dirs = list(extra_dirs)
        runs = os.path.join(self.path, "runs")
        if os.path.isdir(runs):
            dirs += [os.path.join(runs, d) for d in sorted(os.listdir(runs))]
        out = []
        for d in dirs:
            if os.path.isdir(d):
                out += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(suffix)]
        return out


def parse_readback(path: str) -> dict:
    """<name>.readback.txt written by launch/wait_ready.sh: 'SEEN [src]' / 'NOT SEEN [src]'
    followed by an indented line. The patterns are log templates read in the pinned
    source; whether they appear is untested until GPU."""
    lines = _read_text(path).splitlines()
    out: dict[str, Any] = {"path": path, "config": None, "name": None, "entries": []}
    m = re.match(r"^# Read-back for (\S+) \(config (\S+)\)", lines[0]) if lines else None
    if m:
        out["name"], out["config"] = m.group(1), m.group(2)
    for i, ln in enumerate(lines):
        m = re.match(r"^(SEEN|NOT SEEN)\s+\[(.*)\]\s*$", ln)
        if m:
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            out["entries"].append({"seen": m.group(1) == "SEEN", "src": m.group(2), "text": nxt})
    return out


def readback_seen(rb: dict, *needles: str) -> str | None:
    """Text of the first SEEN entry whose source or text contains one of the needles."""
    for e in rb["entries"]:
        if e["seen"] and any(n in e["src"] or n in e["text"] for n in needles):
            return e["text"]
    return None


# ---------------------------------------------------------------- launch records (every gate)

_ENV_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def parse_env_snapshot(text: str) -> dict[str, str]:
    """KEY="value", KEY='value' and KEY=value lines of a copy of launch/common.env;
    trailing comments are dropped."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        m = _ENV_LINE.match(line.strip())
        if not m:
            continue
        rest = m.group(2)
        if rest[:1] in ("'", '"'):
            end = rest.find(rest[0], 1)
            value = rest[1:end] if end > 0 else rest[1:]
        else:
            value = rest.split()[0] if rest.split() else ""
        out[m.group(1)] = value
    return out


def argv_value(argv: list[str], flag: str) -> str | None:
    """Value of the last `flag VALUE` or `flag=VALUE` in a one-argument-per-line argv."""
    value = None
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            value = argv[i + 1]
        elif a.startswith(flag + "="):
            value = a[len(flag) + 1:]
    return value


def _json_obj(text: str | None) -> dict | None:
    try:
        obj = json.loads(text) if text else None
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


class LaunchRecords:
    """Launch records that env/collect_manifest.sh --run-dir copies into <manifest>/runs/<run_id>/:
    deployment.txt, common.env.snapshot, <name>.argv.txt, <name>.cmd.sh, <name>.readback.txt
    (file names written by launch/_lib.sh; tested locally against stub executables only)."""

    def __init__(self, md: ManifestDir, extra_dirs: list[str]):
        self.snapshot_path = md.file("common.env.snapshot")
        self.snapshot: dict[str, str] | None = None
        self.snapshot_sha: str | None = None
        if os.path.isfile(self.snapshot_path):
            self.snapshot = parse_env_snapshot(_read_text(self.snapshot_path))
            self.snapshot_sha = sha256_file(self.snapshot_path)
        dirs = list(extra_dirs)
        runs_dir = md.file("runs")
        if os.path.isdir(runs_dir):
            dirs += [os.path.join(runs_dir, d) for d in sorted(os.listdir(runs_dir))]
        self.runs: list[dict] = []
        for d in dirs:
            if os.path.isdir(d):
                self.runs.append(self._run(d))

    @staticmethod
    def _run(d: str) -> dict:
        dep: dict[str, str] = {}
        dpath = os.path.join(d, "deployment.txt")
        if os.path.isfile(dpath):
            for line in _read_text(dpath).splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    dep.setdefault(k.strip(), v.strip())
        snap = os.path.join(d, "common.env.snapshot")
        run: dict[str, Any] = {
            "dir": d, "run_id": os.path.basename(d), "config": dep.get("config"),
            "common_env_sha256": dep.get("common_env_sha256"),
            "snapshot_sha": sha256_file(snap) if os.path.isfile(snap) else None,
            "workers": [], "proxies": [], "files": [p for p in (dpath, snap) if os.path.isfile(p)],
        }
        for f in sorted(os.listdir(d)):
            if not f.endswith(".argv.txt"):
                continue
            name = f[: -len(".argv.txt")]
            path = os.path.join(d, f)
            argv = _read_text(path).splitlines()
            cmd = os.path.join(d, name + ".cmd.sh")
            cmd_text = _read_text(cmd) if os.path.isfile(cmd) else ""
            port = argv_value(argv, "--port")
            rb = os.path.join(d, name + ".readback.txt")
            kv = _json_obj(argv_value(argv, "--kv-transfer-config"))
            entry = {
                "name": name, "argv": argv, "argv_path": path,
                # `exec env VAR=value ... vllm serve` lines of <name>.cmd.sh (launch/_lib.sh)
                "env": dict(re.findall(r"^\s+([A-Z_][A-Z0-9_]*)=(\S+) \\$", cmd_text, re.M)),
                "port": int(port) if port and port.isdigit() else None,
                "kv_role": kv.get("kv_role") if kv else None,
                "readback": parse_readback(rb) if os.path.isfile(rb) else None,
            }
            run["files"] += [p for p in (path, cmd if cmd_text else None, rb if entry["readback"] else None) if p]
            (run["workers"] if "serve" in argv else run["proxies"]).append(entry)
        return run

    def workers(self, configs: Iterable[str] | None = None) -> list[tuple[dict, dict]]:
        want = set(configs) if configs is not None else None
        return [(r, w) for r in self.runs for w in r["workers"] if want is None or r["config"] in want]

    def files(self) -> list[str]:
        return ([self.snapshot_path] if self.snapshot is not None else []) + [f for r in self.runs for f in r["files"]]


def load_launch(rep: Report, args: argparse.Namespace) -> tuple[ManifestDir | None, LaunchRecords | None]:
    ids = ["CFG.frozen.model_runner_v2", "CFG.frozen.launch_values", "CFG.frozen.common_env_frozen"]
    if not args.manifest:
        rep.ne_many(ids, "no --manifest was supplied (env/collect_manifest.sh --out ... --run-dir <run_dir> "
                         "after the gate's launches)")
        return None, None
    rep.inputs["manifest"] = [{"path": args.manifest}]
    try:
        md = ManifestDir(args.manifest)
        lr = LaunchRecords(md, args.run_dir or [])
    except Missing as e:
        rep.note(f"manifest: {e.reason}")
        rep.ne_many(ids, e.reason, [e.path])
        return None, None
    rep.inputs["common_env"] = {"path": lr.snapshot_path, "sha256": lr.snapshot_sha, "values": lr.snapshot}
    return md, lr


def check_runner(rep: Report, lr: LaunchRecords | None) -> None:
    """The trace patch emits draft_step only from the Model Runner V2 speculator
    (vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py, instrumentation/README.md
    risk 7). Under V1 the draft forward counts of Gates B and D cannot exist, so the runner is
    checked at every gate: configured default or v2, and the V2 start-up line
    (vllm/v1/worker/gpu_worker.py:517-518) read back from every worker."""
    cid = "CFG.frozen.model_runner_v2"
    if lr is None:
        return
    if lr.snapshot is None:
        rep.ne(cid, "the manifest has no common.env.snapshot", [lr.snapshot_path])
        return
    workers = lr.workers()
    if not workers:
        rep.ne(cid, "the manifest holds no worker launch record (collect_manifest.sh --run-dir)", lr.files())
        return
    choice = lr.snapshot.get("RUNNER_GENERATION")
    ev = lr.files()
    if choice not in ("default", "v1", "v2"):
        rep.ne(cid, f"RUNNER_GENERATION is {choice!r}: TODO(GATE-A)", ev)
        return
    no_rb = [f"{r['run_id']}/{w['name']}" for r, w in workers if w["readback"] is None]
    seen = {f"{r['run_id']}/{w['name']}": readback_seen(w["readback"], "Using V2 Model Runner") is not None
            for r, w in workers if w["readback"] is not None}
    forced_v1 = [f"{r['run_id']}/{w['name']}" for r, w in workers if w["env"].get("VLLM_USE_V2_MODEL_RUNNER") == "0"]
    measured = {"configured": choice, "v2_line_seen": seen, "VLLM_USE_V2_MODEL_RUNNER=0": forced_v1}
    if choice == "v1" or forced_v1 or not all(seen.values()):
        rep.put(cid, FAIL, measured, ev,
                "Model Runner V1 (configured, forced, or the 'Using V2 Model Runner' line was not read back on every "
                "worker). The trace patch has no V1 draft_step, so Gates B to D cannot pass: stop and ask "
                "(gates/RUNBOOK.md S17).")
    elif no_rb:
        rep.ne(cid, f"no read-back for: {no_rb}", ev)
    else:
        rep.present(cid, measured, ev)


def check_launch_values(rep: Report, gate: str, lr: LaunchRecords | None,
                        priors: dict[str, dict | None] | None = None) -> None:
    """Every worker command line of the gate against the frozen values (audit item 1;
    pilot-plan.md "Candidate environment and pinning"). From Gate B on, the cache budget,
    batch limits, memory fraction and chunking flags must also equal those recorded by the
    earlier gates' verdicts (a change is a stop condition, gates/RUNBOOK.md)."""
    cid = "CFG.frozen.launch_values"
    if lr is None:
        return
    workers = lr.workers()
    if not workers:
        rep.ne(cid, "the manifest holds no worker argv record (collect_manifest.sh --run-dir)", lr.files())
        return
    exp = rep.th.by_id[cid].get("expected") or {}
    want_len = str(rep.th.value("W.frozen.context_cap"))
    want_k = rep.th.value("D.frozen.k")[0]
    want_rev = rep.th.value("A.frozen.draft_revision")
    snap = lr.snapshot or {}
    problems: list[str] = []
    configs = {r["config"] for r in lr.runs if r["workers"] or r["proxies"]}
    for r in lr.runs:
        if (r["workers"] or r["proxies"]) and r["config"] not in GATE_CONFIGS[gate]:
            problems.append(f"{r['run_id']}: configuration {r['config']!r} is not one of Gate {gate}'s "
                            f"{sorted(GATE_CONFIGS[gate])}")
    for c in sorted(GATE_CONFIGS[gate] - configs):
        problems.append(f"no launch record of {c}")
    budgets: dict[tuple, list[str]] = {}
    specs: dict[str, list[str]] = {}
    for r, w in workers:
        a, tag = w["argv"], f"{r['run_id']}/{w['name']}"
        bad = [] if lr.snapshot is not None else ["no common.env.snapshot to compare with"]
        if argv_value(a, "--max-model-len") != want_len:
            bad.append(f"--max-model-len {argv_value(a, '--max-model-len')!r}, frozen {want_len}")
        if "--no-enable-prefix-caching" not in a or "--enable-prefix-caching" in a:
            bad.append("prefix caching is not switched off")
        rev, trev, target = argv_value(a, "--revision"), argv_value(a, "--tokenizer-revision"), snap.get("TARGET_REVISION")
        if not (isinstance(rev, str) and re.fullmatch(r"[0-9a-f]{40}", rev) and rev == trev == target):
            bad.append(f"target revision {rev!r} / tokenizer revision {trev!r}, common.env {target!r}")
        if argv_value(a, "--dtype") != snap.get("DTYPE"):
            bad.append(f"--dtype {argv_value(a, '--dtype')!r}, common.env {snap.get('DTYPE')!r}")
        backend, got = snap.get("ATTENTION_BACKEND"), argv_value(a, "--attention-backend")
        if got != (None if backend in (None, "", "auto") else backend):
            bad.append(f"--attention-backend {got!r}, common.env {backend!r}")
        sc_raw = argv_value(a, "--speculative-config")
        if r["config"] in SPEC_CONFIGS:
            sc = _json_obj(sc_raw)
            if sc is None:
                bad.append("no readable --speculative-config")
            else:
                if sc.get("model") != exp.get("draft_model"):
                    bad.append(f"draft model {sc.get('model')!r}")
                if sc.get("revision") != want_rev:
                    bad.append(f"draft revision {sc.get('revision')!r}")
                if not _eq(sc.get("num_speculative_tokens"), want_k):
                    bad.append(f"num_speculative_tokens {sc.get('num_speculative_tokens')!r}, frozen K={want_k}")
                specs.setdefault(json.dumps(sc, sort_keys=True), []).append(tag)
        elif sc_raw is not None:
            bad.append("a target-only configuration was launched with --speculative-config")
        if r["config"] in ("M2", "M4"):
            kv = _json_obj(argv_value(a, "--kv-transfer-config")) or {}
            if w["kv_role"] not in ("kv_producer", "kv_consumer"):
                bad.append(f"kv_role {w['kv_role']!r}")
            if w["kv_role"] == "kv_consumer" and kv.get("kv_load_failure_policy") != exp.get("kv_load_failure_policy"):
                bad.append(f"decode kv_load_failure_policy {kv.get('kv_load_failure_policy')!r}")
        elif argv_value(a, "--kv-transfer-config") is not None:
            bad.append("a colocated configuration was launched with --kv-transfer-config")
        chunk = "on" if "--enable-chunked-prefill" in a else ("off" if "--no-enable-chunked-prefill" in a else None)
        budgets.setdefault(tuple(argv_value(a, f) for f in BUDGET_FLAGS) + (chunk,), []).append(tag)
        problems += [f"{tag}: {b}" for b in bad]
    for r in lr.runs:
        if r["config"] in ("M2", "M4"):
            roles = sorted(str(w["kv_role"]) for w in r["workers"])
            if roles != ["kv_consumer", "kv_producer"]:
                problems.append(f"{r['run_id']}: worker roles {roles}, expected one producer and one consumer")
    names = BUDGET_FLAGS + ("chunked_prefill",)
    if len(budgets) > 1:
        problems.append("workers differ in cache budget, block size, compilation, dtype, backend or chunking flags: "
                        + json.dumps([dict(zip(names, k), workers=v) for k, v in budgets.items()]))
    elif budgets:
        rep.inputs["launch_budget"] = dict(zip(names, next(iter(budgets))))
        for g, v in sorted((priors or {}).items()):
            if g == "A" or v is None:
                continue
            then = (v.get("inputs") or {}).get("launch_budget")
            if then != rep.inputs["launch_budget"]:
                problems.append(f"launch budget flags differ from Gate {g}'s: {then} -> {rep.inputs['launch_budget']}")
    if len(specs) > 1:
        problems.append(f"workers run different speculative configurations (same drafter and K required): {specs}")
    rep.cmp(cid, len(problems), lr.files(), f"{len(workers)} worker command lines" +
            (f"; {'; '.join(problems[:6])}" if problems else ""))


def check_common_env(rep: Report, gate: str, lr: LaunchRecords | None, priors: dict[str, dict | None]) -> None:
    """common.env is frozen from Gate B on: every run of the gate was launched with the file
    the manifest recorded, and that file equals the one recorded by the earlier gates."""
    cid = "CFG.frozen.common_env_frozen"
    if lr is None:
        return
    if lr.snapshot is None:
        rep.ne(cid, "the manifest has no common.env.snapshot", [lr.snapshot_path])
        return
    problems = []
    for r in lr.runs:
        if r["snapshot_sha"] is None and r["common_env_sha256"] is None:
            problems.append(f"{r['run_id']}: no record of the common.env it was launched with")
        for label, v in (("common.env.snapshot", r["snapshot_sha"]), ("deployment.txt", r["common_env_sha256"])):
            if v is not None and v != lr.snapshot_sha:
                problems.append(f"{r['run_id']}: {label} sha256 {v} differs from the manifest's {lr.snapshot_sha}")
    ev = lr.files()
    need = {"A": [], "B": ["A"], "C": ["B"], "D": ["B", "C"]}[gate]
    for g in need:
        v = priors.get(g)
        if v is None:
            rep.ne(cid, f"no readable Gate {g} verdict to compare common.env with (--gate-{g.lower()}-verdict)", ev)
            return
        ev.append(v["_path"])
        rec = (v.get("inputs") or {}).get("common_env") or {}
        if g == "A":
            before, now = rec.get("values"), lr.snapshot
            if not isinstance(before, dict):
                problems.append("the Gate A verdict records no common.env values")
                continue
            changed = sorted(k for k in set(before) | set(now) if k not in PD_SETUP_KEYS and before.get(k) != now.get(k))
            if changed:
                problems.append(f"common.env keys changed since Gate A: {changed}")
        elif rec.get("sha256") != lr.snapshot_sha:
            problems.append(f"common.env sha256 {lr.snapshot_sha} differs from Gate {g}'s {rec.get('sha256')}")
    rep.cmp(cid, len(problems), ev, "; ".join(problems[:6]))


# ---------------------------------------------------------------- earlier verdicts


def load_prior(rep: Report, key: str, path: str | None) -> dict | None:
    if not path:
        return None
    rep.inputs[key] = [{"path": path, "sha256": sha256_file(path)}]
    try:
        v = load_json(path)
    except Missing as e:
        rep.note(f"{key}: {e.reason}")
        return None
    if not isinstance(v, dict):
        rep.note(f"{key}: {path} is not a verdict of this tool")
        return None
    v["_path"], v["_sha256"] = path, sha256_file(path)
    return v


def _recorded_sha(v: dict, key: str) -> str | None:
    rows = (v.get("inputs") or {}).get(key)
    if isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict):
        return rows[0].get("sha256")
    return None


def check_prior_gates(rep: Report, gate: str, priors: dict[str, dict | None],
                      refs: list[tuple[str, str, str]]) -> None:
    """The earlier gates passed (canonical thresholds) and the reference evidence supplied
    now is the evidence they judged. refs: (input key now, earlier gate, input key there)."""
    cid = "CFG.frozen.prior_gates_and_references"
    need = {"B": ["A"], "C": ["B"], "D": ["B", "C"]}[gate]
    missing = [g for g in need if priors.get(g) is None]
    if missing:
        rep.ne(cid, "no readable earlier verdict: " + ", ".join(f"--gate-{g.lower()}-verdict" for g in missing))
        return
    problems, ev = [], [priors[g]["_path"] for g in need]  # type: ignore[index]
    for g in need:
        v = priors[g]
        assert v is not None
        if v.get("gate") != g:
            problems.append(f"{v['_path']} is a Gate {v.get('gate')} verdict, not Gate {g}")
        if (v.get("frozen") or {}).get("verdict") != PASS:
            problems.append(f"Gate {g} frozen verdict is {(v.get('frozen') or {}).get('verdict')!r}, not 'pass'")
        if v.get("thresholds_canonical") is not True or v.get("thresholds_sha256") != CANONICAL_THRESHOLDS_SHA256:
            problems.append(f"Gate {g} was checked with a non-canonical thresholds file")
    for key_now, g, key_then in refs:
        now = (rep.inputs.get(key_now) or [{}])[0].get("sha256")
        then = _recorded_sha(priors[g], key_then)  # type: ignore[arg-type]
        if now is None:
            rep.ne(cid, f"--{key_now.replace('_', '-')} was not supplied", ev)
            return
        if now != then:
            problems.append(f"{key_now} (sha256 {now}) is not the {key_then} that Gate {g} judged ({then})")
    if gate == "D":
        then = _recorded_sha(priors["C"], "gate_b_verdict")  # type: ignore[arg-type]
        if then != priors["B"]["_sha256"]:  # type: ignore[index]
            problems.append("the Gate C verdict was made against another Gate B verdict")
    rep.cmp(cid, len(problems), ev, "; ".join(problems[:6]))


# ---------------------------------------------------------------- provenance and output sanity


def check_provenance(rep: Report, lr: LaunchRecords | None, roles: list[tuple[Run | None, str, str]]) -> None:
    """Client runs are the cells they claim to be. roles: (run, kind, where) with kind
    'target' (M1, M2: no per-request speculative block), 'spec' (M3, M4: one on every
    success) or 'control'; where 'M1'/'M3' (a colocated worker port of that config),
    'proxy' (the proxy of the P/D run), 'decode' (the decode worker of the P/D run) or
    'reference' (an earlier gate's run, tied to it by CFG.frozen.prior_gates_and_references)."""
    cid = "CFG.frozen.records_provenance"
    present = [(r, k, w) for r, k, w in roles if r is not None]
    if not present or len(present) != len(roles):
        rep.ne(cid, "a client run is missing", [f for r, _k, _w in present for f in r.files])
        return
    files = [f for r, _k, _w in present for f in r.files]
    problems: list[str] = []
    by_sha: dict[str | None, list[str]] = {}
    for r, _k, _w in present:
        by_sha.setdefault(sha256_file(r.path), []).append(f"{r.key}={r.path}")
    for sha, names in by_sha.items():
        if len(names) > 1:
            problems.append(f"one file is supplied in several roles: {names}")
    for r, kind, _w in present:
        ok = [rec for rec in r.records if rec.get("status") == "success"]
        if kind == "target" and any(spec_block(rec) is not None for rec in ok):
            problems.append(f"{r.key}: a target-only run carries per-request speculative metrics")
        if kind == "spec" and any(spec_block(rec) is None for rec in ok):
            problems.append(f"{r.key}: a speculative run has successful requests without speculative metrics")
    local = [(r, w) for r, _k, w in present if w != "reference"]
    if local and lr is None:
        rep.ne(cid, "no --manifest: the endpoints of this gate's runs cannot be tied to its launches", files)
        return
    if lr is not None:
        files += lr.files()
        pd_cfg = [c for c in ("M2", "M4") if c in {x["config"] for x in lr.runs}]
        ports = {
            "M1": {w["port"] for _r, w in lr.workers(["M1"])},
            "M3": {w["port"] for _r, w in lr.workers(["M3"])},
            "proxy": {argv_value(p["argv"], "--port") for r in lr.runs if r["config"] in pd_cfg for p in r["proxies"]},
            "decode": {w["port"] for _r, w in lr.workers(pd_cfg) if w["kv_role"] == "kv_consumer"},
        }
        ports["proxy"] = {int(p) for p in ports["proxy"] if p and p.isdigit()}
        for r, where in local:
            if r.port() is None or r.port() not in ports.get(where, set()):
                problems.append(f"{r.key}: endpoint {r.endpoint()!r} is not the {where} port {sorted(ports.get(where, set()))} "
                                "of this gate's launch records")
    limit = rep.th.value("BUDGET.frozen.request_timeout_s")
    for r, _k, w in present:
        t = r.request_timeout_s()
        if w != "reference" and not (_num(t) and 0 < t <= limit):
            rep.note(f"{r.key}: request timeout {t!r} s is not set at or below {limit} s "
                     "(BUDGET.frozen.request_timeout_s); a hang could have run that long on paid time.")
    rep.cmp(cid, len(problems), files, "; ".join(problems[:6]))


def _nonfinite(x: Any) -> bool:
    if isinstance(x, float):
        return x != x or x in (float("inf"), float("-inf"))
    if isinstance(x, dict):
        return any(_nonfinite(v) for v in x.values())
    if isinstance(x, list):
        return any(_nonfinite(v) for v in x)
    return False


def degenerate_reason(rec: dict, min_len: int) -> str | None:
    """pilot-plan.md asks for finite outputs and the audit stops on NaNs. Two cheap signs of
    a broken path in a successful record: one token id repeated over the whole output (at
    least min_len tokens), or a non-finite number anywhere in the record (logprobs,
    speculative metrics)."""
    if rec.get("status") != "success":
        return None
    ids = rec.get("output_token_ids")
    if isinstance(ids, list) and len(ids) >= min_len and len({json.dumps(i) for i in ids}) == 1:
        return f"one token id ({ids[0]!r}) repeated over all {len(ids)} output tokens"
    if _nonfinite({k: v for k, v in rec.items() if k != "events"}):
        return "a non-finite number in the record"
    return None


def check_degenerate(rep: Report) -> None:
    cid = "OUT.frozen.no_degenerate_output"
    if not rep.runs:
        rep.ne(cid, "no client records were supplied")
        return
    min_len = rep.th.param(cid, "min_output_tokens")
    bad = [f"{r.key}:{rec.get('request_id')}: {why}" for r in rep.runs for rec in r.records
           if (why := degenerate_reason(rec, min_len))]
    rep.cmp(cid, len(bad), [f for r in rep.runs for f in r.files],
            f"{sum(len(r.records) for r in rep.runs)} records" + (f"; {bad[:5]}" if bad else ""))


# --------------------------------------------------------------------------
# Shared checks
# --------------------------------------------------------------------------


def _ts(value: Any) -> _dt.datetime:
    if not isinstance(value, str):
        raise ValueError(f"not a timestamp: {value!r}")
    t = _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError(f"timestamp without a UTC offset: {value!r}")
    return t


def _utc(t: _dt.datetime) -> str:
    return t.astimezone(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_budget(rep: Report, path: str | None, as_of: str | None) -> None:
    """Budget log (gates/RUNBOOK.md "Budget log"). --as-of is the UTC time of this check.
    The log must be current: an entry still open, or the last entry closed no more than
    BUDGET.frozen.log_current's max_minutes_after_last_entry_end before --as-of; and every
    client run of this verdict must have started inside a logged entry."""
    ids = ["BUDGET.frozen.gpu_hours_cap", "BUDGET.frozen.price_ceiling", "BUDGET.frozen.quote_recorded",
           "BUDGET.frozen.log_current"]
    if not path:
        rep.ne_many(ids, "no --budget-log was supplied")
        return
    rep.inputs["budget_log"] = [{"path": path, "sha256": sha256_file(path)}]
    try:
        log = load_json(path)
        if not isinstance(log, dict) or not isinstance(log.get("entries"), list):
            raise Missing(f"{path}: expected an object with an 'entries' list", path)
    except Missing as e:
        rep.ne_many(ids, e.reason, [path])
        return
    price = log.get("price_per_gpu_hour_usd")
    if not (_num(price) and price > 0):
        price = None  # 0.0 is the template's "not filled in" value, not a free machine

    spans: list[tuple[_dt.datetime, _dt.datetime, Any, bool, Any]] = []
    try:
        now = _ts(as_of) if as_of else None
        total = 0.0
        for e in log["entries"]:
            start = _ts(e.get("start_utc"))
            is_open = not e.get("end_utc")
            if is_open and now is None:
                raise ValueError(f"entry {e.get('label')!r} is still open; pass --as-of (the UTC time of this check)")
            end = now if is_open else _ts(e.get("end_utc"))
            assert end is not None
            gpus = e.get("gpus_billed", log.get("gpus_billed"))
            if not (_num(gpus) and gpus > 0):
                raise ValueError(f"entry {e.get('label')!r} has no gpus_billed")
            if end < start:
                raise ValueError(f"entry {e.get('label')!r} ends before it starts")
            spans.append((start, end, e.get("label"), is_open, gpus))
            total += (end - start).total_seconds() / 3600.0 * gpus
        spans.sort(key=lambda x: x[0])
        for (s0, e0, l0, _o0, _g0), (s1, _e1, l1, _o1, _g1) in zip(spans, spans[1:]):
            if s1 < e0:
                raise ValueError(f"entries {l0!r} and {l1!r} overlap")
        if not spans:
            raise ValueError("the log has no entries")
    except ValueError as e:
        rep.ne_many(["BUDGET.frozen.gpu_hours_cap", "BUDGET.frozen.log_current"], f"{path}: {e}", [path])
        spans = []
    else:
        cap = rep.th.value("BUDGET.frozen.gpu_hours_cap")
        left = cap - total
        gpus_now = spans[-1][4]
        detail = f"{len(spans)} entries; {round(total, 4)} GPU-hours used, {round(left, 4)} left under the cap"
        if price is not None:
            detail += f"; ${total * price:.2f} of GPU time at ${price}/GPU-hour (storage and setup are separate)"
        if spans[-1][3] and now is not None and left > 0:
            detail += f"; at {gpus_now} GPUs the cap is reached at {_utc(now + _dt.timedelta(hours=left / gpus_now))}"
        rep.cmp("BUDGET.frozen.gpu_hours_cap", round(total, 4), [path], detail)

    if price is not None:
        rep.cmp("BUDGET.frozen.price_ceiling", price, [path])
    else:
        rep.ne("BUDGET.frozen.price_ceiling", "price_per_gpu_hour_usd is not a positive number in the budget log", [path])
    quote = log.get("quote_source")
    if isinstance(quote, str) and quote.strip() and price is not None:
        rep.present("BUDGET.frozen.quote_recorded", quote.strip(), [path])
    else:
        rep.ne("BUDGET.frozen.quote_recorded", "quote_source (where the two-GPU quote was read) or the price is missing", [path])

    if not spans:
        return
    cid = "BUDGET.frozen.log_current"
    if now is None:
        rep.ne(cid, "no --as-of (the UTC time of this check): whether the log is current cannot be judged", [path])
        return
    limit = rep.th.param(cid, "max_minutes_after_last_entry_end")
    problems = []
    last_end, last_open = max(sp[1] for sp in spans), any(sp[3] for sp in spans)
    if not last_open and (now - last_end).total_seconds() > 60 * limit:
        problems.append(f"every entry is closed and the last ended at {_utc(last_end)}, more than {limit} minutes "
                        f"before this check ({_utc(now)}); log the session that is running")
    if now < last_end:
        problems.append(f"--as-of {_utc(now)} is before the end of the last entry ({_utc(last_end)})")
    files = [path]
    for r in rep.runs:
        t = r.start_wall_time()
        files += r.files
        if t is None:
            rep.ne(cid, f"{r.key}: the run manifest records no start_wall_time to place it in the budget log", files)
            return
        when = _dt.datetime.fromtimestamp(t, _dt.timezone.utc)
        if not any(sp[0] <= when <= sp[1] for sp in spans):
            problems.append(f"{r.key} started at {_utc(when)}, outside every budget-log entry")
    rep.cmp(cid, len(problems), files, "; ".join(problems[:6]) or f"{len(rep.runs)} client runs inside logged entries")


def load_prompts(path: str) -> tuple[dict[str, dict], dict | None, list[str]]:
    rows = {str(r.get("prompt_id")): r for r in load_jsonl(path)}
    mpath = path + ".manifest.json"
    manifest = load_json(mpath) if os.path.isfile(mpath) else None
    return rows, manifest if isinstance(manifest, dict) else None, [path] + ([mpath] if manifest else [])


def check_workload(rep: Report, primary: Run | None, all_runs: list[Run], prompts_path: str | None) -> None:
    """W.* criteria. `primary` is the run that sends each prompt of the set once."""
    runs = [r for r in all_runs if r is not None]
    recs = [rec for r in runs for rec in r.records]
    files = [f for r in runs for f in r.files]
    if not recs:
        rep.ne_many(["W.frozen.max_output_tokens", "W.frozen.context_cap", "W.frozen.prompt_tokens_match"],
                    "no client records were supplied")
    else:
        caps = [rec.get("max_tokens_requested") for rec in recs]
        sizes = [rec.get("prompt_tokens_expected") for rec in recs]
        if all(_num(c) for c in caps):
            rep.cmp("W.frozen.max_output_tokens", max(caps), files)
        else:
            rep.ne("W.frozen.max_output_tokens", "a record has no max_tokens_requested", files)
        if all(_num(c) for c in caps) and all(_num(s) for s in sizes):
            rep.cmp("W.frozen.context_cap", max(s + c for s, c in zip(sizes, caps)), files)
        else:
            rep.ne("W.frozen.context_cap", "a record has no prompt_tokens_expected or max_tokens_requested", files)
        ok = [rec for rec in recs if rec.get("status") == "success"]
        if ok:
            bad = [rec["request_id"] for rec in ok if rec.get("prompt_tokens_match") is not True]
            rep.cmp("W.frozen.prompt_tokens_match", len(bad), files, f"first: {bad[:5]}" if bad else "")
        else:
            rep.ne("W.frozen.prompt_tokens_match", "no successful request to compare", files)

    need_prompts = ["W.frozen.length_classes", "W.frozen.unique_prompts", "W.frozen.no_shared_prefix",
                    "W.frozen.thinking_disabled"]
    if not prompts_path:
        rep.ne_many(need_prompts, "no --prompts file was supplied")
        return
    rep.inputs["prompts"] = [{"path": prompts_path, "sha256": sha256_file(prompts_path)}]
    try:
        prompts, pman, pfiles = load_prompts(prompts_path)
    except Missing as e:
        rep.ne_many(need_prompts, e.reason, [prompts_path])
        return
    if primary is None:
        rep.ne_many(["W.frozen.length_classes", "W.frozen.unique_prompts"], "the run that sends the prompt set is missing")
    else:
        used = [str(rec.get("prompt_id")) for rec in primary.records]
        unknown = sorted({p for p in used if p not in prompts})
        ev = primary.files + pfiles
        if unknown:
            rep.ne_many(["W.frozen.length_classes", "W.frozen.unique_prompts"],
                        f"records name prompts that are not in the prompts file: {unknown[:5]}", ev)
        else:
            targets = sorted({prompts[p].get("target_tokens") for p in used if _num(prompts[p].get("target_tokens"))})
            rep.cmp("W.frozen.length_classes", targets, ev)
            hashes = [prompts[p].get("token_ids_sha256") for p in set(used)]
            if any(not h for h in hashes):
                rep.ne("W.frozen.unique_prompts", "a prompt has no token_ids_sha256", ev)
            else:
                dup = (len(used) - len(set(used))) + (len(hashes) - len(set(hashes)))
                rep.cmp("W.frozen.unique_prompts", dup, ev, f"{len(used)} requests, {len(set(used))} prompts")
    if pman is None:
        rep.ne_many(["W.frozen.no_shared_prefix", "W.frozen.thinking_disabled"],
                    f"{prompts_path}.manifest.json is missing", pfiles)
        return
    lcp, pre = pman.get("max_pairwise_lcp"), pman.get("template_prefix_len")
    if _num(lcp) and _num(pre):
        rep.cmp("W.frozen.no_shared_prefix", lcp - pre, pfiles, f"max_pairwise_lcp={lcp}, template_prefix_len={pre}")
    else:
        rep.ne("W.frozen.no_shared_prefix", "max_pairwise_lcp or template_prefix_len is not in the prompts manifest", pfiles)
    kw = pman.get("chat_template_kwargs")
    if pman.get("render") == "chat" and isinstance(kw, dict) and isinstance(kw.get("enable_thinking"), bool):
        rep.cmp("W.frozen.thinking_disabled", kw["enable_thinking"], pfiles)
    else:
        rep.ne("W.frozen.thinking_disabled", "the prompts manifest does not record chat rendering with an "
               "explicit enable_thinking", pfiles)


def count_invalid(rep: Report, cid: str, runs: list[Run | None], what: str) -> None:
    present = [r for r in runs if r is not None]
    if len(present) != len(runs) or not present:
        rep.ne(cid, f"{what}: a run is missing", [f for r in present for f in r.files])
        return
    recs = [rec for r in present for rec in r.records]
    files = [f for r in present for f in r.files]
    if not recs:
        rep.ne(cid, f"{what}: no request records", files)
        return
    bad = [rec["request_id"] for rec in recs if not valid_output(rec)]
    rep.cmp(cid, len(bad), files, f"{len(recs)} requests" + (f"; first invalid: {bad[:5]}" if bad else ""))


def check_greedy_compare(rep: Report, cid: str, a: Run | None, b: Run | None, la: str, lb: str) -> None:
    if a is None or b is None:
        rep.ne(cid, f"{la} or {lb} records are missing")
        return
    files = a.files + b.files
    cmpd = compare_outputs(a.records, b.records)
    if cmpd["n_common"] == 0 or cmpd["n_common"] != cmpd["n_a"] or cmpd["n_common"] != cmpd["n_b"]:
        rep.ne(cid, f"the two runs do not cover the same prompts ({la}: {cmpd['n_a']}, {lb}: {cmpd['n_b']}, "
                    f"common: {cmpd['n_common']})", files)
        return
    if cmpd["n_comparable"] != cmpd["n_common"]:
        rep.ne(cid, f"only {cmpd['n_comparable']} of {cmpd['n_common']} prompt pairs are both successful", files)
        return
    measured = {"pairs": cmpd["n_comparable"], "exact_match": cmpd["n_exact"], "units": cmpd["units"]}
    rep.present(cid, measured, files, "diagnostic; see 'attention' for mismatches")
    if cmpd["mismatches"]:
        rep.note(f"{cid}: {len(cmpd['mismatches'])} of {cmpd['n_comparable']} greedy outputs differ between {la} "
                 f"and {lb} (first: {cmpd['mismatches'][:3]}). pilot-plan.md: differences 'must be investigated "
                 "rather than automatically classified as connector corruption'.")


def check_rejected(rep: Report, cid: str, runs: list[Run | None]) -> None:
    """Proposed minus accepted draft tokens over the speculative runs: the correctness probes
    need rejected prefixes as well as accepted ones (0 < accepted < proposed)."""
    present = [r for r in runs if r is not None]
    files = [f for r in present for f in r.files]
    if len(present) != len(runs):
        rep.ne(cid, "a speculative run is missing", files)
        return
    tot = spec_totals([rec for r in present for rec in r.records])
    if tot["n"] == 0 or tot["missing"]:
        rep.ne(cid, f"{tot['missing']} of {tot['n']} successful requests carry no per-request speculative metrics", files)
        return
    rep.cmp(cid, tot["drafted"] - tot["accepted"], files, f"accepted {tot['accepted']} of {tot['drafted']} proposed")


# --------------------------------------------------------------------------
# Gate A
# --------------------------------------------------------------------------


def gate_a(rep: Report, args: argparse.Namespace) -> None:
    m1 = opt_run(rep, "m1_smoke", args.m1_smoke)
    m3 = [opt_run(rep, "m3_smoke", p) for p in (args.m3_smoke or [])]
    md, lr = load_launch(rep, args)
    check_runner(rep, lr)
    check_launch_values(rep, "A", lr)
    check_common_env(rep, "A", lr, {})
    check_provenance(rep, lr, [(m1, "target", "M1")] + ([(r, "spec", "M3") for r in m3] or [(None, "spec", "M3")]))

    if args.m1_smoke:
        count_invalid(rep, "A.frozen.target_loads", [m1], "M1 smoke")
    if m3 and all(r is not None for r in m3):
        runs = [r for r in m3 if r is not None]
        files = [f for r in runs for f in r.files]
        recs = [rec for r in runs for rec in r.records]
        if recs:
            bad = [rec["request_id"] for rec in recs if not valid_output(rec) or spec_block(rec) is None]
            rep.cmp("A.frozen.draft_loads", len(bad), files, f"{len(recs)} requests")
        both_gpus_operate(rep, md, lr, runs)

    if md is None:
        return

    def guarded(cids: list[str], fn) -> None:
        try:
            fn()
        except Missing as e:
            rep.ne_many(cids, e.reason, [e.path])

    def gpus() -> None:
        rows, path = md.csv_rows("name")
        names = [r[1] for r in rows]
        rep.cmp("A.frozen.gpu_count", len(rows), [path])
        rep.cmp("A.frozen.gpu_models_identical", len(set(names)), [path], f"names: {names}")
        rep.cmp("A.frozen.gpu_model_allowed", names, [path])

    guarded(["A.frozen.gpu_count", "A.frozen.gpu_models_identical", "A.frozen.gpu_model_allowed"], gpus)

    def version() -> None:
        kv, path = md.kv("vllm_pin_check.txt")
        installed = kv.get("installed_version", "")
        if not installed or installed.startswith("NOT INSTALLED"):
            raise Missing("vllm_pin_check.txt has no installed version", path)
        rep.cmp("A.frozen.vllm_version", installed.split("+", 1)[0], [path], f"installed_version={installed}")

    guarded(["A.frozen.vllm_version"], version)

    def commit() -> None:
        # installed_commit= is written by env/collect_manifest.sh from vllm/_version.py
        # (setuptools-scm commit_id), from a '+g<sha>' version suffix, or from the source
        # checkout the wheel was built from. A release wheel may carry none of these; the
        # check is then not evaluable, never a pass. Untested until GPU.
        kv, path = md.kv("vllm_pin_check.txt")
        got = kv.get("installed_commit", "")
        want = rep.th.value("A.frozen.vllm_commit")
        m = re.fullmatch(r"g?([0-9a-f]{7,40})", got)
        if not m:
            raise Missing(f"vllm_pin_check.txt records no installed commit ({got[:60]!r})", path)
        ok = want.startswith(m.group(1))
        rep.put("A.frozen.vllm_commit", PASS if ok else FAIL, got, [path],
                f"source: {kv.get('installed_commit_source', 'not stated')}"
                + ("" if ok else f"; the pinned commit is {want}"))

    guarded(["A.frozen.vllm_commit"], commit)

    def target() -> None:
        kv, mpath = md.kv("manifest.txt")
        rev = kv.get("target_revision_configured", "")
        cache, cpath = md.probe_json("hf_cache_target")
        if not re.fullmatch(r"[0-9a-f]{40}", rev):
            rep.ne_many(["A.frozen.target_revision_frozen", "A.frozen.chat_template_hash_recorded"],
                        f"TARGET_REVISION is not a 40-hex commit ({rev!r}): TODO(GATE-A)", [mpath])
            return
        if cache.get("pinned_revision") != rev or cache.get("verdict") != "PINNED_SNAPSHOT_PRESENT":
            rep.put("A.frozen.target_revision_frozen", FAIL, cache.get("verdict"), [mpath, cpath],
                    "the cache does not hold the configured revision")
        else:
            rep.present("A.frozen.target_revision_frozen", rev, [mpath, cpath])
        snap = (cache.get("snapshots") or {}).get(rev) or {}
        digest = snap.get("chat_template_in_tokenizer_config_sha256")
        if not digest:
            for name, info in (snap.get("files") or {}).items():
                if os.path.basename(name) == "chat_template.jinja" and isinstance(info, dict) and info.get("sha256"):
                    digest = info["sha256"]
        if digest:
            rep.present("A.frozen.chat_template_hash_recorded", digest, [cpath])
        else:
            rep.ne("A.frozen.chat_template_hash_recorded", "no chat-template hash for the pinned snapshot", [cpath])

    guarded(["A.frozen.target_revision_frozen", "A.frozen.chat_template_hash_recorded"], target)

    def draft() -> None:
        cache, path = md.probe_json("hf_cache_draft")
        want = rep.th.value("A.frozen.draft_revision")
        snaps = sorted((cache.get("snapshots") or {}).keys())
        if not snaps:
            raise Missing("no draft snapshot in the Hugging Face cache", path)
        detail = f"snapshots present: {snaps}; pinned_revision in the probe: {cache.get('pinned_revision')}"
        if want not in snaps:
            rep.cmp("A.frozen.draft_revision", snaps[0], [path], detail)
            return
        # The snapshot directory must hold the weights, not only exist (an interrupted
        # download leaves a directory behind). File names: the hub probe of collect_manifest.sh.
        files = ((cache["snapshots"][want] or {}).get("files") or {})

        def present(name: str) -> bool:
            info = files.get(name)
            return isinstance(info, dict) and info.get("exists") is True and _num(info.get("size")) and info["size"] > 0

        weights = sorted(n for n in files if n.endswith(".safetensors") and present(n))
        if not present("config.json") or not weights:
            rep.put("A.frozen.draft_revision", FAIL, {"revision": want, "config.json": present("config.json"),
                                                      "safetensors": weights}, [path],
                    detail + "; the pinned draft snapshot lacks a non-empty config.json or *.safetensors file")
        else:
            rep.cmp("A.frozen.draft_revision", want, [path], detail + f"; weights: {weights}")

    guarded(["A.frozen.draft_revision"], draft)

    def image() -> None:
        kv, path = md.kv("container_image.txt")
        img = kv.get("operator_supplied_image", "")
        if re.search(r"@sha256:[0-9a-f]{64}$", img):
            rep.present("A.frozen.image_digest_recorded", img, [path])
        else:
            raise Missing(f"no repo@sha256:<digest> recorded ({img[:60]!r})", path)

    guarded(["A.frozen.image_digest_recorded"], image)

    def python_side() -> None:
        tm, tpath = md.probe_json("python_torch_mooncake")
        pk, ppath = md.probe_json("python_packages")
        packages = pk.get("packages") or {}
        moon = {n: v for n, v in packages.items() if n.startswith("mooncake-transfer-engine") and v != "not installed"}
        if tm.get("mooncake_engine_import") != "ok":
            rep.put("A.frozen.mooncake_import_ok", FAIL, tm.get("mooncake_engine_import"), [tpath],
                    "import mooncake.engine failed; the measured value is the error. A wheel for the wrong "
                    "CUDA major fails with a missing libcudart (docs/features/mooncake_connector_usage.md:15)")
        elif len(moon) != 1:
            rep.put("A.frozen.mooncake_import_ok", FAIL, moon, [tpath, ppath],
                    "exactly one Mooncake package must be installed; both provide the 'mooncake' module")
        else:
            rep.present("A.frozen.mooncake_import_ok", moon, [tpath, ppath])
        if "torch_error" in tm or not _num(tm.get("device_count")):
            raise Missing(f"torch probe failed: {tm.get('torch_error')}", tpath)
        rep.cmp("A.frozen.cuda_devices_visible", tm["device_count"], [tpath])
        devs = tm.get("devices") or []
        if devs and all(isinstance(d.get("can_access_peer"), dict) and d["can_access_peer"] for d in devs):
            rep.present("A.frozen.peer_access_recorded", {str(d.get("index")): d["can_access_peer"] for d in devs}, [tpath])
        else:
            rep.ne("A.frozen.peer_access_recorded", "can_access_peer was not recorded for every device", [tpath])
        drv, dpath = md.csv_rows("driver_version")
        if tm.get("torch") and tm.get("torch_cuda_build"):
            rep.present("A.frozen.driver_cuda_torch_recorded",
                        {"driver": sorted({r[1] for r in drv}), "torch": tm["torch"], "torch_cuda_build": tm["torch_cuda_build"]},
                        [tpath, dpath])
        else:
            rep.ne("A.frozen.driver_cuda_torch_recorded", "torch version or CUDA build missing from the probe", [tpath])

    guarded(["A.frozen.mooncake_import_ok", "A.frozen.cuda_devices_visible", "A.frozen.peer_access_recorded",
             "A.frozen.driver_cuda_torch_recorded"], python_side)

    def topology() -> None:
        need = ["gpu_topo_matrix", "gpu_query_pci_bus_id", "pci_gpu_sysfs", "numa_sysfs", "host_lscpu"]
        paths = [md.probe_lines(n)[1] for n in need]
        rep.present("A.frozen.topology_recorded", need, paths)

    guarded(["A.frozen.topology_recorded"], topology)

    # ---- launch records copied into the manifest (collect_manifest.sh --run-dir)
    extra = args.run_dir or []
    readbacks = []
    for p in md.run_files(".readback.txt", extra):
        try:
            readbacks.append(parse_readback(p))
        except Missing as e:
            rep.note(f"read-back: {e.reason}")
    rb_ids = ["A.frozen.attention_backend_recorded", "A.frozen.memory_headroom_recorded"]
    if not readbacks:
        rep.ne_many(rb_ids, "the manifest holds no launch read-back (run env/collect_manifest.sh --run-dir <run_dir> "
                            "after the smoke launches)")
    else:
        rb_files = [rb["path"] for rb in readbacks]
        backend = {os.path.basename(rb["path"]): readback_seen(rb, "vllm/platforms/cuda.py", "flash_attn.py")
                   for rb in readbacks}
        if all(backend.values()):
            rep.present("A.frozen.attention_backend_recorded", backend, rb_files)
        else:
            rep.ne("A.frozen.attention_backend_recorded", "no attention-backend line was seen for: "
                   + ", ".join(k for k, v in backend.items() if not v) + " (read the worker log by eye)", rb_files)
        spec_rb = [rb for rb in readbacks if rb["config"] in ("M3", "M4")]
        mem = {os.path.basename(rb["path"]): readback_seen(rb, "Available KV cache memory:") for rb in spec_rb}
        if spec_rb and all(mem.values()):
            rep.present("A.frozen.memory_headroom_recorded", mem, [rb["path"] for rb in spec_rb])
        else:
            rep.ne("A.frozen.memory_headroom_recorded", "no 'Available KV cache memory' read-back from a worker with "
                   "the draft loaded (M3 or M4)", rb_files)


def both_gpus_operate(rep: Report, md: ManifestDir | None, lr: LaunchRecords | None, runs: list[Run]) -> None:
    """Distinct physical GPUs (nvidia-smi UUIDs) behind the M3 smokes that answered: smoke
    endpoint port -> M3 worker with that --port -> its CUDA_VISIBLE_DEVICES -> UUID."""
    cid = "A.frozen.both_gpus_operate"
    files = [f for r in runs for f in r.files]
    if md is None or lr is None:
        rep.ne(cid, "no --manifest: the smoke endpoints cannot be mapped to GPUs", files)
        return
    try:
        rows, upath = md.csv_rows("uuid")
    except Missing as e:
        rep.ne(cid, e.reason, files + [e.path])
        return
    uuid_of = dict((r[0], r[1]) for r in rows)
    workers = lr.workers(["M3"])
    gpus, unmapped, failed = {}, [], []
    for r in runs:
        if not (r.records and all(valid_output(rec) for rec in r.records)):
            failed.append(r.key or r.path)
            continue
        ws = [w for _run, w in workers if r.port() is not None and w["port"] == r.port()]
        dev = ws[0]["env"].get("CUDA_VISIBLE_DEVICES") if len(ws) == 1 else None
        u = dev if dev and dev.startswith("GPU-") else uuid_of.get(dev or "")
        if u is None:
            unmapped.append(f"{r.path} (port {r.port()}, {len(ws)} M3 worker(s) on that port, device {dev!r})")
        else:
            gpus.setdefault(u, []).append(r.path)
    ev = files + [upath] + [w["argv_path"] for _run, w in workers]
    if unmapped:
        rep.ne(cid, f"smoke endpoint not mapped to one GPU: {unmapped}", ev)
    else:
        rep.cmp(cid, len(gpus), ev, f"GPUs answering: {sorted(gpus)}" + (f"; failed smokes: {failed}" if failed else ""))


# --------------------------------------------------------------------------
# Gate B
# --------------------------------------------------------------------------


def gate_b(rep: Report, args: argparse.Namespace) -> None:
    m1 = opt_run(rep, "m1_records", args.m1_records)
    m3 = opt_run(rep, "m3_records", args.m3_records)
    m3c4 = opt_run(rep, "m3_records_c4", args.m3_records_c4)
    m3s = opt_run(rep, "m3_sampled_records", args.m3_sampled_records)
    priors = {"A": load_prior(rep, "gate_a_verdict", args.gate_a_verdict)}
    greedy = [m1, m3, m3c4]
    check_workload(rep, m3, [r for r in (m1, m3, m3c4, m3s) if r is not None], args.prompts)
    md, lr = load_launch(rep, args)
    check_runner(rep, lr)
    check_launch_values(rep, "B", lr, priors)
    check_common_env(rep, "B", lr, priors)
    check_prior_gates(rep, "B", priors, [])
    check_provenance(rep, lr, [(m1, "target", "M1"), (m3, "spec", "M3"), (m3c4, "spec", "M3"), (m3s, "spec", "M3")])

    if m1 and m3:
        rep.cmp("B.frozen.identical_prompts", prompt_set_differences(m1.records, m3.records), m1.files + m3.files)
    if all(greedy):
        temps = {r.path: r.temperature() for r in greedy}  # type: ignore[union-attr]
        files = [f for r in greedy for f in r.files]  # type: ignore[union-attr]
        if any(t is None for t in temps.values()):
            rep.ne("B.frozen.greedy_diagnostic", "a run manifest does not record the temperature", files)
        else:
            rep.cmp("B.frozen.greedy_diagnostic", sum(1 for t in temps.values() if not (_num(t) and t == 0)), files)
    if args.m1_records:
        count_invalid(rep, "B.frozen.m1_outputs_finite", [m1], "M1")
    if args.m3_records and args.m3_records_c4 and args.m3_sampled_records:
        count_invalid(rep, "B.frozen.m3_outputs_finite", [m3, m3c4, m3s], "M3")
    if m3 and m3c4:
        conc = [m3.concurrency(), m3c4.concurrency()]
        if all(_num(c) for c in conc):
            rep.cmp("B.frozen.concurrency_1_then_4", sorted(set(conc)), m3.files + m3c4.files)
        else:
            rep.ne("B.frozen.concurrency_1_then_4", "a run manifest does not record the concurrency", m3.files + m3c4.files)

    spec_runs = [r for r in (m3, m3c4) if r is not None]
    if m3 and m3c4:
        files = [f for r in spec_runs for f in r.files]
        tot = spec_totals([rec for r in spec_runs for rec in r.records])
        if tot["n"] == 0 or tot["missing"]:
            rep.ne_many(["B.frozen.k", "B.frozen.drafts_proposed", "B.frozen.drafts_accepted"],
                        f"{tot['missing']} of {tot['n']} successful M3 requests carry no per-request speculative "
                        "metrics (--per-request-spec-decode-metrics, usage in the stream)", files)
        else:
            rep.cmp("B.frozen.k", sorted(tot["k"]), files)
            rep.cmp("B.frozen.drafts_proposed", tot["drafted"], files)
            rep.cmp("B.frozen.drafts_accepted", tot["accepted"], files,
                    f"acceptance = {tot['accepted']}/{tot['drafted']}")
        bad = [rec["request_id"] for r in (m1, m3, m3c4) if r for rec in r.records
               if rec.get("status") == "success" and not isinstance(rec.get("output_token_ids"), list)]
        if m1:
            rep.cmp("B.frozen.token_ids_saved", len(bad), files + m1.files)
    if m3 or m3c4 or m3s:
        check_rejected(rep, "B.frozen.drafts_rejected", [m3, m3c4, m3s])

    if m3s:
        tot = spec_totals(m3s.records)
        temp = m3s.temperature()
        measured = {"temperature": temp, "requests": tot["n"], "drafted": tot["drafted"], "accepted": tot["accepted"]}
        if not _num(temp):
            rep.ne("B.frozen.sampled_run", "the sampled run's manifest does not record the temperature", m3s.files)
        elif temp <= 0:
            rep.put("B.frozen.sampled_run", FAIL, measured, m3s.files, "the run is greedy, not sampled")
        elif tot["n"] == 0 or tot["missing"]:
            rep.ne("B.frozen.sampled_run", "no successful request with speculative metrics in the sampled run", m3s.files)
        elif tot["accepted"] <= 0:
            rep.put("B.frozen.sampled_run", FAIL, measured, m3s.files, "no draft token was accepted under sampling")
        else:
            rep.present("B.frozen.sampled_run", measured, m3s.files)

    check_greedy_compare(rep, "B.frozen.m1_m3_greedy_compared", m1, m3, "M1", "M3")

    prom = opt_load(rep, "m3_prom", args.m3_prom, load_prom)
    idles = [d for d in (opt_load(rep, "m3_prom_idle", p, load_prom) for p in (args.m3_prom_idle or [])) if d]
    if prom:
        try:
            acc = counter_series(prom, M_ACCEPTED)
            rep.cmp("B.frozen.accepted_counter", sum(acc.values()), [prom["_path"]])
        except Missing as e:
            rep.ne("B.frozen.accepted_counter", e.reason, [e.path])
        try:
            pos = {(_labels(k).get("position")) for k in counter_series(prom, M_ACCEPTED_POS)}
            rep.cmp("B.frozen.acceptance_per_position_saved", len(pos - {None}), [prom["_path"]], f"positions: {sorted(p for p in pos if p)}")
        except Missing as e:
            rep.ne("B.frozen.acceptance_per_position_saved", e.reason, [e.path])
        try:
            worst, rows = kv_usage_excess(prom, idles)
            rep.cmp("B.frozen.kv_usage_returns_to_baseline", worst, [prom["_path"]] + [d["_path"] for d in idles], json.dumps(rows))
        except Missing as e:
            rep.ne("B.frozen.kv_usage_returns_to_baseline", e.reason, [e.path])

    trace = opt_load(rep, "m3_trace", args.m3_trace, Trace)
    if trace and spec_runs:
        ok = [rec for r in spec_runs for rec in r.records if rec.get("status") == "success"]
        files = [trace.path] + [f for r in spec_runs for f in r.files]
        joined = [(rec, local_record_for(rec, trace)) for rec in ok]
        unjoined = [rec["request_id"] for rec, t in joined if t is None]
        sids = [rec.get("server_id") for rec in ok]
        if len(sids) != len(set(sids)):
            # Two runs with the same --run-id produce the same chunk ids; the join is then ambiguous.
            rep.ne_many(["B.frozen.forward_token_counts_recorded", "B.frozen.blocks_released"],
                        "two M3 requests share a server_id (give every client run its own --run-id)", files)
        elif not ok or unjoined:
            rep.ne_many(["B.frozen.forward_token_counts_recorded", "B.frozen.blocks_released"],
                        f"{len(unjoined)} of {len(ok)} successful M3 requests have no trace record (first: {unjoined[:5]})", files)
        else:
            views = [t["local"] for _rec, t in joined]  # type: ignore[index]
            rep.cmp("B.frozen.forward_token_counts_recorded",
                    sum(1 for v in views if not v.get("steps") or not v.get("draft_steps")), files,
                    "sched_step and draft_step per request (draft_step exists under Model Runner V2 only)")
            rep.cmp("B.frozen.blocks_released", sum(1 for v in views if not v.get("free")), files)


# --------------------------------------------------------------------------
# Gates C and D: prefill/decode transfer
# --------------------------------------------------------------------------


def check_pd(rep: Report, trace: Trace | None, runs: list[Run], cancel: Run | None, control_ids: set[str],
             prom_p: dict | None, prom_d: dict | None, idle_p: list[dict], idle_d: list[dict]) -> dict:
    """Criteria shared by Gate C (M2) and Gate D (M4). Returns what Gate D reuses."""
    ctx: dict[str, Any] = {"scored": [], "ledger": [], "d_layers": None}
    client = [rec for r in runs for rec in r.records] + (cancel.records if cancel else [])
    cfiles = [f for r in runs for f in r.files] + (cancel.files if cancel else [])

    # ---- server-side counters and gauges (worker /metrics; the proxy has none)
    if prom_d:
        try:
            rep.cmp("PD.frozen.external_hits_counter", sum(counter_series(prom_d, M_EXT_HITS).values()), [prom_d["_path"]])
        except Missing as e:
            rep.ne("PD.frozen.external_hits_counter", e.reason, [e.path])
    if prom_p and prom_d:
        try:
            wp, rp = kv_usage_excess(prom_p, idle_p)
            wd, rd = kv_usage_excess(prom_d, idle_d)
            rep.cmp("PD.frozen.kv_usage_returns_to_baseline", max(wp, wd),
                    [prom_p["_path"], prom_d["_path"]] + [d["_path"] for d in idle_p + idle_d],
                    json.dumps({"prefill": rp, "decode": rd}))
        except Missing as e:
            rep.ne("PD.frozen.kv_usage_returns_to_baseline", e.reason, [e.path])

    if trace is None:
        return ctx
    reg, tfile = trace.reg, [trace.path]
    sides = reg.get("sides") or {}
    info = reg.get("trace") or {}

    problems, detail = 0, []
    for role in ("p", "d"):
        t = info.get(role)
        if not isinstance(t, dict) or not t.get("trace_lines"):
            problems += 1
            detail.append(f"{role}: no trace lines")
            continue
        problems += int(t.get("malformed") or 0) + len(t.get("trace_errors") or [])
        if t.get("malformed") or t.get("trace_errors"):
            detail.append(f"{role}: {t.get('malformed')} malformed, {len(t.get('trace_errors') or [])} trace_error")
        if not isinstance(sides.get(role), dict):
            problems += 1
            detail.append(f"{role}: no registration events")
    rep.cmp("PD.frozen.trace_integrity", problems, tfile, "; ".join(detail))
    if reg.get("mono_comparable") is False:
        rep.note("The P and D processes disagree on wall-minus-monotonic time; cross-process intervals are withheld by parse_trace.py.")

    protos = {role: ((info.get(role) or {}).get("native") or {}).get("protocol") for role in ("p", "d")}
    if not all(protos.values()):
        rep.ne("PD.frozen.protocol_recorded", f"the configured-protocol line was not found in both logs: {protos}", tfile)
    elif protos["p"] != protos["d"]:
        rep.put("PD.frozen.protocol_recorded", FAIL, protos, tfile, "P and D were configured with different protocols")
    else:
        rep.present("PD.frozen.protocol_recorded", protos, tfile, "configured string only, not the effective transport")

    checks = reg.get("checks") or {}
    p_side, d_side = sides.get("p"), sides.get("d")
    if not (isinstance(p_side, dict) and isinstance(d_side, dict)) or not checks:
        rep.ne("PD.frozen.layout_compatible", "registration events are missing on P or on D", tfile)
    elif checks.get("shape_mismatch") is None:
        rep.ne("PD.frozen.layout_compatible", "layer shapes could not be compared", tfile)
    else:
        keys = ("missing_on_p", "missing_on_d", "group_mismatch", "dtype_mismatch", "shape_mismatch", "class_mismatch")
        bad = {k: checks.get(k) or [] for k in keys}
        bad["layout_remote_only_layers"] = (reg.get("layout") or {}).get("remote_only_layers") or []
        n = len({str(x) for v in bad.values() for x in v})
        rep.cmp("PD.frozen.layout_compatible", n, tfile, json.dumps({k: v for k, v in bad.items() if v}))
    ctx["d_layers"] = d_side.get("layers") if isinstance(d_side, dict) else None

    # ---- join client records to trace records
    by_tid = {t.get("transfer_id"): t for t in trace.requests if t.get("transfer_id")}
    ok = [rec for rec in client if rec.get("status") == "success"]
    scored, unjoined = [], []
    for rec in ok:
        t = by_tid.get(transfer_id_for(rec))
        (scored.append((rec, t)) if t is not None else unjoined.append(rec["request_id"]))
    ctx["scored"] = scored
    ctx["by_tid"] = by_tid
    files = tfile + cfiles
    if not ok:
        rep.ne("PD.frozen.join_complete", "no successful client request was supplied", files)
    else:
        rep.cmp("PD.frozen.join_complete", len(unjoined), files, f"{len(ok)} successful requests" + (f"; first unjoined: {unjoined[:5]}" if unjoined else ""))
    joined_tids = {t["transfer_id"] for _r, t in scored}
    cancelled = [rec for rec in client if rec.get("status") == "cancelled_by_client"]
    cancelled_t = [(rec, by_tid.get(transfer_id_for(rec))) for rec in cancelled]
    known = joined_tids | {t["transfer_id"] for _r, t in cancelled_t if t} | control_ids
    stray = sorted(str(tid) for tid in by_tid if tid not in known)
    if stray:
        rep.note(f"{len(stray)} request(s) in the trace join no supplied client record and are not declared controls "
                 f"(first: {stray[:5]}). They are still counted by PD.frozen.no_recompute_after_claimed_import.")

    # ---- the stop criterion: counted over everything in the trace except declared controls
    others = [t for t in trace.requests if t.get("transfer_id") not in control_ids]
    if not others:
        rep.ne("PD.frozen.no_recompute_after_claimed_import", "the trace holds no request record", tfile)
    else:
        rec_ids = [t.get("transfer_id") for t in others if "recompute_after_claimed_success" in (t.get("flags") or [])]
        rep.cmp("PD.frozen.no_recompute_after_claimed_import", len(rec_ids), tfile,
                f"{len(others)} requests in the trace" + (f"; recomputed: {rec_ids[:5]}" if rec_ids else ""))

    per_request = ["PD.frozen.prompt_tokens_consistent", "PD.frozen.bytes_moved", "PD.frozen.block_counts_equal",
                   "PD.frozen.target_bytes_ledger", "PD.frozen.receive_complete", "PD.frozen.external_tokens_reported",
                   "PD.frozen.boundary_resume"]
    if not scored:
        rep.ne_many(per_request + ["PD.frozen.blocks_freed"], "no successful client request joins a trace record", files)
        return ctx

    def flags(t: dict) -> list:
        return t.get("flags") or []

    def count(cid: str, pred, extra: str = "") -> None:
        bad = [t.get("transfer_id") for rec, t in scored if pred(rec, t)]
        rep.cmp(cid, len(bad), files, f"{len(scored)} requests" + (f"; first: {bad[:5]}" if bad else "") + extra)

    count("PD.frozen.prompt_tokens_consistent",
          lambda rec, t: not (_num(rec.get("prompt_tokens")) and
                              (t.get("prompt_tokens") or {}).get("p") == rec["prompt_tokens"] and
                              (t.get("prompt_tokens") or {}).get("d") == rec["prompt_tokens"]))
    count("PD.frozen.bytes_moved",
          lambda rec, t: not _num((t.get("transfer") or {}).get("bytes")) or (t["transfer"]["bytes"] <= 0)
          or bool({"no_transfer_plan", "bytes_zero", "bytes_inconsistent"} & set(flags(t))))

    def blocks_differ(_rec: dict, t: dict) -> bool:
        tr = t.get("transfer") or {}
        sk, dk = tr.get("src_blocks_by_group_kernel"), tr.get("dst_blocks_by_group_kernel")
        sl, dl = tr.get("src_blocks_by_group_logical"), tr.get("dst_blocks_by_group_logical")
        return not (isinstance(sk, list) and sk and sk == dk and isinstance(sl, list) and sl and sl == dl)

    count("PD.frozen.block_counts_equal", blocks_differ, "; kernel counts from P's plan, logical counts from src_ready and recv_done")
    count("PD.frozen.receive_complete",
          lambda _rec, t: not _num((t.get("transfer") or {}).get("src_ready_mono"))
          or not _num((t.get("transfer") or {}).get("recv_done_mono"))
          or (t.get("transfer") or {}).get("recv_marked_failed") is not False
          or "transfer_failed" in flags(t))
    count("PD.frozen.external_tokens_reported",
          lambda _rec, t: not _num((t.get("decode") or {}).get("ext_tokens_reported"))
          or (t["decode"]["ext_tokens_reported"] != (t.get("prompt_tokens") or {}).get("d")))
    def not_boundary(_rec: dict, t: dict) -> bool:
        # parse_trace.py classifies the first two steps after import; the import's
        # replay_tokens must be 0 for this full-attention target (prefix_replay_tokens is 0
        # except for SlidingWindowMLASpec: vllm/v1/kv_cache_interface.py:200-203, :972-974)
        # and each of the first two D steps schedules exactly one new target token.
        dec = t.get("decode") or {}
        new = dec.get("new_target_tokens_first_two_steps")
        replay = (dec.get("import") or {}).get("replay_tokens")
        return (dec.get("resume") != "boundary_only" or (replay is not None and replay != 0)
                or "replay_tokens_nonzero" in flags(t)
                or not (isinstance(new, list) and new and all(_eq(n, 1) for n in new)))

    count("PD.frozen.boundary_resume", not_boundary,
          "; resume classes: " + json.dumps(_tally((t.get("decode") or {}).get("resume") for _r, t in scored)))

    freed = scored + [(rec, t) for rec, t in cancelled_t if t is not None]
    lost = [rec["request_id"] for rec, t in cancelled_t if t is None]
    bad = [t.get("transfer_id") for _rec, t in freed
           if not ((t.get("prefill") or {}).get("free") and (t.get("decode") or {}).get("free"))]
    rep.cmp("PD.frozen.blocks_freed", len(bad) + len(lost), files,
            f"{len(freed)} finished or cancelled requests" + (f"; no release event: {bad[:5]}" if bad else "")
            + (f"; cancelled requests with no trace record: {lost[:5]}" if lost else ""))

    # ---- byte ledger
    if not ctx["d_layers"]:
        rep.ne("PD.frozen.target_bytes_ledger", "no layer registration from D to build the ledger", tfile)
        return ctx
    try:
        rows = [ledger_row(t, ctx["d_layers"]) for _rec, t in scored]
    except Missing as e:
        rep.ne("PD.frozen.target_bytes_ledger", e.reason, tfile)
        return ctx
    ctx["ledger"] = rows
    unsupported = [r for r in rows if "unsupported" in r]
    if unsupported:
        rep.ne("PD.frozen.target_bytes_ledger", f"{unsupported[0]['unsupported']} ({len(unsupported)} requests)", tfile)
        return ctx
    bad = [r["transfer_id"] for r in rows if "problem" in r or not _num(r["measured_target"])
           or r["measured_target"] != r["expected_target"] or r["expected_target"] <= 0]
    worst = max((abs(r["measured_target"] - r["expected_target"]) for r in rows
                 if "problem" not in r and _num(r["measured_target"])), default=None)
    rep.cmp("PD.frozen.target_bytes_ledger", len(bad), files,
            f"{len(rows)} requests; largest difference {worst} bytes" + (f"; first: {bad[:5]}" if bad else ""))
    return ctx


def _tally(values: Iterable[Any]) -> dict:
    out: dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


def _pd_inputs(rep: Report, args: argparse.Namespace):
    trace = opt_load(rep, "trace", args.trace, Trace)
    prom_p = opt_load(rep, "prom_prefill", args.prom_prefill, load_prom)
    prom_d = opt_load(rep, "prom_decode", args.prom_decode, load_prom)
    idle_p = [d for d in (opt_load(rep, "prom_prefill_idle", p, load_prom) for p in (args.prom_prefill_idle or [])) if d]
    idle_d = [d for d in (opt_load(rep, "prom_decode_idle", p, load_prom) for p in (args.prom_decode_idle or [])) if d]
    return trace, prom_p, prom_d, idle_p, idle_d


def gate_c(rep: Report, args: argparse.Namespace) -> None:
    m2 = opt_run(rep, "m2_records", args.m2_records)
    m1 = opt_run(rep, "m1_records", args.m1_records)
    priors = {"B": load_prior(rep, "gate_b_verdict", args.gate_b_verdict)}
    trace, prom_p, prom_d, idle_p, idle_d = _pd_inputs(rep, args)
    check_workload(rep, m2, [m2] if m2 else [], args.prompts)
    md, lr = load_launch(rep, args)
    check_runner(rep, lr)
    check_launch_values(rep, "C", lr, priors)
    check_common_env(rep, "C", lr, priors)
    check_prior_gates(rep, "C", priors, [("m1_records", "B", "m1_records"), ("prompts", "B", "prompts")])
    check_provenance(rep, lr, [(m2, "target", "proxy"), (m1, "target", "reference")])
    if args.m2_records:
        count_invalid(rep, "C.frozen.outputs_finite", [m2], "M2")
    check_greedy_compare(rep, "C.frozen.output_compared_with_m1", m2, m1, "M2", "M1")
    ctx = check_pd(rep, trace, [m2] if m2 else [], None, set(), prom_p, prom_d, idle_p, idle_d)
    if trace:
        sides = trace.reg.get("sides") or {}
        if not all(isinstance(sides.get(r), dict) for r in ("p", "d")):
            rep.ne("C.frozen.m2_has_no_draft", "registration events are missing on P or on D", [trace.path])
        else:
            n = sides["p"].get("n_draft", 0) + sides["d"].get("n_draft", 0)
            n += sum(1 for _rec, t in ctx["scored"] if ((t.get("transfer") or {}).get("bytes_draft") or 0) > 0)
            rep.cmp("C.frozen.m2_has_no_draft", n, [trace.path])


def gate_d(rep: Report, args: argparse.Namespace) -> None:
    m4 = opt_run(rep, "m4_records", args.m4_records)
    conc = opt_run(rep, "m4_concurrent_records", args.m4_concurrent_records)
    cancel = opt_run(rep, "m4_cancel_records", args.m4_cancel_records)
    m3 = opt_run(rep, "m3_records", args.m3_records)
    m2 = opt_run(rep, "m2_records", args.m2_records)
    control = opt_run(rep, "failure_control_records", args.failure_control_records)
    priors = {"B": load_prior(rep, "gate_b_verdict", args.gate_b_verdict),
              "C": load_prior(rep, "gate_c_verdict", args.gate_c_verdict)}
    trace, prom_p, prom_d, idle_p, idle_d = _pd_inputs(rep, args)
    control_ids = set(args.failure_control_id or [])
    rep.inputs["failure_control_ids"] = sorted(control_ids)
    m4_runs = [r for r in (m4, conc) if r is not None]
    check_workload(rep, m4, m4_runs + ([cancel] if cancel else []), args.prompts)
    md, lr = load_launch(rep, args)
    check_runner(rep, lr)
    check_launch_values(rep, "D", lr, priors)
    check_common_env(rep, "D", lr, priors)
    check_prior_gates(rep, "D", priors, [("m3_records", "B", "m3_records"), ("m2_records", "C", "m2_records"),
                                         ("prompts", "B", "prompts"), ("prompts", "C", "prompts")])
    check_provenance(rep, lr, [(m4, "spec", "proxy"), (conc, "spec", "proxy"), (cancel, "spec", "proxy"),
                               (control, "control", "decode"), (m3, "spec", "reference"), (m2, "target", "reference")])

    cancel_done = None
    if cancel:
        cancel_done = [rec for rec in cancel.records if rec.get("status") != "cancelled_by_client"]
    if m4 and conc and cancel:
        recs = m4.records + conc.records + (cancel_done or [])
        files = m4.files + conc.files + cancel.files
        bad = [rec["request_id"] for rec in recs if not valid_output(rec)]
        rep.cmp("D.frozen.outputs_finite", len(bad), files, f"{len(recs)} requests" + (f"; first invalid: {bad[:5]}" if bad else ""))
    if m4 and m3:
        rep.cmp("D.frozen.same_prompts_as_m3", prompt_set_differences(m4.records, m3.records), m4.files + m3.files)
    if m4 and m2:
        rep.cmp("D.frozen.same_prompts_as_m2", prompt_set_differences(m4.records, m2.records), m4.files + m2.files)

    ctx = check_pd(rep, trace, m4_runs, cancel, control_ids, prom_p, prom_d, idle_p, idle_d)
    scored = ctx["scored"]

    # ---- accepted drafts (client per-request metrics from D; counter on D)
    tot = None
    if m4:
        tot = spec_totals(m4.records + (conc.records if conc else []))
        files = [f for r in m4_runs for f in r.files]
        if tot["n"] == 0 or tot["missing"]:
            rep.ne_many(["D.frozen.drafts_proposed", "D.frozen.drafts_accepted"],
                        f"{tot['missing']} of {tot['n']} successful M4 requests carry no per-request speculative metrics", files)
            tot = None
        else:
            rep.cmp("D.frozen.drafts_proposed", tot["drafted"], files)
            rep.cmp("D.frozen.drafts_accepted", tot["accepted"], files, f"acceptance = {tot['accepted']}/{tot['drafted']}")
    if m4 or conc:
        check_rejected(rep, "D.frozen.drafts_rejected", [m4, conc])
    if prom_d:
        try:
            rep.cmp("D.frozen.accepted_counter", sum(counter_series(prom_d, M_ACCEPTED).values()), [prom_d["_path"]])
        except Missing as e:
            rep.ne("D.frozen.accepted_counter", e.reason, [e.path])

    # ---- acceptance next to M3, same requests
    check_greedy_compare(rep, "D.frozen.greedy_compared_with_m3", m4, m3, "M4", "M3")
    rel_all = rel_worst = None
    if m4 and m3:
        files = m4.files + m3.files
        a4, a3 = spec_totals(m4.records), spec_totals(m3.records)
        if prompt_set_differences(m4.records, m3.records):
            rep.ne("D.frozen.acceptance_compared_with_m3", "M4 and M3 did not run the same prompts", files)
        elif a4["missing"] or a3["missing"] or not a4["drafted"] or not a3["drafted"]:
            rep.ne("D.frozen.acceptance_compared_with_m3", "per-request speculative metrics are missing, or no draft "
                   "token was proposed, in M4 or M3", files)
        else:
            def rate(x: dict) -> float:
                return x["accepted"] / x["drafted"]

            groups = {}
            for cls in sorted(set(a4["by_class"]) | set(a3["by_class"])):
                g4, g3 = a4["by_class"].get(cls), a3["by_class"].get(cls)
                if g4 and g3 and g4["drafted"] and g3["drafted"] and g3["accepted"]:
                    groups[cls] = {"m3": rate(g3), "m4": rate(g4), "rel_err": abs(rate(g4) - rate(g3)) / rate(g3)}
                else:
                    groups[cls] = {"m3": None, "m4": None, "rel_err": None}
            if a3["accepted"]:
                rel_all = abs(rate(a4) - rate(a3)) / rate(a3)
            rels = [g["rel_err"] for g in groups.values()]
            rel_worst = max(rels) if rels and all(r is not None for r in rels) else None
            rep.present("D.frozen.acceptance_compared_with_m3",
                        {"m3": rate(a3), "m4": rate(a4), "rel_err": rel_all, "by_class": groups}, files,
                        "rate = accepted / proposed draft tokens. Whether placeholder drafts of a padded first step "
                        "are counted was not traced at the pin (instrumentation/README.md section 8).")
            rep.note("D.frozen.acceptance_compared_with_m3 (user decision, gates/RUNBOOK.md S5): acceptance "
                     f"M3 {rate(a3):.4f} ({a3['accepted']}/{a3['drafted']}), M4 {rate(a4):.4f} "
                     f"({a4['accepted']}/{a4['drafted']}), relative difference "
                     + (f"{rel_all:.4f}" if rel_all is not None else "undefined (M3 accepted nothing)")
                     + "; by class: " + json.dumps({k: g["rel_err"] for k, g in groups.items()})
                     + ". The frozen documents set no tolerance: the user decides in writing whether this is a "
                     "systematic acceptance loss to investigate.")
            if rel_all is not None:
                rep.cmp("D.prov.acceptance_rel_err_overall", round(rel_all, 6), files)
            if rel_worst is not None:
                rep.cmp("D.prov.acceptance_rel_err_worst_group", round(rel_worst, 6), files, json.dumps(groups))

    # ---- registration: target and draft layers
    if trace:
        tfile = [trace.path]
        sides = trace.reg.get("sides") or {}
        p_side, d_side = sides.get("p"), sides.get("d")
        if not (isinstance(p_side, dict) and isinstance(d_side, dict)):
            rep.ne_many(["D.frozen.layer_classes_known", "D.frozen.draft_layers_registered_p",
                         "D.frozen.draft_layers_registered_d"], "registration events are missing on P or on D", tfile)
        else:
            unknown = p_side.get("n_unknown", 0) + d_side.get("n_unknown", 0)
            rep.cmp("D.frozen.layer_classes_known", unknown, tfile)
            if unknown:
                rep.ne_many(["D.frozen.draft_layers_registered_p", "D.frozen.draft_layers_registered_d"],
                            "layers cannot be classified as target or draft (Model Runner V1: rerun parse_trace.py "
                            "with --target-layers N)", tfile)
            else:
                rep.cmp("D.frozen.draft_layers_registered_p", p_side.get("n_draft"), tfile, f"{p_side.get('n_layers')} layers on P")
                rep.cmp("D.frozen.draft_layers_registered_d", d_side.get("n_draft"), tfile, f"{d_side.get('n_layers')} layers on D")

    if trace and scored:
        files = [trace.path] + [f for r in m4_runs for f in r.files] + (cancel.files if cancel else [])
        # K on both workers
        kp = {s.get("k") for _r, t in scored for s in ((t.get("prefill") or {}).get("draft_steps") or [])}
        kd = {s.get("k") for _r, t in scored for s in ((t.get("decode") or {}).get("draft_steps") or [])}
        if tot:
            kd |= tot["k"]
        if not kp or not kd or None in kp or None in kd:
            rep.ne("D.frozen.k", f"K was not observed on both workers (P: {sorted(map(str, kp))}, D: {sorted(map(str, kd))}); "
                   "draft_step exists under Model Runner V2 only", files)
        else:
            rep.cmp("D.frozen.k", sorted(kp | kd), files, f"P: {sorted(kp)}, D: {sorted(kd)}")

        nostep = [t.get("transfer_id") for _r, t in scored if not (t.get("decode") or {}).get("draft_steps")]
        rep.cmp("D.frozen.d_draft_step_recorded", len(nostep), files, f"{len(scored)} requests")
        firsts = []
        for _r, t in scored:
            dp = ((t.get("decode") or {}).get("draft_pass_tokens_first_two_steps") or [None])[0]
            if _num(dp):
                firsts.append((t.get("transfer_id"), dp, (t.get("prompt_tokens") or {}).get("d")))
        passes = [((t.get("decode") or {}).get("draft_pass_tokens_first_two_steps") or []) for _r, t in scored]
        if not passes or any(not p or not all(_num(x) for x in p) for p in passes):
            rep.ne("D.frozen.d_first_draft_passes_bounded", "a scored request has no D draft pass after the import", files)
        else:
            worst = max(x for p in passes for x in p)
            rep.cmp("D.frozen.d_first_draft_passes_bounded", worst, files,
                    f"largest of the first two D draft passes over {len(passes)} requests: {worst} tokens")
        if not firsts or any(not _num(p) for _tid, _dp, p in firsts):
            rep.ne("D.frozen.d_draft_not_full_prompt", "no draft step with a prompt length on D", files)
        else:
            full = [tid for tid, dp, p in firsts if dp >= p]
            rep.cmp("D.frozen.d_draft_not_full_prompt", len(full), files,
                    f"largest first draft pass on D: {max(dp for _t, dp, _p in firsts)} tokens")
            if len(firsts) == len(scored):
                rep.cmp("D.prov.draft_reuse_max_tokens", max(dp for _t, dp, _p in firsts), files)

        # draft byte ledger
        rows = ctx["ledger"]
        if rows and not any("unsupported" in r for r in rows):
            bad = [r["transfer_id"] for r in rows if "problem" in r or not _num(r["measured_draft"])
                   or r["expected_draft"] <= 0 or r["measured_draft"] != r["expected_draft"]]
            rep.cmp("D.frozen.draft_bytes_ledger", len(bad), files,
                    f"{len(rows)} requests" + (f"; first: {bad[:5]}; e.g. " + json.dumps(next(r for r in rows if r['transfer_id'] == bad[0])) if bad else ""))
            within = 0
            for r in rows:
                if "problem" in r or not (_num(r["measured_target"]) and _num(r["measured_draft"])):
                    continue
                if (abs(r["measured_target"] - r["expected_target"]) <= r["one_block_target"]
                        and abs(r["measured_draft"] - r["expected_draft"]) <= r["one_block_draft"]
                        and r["expected_draft"] > 0):
                    within += 1
            rep.cmp("D.prov.bytes_within_one_block_fraction", round(within / len(rows), 6), files, f"{within} of {len(rows)} requests")

        # provisional target reuse
        limit = rep.th.value("D.prov.target_reuse_max_tokens")
        good = 0
        for _r, t in scored:
            steps = (t.get("decode") or {}).get("steps") or []
            p = (t.get("prompt_tokens") or {}).get("d")
            if steps and _num(p) and _num(steps[0].get("computed_before")) and p - steps[0]["computed_before"] <= limit:
                good += 1
        rep.cmp("D.prov.target_reuse_fraction", round(good / len(scored), 6), files, f"{good} of {len(scored)} requests")

    # ---- concurrent batch
    by_tid = ctx.get("by_tid") or {}

    def reused(rec: dict) -> bool:
        t = by_tid.get(transfer_id_for(rec))
        return bool(t and t.get("state_reuse_ok") is True and (t.get("decode") or {}).get("resume") == "boundary_only")

    if conc and trace:
        files = conc.files + [trace.path]
        c = conc.concurrency()
        if not _num(c):
            rep.ne("D.frozen.concurrent_batch", "the run manifest does not record the concurrency", files)
        elif not conc.records:
            rep.ne("D.frozen.concurrent_batch", "the concurrent run has no records", files)
        else:
            problems = (1 if c < 2 else 0) + sum(1 for rec in conc.records if not valid_output(rec) or not reused(rec))
            rep.cmp("D.frozen.concurrent_batch", problems, files, f"concurrency {c}, {len(conc.records)} requests")
            rep.cmp("D.prov.probes_concurrency", c, files)
            rep.cmp("D.prov.probes_rounds", len(conc.records) / c if c else None, files, f"{len(conc.records)} requests")

    # ---- cancellation and reuse
    if cancel and trace:
        files = cancel.files + [trace.path]
        gone = [rec for rec in cancel.records if rec.get("status") == "cancelled_by_client"]
        again = [rec for rec in cancel.records if rec.get("phase") == "after_cancel"]
        if not again:
            rep.ne("D.frozen.cancel_reuse", "the cancel run has no after_cancel phase", files)
        else:
            problems = 0 if gone else 1
            for rec in gone:
                t = by_tid.get(transfer_id_for(rec))
                if not (t and (t.get("decode") or {}).get("free") and (t.get("prefill") or {}).get("free")):
                    problems += 1
            problems += sum(1 for rec in again if not valid_output(rec) or not reused(rec))
            rep.cmp("D.frozen.cancel_reuse", problems, files, f"{len(gone)} cancelled, {len(again)} re-sent")
        rep.cmp("D.prov.probes_cancellations", len(gone), files)
    if cancel and m4:
        # The re-sent requests run after cancellations freed blocks; under greedy decoding
        # their output must equal the M4 sequential output for the same prompt (stale
        # state shows up here). pilot-plan.md asks for resumed-state and cancellation probes.
        again = [rec for rec in cancel.records if rec.get("phase") == "after_cancel"]
        seq = {str(rec.get("prompt_id")): rec for rec in m4.records}
        if not again:
            rep.ne("D.frozen.cancel_resend_matches_sequential", "the cancel run has no after_cancel phase", cancel.files)
        else:
            diff = []
            for rec in again:
                other = seq.get(str(rec.get("prompt_id")))
                c = compare_outputs([rec], [other]) if other else None
                if not c or c["n_comparable"] != 1 or c["n_exact"] != 1:
                    diff.append(rec["request_id"])
            rep.cmp("D.frozen.cancel_resend_matches_sequential", len(diff), cancel.files + m4.files,
                    f"{len(again)} re-sent requests" + (f"; differ from or have no M4 sequential output: {diff[:5]}" if diff else ""))

    # ---- deliberate failure control (audit item 5)
    ctrace = opt_load(rep, "failure_control_trace", args.failure_control_trace, Trace) if args.failure_control_trace else trace
    if control_ids and ctrace:
        cby = {t.get("transfer_id"): t for t in ctrace.requests}
        measured, verdict, why = {}, PASS, ""
        for cid in sorted(control_ids):
            t = cby.get(cid)
            if t is None:
                verdict, why = NE, f"control request {cid} is not in {ctrace.path}"
                break
            fl = sorted(set(t.get("flags") or []) & set(FAILURE_FLAGS))
            measured[cid] = {"state_reuse_ok": t.get("state_reuse_ok"), "failure_flags": fl,
                             "resume": (t.get("decode") or {}).get("resume")}
            measured[cid]["decode_free"] = bool((t.get("decode") or {}).get("free"))
            if t.get("state_reuse_ok") is not False or not fl:
                verdict, why = FAIL, f"{cid}: the failure was not identified, or the request is scored as state reuse"
            elif not measured[cid]["decode_free"]:
                verdict, why = FAIL, f"{cid}: D never released the control request's blocks (no blocks_free event)"
        ev = [ctrace.path]
        if verdict != NE:
            if control is None:
                verdict, why = NE, "no --failure-control-records: the client side of the control request is missing"
            else:
                ev += control.files
                statuses = sorted({str(rec.get("status")) for rec in control.records})
                measured["client_status"] = statuses
                if not control.records or any(rec.get("status") in ("success", "cancelled_by_client")
                                              for rec in control.records):
                    verdict, why = FAIL, f"the control request did not fail at the client (status {statuses})"
        if verdict == NE:
            rep.ne("D.frozen.failure_control_identified", why, ev)
        else:
            rep.put("D.frozen.failure_control_identified", verdict, measured, ev, why)
    elif not control_ids:
        rep.ne("D.frozen.failure_control_identified", "no --failure-control-id was declared")

    # ---- provisional workload probes and reclamation
    if m4:
        ids = {str(rec.get("prompt_id")) for rec in m4.records}
        rep.cmp("D.prov.probes_prompts", len(ids), m4.files)
        per = _tally(rec.get("class") for rec in m4.records)
        rep.cmp("D.prov.probes_prompts_per_class", min(per.values()) if len(per) == 3 else 0, m4.files, json.dumps(per))
    if prom_p and prom_d:
        window = rep.th.value("D.prov.reclamation_window_s")
        try:
            done = []
            for main, idles in ((prom_p, idle_p), (prom_d, idle_d)):
                _w, rows = kv_usage_excess(main, idles)
                done.append(sum(1 for r in rows if _num(r["elapsed_wall_s"]) and r["elapsed_wall_s"] <= window
                                and r["after_idle"] <= r["baseline"]))
            rep.cmp("D.prov.reclamation_cycles", min(done), [prom_p["_path"], prom_d["_path"]] + [d["_path"] for d in idle_p + idle_d],
                    f"cycles within {window} s: prefill {done[0]}, decode {done[1]}")
        except Missing as e:
            rep.ne("D.prov.reclamation_cycles", e.reason, [e.path])


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="check_gate.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="gate", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--thresholds", default=DEFAULT_THRESHOLDS)
        p.add_argument("--budget-log", default=None, help="operator-kept JSON, see gates/RUNBOOK.md")
        p.add_argument("--as-of", default=None, help="UTC time of this check (closes an open budget entry; "
                                                         "judges whether the budget log is current)")
        p.add_argument("--out", default=None, help="also write the verdict JSON to this file (must not exist)")
        p.add_argument("--manifest", default=None, help="directory written by env/collect_manifest.sh --run-dir <run_dir> "
                                                         "after this gate's launches")
        p.add_argument("--run-dir", action="append", help="extra launch run directory to read argv and read-backs from")

    def pd(p: argparse.ArgumentParser) -> None:
        p.add_argument("--prompts", default=None, help="prompts JSONL from 'pilot_client workload'")
        p.add_argument("--trace", default=None, help="output of instrumentation/parse_trace.py --prefill ... --decode ...")
        p.add_argument("--prom-prefill", default=None, help="scrape diff of P: before the run -> after the run (--all)")
        p.add_argument("--prom-decode", default=None, help="scrape diff of D: before the run -> after the run (--all)")
        p.add_argument("--prom-prefill-idle", action="append", help="scrape diff of P: after the run -> idle (--all); repeatable")
        p.add_argument("--prom-decode-idle", action="append", help="scrape diff of D: after the run -> idle (--all); repeatable")

    p = sub.add_parser("a", help="Gate A: environment")
    common(p)
    p.add_argument("--m1-smoke", default=None, help="records of a target-only smoke")
    p.add_argument("--m3-smoke", action="append", help="records of a target+draft smoke; one per replica")
    p.set_defaults(func=gate_a)

    p = sub.add_parser("b", help="Gate B: local speculation (M1, M3)")
    common(p)
    p.add_argument("--gate-a-verdict", default=None, help="the --out file of the passing Gate A check")
    p.add_argument("--prompts", default=None)
    p.add_argument("--m1-records", default=None, help="M1 greedy, concurrency 1")
    p.add_argument("--m3-records", default=None, help="M3 greedy, concurrency 1, same prompts as M1")
    p.add_argument("--m3-records-c4", default=None, help="M3 greedy, concurrency 4")
    p.add_argument("--m3-sampled-records", default=None, help="M3 with the frozen sampling parameters")
    p.add_argument("--m3-trace", default=None, help="output of instrumentation/parse_trace.py --log <replica log>")
    p.add_argument("--m3-prom", default=None, help="scrape diff of the replica: before -> after the runs (--all)")
    p.add_argument("--m3-prom-idle", action="append", help="scrape diff: after the runs -> idle (--all)")
    p.set_defaults(func=gate_b)

    p = sub.add_parser("c", help="Gate C: ordinary P/D transfer (M2)")
    common(p)
    pd(p)
    p.add_argument("--gate-b-verdict", default=None, help="the --out file of the passing Gate B check")
    p.add_argument("--m2-records", default=None)
    p.add_argument("--m1-records", default=None, help="Gate B's M1 greedy run on the same prompts")
    p.set_defaults(func=gate_c)

    p = sub.add_parser("d", help="Gate D: speculative P/D transfer (M4)")
    common(p)
    pd(p)
    p.add_argument("--gate-b-verdict", default=None, help="the --out file of the passing Gate B check")
    p.add_argument("--gate-c-verdict", default=None, help="the --out file of the passing Gate C check")
    p.add_argument("--m4-records", default=None, help="M4 greedy, concurrency 1, the Gate C prompt set")
    p.add_argument("--m4-concurrent-records", default=None)
    p.add_argument("--m4-cancel-records", default=None, help="records of 'pilot_client cancel-test'")
    p.add_argument("--m3-records", default=None, help="Gate B's M3 greedy run on the same prompts")
    p.add_argument("--m2-records", default=None, help="Gate C's M2 run on the same prompts")
    p.add_argument("--failure-control-id", action="append", help="transfer id of a deliberate-failure request; repeatable")
    p.add_argument("--failure-control-trace", default=None, help="trace holding the control request (default: --trace)")
    p.add_argument("--failure-control-records", default=None, help="client records of the control request (m4_control.jsonl)")
    p.set_defaults(func=gate_d)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        th = Thresholds(args.thresholds)
        rep = Report(args.gate.upper(), th)
        if args.out and os.path.exists(args.out):
            raise InputError(f"{args.out} already exists; nothing is overwritten")
        args.func(rep, args)
        check_budget(rep, args.budget_log, args.as_of)
        check_degenerate(rep)
        verdict = rep.build()
    except InputError as e:
        print(f"check_gate: {e}", file=sys.stderr)
        return 64
    text = json.dumps(verdict, indent=2, sort_keys=False, default=str) + "\n"
    sys.stdout.write(text)
    if args.out:
        with open(args.out, "x", encoding="utf-8") as fh:
            fh.write(text)
    f, pv = verdict["frozen"], verdict["provisional"]
    print(f"gate {verdict['gate']}: frozen {f['verdict']} {f['counts']}; provisional (separate, needs user decision) "
          f"{pv['verdict']} {pv['counts']}; manual items {len(verdict['manual_evidence_required'])}; "
          f"attention {len(verdict['attention'])}", file=sys.stderr)
    return verdict["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
