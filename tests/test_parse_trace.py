"""Tests for instrumentation/parse_trace.py and for the text of
instrumentation/gate_trace.patch.

Everything here is synthetic. Layer names, shapes, byte sizes, block counts and
timestamps are made up for the tests; none of them was produced by vLLM, by
Mooncake or by a GPU. What these tests establish:

  * the parser joins P and D trace lines on the transfer id and classifies the
    decode-side resume the way instrumentation/README.md says it does;
  * the field names the parser reads are the field names the patch emits
    (contract tests that load the patch's new module against a stub logger and
    read the inline hunks as text).

They do not establish that the patched vLLM emits these lines at run time.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTR = os.path.join(ROOT, "instrumentation")
if INSTR not in sys.path:
    sys.path.insert(0, INSTR)

import parse_trace as pt  # noqa: E402

PATCH_PATH = os.path.join(INSTR, "gate_trace.patch")
OFFSET = 1_800_000_000.0  # synthetic (wall - mono), identical for P and D on one host
T0, T1, D0 = "tgt.layers.0.attn", "tgt.layers.1.attn", "drf.layers.2.attn"
PAGE = 65536  # synthetic bytes per block per layer
BASE = {T0: 0x10000000, T1: 0x20000000, D0: 0x30000000}
XFER = "xfer-0001"
P_REQ, D_REQ = "chatcmpl-0001-aaaaaaaa", "chatcmpl-0001-bbbbbbbb"


def line(ev, mono, pid=4242, offset=OFFSET, **fields):
    """One synthetic worker log line in the default vLLM layout
    (vllm/logger.py:28-33: prefix, level, timestamp, [file:line], message)."""
    payload = {"ev": ev, "mono": mono, "wall": mono + offset, "pid": pid, **fields}
    body = json.dumps(payload, separators=(",", ":"))
    return f"(EngineCore pid={pid}) INFO 11-17 12:00:01 [pilot_trace.py:35] PILOT_TRACE {body}"


def kv_layer(name, index, group, producer, is_draft, pid, v2=True, blocks=1000):
    return line(
        "kv_layer", 10.0, pid=pid, producer=producer, engine_id="eng-p" if producer else "eng-d",
        layer=name, layer_index=index, group=group, shape=[blocks, 2, 16, 8, 128], dtype="torch.bfloat16",
        spec="FullAttentionSpec", page_bytes=PAGE, is_draft=is_draft, v2_runner=v2,
    )


def region(name, index, group=0, kv_len=PAGE, block_len=PAGE, base=None):
    return [name, index, group, BASE[name] if base is None else base, kv_len, block_len]


def pd_logs(
    prompt=600,
    blocks=38,
    p_layers=((T0, 0, False), (T1, 1, False), (D0, 2, True)),
    d_layers=((T0, 0, False), (T1, 1, False), (D0, 2, True)),
    d_first_computed=None,
    d_first_target=1,
    d_first_spec=0,
    load_failed=False,
    d_offset=OFFSET,
    d_prompt=None,
    with_import=True,
    v2=True,
):
    """A minimal P log and D log for one transferred request."""
    d_prompt = prompt if d_prompt is None else d_prompt
    d_first_computed = d_prompt - 1 if d_first_computed is None else d_first_computed
    sent = [name for name, _, _ in p_layers if name in {n for n, _, _ in d_layers}]
    p = [kv_layer(n, i, 0, True, dr, pid=100, v2=v2) for n, i, dr in p_layers]
    p += [
        line("sched_admit", 100.000, pid=100, req_id=P_REQ, transfer_id=XFER, load_kv_async=False,
             ext_tokens=0, local_cached_tokens=0, computed_tokens=0, new_tokens=prompt, prompt_tokens=prompt),
        line("sched_step", 100.001, pid=100, req_id=P_REQ, transfer_id=XFER, n=1, sched_step=7,
             target_tokens=prompt, spec_tokens=0, computed_before=0, prompt_tokens=prompt),
        line("src_ready", 100.250, pid=100, transfer_id=XFER, p_req_id=P_REQ, src_blocks_by_group=[blocks]),
        line("xfer_layout", 100.255, pid=100, peer="10.0.0.1:20000",
             local=[region(n, i) for n, i, _ in p_layers],
             remote=[region(n, i) for n, i, _ in d_layers],
             final=[region(n, i) for n, i, _ in p_layers if n in sent]),
        line("xfer_plan", 100.260, pid=100, d_req_id=D_REQ, transfer_id=XFER, p_req_id=P_REQ,
             peer="10.0.0.1:20000", src_blocks_held=[blocks], src_blocks_by_group=[blocks],
             dst_blocks_by_group=[blocks], n_desc=len(sent), bytes=len(sent) * blocks * PAGE,
             regions=[[n, 0, BASE[n], blocks, PAGE] for n in sent]),
        line("blocks_free", 100.400, pid=100, req_id=P_REQ, transfer_id=XFER,
             status="FINISHED_LENGTH_CAPPED", blocks_by_group=[blocks], pool_free=900),
    ]
    d = [kv_layer(n, i, 0, False, dr, pid=200, v2=v2) for n, i, dr in d_layers]
    d += [
        line("sched_admit", 100.005, pid=200, offset=d_offset, req_id=D_REQ, transfer_id=XFER,
             load_kv_async=True, ext_tokens=d_prompt, local_cached_tokens=0, computed_tokens=d_prompt,
             new_tokens=0, prompt_tokens=d_prompt),
        line("recv_done", 100.380, pid=200, offset=d_offset, d_req_id=D_REQ, transfer_id=XFER,
             dst_blocks_by_group=[blocks], pending_pulls=0, failed=False),
    ]
    if with_import:
        d += [
            line("sched_import", 100.390, pid=200, offset=d_offset, req_id=D_REQ, transfer_id=XFER,
                 load_failed=load_failed, computed_tokens=0 if load_failed else d_prompt - 1,
                 num_tokens=d_prompt, replay_tokens=0, prompt_tokens=d_prompt),
            line("sched_step", 100.391, pid=200, offset=d_offset, req_id=D_REQ, transfer_id=XFER, n=1,
                 sched_step=11, target_tokens=d_first_target, spec_tokens=d_first_spec,
                 computed_before=d_first_computed, prompt_tokens=d_prompt),
            line("draft_step", 100.410, pid=200, offset=d_offset, req_id=D_REQ, n=1, k=3,
                 draft_pass_tokens=d_first_target, computed_before=d_first_computed,
                 verified_draft_tokens=0, batch_reqs=1, batch_tokens=d_first_target,
                 batch_run=d_first_target),
            line("sched_step", 100.420, pid=200, offset=d_offset, req_id=D_REQ, transfer_id=XFER, n=2,
                 sched_step=12, target_tokens=4, spec_tokens=3, computed_before=d_prompt,
                 prompt_tokens=d_prompt),
            line("draft_step", 100.430, pid=200, offset=d_offset, req_id=D_REQ, n=2, k=3,
                 draft_pass_tokens=4, computed_before=d_prompt, verified_draft_tokens=3,
                 batch_reqs=1, batch_tokens=4, batch_run=4),
            line("blocks_free", 101.500, pid=200, offset=d_offset, req_id=D_REQ, transfer_id=XFER,
                 status="FINISHED_STOPPED", blocks_by_group=[blocks + 1], pool_free=950),
        ]
    return p, d


def build(p=None, d=None, local=None, **kw):
    sides = {}
    for role, lines in (("p", p), ("d", d), ("local", local)):
        if lines is not None:
            sides[role] = pt.SideLog(role).feed(lines, f"<{role}>")
    records = pt.build_records(sides, **kw)
    return records[0], [r for r in records[1:] if r["record"] == "request"]


# ---------------------------------------------------------------- line level


def test_parse_line_plain_ansi_and_json_formatter():
    raw = line("src_ready", 1.5, transfer_id=XFER, p_req_id=P_REQ, src_blocks_by_group=[3])
    kind, ev = pt.parse_line(raw)
    assert kind == "trace" and ev["ev"] == "src_ready" and ev["src_blocks_by_group"] == [3]

    kind, ev = pt.parse_line(raw + "\x1b[0m\n")  # colour reset appended by a formatter
    assert kind == "trace" and ev["transfer_id"] == XFER

    escaped = json.dumps({"levelname": "INFO", "message": raw.split("] ", 1)[1]})
    kind, ev = pt.parse_line(escaped)  # payload escaped inside a JSON log record
    assert kind == "trace" and ev["p_req_id"] == P_REQ


def test_truncated_trace_line_is_counted_not_dropped():
    raw = line("xfer_plan", 2.0, transfer_id=XFER, bytes=10)
    side = pt.SideLog("p").feed([raw[: len(raw) - 9], "unrelated INFO line", raw])
    assert side.n_lines == 3 and side.n_trace == 1 and len(side.malformed) == 1
    kind, _ = pt.parse_line("... PILOT_TRACE not json at all")
    assert kind == "malformed"


def test_native_lines_are_recognised():
    # Formats quoted from the pin: mooncake_connector.py:2404-2405, :1208-1210,
    # vllm/v1/worker/gpu_worker.py:517-518.
    side = pt.SideLog("d").feed(
        [
            "(EngineCore pid=9) ERROR 11-17 12:00:02 [mooncake_connector.py:2405] pulling kv_caches "
            f"for ['{D_REQ}'] failed: remote engine_id does-not-exist not found from bootstrap server x",
            "(EngineCore pid=9) INFO 11-17 12:00:00 [mooncake_connector.py:1208] The Mooncake Transfer "
            "Engine is using tcp as its protocol.",
            "(EngineCore pid=9) INFO 11-17 12:00:00 [gpu_worker.py:518] Using V2 Model Runner",
        ]
    )
    assert side.native == {"protocol": "tcp", "v2_runner_line": True}
    assert side.native_recv_failed[D_REQ].startswith("remote engine_id does-not-exist")


# ------------------------------------------------------- successful transfer


def test_successful_import_is_boundary_only_and_bytes_split_by_class():
    reg, (rec,) = build(*pd_logs())
    assert reg["flags"] == [] and reg["mono_comparable"] is True
    assert reg["sides"]["p"]["n_target"] == 2 and reg["sides"]["p"]["n_draft"] == 1
    assert reg["sides"]["d"]["groups"] == {"0": {"target": 2, "draft": 1}}
    assert reg["checks"]["missing_on_p"] == [] and reg["checks"]["missing_on_d"] == []

    assert rec["transfer_id"] == XFER and rec["p_req_id"] == P_REQ and rec["d_req_id"] == D_REQ
    assert rec["prompt_tokens"] == {"p": 600, "d": 600}
    tr = rec["transfer"]
    assert tr["bytes"] == 3 * 38 * PAGE == tr["bytes_from_regions"]
    assert tr["bytes_target"] == 2 * 38 * PAGE and tr["bytes_draft"] == 38 * PAGE
    assert tr["bytes_padding"] == 0 and tr["bytes_unknown_class"] == 0
    assert tr["bytes_by_group"] == {"0": 3 * 38 * PAGE}
    assert tr["bytes_by_layer"][D0] == 38 * PAGE
    assert tr["src_blocks_by_group_kernel"] == tr["dst_blocks_by_group_kernel"] == [38]

    dec = rec["decode"]
    assert dec["ext_tokens_reported"] == 600
    assert dec["import"]["load_failed"] is False
    assert dec["import"]["computed_tokens_after_import"] == 599
    assert dec["resume"] == "boundary_only"
    assert dec["target_tokens_first_two_steps"] == [1, 4]
    assert dec["new_target_tokens_first_two_steps"] == [1, 1]
    assert dec["draft_pass_tokens_first_two_steps"] == [1, 4]
    assert dec["free"]["status"] == "FINISHED_STOPPED"
    assert rec["prefill"]["free"]["status"] == "FINISHED_LENGTH_CAPPED"
    assert rec["prefill"]["steps"][0]["target_tokens"] == 600

    tm = rec["timing"]
    assert tm["cross_process_clock"] == "monotonic"
    assert tm["src_ready_to_recv_done_s"] == pytest.approx(0.130)
    assert tm["plan_to_recv_done_s"] == pytest.approx(0.120)
    assert tm["d_admit_to_recv_done_s"] == pytest.approx(0.375)
    assert tm["recv_done_to_import_s"] == pytest.approx(0.010)
    assert tm["p_first_step_to_src_ready_s"] == pytest.approx(0.249)
    assert rec["flags"] == [] and rec["state_reuse_ok"] is True


def test_padded_first_step_after_import_is_still_boundary_only():
    """With speculation on, the pinned scheduler pads a one-token step of a newly
    scheduled request to 1 + K rows with placeholder drafts (scheduler.py:1131-1153,
    :1371-1375). The resume is judged on target tokens minus draft rows."""
    _, (rec,) = build(*pd_logs(d_first_target=4, d_first_spec=3))
    dec = rec["decode"]
    assert dec["target_tokens_first_two_steps"] == [4, 4]
    assert dec["new_target_tokens_first_two_steps"] == [1, 1]
    assert dec["draft_pass_tokens_first_two_steps"] == [4, 4]
    assert dec["resume"] == "boundary_only" and rec["state_reuse_ok"] is True


def test_m2_without_draft_layers_has_no_draft_flags():
    layers = ((T0, 0, False), (T1, 1, False))
    reg, (rec,) = build(*pd_logs(p_layers=layers, d_layers=layers))
    assert reg["draft_expected"] is False and reg["flags"] == []
    assert rec["transfer"]["bytes_draft"] == 0 and rec["flags"] == []
    assert rec["state_reuse_ok"] is True


# ------------------------------------------------- decode side recomputation


def test_whole_prompt_recompute_after_claimed_success_is_visible():
    """The audit's stop criterion: a load reported as successful, followed by an
    O(prompt) target forward on D."""
    p, d = pd_logs(d_first_computed=0, d_first_target=600)
    _, (rec,) = build(p, d)
    dec = rec["decode"]
    assert dec["import"]["load_failed"] is False
    assert dec["resume"] == "full_recompute"
    assert dec["steps"][0]["computed_before"] == 0
    assert dec["target_tokens_first_two_steps"][0] == 600
    assert dec["draft_pass_tokens_first_two_steps"][0] == 600
    assert "recompute_after_claimed_success" in rec["flags"]
    assert rec["state_reuse_ok"] is False
    # nonzero bytes and a completed receive do not rescue the record
    assert rec["transfer"]["bytes"] > 0 and rec["transfer"]["recv_done_mono"] is not None


def test_chunked_recompute_is_still_full_recompute():
    p, d = pd_logs(prompt=7000, blocks=438, d_first_computed=0, d_first_target=2048)
    _, (rec,) = build(p, d)
    assert rec["decode"]["resume"] == "full_recompute"
    assert rec["decode"]["target_tokens_first_two_steps"][0] == 2048
    assert rec["state_reuse_ok"] is False


def test_partial_recompute_is_distinguished():
    p, d = pd_logs(d_first_computed=320, d_first_target=280)
    _, (rec,) = build(p, d)
    assert rec["decode"]["resume"] == "partial_recompute"
    assert "recompute_after_claimed_success" in rec["flags"]


def _edit_event(lines, ev, fn, which=0):
    """Apply fn to the payload of the which-th trace line of event ev."""
    out, seen = [], 0
    for ln in lines:
        i = ln.find("PILOT_TRACE ")
        if i >= 0:
            obj = json.loads(ln[i + len("PILOT_TRACE "):])
            if obj.get("ev") == ev:
                if seen == which:
                    ln = ln[: i + len("PILOT_TRACE ")] + json.dumps(fn(obj), separators=(",", ":"))
                seen += 1
        out.append(ln)
    return out


def test_a_replay_window_does_not_excuse_a_full_prompt_recompute():
    """Review case E1: D reports replay_tokens equal to the prompt and computed 0 after
    the import, then runs a 7000-token target step. The old rule (boundary =
    max(1, replay)) scored this boundary_only. The full-attention target has no replay
    window at the pin (vllm/v1/kv_cache_interface.py:200-203), so it is a recompute."""
    p, d = pd_logs(prompt=7000, blocks=438, d_first_computed=0, d_first_target=7003, d_first_spec=3)
    d = _edit_event(d, "sched_import", lambda o: dict(o, replay_tokens=7000, computed_tokens=0))
    _, (rec,) = build(p, d)
    assert rec["decode"]["resume"] == "full_recompute"
    assert "replay_tokens_nonzero" in rec["flags"] and "recompute_after_claimed_success" in rec["flags"]
    assert rec["state_reuse_ok"] is False


def test_any_nonzero_replay_is_critical_even_with_a_boundary_shaped_step():
    p, d = pd_logs()
    d = _edit_event(d, "sched_import", lambda o: dict(o, replay_tokens=1))
    _, (rec,) = build(p, d)
    assert rec["decode"]["resume"] == "boundary_only"  # the step itself looks normal
    assert "replay_tokens_nonzero" in rec["flags"] and "replay_tokens_nonzero" in pt.CRITICAL_FLAGS
    assert rec["state_reuse_ok"] is False


def test_the_second_iteration_after_import_is_judged_too():
    """Audit item 4: 'Inspect the first two iterations after import.' A clean first step
    followed by a prompt-length second step is not a boundary resume."""
    p, d = pd_logs(prompt=7000, blocks=438)
    d = _edit_event(d, "sched_step", lambda o: dict(o, target_tokens=2051, spec_tokens=3, computed_before=6999 - 2048),
                    which=1)
    _, (rec,) = build(p, d)
    assert rec["decode"]["new_target_tokens_first_two_steps"] == [1, 2048]
    assert rec["decode"]["resume"] == "partial_recompute"
    assert "recompute_after_claimed_success" in rec["flags"] and rec["state_reuse_ok"] is False

    d2 = _edit_event(pd_logs()[1], "sched_step", lambda o: dict(o, computed_before=0, target_tokens=600, spec_tokens=0),
                     which=1)
    _, (rec,) = build(p=pd_logs()[0], d=d2)
    assert rec["decode"]["resume"] == "full_recompute"


def test_recompute_after_failed_load_with_native_reason():
    p, d = pd_logs(load_failed=True, d_first_computed=0, d_first_target=600)
    d.append(
        "(EngineCore pid=200) ERROR 11-17 12:00:02 [mooncake_connector.py:2405] pulling kv_caches "
        f"for ['{D_REQ}'] failed: Mooncake transfer engine returned -1"
    )
    _, (rec,) = build(p, d)
    assert rec["decode"]["recv_failed_reason"] == "Mooncake transfer engine returned -1"
    assert rec["decode"]["import"]["load_failed"] is True
    assert rec["decode"]["resume"] == "full_recompute"
    for flag in ("load_failed", "recompute_after_failed_load", "transfer_failed"):
        assert flag in rec["flags"]
    assert "recompute_after_claimed_success" not in rec["flags"]
    assert rec["state_reuse_ok"] is False


def test_failed_request_without_import_or_steps():
    p, d = pd_logs(with_import=False)
    d = [x for x in d if '"ev":"recv_done"' not in x]
    d.append(
        "(EngineCore pid=200) ERROR 11-17 12:00:02 [mooncake_connector.py:2405] pulling kv_caches "
        f"for ['{D_REQ}'] failed: Timeout waiting for P side ready."
    )
    _, (rec,) = build(p, d)
    assert rec["decode"]["resume"] == "no_step"
    for flag in ("transfer_failed", "no_import_event", "no_recv_done_event", "no_free_event_d"):
        assert flag in rec["flags"]
    assert rec["state_reuse_ok"] is False


def test_import_without_a_scheduled_step_is_not_scored_as_reuse():
    """Aborted right after the import: bytes moved, nothing shows how D resumed."""
    p, d = pd_logs()
    d = [x for x in d if '"ev":"sched_step"' not in x and '"ev":"draft_step"' not in x]
    _, (rec,) = build(p, d, expect_draft=False)
    assert rec["decode"]["resume"] == "no_step"
    assert not (set(rec["flags"]) & pt.CRITICAL_FLAGS)
    assert rec["state_reuse_ok"] is False


# ------------------------------------------------------- missing draft state


def test_missing_draft_layers_on_prefill_side():
    """D registered a draft layer that P never registered. The pinned alignment
    raises no error for this (mooncake_connector.py:396-411); the record must."""
    p, d = pd_logs(p_layers=((T0, 0, False), (T1, 1, False)))
    reg, (rec,) = build(p, d)
    assert reg["checks"]["missing_on_p"] == [D0]
    assert reg["checks"]["draft_missing_on_p"] == [D0]
    assert reg["layout"]["remote_only_layers"] == [D0]
    assert "draft_layers_missing_on_p" in reg["flags"]
    assert rec["transfer"]["bytes_draft"] == 0
    assert rec["transfer"]["bytes_target"] == 2 * 38 * PAGE
    assert rec["decode"]["resume"] == "boundary_only"  # generation looks normal
    assert "draft_layers_missing_on_p" in rec["flags"] and "draft_bytes_zero" in rec["flags"]
    assert rec["state_reuse_ok"] is False


def test_draft_layers_absent_on_both_sides_when_expected():
    layers = ((T0, 0, False), (T1, 1, False))
    p, d = pd_logs(p_layers=layers, d_layers=layers)
    reg, (rec,) = build(p, d, expect_draft=True)
    assert "draft_layers_absent" in reg["flags"]
    assert "draft_layers_absent" in rec["flags"] and "draft_bytes_zero" in rec["flags"]
    assert rec["state_reuse_ok"] is False


def test_draft_layer_registered_but_not_in_this_transfer():
    p, d = pd_logs()
    plan = next(x for x in p if '"ev":"xfer_plan"' in x)
    payload = json.loads(plan.split("PILOT_TRACE ", 1)[1])
    payload["regions"] = [r for r in payload["regions"] if r[0] != D0]
    payload["bytes"] = 2 * 38 * PAGE
    p[p.index(plan)] = plan.split("PILOT_TRACE ", 1)[0] + "PILOT_TRACE " + json.dumps(payload)
    reg, (rec,) = build(p, d)
    assert reg["flags"] == []
    assert rec["flags"] == ["draft_bytes_zero"] and rec["state_reuse_ok"] is False


def test_v1_runner_layers_are_unknown_until_target_layers_is_given():
    p, d = pd_logs(v2=False, p_layers=((T0, 0, False), (T1, 1, False), (D0, 2, False)),
                   d_layers=((T0, 0, False), (T1, 1, False), (D0, 2, False)))
    reg, (rec,) = build(p, d)
    assert reg["sides"]["p"]["n_unknown"] == 3 and "draft_class_unknown" in reg["flags"]
    assert rec["transfer"]["bytes_unknown_class"] == 3 * 38 * PAGE
    assert "draft_class_unknown" in rec["flags"]

    reg, (rec,) = build(p, d, target_layers=2)
    assert reg["sides"]["p"]["n_draft"] == 1 and reg["flags"] == []
    assert rec["transfer"]["bytes_draft"] == 38 * PAGE and rec["flags"] == []

    reg, (rec,) = build(p, d, expect_draft=False)  # M2: nothing to classify
    assert "draft_class_unknown" not in reg["flags"] and rec["flags"] == []


# ------------------------------------------------------------- consistency


def test_coalesced_region_is_split_by_address_containment():
    """One transfer region spanning a target and a draft view in the same block
    row, with padding at the end of the row."""
    row = 3 * PAGE
    local = [[T0, 0, 0, 0x5000, PAGE, row], [D0, 2, 0, 0x5000 + PAGE, PAGE, row]]
    p = [kv_layer(T0, 0, 0, True, False, 100), kv_layer(D0, 2, 0, True, True, 100)]
    p += [
        line("xfer_layout", 1.0, pid=100, peer="h:1", local=local, remote=local,
             final=[[T0, 0, 0, 0x5000, row, row]]),
        line("src_ready", 1.1, pid=100, transfer_id=XFER, p_req_id=P_REQ, src_blocks_by_group=[4]),
        line("xfer_plan", 1.2, pid=100, d_req_id=D_REQ, transfer_id=XFER, p_req_id=P_REQ, peer="h:1",
             src_blocks_held=[4], src_blocks_by_group=[4], dst_blocks_by_group=[4], n_desc=1,
             bytes=4 * row, regions=[[T0, 0, 0x5000, 4, row]]),
    ]
    reg, (rec,) = build(p=p)
    tr = rec["transfer"]
    assert reg["layout"]["coalesced"] is True
    assert tr["regions"][0]["member_layers"] == [T0, D0]
    assert tr["bytes_target"] == 4 * PAGE and tr["bytes_draft"] == 4 * PAGE
    assert tr["bytes_padding"] == 4 * PAGE and tr["bytes"] == 12 * PAGE
    assert "bytes_inconsistent" not in rec["flags"]


def test_byte_and_block_inconsistencies_are_flagged():
    p, d = pd_logs()
    plan = next(x for x in p if '"ev":"xfer_plan"' in x)
    payload = json.loads(plan.split("PILOT_TRACE ", 1)[1])
    payload["bytes"] += 1
    payload["dst_blocks_by_group"] = [37]
    p[p.index(plan)] = plan.split("PILOT_TRACE ", 1)[0] + "PILOT_TRACE " + json.dumps(payload)
    _, (rec,) = build(p, d)
    assert "bytes_inconsistent" in rec["flags"] and "block_count_mismatch" in rec["flags"]
    assert rec["state_reuse_ok"] is False


def test_prompt_token_mismatch_between_p_and_d():
    _, (rec,) = build(*pd_logs(d_prompt=601))
    assert rec["prompt_tokens"] == {"p": 600, "d": 601}
    assert "prompt_token_mismatch" in rec["flags"] and rec["state_reuse_ok"] is False


def test_cross_process_intervals_are_withheld_when_clocks_disagree():
    reg, (rec,) = build(*pd_logs(d_offset=OFFSET + 3.0))
    assert reg["mono_comparable"] is False and "mono_not_comparable" in reg["flags"]
    assert rec["timing"]["src_ready_to_recv_done_s"] is None
    assert rec["timing"]["cross_process_clock"] == "not_comparable"
    assert rec["timing"]["d_admit_to_recv_done_s"] == pytest.approx(0.375)  # same process


def test_only_first_occurrence_of_each_step_number_is_kept():
    p, d = pd_logs()
    d.append(line("sched_step", 105.0, pid=200, req_id=D_REQ, transfer_id=XFER, n=1, sched_step=99,
                  target_tokens=555, spec_tokens=0, computed_before=0, prompt_tokens=600))
    _, (rec,) = build(p, d)
    assert rec["decode"]["target_tokens_first_two_steps"] == [1, 4]


def test_decode_log_alone_and_prefill_log_alone():
    p, d = pd_logs()
    _, (rec,) = build(d=d)
    assert rec["decode"]["resume"] == "boundary_only" and rec["prefill"] is None
    assert rec["state_reuse_ok"] is False  # one log cannot establish reuse
    _, (rec,) = build(p=p)
    assert rec["decode"] is None and rec["transfer"]["bytes"] == 3 * 38 * PAGE


def test_colocated_log_gives_one_record_per_request():
    local = [
        line("sched_step", 5.0, req_id="cmpl-a", transfer_id=None, n=1, sched_step=1, target_tokens=512,
             spec_tokens=0, computed_before=0, prompt_tokens=512),
        line("draft_step", 5.1, req_id="cmpl-a", n=1, k=3, draft_pass_tokens=512, computed_before=0,
             verified_draft_tokens=0, batch_reqs=1, batch_tokens=512, batch_run=512),
        line("blocks_free", 6.0, req_id="cmpl-a", transfer_id=None, status="FINISHED_STOPPED",
             blocks_by_group=[33], pool_free=10),
    ]
    reg, (rec,) = build(local=local, expect_draft=True)
    assert "no_registration_events_local" in reg["flags"] and "draft_layers_absent" not in reg["flags"]
    assert rec["transfer_id"] is None and rec["local"]["steps"][0]["target_tokens"] == 512
    assert rec["local"]["draft_steps"][0]["draft_pass_tokens"] == 512 and rec["flags"] == []


# -------------------------------------------------------------------- CLI


def test_cli_writes_jsonl_and_strict_exit_codes(tmp_path, capsys):
    p, d = pd_logs()
    (tmp_path / "p.log").write_text("\n".join(p) + "\n")
    (tmp_path / "d.log").write_text("\n".join(d) + "\n")
    out = tmp_path / "out.jsonl"
    rc = pt.main(["--prefill", str(tmp_path / "p.log"), "--decode", str(tmp_path / "d.log"),
                  "--out", str(out), "--strict"])
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rc == 0 and [r["record"] for r in rows] == ["registration", "request"]
    summary = json.loads(capsys.readouterr().err)["summary"]
    assert summary["n_requests"] == 1 and summary["n_state_reuse_ok"] == 1 and summary["critical"] == []

    p2, d2 = pd_logs(d_first_computed=0, d_first_target=600)
    (tmp_path / "d2.log").write_text("\n".join(d2) + "\n")
    rc = pt.main(["--prefill", str(tmp_path / "p.log"), "--decode", str(tmp_path / "d2.log"),
                  "--out", str(out), "--strict"])
    assert rc == 1
    assert "recompute_after_claimed_success" in json.loads(capsys.readouterr().err)["summary"]["critical"]

    (tmp_path / "d3.log").write_text("\n".join(d + [d[-1][:-20]]) + "\n")  # one truncated line
    rc = pt.main(["--prefill", str(tmp_path / "p.log"), "--decode", str(tmp_path / "d3.log"),
                  "--out", str(out), "--strict"])
    assert rc == 1
    assert "malformed_trace_lines" in json.loads(capsys.readouterr().err)["summary"]["critical"]


def test_strict_fails_when_a_log_has_no_trace_lines(tmp_path, capsys):
    """An unpatched worker, or one started without VLLM_PILOT_TRACE=1, must not pass."""
    (tmp_path / "p.log").write_text("(EngineCore pid=1) INFO 11-17 12:00:00 [x.py:1] ordinary line\n")
    p, d = pd_logs()
    (tmp_path / "d.log").write_text("\n".join(d) + "\n")
    args = ["--prefill", str(tmp_path / "p.log"), "--decode", str(tmp_path / "d.log"), "--out", str(tmp_path / "o.jsonl")]
    assert pt.main(args) == 0  # without --strict the records are still written
    summary = json.loads(capsys.readouterr().err)["summary"]
    assert "no_trace_lines_p" in summary["critical"] and summary["n_state_reuse_ok"] == 0
    assert pt.main(args + ["--strict"]) == 1
    capsys.readouterr()

    (tmp_path / "d.log").write_text("ordinary line\n")
    assert pt.main(args + ["--strict"]) == 1
    critical = json.loads(capsys.readouterr().err)["summary"]["critical"]
    assert critical == ["no_request_records", "no_trace_lines_d", "no_trace_lines_p"]


# ------------------------------------------------- patch text and contract


def _patch_text():
    with open(PATCH_PATH, encoding="utf-8") as fh:
        return fh.read()


def _patch_files():
    """{path: [added line, ...]} from the unified diff."""
    files, current = {}, None
    for raw in _patch_text().splitlines():
        if raw.startswith("+++ "):
            current = raw[4:].removeprefix("b/")
            files[current] = []
        elif raw.startswith("+") and current is not None:
            files[current].append(raw[1:])
    return files


def _load_patch_module(monkeypatch, enabled):
    """Exec the patch's new vllm/pilot_trace.py against a stub vllm.logger.
    No file of the pinned checkout is imported or executed."""
    source = "\n".join(_patch_files()["vllm/pilot_trace.py"]) + "\n"
    fake_vllm, fake_logger = types.ModuleType("vllm"), types.ModuleType("vllm.logger")
    fake_logger.init_logger = logging.getLogger
    fake_vllm.logger = fake_logger
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.logger", fake_logger)
    if enabled:
        monkeypatch.setenv("VLLM_PILOT_TRACE", "1")
    else:
        monkeypatch.delenv("VLLM_PILOT_TRACE", raising=False)
    spec = importlib.util.spec_from_loader("pilot_trace_under_test", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, "vllm/pilot_trace.py", "exec"), module.__dict__)
    return module


def test_patch_only_adds_guarded_lines():
    text = _patch_text()
    removed = [x for x in text.splitlines() if x.startswith("-") and not x.startswith("---")]
    assert removed == []
    files = _patch_files()
    assert sorted(files) == [
        "vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py",
        "vllm/pilot_trace.py",
        "vllm/v1/core/sched/scheduler.py",
        "vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py",
    ]
    assert sum(len(v) for v in files.values()) < 150
    guards = ("if pilot_trace.ENABLED", "if _pt is not None")
    for path, added in files.items():
        if path == "vllm/pilot_trace.py":
            continue
        guard_indent = None
        for added_line in added:
            stripped = added_line.strip()
            indent = len(added_line) - len(added_line.lstrip())
            if stripped == "import vllm.pilot_trace as pilot_trace":
                continue
            if stripped == "_pt = ([], len(lengths)) if pilot_trace.ENABLED else None":
                guard_indent = None
                continue
            if stripped.startswith(guards):
                guard_indent = indent
                continue
            # every other added line must sit inside the body of a guard
            assert guard_indent is not None and indent > guard_indent, (path, added_line)
        # no control-flow statement and no assignment other than the trace-private `_pt`
        for added_line in added:
            assert not re.search(r"\b(return|break|continue|raise|await|yield|del|global|nonlocal)\b", added_line), (
                path, added_line)
            assignment = re.match(r"\s*([A-Za-z_][\w.\[\]]*)\s*(=|\+=|-=)(?!=)", added_line)
            assert assignment is None or assignment.group(1) == "_pt", (path, added_line)


def test_patch_never_references_prompt_text_or_token_ids():
    added = "\n".join(x for lines in _patch_files().values() for x in lines)
    for needle in ("token_ids", "input_ids", "prompt_embeds", "prompt_text", "draft_tokens[", ".decode("):
        assert needle not in added, needle


def test_patch_module_is_inert_without_the_environment_variable(monkeypatch):
    assert _load_patch_module(monkeypatch, enabled=False).ENABLED is False
    assert _load_patch_module(monkeypatch, enabled=True).ENABLED is True


def test_patch_module_output_is_read_by_the_parser(monkeypatch, caplog):
    mod = _load_patch_module(monkeypatch, enabled=True)
    ns = types.SimpleNamespace

    def req(rid, prompt, computed, status="FINISHED_STOPPED"):
        return ns(request_id=rid, kv_transfer_params={"transfer_id": XFER}, num_prompt_tokens=prompt,
                  num_computed_tokens=computed, status=ns(name=status))

    draft_layer = ns(is_draft_layer=True)
    worker = ns(
        vllm_config=ns(compilation_config=ns(static_forward_context={D0: draft_layer, T0: ns(is_draft_layer=False)}),
                       use_v2_model_runner=True),
        is_kv_producer=False, engine_id="eng-d",
    )
    cache = ns(shape=(1000, 2, 16, 8, 128), dtype="torch.bfloat16")
    spec = ns(page_size_bytes=PAGE)
    regions = [ns(layer_name=T0, layer_index=0, group_index=0, base_addr=BASE[T0], kv_block_len=PAGE, block_len=PAGE),
               ns(layer_name=D0, layer_index=2, group_index=0, base_addr=BASE[D0], kv_block_len=PAGE, block_len=PAGE)]
    d_request = req(D_REQ, 600, 599)
    sched = ns(
        requests={D_REQ: d_request}, current_step=11,
        kv_cache_manager=ns(coordinator=ns(get_blocks=lambda rid: ([1] * 38,)),
                            block_pool=ns(get_num_free_blocks=lambda: 950)),
    )
    batch = ns(req_ids=[D_REQ], num_scheduled_tokens=[1], num_computed_tokens_np=[599],
               num_draft_tokens_per_req=None, num_reqs=1)

    with caplog.at_level(logging.INFO, logger="pilot_trace_under_test"):
        mod.emit("kv_layer", lambda: mod.layer_fields(worker, T0, 0, 0, cache, spec))
        mod.emit("kv_layer", lambda: mod.layer_fields(worker, D0, 2, 0, cache, spec))
        mod.emit("xfer_layout", lambda: mod.layout_fields(ns(remote_hostname="h", remote_port=1), regions, regions, regions))
        mod.emit("sched_import", lambda: {**mod.ids(d_request), "load_failed": False, "computed_tokens": 599,
                                          "num_tokens": 600, "replay_tokens": 0, "prompt_tokens": 600})
        mod.emit("sched_step", lambda: mod.sched_step_rows(sched, {D_REQ: 1}, {}))
        mod.emit("draft_step", lambda: mod.draft_rows(batch, 3, 1, 1))
        d_request.num_computed_tokens = 600  # the boundary token was computed in the first step
        mod.emit("sched_step", lambda: mod.sched_step_rows(sched, {D_REQ: 4}, {D_REQ: [5, 6, 7]}))
        mod.emit("sched_step", lambda: mod.sched_step_rows(sched, {D_REQ: 4}, {D_REQ: [5, 6, 7]}))  # third step
        mod.emit("blocks_free", lambda: mod.free_fields(sched, d_request))
        mod.emit("boom", lambda: 1 / 0)  # a failing field function must not raise
        mod.emit("nothing", lambda: None)

    lines = [r.getMessage() for r in caplog.records]
    assert all(x.startswith("PILOT_TRACE {") and "\n" not in x for x in lines)
    side = pt.SideLog("d").feed(lines)
    assert side.malformed == []
    assert [e["at"] for e in side.events["trace_error"]] == ["boom"]
    assert len(side.events["sched_step"]) == 2  # only the first two steps of a request are logged
    assert all(
        isinstance(e["mono"], float) and isinstance(e["wall"], float) and isinstance(e["pid"], int)
        for name, evs in side.events.items()
        if name != "trace_error"
        for e in evs
    )

    reg, (rec,) = build(d=lines)
    assert reg["sides"]["d"]["n_target"] == 1 and reg["sides"]["d"]["n_draft"] == 1
    assert reg["sides"]["d"]["layers"][0]["shape"] == [1000, 2, 16, 8, 128]
    assert "trace_errors" in reg["flags"]
    dec = rec["decode"]
    assert rec["transfer_id"] == XFER and dec["resume"] == "boundary_only"
    assert dec["target_tokens_first_two_steps"] == [1, 4] and dec["new_target_tokens_first_two_steps"] == [1, 1]
    assert dec["draft_pass_tokens_first_two_steps"] == [1]
    assert dec["free"] == {"mono": dec["free"]["mono"], "status": "FINISHED_STOPPED",
                           "blocks_by_group": [38], "pool_free_before": 950}

    p_side = pt.SideLog("p").feed(lines)
    summary, local = pt.layout_summary(p_side)
    assert summary["n_local_regions"] == 2 and local[1]["base"] == BASE[D0]


@pytest.mark.parametrize(
    "event,keys",
    [
        ("src_ready", ["transfer_id", "p_req_id", "src_blocks_by_group"]),
        ("xfer_plan", ["d_req_id", "transfer_id", "p_req_id", "peer", "src_blocks_held",
                       "src_blocks_by_group", "dst_blocks_by_group", "n_desc", "bytes", "regions"]),
        ("recv_done", ["d_req_id", "transfer_id", "dst_blocks_by_group", "pending_pulls", "failed"]),
        ("sched_admit", ["load_kv_async", "ext_tokens", "local_cached_tokens", "computed_tokens",
                         "new_tokens", "prompt_tokens"]),
        ("sched_import", ["load_failed", "computed_tokens", "num_tokens", "replay_tokens", "prompt_tokens"]),
    ],
)
def test_inline_hunks_emit_the_keys_the_parser_reads(event, keys):
    """These five events are built inline in the patched vLLM files, so they
    cannot be executed here. Check the hunk text carries every key."""
    text = _patch_text()
    start = text.index(f'pilot_trace.emit("{event}"')
    hunk = text[start : text.index("# fmt: skip", start)]
    for key in keys:
        assert f'"{key}"' in hunk, (event, key)
    if event in ("sched_admit", "sched_import"):
        assert "pilot_trace.ids(request)" in hunk


def test_plan_region_row_order_matches_the_parser():
    text = _patch_text()
    start = text.index("_pt[0].append([")
    row = re.sub(r"[+\s]", "", text[start : text.index("])", start)])
    assert row == ("_pt[0].append([local_region.layer_name,local_region.group_index,"
                   "local_region.base_addr,len(local_block_ids),transfer_len,")
