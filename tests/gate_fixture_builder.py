"""Builds the synthetic fixtures under tests/fixtures/check_gate/.

EVERYTHING HERE IS SYNTHETIC. Layer names, page sizes, block counts, byte counts,
acceptance counts, GPU names, versions and timestamps are invented for the tests. None of
it was produced by vLLM, by Mooncake or by a GPU, and none of it says how the real system
behaves.

What the builder does keep real is the *shape* of each file, by going through the tools
that write those shapes:

  * trace JSONL is produced by instrumentation/parse_trace.py from synthetic PILOT_TRACE
    log lines (the same line layout tests/test_parse_trace.py uses);
  * Prometheus diffs are produced by pilot_client.promscrape from synthetic exposition
    text;
  * client records use the field names of pilot_client.loadgen (checked by a test);
  * the manifest directory uses the file names of env/collect_manifest.sh.

Regenerate (overwrites only files inside tests/fixtures/check_gate/):

    uv run --with aiohttp python tests/gate_fixture_builder.py

tests/test_check_gate.py fails if the files on disk differ from what build_all() returns.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "instrumentation")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse_trace as pt  # noqa: E402

from pilot_client import promscrape  # noqa: E402

FIXTURES = os.path.join(ROOT, "tests", "fixtures", "check_gate")
MARK = "SYNTHETIC FIXTURE - not produced by vLLM, Mooncake or a GPU"

# ---------------------------------------------------------------- synthetic constants
K = 3
BLOCK_TOKENS = 16  # synthetic scheduler block size
T0, T1, D0 = "model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn", "drafter.layers.2.self_attn.attn"
PAGE = {T0: 147456, T1: 147456, D0: 65536}  # synthetic bytes per block
BASE = {T0: 0x10000000, T1: 0x40000000, D0: 0x70000000}
LAYERS_M4 = ((T0, 0, False), (T1, 1, False), (D0, 2, True))
LAYERS_M2 = ((T0, 0, False), (T1, 1, False))
OFFSET = 1_800_000_000.0  # synthetic (wall - mono), the same for P and D on one host
MODEL = "qwen3-8b"
DRAFT_REV = "08610ffa01dd9f16731fe8f627b85905b6aa51c4"
TARGET_REV = "1234567890abcdef1234567890abcdef12345678"  # invented; the real revision is not frozen
CONTROL_ID = "xfer-fail-control-1"
VLLM_COMMIT = "5df63a7203cdb9328d824a27b682e77c7b9928be"  # the pin (launch/common.env VLLM_COMMIT)
GPU_UUIDS = ("GPU-00000000-1111-2222-3333-000000000000", "GPU-00000000-1111-2222-3333-111111111111")  # invented
REQUEST_TIMEOUT_S = 120
# synthetic start times of the client runs, inside the budget-log entries of budget()
GATE_START_HOUR = {"gateA": 15.5, "gateB": 16.5, "gateC": 17.5, "gateD": 18.5}
AS_OF = "2026-11-20T19:05:00Z"  # the --as-of the tests pass: five minutes after the last entry ends

# (prompt_id, class, target_tokens, achieved_tokens)
PROMPT_SPECS = [
    ("p512-0000", "p512", 512, 511),
    ("p512-0001", "p512", 512, 512),
    ("p2k-0000", "p2k", 2048, 2047),
    ("p2k-0001", "p2k", 2048, 2048),
    ("p7k-0000", "p7k", 7000, 6999),
    ("p7k-0001", "p7k", 7000, 7000),
]
# synthetic per-class speculative counts: (verify steps, proposed, accepted)
SPEC = {"p512": (10, 30, 18), "p2k": (10, 30, 20), "p7k": (10, 30, 21)}


def uid(cell: str, rid: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"pilot-fixture/{cell}/{rid}"))


def dumps(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def jsonl(rows) -> str:
    return "".join(dumps(r) + "\n" for r in rows)


def pretty(obj) -> str:
    return json.dumps(obj, sort_keys=True, indent=1) + "\n"


# ---------------------------------------------------------------- prompts
def prompts() -> dict[str, str]:
    rows = []
    for pid, cls, target, achieved in PROMPT_SPECS:
        rows.append(
            {
                "prompt_id": pid,
                "class": cls,
                "target_tokens": target,
                "achieved_tokens": achieved,
                "render": "chat",
                "token_ids_sha256": uuid.uuid5(uuid.NAMESPACE_URL, "ids/" + pid).hex * 2,
                "note": MARK + "; prompt_token_ids omitted",
            }
        )
    manifest = {
        "generator": MARK,
        "render": "chat",
        "chat_template_kwargs": {"enable_thinking": False},
        "template_prefix_len": 3,
        "max_pairwise_lcp": 3,
        "max_extra_shared_tokens": 0,
        "tolerance": 2,
        "n_prompts": len(rows),
        "specs": [{"class": c, "target_tokens": t, "count": 2} for c, t in (("p512", 512), ("p2k", 2048), ("p7k", 7000))],
        "server_max_model_len": 8192,
    }
    return {"common/prompts.jsonl": jsonl(rows), "common/prompts.jsonl.manifest.json": pretty(manifest)}


def budget(hours_per_gate: float = 1.0, price: float = 0.55) -> str:
    entries, t = [], 15
    for gate in "ABCD":
        end = t + hours_per_gate
        entries.append(
            {
                "label": f"gate {gate}",
                "start_utc": f"2026-11-20T{int(t):02d}:{int(t % 1 * 60):02d}:00Z",
                "end_utc": f"2026-11-20T{int(end):02d}:{int(end % 1 * 60):02d}:00Z",
                "gpus_billed": 2,
            }
        )
        t = end
    return pretty(
        {
            "note": MARK,
            "currency": "USD",
            "price_per_gpu_hour_usd": price,
            "quote_source": "synthetic: provider console, two-GPU instance, read 2026-11-20T14:50Z",
            "gpus_billed": 2,
            "entries": entries,
        }
    )


# ---------------------------------------------------------------- client records
def client_record(run_id, rid, index, spec, *, server_id, spec_counts=None, status="success", phase=None,
                  mode="smoke", n_out=16, max_tokens=128):
    pid, cls, _target, achieved = spec
    ok = status == "success"
    p_idx = [s[0] for s in PROMPT_SPECS].index(pid)
    ids = [7000 + p_idx * 100 + j for j in range(n_out)]
    metrics = None
    if spec_counts is not None and ok:
        steps, drafted, accepted = spec_counts
        metrics = {
            "time_to_first_token_ms": 50.0,
            "speculative_decoding": {
                "mean_acceptance_length": 1 + accepted / steps,
                "draft_acceptance_rate": accepted / drafted if drafted else 0.0,
                "acceptance_histogram": [0, 0, 0, 0],
                "num_spec_steps": steps,
                "num_accepted_draft_tokens": accepted,
                "num_draft_tokens": drafted,
                "num_spec_tokens": K,
            },
        }
    return {
        "request_id": rid,
        "client_request_id": f"{run_id}-{rid}",
        "index": index,
        "class": cls,
        "prompt_id": pid,
        "mode": mode,
        "phase": phase,
        "run_id": run_id,
        "max_tokens_requested": max_tokens,
        "prompt_tokens_expected": achieved,
        "http_status": 200,
        "events": [],
        "n_out": n_out if ok else 3,
        "n_out_source": "final_usage" if ok else "partial_continuous_usage",
        "token_count_mismatch": False if ok else None,
        "prompt_tokens": achieved if ok else None,
        "prompt_tokens_match": True if ok else None,
        "usage": {"prompt_tokens": achieved, "completion_tokens": n_out, "total_tokens": achieved + n_out} if ok else None,
        "finish_reason": "length" if ok else None,
        "status": status,
        "error_kind": None,
        "output_text": "synthetic " * (n_out if ok else 3),
        "output_reasoning": "",
        "output_token_ids": ids if ok else None,
        "server_id": server_id,
        "server_id_matches_client": None,
        "server_metrics": metrics,
    }


def start_for(run_id: str) -> float:
    """Synthetic start_wall_time (epoch seconds) of a client run of the given gate."""
    h = GATE_START_HOUR[run_id[:5]]
    t = datetime.datetime(2026, 11, 20, tzinfo=datetime.timezone.utc) + datetime.timedelta(hours=h)
    return t.timestamp()


def run_manifest(base_url, n, *, concurrency=1, temperature=0, mode="smoke", status_counts=None, extra=None, start=None):
    m = {
        "mode": mode,
        "config": {"base_url": base_url, "api": "completions", "model": MODEL,
                   "payload_template": {"temperature": temperature}, "prompt_as": "token_ids",
                   "return_token_ids": True, "continuous_usage": True, "request_timeout_s": REQUEST_TIMEOUT_S},
        "endpoint": base_url + "/v1/completions",
        "start_wall_time": start,
        "concurrency": concurrency,
        "n_requests": n,
        "n_records": n,
        "status_counts": status_counts or {"success": n},
        "tested": MARK,
    }
    m.update(extra or {})
    return m


def colocated_run(cell, run_id, base_url, *, spec=True, concurrency=1, temperature=0, accept_scale=1.0, specs=PROMPT_SPECS):
    """Records of a smoke against one colocated replica: the chunk id is the client's
    request id with the API prefix (interface/client-api.md section 6)."""
    recs = []
    for i, s in enumerate(specs):
        rid = f"s{i:06d}"
        counts = None
        if spec:
            steps, drafted, accepted = SPEC[s[1]]
            counts = (steps, drafted, int(round(accepted * accept_scale)))
        recs.append(client_record(run_id, rid, i, s, server_id=f"cmpl-{run_id}-{rid}", spec_counts=counts))
    return recs, run_manifest(base_url, len(recs), concurrency=concurrency, temperature=temperature, start=start_for(run_id))


def pd_run(cell, run_id, *, spec, concurrency=1, accept_scale=1.0, specs=PROMPT_SPECS, prefix="s"):
    """Records of a smoke through the proxy: the chunk id carries the proxy's own uuid."""
    recs = []
    for i, s in enumerate(specs):
        rid = f"{prefix}{i:06d}"
        counts = None
        if spec:
            steps, drafted, accepted = SPEC[s[1]]
            counts = (steps, drafted, int(round(accepted * accept_scale)))
        recs.append(client_record(run_id, rid, i, s, server_id="cmpl-" + uid(cell, f"{run_id}/{rid}"), spec_counts=counts))
    return recs, run_manifest("http://127.0.0.1:8000", len(recs), concurrency=concurrency, start=start_for(run_id))


def cancel_run(cell, run_id, *, spec=True, accept_scale=1.0, specs=PROMPT_SPECS[:2]):
    recs = []
    for i, s in enumerate(specs):
        rid = f"s{i:06d}"
        recs.append(client_record(run_id, rid, i, s, server_id="cmpl-" + uid(cell, f"{run_id}/{rid}"),
                                  status="cancelled_by_client", phase="cancel", mode="cancel_test"))
    for i, s in enumerate(specs):
        rid = f"s{i:06d}-again"
        steps, drafted, accepted = SPEC[s[1]]
        counts = (steps, drafted, int(round(accepted * accept_scale))) if spec else None
        recs.append(client_record(run_id, rid, i, s, server_id="cmpl-" + uid(cell, f"{run_id}/{rid}"),
                                  spec_counts=counts, phase="after_cancel", mode="cancel_test"))
    man = run_manifest("http://127.0.0.1:8000", len(recs), mode="cancel_test", start=start_for(run_id), extra={
        "cancel_after_events": 3, "cancel_request_ids": [f"s{i:06d}" for i in range(len(specs))],
        "phase_cancel_status_counts": {"cancelled_by_client": len(specs)},
        "phase_after_cancel_status_counts": {"success": len(specs)}})
    man.pop("status_counts")
    return recs, man


def control_run(run_id="gateD-control"):
    """Client record of the deliberate-failure control request, sent straight to D (port
    8020): the request fails, so the client records an HTTP error."""
    rec = client_record(run_id, "s000000", 0, PROMPT_SPECS[0], server_id=None, status="http_error", max_tokens=16)
    rec.update(http_status=500, error_kind="http_500", output_text="", events=[])
    return [rec], run_manifest("http://127.0.0.1:8020", 1, status_counts={"http_error": 1}, start=start_for(run_id))


# ---------------------------------------------------------------- synthetic worker logs
def tline(ev, mono, pid, **fields):
    payload = {"ev": ev, "mono": round(mono, 6), "wall": round(mono + OFFSET, 6), "pid": pid, **fields}
    return f"(EngineCore pid={pid}) INFO 11-20 15:00:01 [pilot_trace.py:35] PILOT_TRACE {dumps(payload)}"


def native(pid, text, level="INFO", where="mooncake_connector.py:1208"):
    return f"(EngineCore pid={pid}) {level} 11-20 15:00:00 [{where}] {text}"


def kv_layers(layers, producer, pid):
    return [
        tline("kv_layer", 10.0, pid, producer=producer, engine_id="eng-p" if producer else "eng-d", layer=n,
              layer_index=i, group=0, shape=[1000, 2, BLOCK_TOKENS, 8, 128], dtype="torch.bfloat16",
              spec="FullAttentionSpec", page_bytes=PAGE[n], is_draft=dr, v2_runner=True)
        for n, i, dr in layers
    ]


def region(name, index):
    return [name, index, 0, BASE[name], PAGE[name], PAGE[name]]


def pd_logs(requests, *, p_layers, d_layers, draft, variants=None, control=False, protocol="tcp"):
    """P and D logs. `requests` is a list of (uuid, prompt_tokens). `variants` maps a uuid to
    one of: "full_recompute", "draft_blocks_short", "cancelled"."""
    variants = variants or {}
    sent = [n for n, _i, _d in p_layers if n in {x[0] for x in d_layers}]
    p = [native(100, f"The Mooncake Transfer Engine is using {protocol} as its protocol."),
         native(100, "Using V2 Model Runner", where="gpu_worker.py:518")] + kv_layers(p_layers, True, 100)
    d = [native(200, f"The Mooncake Transfer Engine is using {protocol} as its protocol."),
         native(200, "Using V2 Model Runner", where="gpu_worker.py:518")] + kv_layers(d_layers, False, 200)
    for n, (u, prompt) in enumerate(requests):
        t = 100.0 + n
        tid, p_req, d_req = f"xfer-{u}", f"cmpl-{u}-0-p{n:07x}", f"cmpl-{u}-0-d{n:07x}"
        blocks = -(-prompt // BLOCK_TOKENS)
        variant = variants.get(u)
        p += [
            tline("sched_admit", t, 100, req_id=p_req, transfer_id=tid, load_kv_async=False, ext_tokens=0,
                  local_cached_tokens=0, computed_tokens=0, new_tokens=prompt, prompt_tokens=prompt),
            tline("sched_step", t + 0.001, 100, req_id=p_req, transfer_id=tid, n=1, sched_step=7 + n,
                  target_tokens=prompt, spec_tokens=0, computed_before=0, prompt_tokens=prompt),
        ]
        if draft:
            p.append(tline("draft_step", t + 0.002, 100, req_id=p_req, n=1, k=K, draft_pass_tokens=prompt,
                           computed_before=0, verified_draft_tokens=0, batch_reqs=1, batch_tokens=prompt, batch_run=prompt))
        p.append(tline("src_ready", t + 0.25, 100, transfer_id=tid, p_req_id=p_req, src_blocks_by_group=[blocks]))
        if n == 0:
            p.append(tline("xfer_layout", t + 0.255, 100, peer="127.0.0.1:20000",
                           local=[region(x, i) for x, i, _ in p_layers],
                           remote=[region(x, i) for x, i, _ in d_layers],
                           final=[region(x, i) for x, i, _ in p_layers if x in sent]))
        regions = []
        for name in sent:
            nb = blocks - 2 if (variant == "draft_blocks_short" and name == D0) else blocks
            regions.append([name, 0, BASE[name], nb, PAGE[name]])
        p += [
            tline("xfer_plan", t + 0.26, 100, d_req_id=d_req, transfer_id=tid, p_req_id=p_req, peer="127.0.0.1:20000",
                  src_blocks_held=[blocks], src_blocks_by_group=[blocks], dst_blocks_by_group=[blocks],
                  n_desc=len(regions), bytes=sum(r[3] * r[4] for r in regions), regions=regions),
            tline("blocks_free", t + 0.40, 100, req_id=p_req, transfer_id=tid, status="FINISHED_LENGTH_CAPPED",
                  blocks_by_group=[blocks], pool_free=900),
        ]
        full = variant == "full_recompute"
        first_new = min(prompt, 2048) if full else 1
        first_target = first_new if (full or not draft) else 1 + K
        first_spec = 0 if (full or not draft) else K
        before = 0 if full else prompt - 1
        d += [
            tline("sched_admit", t + 0.005, 200, req_id=d_req, transfer_id=tid, load_kv_async=True, ext_tokens=prompt,
                  local_cached_tokens=0, computed_tokens=prompt, new_tokens=0, prompt_tokens=prompt),
            tline("recv_done", t + 0.38, 200, d_req_id=d_req, transfer_id=tid, dst_blocks_by_group=[blocks],
                  pending_pulls=0, failed=False),
            tline("sched_import", t + 0.39, 200, req_id=d_req, transfer_id=tid, load_failed=False,
                  computed_tokens=prompt - 1, num_tokens=prompt, replay_tokens=0, prompt_tokens=prompt),
            tline("sched_step", t + 0.391, 200, req_id=d_req, transfer_id=tid, n=1, sched_step=11 + n,
                  target_tokens=first_target, spec_tokens=first_spec, computed_before=before, prompt_tokens=prompt),
        ]
        if draft:
            d.append(tline("draft_step", t + 0.41, 200, req_id=d_req, n=1, k=K, draft_pass_tokens=first_target,
                           computed_before=before, verified_draft_tokens=0, batch_reqs=1,
                           batch_tokens=first_target, batch_run=first_target))
        d.append(tline("sched_step", t + 0.42, 200, req_id=d_req, transfer_id=tid, n=2, sched_step=12 + n,
                       target_tokens=1 + (K if draft else 0), spec_tokens=K if draft else 0,
                       computed_before=prompt, prompt_tokens=prompt))
        if draft:
            d.append(tline("draft_step", t + 0.43, 200, req_id=d_req, n=2, k=K, draft_pass_tokens=1 + K,
                           computed_before=prompt, verified_draft_tokens=K, batch_reqs=1, batch_tokens=1 + K,
                           batch_run=1 + K))
        d.append(tline("blocks_free", t + 0.9, 200, req_id=d_req, transfer_id=tid,
                       status="FINISHED_ABORTED" if variant == "cancelled" else "FINISHED_LENGTH_CAPPED",
                       blocks_by_group=[blocks + 1], pool_free=950))
    if control:
        # Method A of interface/mooncake-pd.md 5.4: a decode-only request with an unknown
        # engine id, sent straight to D under kv_load_failure_policy=fail.
        d_req, t = "cmpl-gateD-control-s000000-0-dcccccc", 900.0
        d += [
            tline("sched_admit", t, 200, req_id=d_req, transfer_id=CONTROL_ID, load_kv_async=True, ext_tokens=512,
                  local_cached_tokens=0, computed_tokens=512, new_tokens=0, prompt_tokens=512),
            native(200, f"pulling kv_caches for ['{d_req}'] failed: remote engine_id does-not-exist not found "
                        "from bootstrap server http://127.0.0.1:8998", level="ERROR", where="mooncake_connector.py:2405"),
            tline("blocks_free", t + 0.2, 200, req_id=d_req, transfer_id=CONTROL_ID, status="FINISHED_ERROR",
                  blocks_by_group=[32], pool_free=968),
        ]
    return p, d


def parse_pd(p_lines, d_lines, expect_draft) -> str:
    sides = {"p": pt.SideLog("p").feed(p_lines, "prefill.log"), "d": pt.SideLog("d").feed(d_lines, "decode.log")}
    return jsonl(pt.build_records(sides, None, expect_draft))


def colocated_log(runs, pid=300):
    """One replica log for the given (run_id, records) pairs. Colocated cells have no
    connector, so there is no kv_layer and no sched_admit line (instrumentation/README.md)."""
    lines = [native(pid, "Using V2 Model Runner", where="gpu_worker.py:518")]
    n = 0
    for _run_id, recs in runs:
        for rec in recs:
            t, prompt = 50.0 + n, rec["prompt_tokens_expected"]
            req = f"{rec['server_id']}-0-c{n:07x}"
            lines += [
                tline("sched_step", t, pid, req_id=req, transfer_id=None, n=1, sched_step=3 + n,
                      target_tokens=min(prompt, 2048), spec_tokens=0, computed_before=0, prompt_tokens=prompt),
                tline("draft_step", t + 0.01, pid, req_id=req, n=1, k=K, draft_pass_tokens=min(prompt, 2048),
                      computed_before=0, verified_draft_tokens=0, batch_reqs=1, batch_tokens=min(prompt, 2048),
                      batch_run=min(prompt, 2048)),
                tline("sched_step", t + 0.02, pid, req_id=req, transfer_id=None, n=2, sched_step=4 + n,
                      target_tokens=1 + K, spec_tokens=K, computed_before=prompt, prompt_tokens=prompt),
                tline("draft_step", t + 0.03, pid, req_id=req, n=2, k=K, draft_pass_tokens=1 + K,
                      computed_before=prompt, verified_draft_tokens=K, batch_reqs=1, batch_tokens=1 + K, batch_run=1 + K),
                tline("blocks_free", t + 0.5, pid, req_id=req, transfer_id=None, status="FINISHED_LENGTH_CAPPED",
                      blocks_by_group=[-(-prompt // BLOCK_TOKENS) + 1], pool_free=900),
            ]
            n += 1
    return lines


def parse_local(lines) -> str:
    return jsonl(pt.build_records({"local": pt.SideLog("local").feed(lines, "replica-gpu0.log")}, None, True))


# ---------------------------------------------------------------- Prometheus diffs
LBL = f'engine="0",model_name="{MODEL}"'


def exposition(*, kv_usage, drafts=None, drafted=None, accepted=None, per_pos=None, ext_hits=None, prompt_tokens=0):
    """Synthetic exposition text. Counter samples carry the '_total' suffix the Prometheus
    client library adds (library behaviour, not read from the pinned source)."""
    out = [
        "# TYPE vllm:kv_cache_usage_perc gauge",
        f"vllm:kv_cache_usage_perc{{{LBL}}} {kv_usage}",
        "# TYPE vllm:prompt_tokens counter",
        f"vllm:prompt_tokens_total{{{LBL}}} {float(prompt_tokens)}",
    ]
    if accepted is not None:
        out += [
            "# TYPE vllm:spec_decode_num_drafts counter",
            f"vllm:spec_decode_num_drafts_total{{{LBL}}} {float(drafts)}",
            "# TYPE vllm:spec_decode_num_draft_tokens counter",
            f"vllm:spec_decode_num_draft_tokens_total{{{LBL}}} {float(drafted)}",
            "# TYPE vllm:spec_decode_num_accepted_tokens counter",
            f"vllm:spec_decode_num_accepted_tokens_total{{{LBL}}} {float(accepted)}",
            "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos counter",
        ]
        out += [f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{LBL},position="{i}"}} {float(v)}'
                for i, v in enumerate(per_pos)]
    if ext_hits is not None:
        out += ["# TYPE vllm:external_prefix_cache_hits counter",
                f"vllm:external_prefix_cache_hits_total{{{LBL}}} {float(ext_hits)}"]
    return "\n".join(out) + "\n"


def snap(wall, **kw):
    s = promscrape.parse_text(exposition(**kw))
    s.update({"url": "http://127.0.0.1:0/metrics (synthetic)", "wall_time": wall, "monotonic": wall - OFFSET})
    return s


def prom_pair(*, spec_after=None, ext_hits_after=None, usage_post=0.0125, idle_cycles=1, idle_gap_s=12.0,
              usage_idle=0.0, prompt_tokens=20000):
    """(main diff base->post, [idle diffs post->idle])."""
    zero_spec = dict(drafts=0, drafted=0, accepted=0, per_pos=[0] * K) if spec_after else {}
    base = snap(OFFSET + 1000.0, kv_usage=0.0, ext_hits=0 if ext_hits_after is not None else None, **zero_spec)
    after_kw = dict(spec_after or {})
    post = snap(OFFSET + 1100.0, kv_usage=usage_post, ext_hits=ext_hits_after, prompt_tokens=prompt_tokens, **after_kw)
    main = promscrape.diff(base, post)
    idles = []
    for c in range(idle_cycles):
        a = snap(OFFSET + 1100.0 + 100 * c, kv_usage=usage_post, ext_hits=ext_hits_after, prompt_tokens=prompt_tokens, **after_kw)
        b = snap(OFFSET + 1100.0 + 100 * c + idle_gap_s, kv_usage=usage_idle, ext_hits=ext_hits_after,
                 prompt_tokens=prompt_tokens, **after_kw)
        idles.append(promscrape.diff(a, b))
    return main, idles


def spec_after_for(records):
    ok = [r for r in records if r["status"] == "success" and r["server_metrics"]]
    sd = [r["server_metrics"]["speculative_decoding"] for r in ok]
    accepted = sum(x["num_accepted_draft_tokens"] for x in sd)
    return dict(drafts=sum(x["num_spec_steps"] for x in sd), drafted=sum(x["num_draft_tokens"] for x in sd),
                accepted=accepted, per_pos=[accepted - 2 * (accepted // 3), accepted // 3, accepted // 3])


# ---------------------------------------------------------------- Gate A manifest directory
def readback(name, config, *, backend=True, v2=True, kv_mem=True):
    def entry(ok, src, text, pattern):
        return f"SEEN      [{src}]\n          {text}\n" if ok else f"NOT SEEN  [{src}]\n          pattern: {pattern}\n"

    out = f"# Read-back for {name} (config {config}) written 2026-11-20T15:20:00Z ({MARK})\n"
    out += "# Patterns are log templates read in the pinned source; a first real run decides whether they appear.\n"
    out += entry(v2, "vllm/v1/worker/gpu_worker.py:517-518 (absent means Model Runner V1)",
                 "INFO 11-20 15:10:00 [gpu_worker.py:518] Using V2 Model Runner", "Using V2 Model Runner")
    out += entry(backend, "vllm/platforms/cuda.py:446 (forced backend: 'Using %s backend.')",
                 "INFO 11-20 15:10:01 [cuda.py:446] Using AttentionBackendEnum.FLASH_ATTN backend.",
                 "Using (AttentionBackendEnum\\.)?[A-Z0-9_]+ backend\\.")
    out += entry(kv_mem, "vllm/v1/worker/gpu_worker.py:759-762",
                 "INFO 11-20 15:11:00 [gpu_worker.py:760] Available KV cache memory: 24.00 GiB", "Available KV cache memory:")
    return out


SPEC_JSON = dumps({"method": "eagle3", "model": "RedHatAI/Qwen3-8B-speculator.eagle3", "revision": DRAFT_REV,
                   "num_speculative_tokens": K, "draft_tensor_parallel_size": 1})


def worker_argv(config, port, kv_role=None):
    """One argument per line, in the order launch/_lib.sh pilot_build_serve_cmd writes them."""
    lines = ["/opt/venv/bin/vllm", "serve", "Qwen/Qwen3-8B", "--revision", TARGET_REV, "--tokenizer-revision", TARGET_REV,
             "--served-model-name", MODEL, "--dtype", "bfloat16", "--max-model-len", "8192", "--seed", "0",
             "--tensor-parallel-size", "1", "--host", "127.0.0.1", "--port", str(port),
             "--gpu-memory-utilization", "0.92", "--max-num-seqs", "256", "--attention-backend", "FLASH_ATTN",
             "--no-enable-prefix-caching", "--enable-chunked-prefill", "--max-num-batched-tokens", "2048",
             "--long-prefill-token-threshold", "0"]
    if config in ("M3", "M4"):
        lines += ["--speculative-config", SPEC_JSON, "--per-request-spec-decode-metrics", "detailed"]
    if kv_role:
        kv = {"kv_connector": "MooncakeConnector", "kv_role": kv_role,
              "kv_connector_extra_config": {"mooncake_protocol": "tcp"}}
        if kv_role == "kv_consumer":
            kv["kv_load_failure_policy"] = "fail"
        lines += ["--kv-transfer-config", dumps(kv)]
    return lines


def cmd_sh(name, gpu, argv_lines):
    """<name>.cmd.sh in the layout of launch/_lib.sh pilot_launch (values here need no quoting)."""
    out = ["#!/usr/bin/env bash", f"# Record of the exact command started by the pilot launch scripts. ({MARK})",
           f"# name={name}", "exec env \\", f"  CUDA_VISIBLE_DEVICES={gpu} \\", "  VLLM_LOGGING_LEVEL=INFO \\",
           "  VLLM_USE_V2_MODEL_RUNNER=1 \\"]
    return "\n".join(out) + "\n  " + " ".join(argv_lines[:3]) + " \\\n    ...\n"


def common_env(gate):
    """A synthetic copy of launch/common.env. The P/D setup keys are filled in after the
    Gate A check (gates/RUNBOOK.md Gate A step 13); everything else stays as at Gate A."""
    pd = gate != "A"
    keys = [("VLLM_VERSION", "0.32.0"), ("VLLM_COMMIT", VLLM_COMMIT), ("MODEL_ID", "Qwen/Qwen3-8B"),
            ("TARGET_REVISION", TARGET_REV), ("DRAFT_MODEL_ID", "RedHatAI/Qwen3-8B-speculator.eagle3"),
            ("DRAFT_REVISION", DRAFT_REV), ("SPEC_METHOD", "eagle3"), ("NUM_SPECULATIVE_TOKENS", str(K)),
            ("MAX_MODEL_LEN", "8192"), ("DTYPE", "bfloat16"), ("ATTENTION_BACKEND", "FLASH_ATTN"), ("PREFIX_CACHING", "off"),
            ("GPU_MEMORY_UTILIZATION", "0.92"), ("MAX_NUM_SEQS", "256"), ("CHUNKED_MAX_NUM_BATCHED_TOKENS", "2048"),
            ("PD_MAX_NUM_BATCHED_TOKENS", "2048"), ("RUNNER_GENERATION", "v2"), ("PD_KV_LOAD_FAILURE_POLICY", "fail"),
            ("PROXY_SCRIPT", "/opt/vllm-src/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py" if pd
             else "TODO_GATE_A_PATH_TO_PINNED_PROXY"),
            ("MOONCAKE_PROTOCOLS_ACKNOWLEDGED", "tcp" if pd else ""), ("MOONCAKE_FORCE_TCP", ""), ("PD_HOST_IP", "")]
    return f"# {MARK}\n" + "".join(f'{k}="{v}"\n' for k, v in keys)


def launch_run(prefix, run_id, config, gate, workers, proxy_port=None):
    """Files copied by collect_manifest.sh --run-dir for one launch run directory.
    workers: (name, gpu, port, kv_role)."""
    env = common_env(gate)
    sha = hashlib.sha256(env.encode("utf-8")).hexdigest()
    d = f"{prefix}/runs/{run_id}"
    files = {f"{d}/common.env.snapshot": env,
             f"{d}/deployment.txt": f"config={config}\nkind=synthetic\nrun_id={run_id}\ncommon_env_sha256={sha}\n"
                                    f"status={MARK}\n"}
    for name, gpu, port, kv_role in workers:
        a = worker_argv(config, port, kv_role)
        files[f"{d}/{name}.argv.txt"] = "\n".join(a) + "\n"
        files[f"{d}/{name}.cmd.sh"] = cmd_sh(name, gpu, a)
        files[f"{d}/{name}.readback.txt"] = readback(name, config)
    if proxy_port:
        files[f"{d}/proxy.argv.txt"] = "\n".join(
            ["/opt/venv/bin/python3", "/opt/vllm-src/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py",
             "--host", "127.0.0.1", "--port", str(proxy_port), "--prefill", "http://127.0.0.1:8010",
             "--decode", "http://127.0.0.1:8020"]) + "\n"
    return files


def gate_manifest(prefix, gate):
    """Manifest directory of Gates B, C and D: collect_manifest.sh --run-dir after the gate's launches."""
    files = {f"{prefix}/manifest.txt": f"manifest_created_utc=2026-11-20T{15 + 'ABCD'.index(gate)}:20:00Z\nstatus={MARK}\n",
             f"{prefix}/common.env.snapshot": common_env(gate)}
    if gate == "B":
        files.update(launch_run(prefix, "gateB-m1", "M1", gate, [("replica-gpu0", 0, 8001, None)]))
        files.update(launch_run(prefix, "gateB-m3", "M3", gate, [("replica-gpu0", 0, 8001, None)]))
    else:
        cfg = "M2" if gate == "C" else "M4"
        files.update(launch_run(prefix, f"gate{gate}-{cfg.lower()}", cfg, gate,
                                [("prefill", 0, 8010, "kv_producer"), ("decode", 1, 8020, "kv_consumer")], proxy_port=8000))
    return files


def manifest_dir(prefix, *, gpu_names=("NVIDIA RTX A6000", "NVIDIA RTX A6000"), draft_snapshot=DRAFT_REV,
                 image="vllm/vllm-openai@sha256:" + "ab" * 32, mooncake_import="ok"):
    files: dict[str, str] = {}
    probes: list[tuple[str, str]] = []

    def probe(name, body, cmd="synthetic"):
        files[f"{prefix}/{name}.txt"] = f"$ {cmd} \n{body}"
        probes.append((name, "0"))

    def csv(field, values):
        probe("gpu_query_" + field.replace(".", "_"),
              f"index, {field}\n" + "".join(f"{i}, {v}\n" for i, v in enumerate(values)),
              f"nvidia-smi --query-gpu=index,{field} --format=csv")

    csv("name", gpu_names)
    csv("uuid", GPU_UUIDS[: len(gpu_names)])
    csv("driver_version", ["580.00.00"] * len(gpu_names))
    csv("pci.bus_id", ["00000000:01:00.0", "00000000:41:00.0"][: len(gpu_names)])
    probe("gpu_topo_matrix", "\tGPU0\tGPU1\nGPU0\t X \tSYS\nGPU1\tSYS\t X \n", "nvidia-smi topo -m")
    probe("pci_gpu_sysfs", "== /sys/bus/pci/devices/0000:01:00.0\nnuma_node=0\n")
    probe("numa_sysfs", "/sys/devices/system/node/node0 cpulist=0-31\n")
    probe("host_lscpu", "Architecture: x86_64\n", "lscpu")
    probe("python_torch_mooncake", pretty({
        "torch": "2.13.0+cu130", "torch_cuda_build": "13.0", "cuda_available": True, "device_count": len(gpu_names),
        "devices": [{"index": i, "name": n, "total_memory": 51527024640, "capability": [8, 6],
                     "can_access_peer": {str(1 - i): True}} for i, n in enumerate(gpu_names)],
        "mooncake_engine_import": mooncake_import}))
    probe("python_packages", pretty({"python": "3.12.0 (synthetic)", "packages": {
        "vllm": "0.32.0+cu130", "torch": "2.13.0+cu130", "mooncake-transfer-engine": "not installed",
        "mooncake-transfer-engine-cuda13": "0.3.12", "aiohttp": "3.14.5"}}))
    probe("hf_cache_target", pretty({
        "repo": "Qwen/Qwen3-8B", "pinned_revision": TARGET_REV, "verdict": "PINNED_SNAPSHOT_PRESENT",
        "snapshots": {TARGET_REV: {"chat_template_in_tokenizer_config_sha256": "cd" * 32, "files": {}}}}))
    probe("hf_cache_draft", pretty({
        "repo": "RedHatAI/Qwen3-8B-speculator.eagle3", "pinned_revision": DRAFT_REV,
        "verdict": "PINNED_SNAPSHOT_PRESENT" if draft_snapshot == DRAFT_REV else "PINNED_SNAPSHOT_ABSENT",
        "snapshots": {draft_snapshot: {"files": {
            "config.json": {"exists": True, "size": 1290, "sha256": "ef" * 32},
            "model.safetensors": {"exists": True, "blob": "01" * 32, "size": 2_000_000_000}}}}}))
    files[f"{prefix}/commands.tsv"] = "utc\tname\texit\tcommand\n" + "".join(
        f"2026-11-20T15:00:00Z\t{n}\t{rc}\tsynthetic\n" for n, rc in probes)
    files[f"{prefix}/manifest.txt"] = (
        f"manifest_created_utc=2026-11-20T15:00:00Z\nstatus={MARK}\nvllm_version_pin=0.32.0\n"
        f"target_revision_configured={TARGET_REV}\ndraft_revision_pin={DRAFT_REV}\n")
    files[f"{prefix}/vllm_pin_check.txt"] = (f"expected_version=0.32.0\nexpected_commit={VLLM_COMMIT}\n"
                                             "installed_version=0.32.0+cu130\nverdict=VERSION_MATCH\n"
                                             f"installed_commit=g{VLLM_COMMIT[:9]}\ninstalled_commit_source=_version.py\n")
    files[f"{prefix}/container_image.txt"] = f"operator_supplied_image={image}\nnote=synthetic\n"
    files[f"{prefix}/common.env.snapshot"] = common_env("A")
    files.update(launch_run(prefix, "gateA-m1", "M1", "A", [("replica-gpu0", 0, 8001, None)]))
    files.update(launch_run(prefix, "gateA-m3", "M3", "A", [("replica-gpu0", 0, 8001, None), ("replica-gpu1", 1, 8002, None)]))
    return files


# ---------------------------------------------------------------- the fixture set
def run_files(prefix, name, recs_man):
    recs, man = recs_man
    return {f"{prefix}/{name}.jsonl": jsonl(recs), f"{prefix}/{name}.manifest.json": pretty(man)}


def pd_requests(cell, *runs):
    """(uuid, prompt_tokens) for every record of the given runs, in order."""
    out = []
    for recs, _man in runs:
        out += [(r["server_id"][len("cmpl-"):], r["prompt_tokens_expected"]) for r in recs]
    return out


def prom_files(prefix, role, main, idles):
    out = {f"{prefix}/prom_{role}.json": pretty(main)}
    for i, d in enumerate(idles):
        out[f"{prefix}/prom_{role}_idle{i + 1}.json"] = pretty(d)
    return out


def gate_d_case(prefix, *, variants_for=None, p_layers=LAYERS_M4, d_layers=LAYERS_M4, accept_scale=1.0,
                only=("records", "trace", "prom")):
    cell = "m4"
    m4 = pd_run(cell, "gateD-m4", spec=True, accept_scale=accept_scale)
    conc = pd_run(cell, "gateD-m4-c4", spec=True, concurrency=4, accept_scale=accept_scale, specs=PROMPT_SPECS[:4])
    cancel = cancel_run(cell, "gateD-m4-cancel", accept_scale=accept_scale)
    reqs = pd_requests(cell, m4, conc, cancel)
    variants = {u: "cancelled" for u, _p in pd_requests(cell, (cancel[0][:2], None))}
    if variants_for:
        variants.update(variants_for(m4[0]))
    files: dict[str, str] = {}
    if "records" in only:
        files.update(run_files(prefix, "m4", m4))
        files.update(run_files(prefix, "m4_conc", conc))
        files.update(run_files(prefix, "m4_cancel", cancel))
        if prefix == "gate_d_pass":
            files.update(run_files(prefix, "m4_control", control_run()))
    if "trace" in only:
        p, d = pd_logs(reqs, p_layers=p_layers, d_layers=d_layers, draft=True, variants=variants, control=True)
        files[f"{prefix}/prefill.log"] = "\n".join(p) + "\n"
        files[f"{prefix}/decode.log"] = "\n".join(d) + "\n"
        files[f"{prefix}/trace.jsonl"] = parse_pd(p, d, True)
    if "prom" in only:
        spec_after = spec_after_for(m4[0] + conc[0] + cancel[0])
        mp, ip = prom_pair(spec_after=dict(spec_after, accepted=0, per_pos=[0] * K), idle_cycles=3)
        md, idd = prom_pair(spec_after=spec_after, ext_hits_after=sum(p for _u, p in reqs), idle_cycles=3)
        files.update(prom_files(prefix, "prefill", mp, ip))
        files.update(prom_files(prefix, "decode", md, idd))
    return files


def build_all() -> dict[str, str]:
    f: dict[str, str] = {"README.txt": MARK + ".\nBuilt by tests/gate_fixture_builder.py; do not edit by hand.\n"}
    f.update(prompts())
    f["common/budget_log.json"] = budget()
    f["common/budget_log_over_cap.json"] = budget(hours_per_gate=1.75)

    # ---- Gate A
    f.update(manifest_dir("gate_a_pass/manifest"))
    f.update(run_files("gate_a_pass", "m1_smoke", colocated_run("m1", "gateA-m1", "http://127.0.0.1:8001", spec=False, specs=PROMPT_SPECS[:1])))
    f.update(run_files("gate_a_pass", "m3_smoke_gpu0", colocated_run("m3", "gateA-m3-g0", "http://127.0.0.1:8001", specs=PROMPT_SPECS[:1])))
    f.update(run_files("gate_a_pass", "m3_smoke_gpu1", colocated_run("m3", "gateA-m3-g1", "http://127.0.0.1:8002", specs=PROMPT_SPECS[:1])))
    f.update(manifest_dir("gate_a_mismatched_gpus/manifest", gpu_names=("NVIDIA RTX A6000", "NVIDIA A40")))
    f.update(manifest_dir("gate_a_wrong_draft_revision/manifest", draft_snapshot="f" * 40))
    f.update(manifest_dir("gate_a_no_image_digest/manifest", image="NOT SUPPLIED (export PILOT_CONTAINER_IMAGE=...)"))

    # ---- Gate B (one replica)
    base = "http://127.0.0.1:8001"
    m1 = colocated_run("m1", "gateB-m1", base, spec=False)
    m3 = colocated_run("m3", "gateB-m3-c1", base)
    m3c4 = colocated_run("m3", "gateB-m3-c4", base, concurrency=4)
    m3s = colocated_run("m3", "gateB-m3-sampled", base, temperature=0.7)
    for name, run in (("m1", m1), ("m3_c1", m3), ("m3_c4", m3c4), ("m3_sampled", m3s)):
        f.update(run_files("gate_b_pass", name, run))
    log = colocated_log([("gateB-m3-c1", m3[0]), ("gateB-m3-c4", m3c4[0]), ("gateB-m3-sampled", m3s[0])])
    f["gate_b_pass/replica-gpu0.log"] = "\n".join(log) + "\n"
    f["gate_b_pass/m3_trace.jsonl"] = parse_local(log)
    main, idles = prom_pair(spec_after=spec_after_for(m3[0] + m3c4[0] + m3s[0]))
    f["gate_b_pass/m3_prom.json"] = pretty(main)
    f["gate_b_pass/m3_prom_idle.json"] = pretty(idles[0])
    # negative: speculation runs, nothing is ever accepted
    n3 = colocated_run("m3", "gateB-m3-c1", base, accept_scale=0.0)
    n3c4 = colocated_run("m3", "gateB-m3-c4", base, concurrency=4, accept_scale=0.0)
    f.update(run_files("gate_b_no_accept", "m3_c1", n3))
    f.update(run_files("gate_b_no_accept", "m3_c4", n3c4))
    f["gate_b_no_accept/m3_prom.json"] = pretty(prom_pair(spec_after=spec_after_for(n3[0] + n3c4[0]))[0])
    # negative: blocks are still held after idle
    f["gate_b_leak/m3_prom_idle.json"] = pretty(prom_pair(spec_after=spec_after_for(m3[0]), usage_idle=0.0125)[1][0])
    f.update(gate_manifest("gate_b_pass/manifest", "B"))

    # ---- Gate C (M2)
    m2 = pd_run("m2", "gateC-m2", spec=False)
    f.update(run_files("gate_c_pass", "m2", m2))
    reqs = pd_requests("m2", m2)
    p, d = pd_logs(reqs, p_layers=LAYERS_M2, d_layers=LAYERS_M2, draft=False)
    f["gate_c_pass/prefill.log"], f["gate_c_pass/decode.log"] = "\n".join(p) + "\n", "\n".join(d) + "\n"
    f["gate_c_pass/trace.jsonl"] = parse_pd(p, d, False)
    f.update(gate_manifest("gate_c_pass/manifest", "C"))
    mp, ip = prom_pair()
    md, idd = prom_pair(ext_hits_after=sum(x for _u, x in reqs))
    f.update(prom_files("gate_c_pass", "prefill", mp, ip))
    f.update(prom_files("gate_c_pass", "decode", md, idd))
    # negative: D replays the 7K prompt although the import was reported as successful
    p, d = pd_logs(reqs, p_layers=LAYERS_M2, d_layers=LAYERS_M2, draft=False, variants={reqs[4][0]: "full_recompute"})
    f["gate_c_recompute/prefill.log"], f["gate_c_recompute/decode.log"] = "\n".join(p) + "\n", "\n".join(d) + "\n"
    f["gate_c_recompute/trace.jsonl"] = parse_pd(p, d, False)

    # ---- Gate D (M4)
    f.update(gate_d_case("gate_d_pass"))
    f.update(gate_manifest("gate_d_pass/manifest", "D"))
    f.update(gate_d_case("gate_d_full_recompute", only=("trace",),
                         variants_for=lambda recs: {recs[5]["server_id"][5:]: "full_recompute"}))
    f.update(gate_d_case("gate_d_no_accept", only=("records", "prom"), accept_scale=0.0))
    f.update(gate_d_case("gate_d_no_draft_layers", only=("trace",), p_layers=LAYERS_M2, d_layers=LAYERS_M2))
    f.update(gate_d_case("gate_d_draft_missing_on_p", only=("trace",), p_layers=LAYERS_M2))
    f.update(gate_d_case("gate_d_ledger_mismatch", only=("trace",),
                         variants_for=lambda recs: {recs[2]["server_id"][5:]: "draft_blocks_short"}))
    f.update(gate_d_case("gate_d_acceptance_drift", only=("records", "prom"), accept_scale=0.8))
    return f


def write_all() -> int:
    files = build_all()
    for rel, text in files.items():
        path = os.path.join(FIXTURES, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    return len(files)


if __name__ == "__main__":
    print(f"wrote {write_all()} files under {FIXTURES}")
