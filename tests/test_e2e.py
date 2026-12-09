"""End-to-end tests of the load generator against tools/mock_server.py.

Everything runs on 127.0.0.1 in one event loop. Timing assertions use wide
tolerances; they check ordering and accounting, not latency.

"tested locally against the mock" is all these tests establish.
"""

import asyncio
import json
import socket
import time

import mock_server
import pytest
from pilot_test_helpers import make_prompts, rows_at, run

from pilot_client import TERMINAL_STATUSES, compare, loadgen, metrics, promscrape

approx = pytest.approx
SLO_LOOSE = {"c": {"ttft_s": 60.0, "tpot_s": 60.0}}


def cfg_for(base, **kw):
    kw.setdefault("run_id", "t")
    kw.setdefault("payload_template", {"temperature": 0})
    kw.setdefault("start_delay_s", 0.05)
    return loadgen.RunConfig(base_url=base, **kw)


# ----------------------------------------------- open loop does not wait

ARRIVALS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]


def check_open_loop(records):
    """Dispatch happens at the scheduled time whatever is outstanding."""
    assert len(records) == len(ARRIVALS)
    for r, a in zip(records, ARRIVALS):
        assert r["a"] == approx(a, abs=1e-5)
        assert 0.0 <= r["lag"] < 0.1, f"request {r['request_id']} dispatched {r['lag']}s late"
    # every request was sent before the first response produced any content
    assert max(r["s"] for r in records) < min(r["first_content_t"] for r in records)


def test_open_loop_does_not_wait_on_slow_responses():
    async def go():
        mc = mock_server.MockConfig(ttfc_s=0.4, inter_chunk_s=0.01)
        prompts = make_prompts(6)
        rows = rows_at(prompts, ARRIVALS, max_tokens=4)
        async with mock_server.running(mc) as (base, app):
            recs, man = await loadgen.run_open_loop(
                cfg_for(base), rows, prompts, window_s=0.5, drain_s=2.0, schedule_sha256="abc"
            )
            return recs, man, app[mock_server.STATS_KEY].as_dict()

    recs, man, stats = run(go())
    check_open_loop(recs)
    assert [r["status"] for r in recs] == ["success"] * 6
    assert all(r["n_out"] == 4 and r["n_out_source"] == "final_usage" for r in recs)
    for r in recs:
        ttft = r["first_content_t"] - r["a"]
        assert 0.38 <= ttft <= 0.65  # server-side 0.4 s to first chunk
        assert r["mode"] == "open_loop"
    # server saw all six within the arrival span, i.e. concurrently
    ts = [x["t"] for x in stats["received"]]
    assert max(ts) - min(ts) < 0.4
    assert man["goodput_denominator_s"] == 2.5 and man["schedule_sha256"] == "abc"
    assert man["status_counts"]["success"] == 6
    assert man["versions"]["aiohttp"] and man["clock"]["monotonic"] is True
    assert man["endpoint"].endswith("/v1/completions")
    # client self-check: the event loop was not the bottleneck in this run
    assert man["event_loop_lag"]["n"] > 10 and man["event_loop_lag"]["max"] < 0.1


def test_broken_closed_loop_dispatcher_is_detected_by_open_loop_check():
    """Broken variant: a dispatcher that waits for each response before
    sending the next while still claiming the schedule's arrival times."""

    async def go():
        mc = mock_server.MockConfig(ttfc_s=0.4, inter_chunk_s=0.01)
        prompts = make_prompts(6)
        rows = rows_at(prompts, ARRIVALS, max_tokens=4)
        loop = asyncio.get_running_loop()
        out = []
        async with mock_server.running(mc) as (base, _app):
            cfg = cfg_for(base)
            async with loadgen._session(cfg) as session:
                t0 = loop.time()
                for r in rows:
                    out.append(
                        await loadgen.do_request(
                            session, cfg, r, prompts[r["prompt_id"]], t0=t0,
                            scheduled_abs=t0 + r["arrival_s"], drain_deadline_abs=None,
                            mode="open_loop",
                        )
                    )
        return out

    recs = run(go())
    assert [r["status"] for r in recs] == ["success"] * 6  # it "works", which is the danger
    with pytest.raises(AssertionError):
        check_open_loop(recs)
    # and the lag it accumulated is visible in the records
    assert recs[-1]["lag"] > 1.0


def test_open_loop_rejects_arrival_outside_window_and_unknown_prompt():
    async def go(rows, prompts):
        return await loadgen.run_open_loop(
            cfg_for("http://127.0.0.1:9"), rows, prompts, window_s=0.2, drain_s=0.1
        )

    prompts = make_prompts(2)
    with pytest.raises(ValueError, match="outside"):
        run(go(rows_at(prompts, [0.0, 0.2]), prompts))
    bad = rows_at(prompts, [0.0, 0.1])
    bad[1]["prompt_id"] = "missing"
    with pytest.raises(ValueError, match="unknown prompt_id"):
        run(go(bad, prompts))


def test_loop_lag_monitor_detects_a_blocked_event_loop():
    """The self-check must be able to fail: block the loop for 0.2 s."""

    async def go(block_s):
        async with loadgen.LoopLagMonitor(0.01) as m:
            await asyncio.sleep(0.05)
            if block_s:
                time.sleep(block_s)  # deliberately blocks the event loop
            await asyncio.sleep(0.05)
        return m.summary()

    quiet = run(go(0.0))
    blocked = run(go(0.2))
    assert quiet["n"] >= 5 and quiet["max"] < 0.05
    assert blocked["max"] >= 0.15


# ------------------------------------------------------------ drain cut-off

T_DRAIN_TEST, D_DRAIN_TEST = 0.3, 0.4


async def _drain_run(drain_s):
    mc = mock_server.MockConfig(
        ttfc_s=0.05,
        inter_chunk_s=0.02,
        overrides_by_request_id={
            "r000001": {"hang": {"after_chunks": 2}},  # stalls after two chunks
            "r000002": {"ttfc_s": 5.0},  # never produces content in time
        },
    )
    prompts = make_prompts(3)
    rows = rows_at(prompts, [0.0, 0.1, 0.2], max_tokens=5)
    loop = asyncio.get_running_loop()
    async with mock_server.running(mc) as (base, app):
        t = loop.time()
        recs, man = await loadgen.run_open_loop(
            cfg_for(base), rows, prompts, window_s=T_DRAIN_TEST, drain_s=drain_s
        )
        elapsed = loop.time() - t
        await asyncio.sleep(0.1)  # let the mock notice the closed connections
        return recs, man, elapsed, list(app[mock_server.STATS_KEY].aborted)


def check_drain(records, window_s, drain_s):
    deadline = window_s + drain_s
    r0, r1, r2 = records
    assert r0["status"] == "success" and r0["n_out"] == 5
    for r in (r1, r2):
        assert r["status"] == "unfinished_at_drain"
        assert r["error_kind"] == "drain_deadline"
        assert deadline - 0.02 <= r["t_end"] <= deadline + 0.2  # closed AT T + D
        assert r["finish_reason"] is None
    # what had arrived before the cut is retained, not discarded
    assert r1["n_content_events"] == 2 and r1["first_content_t"] is not None
    assert r1["n_out"] == 2 and r1["n_out_source"] == "partial_continuous_usage"
    assert r2["n_content_events"] == 0 and r2["http_status"] == 200


def test_drain_cutoff_closes_outstanding_requests_at_T_plus_D():
    recs, man, elapsed, aborted = run(_drain_run(D_DRAIN_TEST))
    check_drain(recs, T_DRAIN_TEST, D_DRAIN_TEST)
    assert elapsed < T_DRAIN_TEST + D_DRAIN_TEST + 0.5  # the run does not outlive T + D
    assert man["status_counts"]["unfinished_at_drain"] == 2
    assert sorted(aborted) == ["cmpl-t-r000001", "cmpl-t-r000002"]  # connections really closed
    s = metrics.summarize(recs, SLO_LOOSE, window_s=T_DRAIN_TEST, drain_s=D_DRAIN_TEST, n_gpu=2)
    assert s["n_qualified"] == 1  # unfinished requests fail
    assert s["G"] == approx(1 / 0.7) and s["G_per_gpu"] == approx(0.5 / 0.7)
    assert s["status_counts"]["unfinished_at_drain"] == 2


def test_broken_drain_longer_than_declared_is_detected():
    """Broken variant: the run drains for 1.2 s while D is declared as 0.4 s."""
    recs, _man, _elapsed, _ = run(_drain_run(1.2))
    with pytest.raises(AssertionError):
        check_drain(recs, T_DRAIN_TEST, D_DRAIN_TEST)


# ------------------------------------------------------------ cancellation


def test_cancellation_after_k_content_events_then_resend():
    async def go():
        mc = mock_server.MockConfig(ttfc_s=0.03, inter_chunk_s=0.03)
        prompts = make_prompts(3)
        rows = rows_at(prompts, [0, 0, 0], max_tokens=10, prefix="s")
        async with mock_server.running(mc) as (base, app):
            recs, man = await loadgen.run_cancel_test(
                cfg_for(base), rows, prompts, cancel_after_events=3, settle_s=0.15
            )
            return recs, man, app[mock_server.STATS_KEY].as_dict()

    recs, man, stats = run(go())
    first, second = recs[:3], recs[3:]
    for r in first:
        assert r["phase"] == "cancel" and r["status"] == "cancelled_by_client"
        assert 3 <= r["n_content_events"] < 10  # stopped early, after at least k
        assert r["t_cancel"] is not None and r["finish_reason"] is None
        assert r["n_out_source"] == "partial_continuous_usage" and 3 <= r["n_out"] < 10
    for r in second:
        assert r["phase"] == "after_cancel" and r["request_id"].endswith("-again")
        assert r["status"] == "success" and r["n_out"] == 10
    # the server saw the three aborts and completed the three resends
    assert len(stats["aborted"]) == 3 and len(stats["completed"]) == 3
    assert man["phase_cancel_status_counts"]["cancelled_by_client"] == 3
    assert man["phase_after_cancel_status_counts"]["success"] == 3
    assert man["cancel_after_events"] == 3


def test_cancel_selected_request_in_open_loop_and_cancel_before_content():
    async def go():
        mc = mock_server.MockConfig(ttfc_s=0.05, inter_chunk_s=0.03)
        prompts = make_prompts(3)
        rows = rows_at(prompts, [0.0, 0.02, 0.04], max_tokens=8)
        async with mock_server.running(mc) as (base, _app):
            return await loadgen.run_open_loop(
                cfg_for(base), rows, prompts, window_s=0.1, drain_s=2.0,
                cancel_after={"r000001": 2, "r000002": 0},
            )

    recs, _ = run(go())
    assert [r["status"] for r in recs] == ["success", "cancelled_by_client", "cancelled_by_client"]
    assert 2 <= recs[1]["n_content_events"] < 8
    assert recs[2]["n_content_events"] == 0 and recs[2]["events"] == []


def test_cancel_ids_must_exist():
    prompts = make_prompts(1)
    rows = rows_at(prompts, [0], prefix="s")
    with pytest.raises(ValueError, match="not in the request list"):
        run(loadgen.run_cancel_test(cfg_for("http://127.0.0.1:9"), rows, prompts,
                                    cancel_after_events=1, cancel_request_ids=["nope"]))


# -------------------------------------------------------- error accounting


def test_error_accounting_every_failure_gets_a_terminal_status():
    async def go():
        mc = mock_server.MockConfig(
            ttfc_s=0.02,
            inter_chunk_s=0.01,
            overrides_by_request_id={
                "s000000": {"error": {"kind": "http", "status": 500, "message": "boom"}},
                "s000001": {"error": {"kind": "stream", "after_chunks": 2}},
                "s000002": {"error": {"kind": "disconnect", "after_chunks": 1}},
                "s000003": {"error": {"kind": "zero_tokens"}},
                "s000005": {"error": {"kind": "http", "status": 400, "message": "bad"}},
            },
        )
        prompts = make_prompts(6)
        rows = rows_at(prompts, [0] * 6, max_tokens=5, prefix="s")
        async with mock_server.running(mc) as (base, _app):
            return await loadgen.run_closed_loop(cfg_for(base), rows, prompts, concurrency=1)

    recs, man = run(go())
    assert all(r["status"] in TERMINAL_STATUSES for r in recs)
    r0, r1, r2, r3, r4, r5 = recs
    assert (r0["status"], r0["http_status"], r0["error_kind"], r0["error_code"]) == (
        "http_error", 500, "http_status", 500)
    assert "boom" in r0["error_text"] and r0["events"] == []
    # in-stream error arrives on HTTP 200; content before it is kept
    assert (r1["status"], r1["http_status"], r1["error_kind"], r1["error_code"]) == (
        "http_error", 200, "sse_error_event", 500)
    assert r1["n_content_events"] == 2 and r1["t_done"] is not None
    assert "Internal server error" in r1["error_text"]
    # connection dropped mid-stream: no finish_reason, never a success
    assert r2["status"] == "connection_error" and r2["error_kind"] and r2["finish_reason"] is None
    assert r2["n_content_events"] <= 1
    assert (r3["status"], r3["n_out"], r3["error_kind"]) == ("invalid_zero_tokens", 0, "usage_zero_tokens")
    # pinned shape: no finish chunk at all, only usage(0) and [DONE] (completion/serving.py:373-379)
    assert r3["finish_reason"] is None and r3["n_content_events"] == 0
    assert [e["kind"] for e in r3["events"]] == ["usage_only", "done"]
    assert r4["status"] == "success" and r4["n_out"] == 5 and r4["finish_reason"] == "length"
    assert (r5["status"], r5["http_status"]) == ("http_error", 400)
    assert man["status_counts"] == {
        "success": 1, "http_error": 3, "client_timeout": 0, "cancelled_by_client": 0,
        "unfinished_at_drain": 0, "invalid_zero_tokens": 1, "connection_error": 1,
    }
    s = metrics.summarize(recs, SLO_LOOSE, window_s=1.0, drain_s=1.0, n_gpu=1)
    assert s["n_qualified"] == 1 and s["G"] == approx(0.5)
    assert s["zero_token_count"] == 1 and s["qualification_fraction"] == approx(1 / 6)
    # the native rule would have called the in-stream-error request a success
    assert metrics.native_style_times(r1)["success"] is True


def test_clean_eof_without_finish_reason_is_not_success():
    """A stream that simply ends (HTTP 200, well-formed, no finish_reason, no
    usage, no [DONE]) is what a relaying proxy can produce when its upstream
    fails after the 200 was sent. It must never count as a completion."""
    mc = mock_server.MockConfig(ttfc_s=0.02, inter_chunk_s=0.01)
    params = {"temperature": 0, "mock": {"error": {"kind": "truncate", "after_chunks": 3}}}
    (r,) = run(_one(mc, payload_template=params))
    assert r["http_status"] == 200 and r["stream_ended"] is True
    assert r["n_content_events"] == 3 and r["finish_reason"] is None and r["t_done"] is None
    assert (r["status"], r["error_kind"]) == ("connection_error", "stream_incomplete")
    assert (r["n_out"], r["n_out_source"]) == (3, "partial_continuous_usage")
    s = metrics.summarize([r], SLO_LOOSE, window_s=1.0, drain_s=1.0, n_gpu=1)
    assert s["n_qualified"] == 0 and s["status_counts"]["connection_error"] == 1
    # truncated before any content at all
    params0 = {"temperature": 0, "mock": {"error": {"kind": "truncate", "after_chunks": 0}}}
    (r0,) = run(_one(mc, payload_template=params0))
    assert (r0["status"], r0["error_kind"], r0["events"]) == ("connection_error", "stream_incomplete", [])


def test_connection_refused_is_connection_error():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()  # nothing listens here now
    prompts = make_prompts(1)
    rows = rows_at(prompts, [0], prefix="s")
    recs, _ = run(loadgen.run_closed_loop(cfg_for(f"http://127.0.0.1:{port}"), rows, prompts))
    assert recs[0]["status"] == "connection_error" and recs[0]["http_status"] is None
    assert recs[0]["error_text"]


def test_client_timeout():
    async def go():
        prompts = make_prompts(1)
        rows = rows_at(prompts, [0], prefix="s")
        async with mock_server.running(mock_server.MockConfig(ttfc_s=3.0)) as (base, _):
            return await loadgen.run_closed_loop(
                cfg_for(base, request_timeout_s=0.2), rows, prompts
            )

    recs, _ = run(go())
    assert recs[0]["status"] == "client_timeout" and recs[0]["error_kind"] == "request_timeout"
    assert 0.18 <= recs[0]["t_end"] - recs[0]["s"] <= 0.6


# ------------------------------------------------- stream shapes, token counts


async def _one(mc, n_prompts=1, max_tokens=6, **cfg_kw):
    prompts = make_prompts(n_prompts)
    rows = rows_at(prompts, [0.0] * n_prompts, max_tokens=max_tokens)
    async with mock_server.running(mc) as (base, _app):
        recs, _man = await loadgen.run_closed_loop(cfg_for(base, **cfg_kw), rows, prompts)
    return recs


def test_multi_token_chunks_counts_from_continuous_usage():
    mc = mock_server.MockConfig(ttfc_s=0.02, inter_chunk_s=0.03, tokens_per_chunk=[1, 3, 2])
    (r,) = run(_one(mc))
    kinds = [e["kind"] for e in r["events"]]
    assert kinds == ["content", "content", "content", "usage_only", "done"]
    content = [e for e in r["events"] if e["kind"] == "content"]
    assert [e["n_tokens"] for e in content] == [1, 3, 2]
    assert {e["n_tokens_source"] for e in content} == {"continuous_usage"}
    assert r["per_event_token_counts"] is True and r["output_token_ids"] is None
    assert (r["n_out"], r["n_out_source"], r["token_count_mismatch"]) == (6, "final_usage", False)
    assert r["status"] == "success" and r["finish_reason"] == "length"
    assert r["prompt_tokens"] == 24 and r["prompt_tokens_match"] is True
    assert r["server_id"] == "cmpl-t-r000000" and r["server_id_matches_client"] is True
    assert r["first_content_t"] == content[0]["t"] and r["last_content_t"] == content[2]["t"]
    assert r["t_done"] >= r["last_content_t"]
    assert json.loads(content[0]["raw"])["choices"][0]["text"]  # raw event kept
    m = metrics.request_metrics(r, SLO_LOOSE)
    assert m["n_content_events"] == 3 and len(m["gaps"]) == 2  # 6 tokens, 2 gaps
    assert m["tpot"] == approx((content[2]["t"] - content[0]["t"]) / 5)
    assert m["gap_later_tokens"] == [3, 2] and m["tokens_in_first_event"] == 1


def test_token_ids_returned_per_event_when_requested():
    mc = mock_server.MockConfig(ttfc_s=0.02, inter_chunk_s=0.01, tokens_per_chunk=[2, 1])
    (r,) = run(_one(mc, return_token_ids=True, continuous_usage=False))
    content = [e for e in r["events"] if e["kind"] == "content"]
    assert [e["n_tokens"] for e in content] == [2, 1, 2, 1]
    assert {e["n_tokens_source"] for e in content} == {"token_ids"}
    assert len(r["output_token_ids"]) == 6 and r["n_out"] == 6
    assert r["token_count_mismatch"] is False
    assert content[0]["n_prompt_token_ids"] == 24 and "prompt_token_ids" not in content[0]
    assert r["output_text"] == "".join(f" w{t}" for t in r["output_token_ids"])


def test_no_token_counts_are_invented_when_server_gives_none():
    mc = mock_server.MockConfig(ttfc_s=0.02, inter_chunk_s=0.01, tokens_per_chunk=[1, 3, 2])
    (r,) = run(_one(mc, return_token_ids=False, continuous_usage=False, save_raw_events=False))
    content = [e for e in r["events"] if e["kind"] == "content"]
    assert [e["n_tokens"] for e in content] == [None, None, None]
    assert r["per_event_token_counts"] is False and r["output_token_ids"] is None
    assert (r["n_out"], r["n_out_source"]) == (6, "final_usage")  # still authoritative
    assert all("raw" not in e for e in r["events"])
    m = metrics.request_metrics(r, SLO_LOOSE, rule="text")
    assert m["tokens_in_first_event"] is None and m["qualifies"] is True
    assert metrics.request_metrics(r, SLO_LOOSE, rule="token")["fail_reasons"] == [
        "not_evaluable_under_rule"
    ]


def test_server_that_reports_no_usage():
    mc = mock_server.MockConfig(ttfc_s=0.02, inter_chunk_s=0.01)
    params = {"temperature": 0, "mock": {"suppress_usage": True}}
    (with_ids,) = run(_one(mc, return_token_ids=True, payload_template=params))
    assert (with_ids["status"], with_ids["n_out"], with_ids["n_out_source"]) == ("success", 6, "token_ids")
    (without,) = run(_one(mc, return_token_ids=False, payload_template=params))
    assert without["status"] == "success" and without["n_out"] is None
    s = metrics.summarize([without], SLO_LOOSE, window_s=1.0, drain_s=1.0, n_gpu=1)
    assert s["n_qualified"] == 0 and s["token_count_missing"] == 1  # cannot be scored


def test_empty_text_finish_chunk_text_rule_vs_token_rule():
    mc = mock_server.MockConfig(ttfc_s=0.02, inter_chunk_s=0.06, empty_text_finish_chunk=True)
    (r,) = run(_one(mc, max_tokens=4))
    kinds = [e["kind"] for e in r["events"]]
    assert kinds == ["content", "content", "content", "empty", "usage_only", "done"]
    empty = r["events"][3]
    assert empty["n_tokens"] == 1 and empty["finish_reason"] == "length"
    assert r["n_out"] == 4 and r["status"] == "success"
    text = metrics.request_metrics(r, rule="text")
    token = metrics.request_metrics(r, rule="token")
    assert text["l"] == r["events"][2]["t"] and token["l"] == empty["t"]
    assert token["l"] - text["l"] >= 0.04
    assert r["last_content_t"] == text["l"] and r["last_token_event_t"] == token["l"]


def check_ttft_excludes_role_chunk(ttft_from_dispatch, record):
    assert ttft_from_dispatch(record) >= 0.28


def test_chat_role_only_first_event_is_not_content():
    async def go():
        mc = mock_server.MockConfig(ttfc_s=0.3, inter_chunk_s=0.02, role_delay_s=0.0)
        prompts = make_prompts(1)
        rows = rows_at(prompts, [0.0], max_tokens=3)
        async with mock_server.running(mc) as (base, _app):
            recs, _ = await loadgen.run_closed_loop(cfg_for(base, api="chat"), rows, prompts)
        return recs[0]

    r = run(go())
    assert r["status"] == "success" and r["n_out"] == 3
    assert r["events"][0]["kind"] == "role_only" and r["events"][0]["n_tokens"] == 0
    assert r["events"][0]["t"] - r["s"] < 0.15  # role chunk came early
    assert r["server_id"] == "chatcmpl-t-r000000"
    assert r["n_content_events"] == 3
    check_ttft_excludes_role_chunk(
        lambda rec: metrics.request_metrics(rec)["ttft_dispatch"], r
    )
    # Broken variant: the native-style rule takes the role chunk as first token.
    with pytest.raises(AssertionError):
        check_ttft_excludes_role_chunk(lambda rec: metrics.native_style_times(rec)["ttft"], r)


def test_keep_alive_comments_are_not_content():
    mc = mock_server.MockConfig(ttfc_s=0.3, inter_chunk_s=0.01, keep_alive_s=0.05)
    (r,) = run(_one(mc, max_tokens=3))
    assert r["n_comments"] >= 3
    assert r["status"] == "success" and r["first_content_t"] - r["s"] >= 0.28
    assert all(e["kind"] in ("content", "usage_only", "done") for e in r["events"])


def test_proxy_style_content_type_is_accepted():
    """The pinned Mooncake proxy relays the stream as application/json
    (examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py:343)."""
    mc = mock_server.MockConfig(ttfc_s=0.02, content_type="application/json")
    (r,) = run(_one(mc, max_tokens=3))
    assert r["status"] == "success" and r["n_out"] == 3 and r["n_content_events"] == 3


def test_request_id_can_be_withheld():
    mc = mock_server.MockConfig(ttfc_s=0.02)
    (r,) = run(_one(mc, max_tokens=2, send_request_id=False))
    assert r["status"] == "success"
    assert r["server_id"].startswith("cmpl-") and r["server_id_matches_client"] is None


def test_closed_loop_concurrency_bound_is_respected():
    async def go():
        mc = mock_server.MockConfig(ttfc_s=0.1, inter_chunk_s=0.01)
        prompts = make_prompts(6)
        rows = rows_at(prompts, [0] * 6, max_tokens=2, prefix="s")
        async with mock_server.running(mc) as (base, _app):
            return await loadgen.run_closed_loop(cfg_for(base), rows, prompts, concurrency=2)

    recs, man = run(go())
    assert man["concurrency"] == 2 and all(r["status"] == "success" for r in recs)
    assert all(r["lag"] == 0 and r["a"] == r["s"] for r in recs)  # closed loop: a := s
    # never more than two requests in flight at any dispatch instant
    for r in recs:
        in_flight = sum(1 for o in recs if o["s"] <= r["s"] < o["t_end"])
        assert in_flight <= 2
    assert man["elapsed_s"] >= 0.28  # three waves of ~0.1 s


# --------------------------------------------------------------- promscrape


def test_promscrape_snapshot_and_diff_against_mock():
    async def go():
        mc = mock_server.MockConfig(ttfc_s=0.02, inter_chunk_s=0.005)
        prompts = make_prompts(3)
        rows = rows_at(prompts, [0] * 3, max_tokens=6, prefix="s")
        async with mock_server.running(mc) as (base, _app):
            before = await promscrape.snapshot(base + "/metrics")
            recs, _ = await loadgen.run_closed_loop(cfg_for(base), rows, prompts)
            after = await promscrape.snapshot(base + "/metrics")
        return before, after, recs

    before, after, recs = run(go())
    d = promscrape.diff(before, after)
    lab = {"engine": "0", "model_name": "mock-model"}
    k = promscrape.sample_key
    assert d["counters"][k("vllm:generation_tokens_total", lab)]["delta"] == sum(
        r["n_out"] for r in recs) == 18
    assert d["counters"][k("vllm:prompt_tokens_total", lab)]["delta"] == 3 * 24
    by_reason = lambda reason: k("vllm:request_success_total", dict(lab, finished_reason=reason))  # noqa: E731
    assert d["counters"][by_reason("length")]["delta"] == 3
    assert d["histograms"][k("vllm:time_to_first_token_seconds_count", lab)]["delta"] == 3
    assert d["histograms"][k("vllm:time_to_first_token_seconds_sum", lab)]["delta"] > 0.05
    assert d["other"][k("vllm:num_requests_running", lab)]["kind"] == "gauge"
    assert d["any_reset"] is False and d["elapsed_wall_s"] > 0
    nz = promscrape.nonzero(d)
    assert by_reason("stop") not in nz["counters"] and by_reason("length") in nz["counters"]
    json.dumps(before)  # snapshots are JSON-serialisable


def test_promscrape_http_error_is_raised():
    async def go():
        async with mock_server.running() as (base, _app):
            await promscrape.snapshot(base + "/not-metrics")

    with pytest.raises(RuntimeError, match="HTTP 404"):
        run(go())


# ------------------------------------------------------------------ compare


def test_compare_two_runs_by_token_ids():
    async def go():
        mc = mock_server.MockConfig(ttfc_s=0.01, inter_chunk_s=0.002)
        prompts = make_prompts(3)
        rows = rows_at(prompts, [0] * 3, max_tokens=8, prefix="s")
        async with mock_server.running(mc) as (base, _app):
            a, _ = await loadgen.run_closed_loop(cfg_for(base, return_token_ids=True), rows, prompts)
            a2, _ = await loadgen.run_closed_loop(cfg_for(base, return_token_ids=True), rows, prompts)
            b, _ = await loadgen.run_closed_loop(
                cfg_for(base, return_token_ids=True,
                        payload_template={"temperature": 0, "mock": {"diverge_at": 4}}),
                rows, prompts)
            c, _ = await loadgen.run_closed_loop(
                cfg_for(base, return_token_ids=True,
                        payload_template={"temperature": 0, "mock": {"n_tokens": 5}}),
                rows, prompts)
        return a, a2, b, c

    a, a2, b, c = run(go())
    same = compare.compare_runs(a, a2)
    assert same["exact_match_rate"] == 1.0 and same["units"] == ["token_ids"]
    diff = compare.compare_runs(a, b)
    assert diff["exact_match_rate"] == 0.0 and diff["min_first_divergence"] == 4
    assert all(p["first_divergence"] == 4 and p["length_difference"] == 0 for p in diff["pairs"])
    shorter = compare.compare_runs(a, c)
    assert all(p["first_divergence"] == 5 and p["length_difference"] == -3 for p in shorter["pairs"])
    assert shorter["n_length_differs"] == 3


# ------------------------------------------------- review fixes (2026-12-02)


def test_mock_natural_eos_is_an_empty_text_finish_chunk_with_the_eos_token():
    """Pinned shape (detokenizer.py:107-127, completion/serving.py:401): the
    stop token is counted in usage and sent with empty text."""
    mc = mock_server.MockConfig(ttfc_s=0.02, inter_chunk_s=0.05)
    params = {"temperature": 0, "mock": {"n_tokens": 4}}
    (r,) = run(_one(mc, max_tokens=8, payload_template=params, return_token_ids=True))
    assert [e["kind"] for e in r["events"]] == ["content"] * 3 + ["empty", "usage_only", "done"]
    fin = r["events"][3]
    assert (fin["finish_reason"], fin["n_tokens"], fin["text_len"]) == ("stop", 1, 0)
    assert r["n_out"] == 4 and r["status"] == "success"
    default = metrics.request_metrics(r)  # token rule
    text = metrics.request_metrics(r, rule="text")
    assert default["l"] == fin["t"] and default["n_tpot"] == 4
    assert text["l"] == r["events"][2]["t"] and text["n_tpot"] == 3
    # both are per-token means over the same cadence (one token per 0.05 s)
    assert default["tpot"] == approx(0.05, abs=0.02) and text["tpot"] == approx(0.05, abs=0.02)


def test_manifest_start_wall_time_is_the_run_origin():
    async def go():
        mc = mock_server.MockConfig(ttfc_s=0.2, inter_chunk_s=0.01)
        prompts = make_prompts(3)
        rows = rows_at(prompts, [0.0, 0.1, 0.2], max_tokens=4)
        async with mock_server.running(mc) as (base, _app):
            cfg = cfg_for(base)
            w0 = time.time()
            recs, man = await loadgen.run_open_loop(cfg, rows, prompts, window_s=0.3, drain_s=2.0)
            w1 = time.time()
            ws = time.time()
            _recs2, man2 = await loadgen.run_closed_loop(cfg, rows[:1], prompts)
            ws_end = time.time()
        return w0, w1, man, cfg.start_delay_s, ws, ws_end, man2

    w0, w1, man, delay, ws, ws_end, man2 = run(go())
    assert w1 - w0 > 0.3  # the run lasted long enough to expose an end-of-run stamp
    assert w0 + delay - 0.01 <= man["start_wall_time"] <= w0 + delay + 0.05
    assert ws_end - ws > 0.15
    assert ws - 0.01 <= man2["start_wall_time"] <= ws + 0.05


def test_finish_before_drain_deadline_with_usage_after_it_is_a_completion():
    mc = mock_server.MockConfig(ttfc_s=0.05, inter_chunk_s=0.01,
                                overrides_by_request_id={"r000000": {"hang": {"after_chunks": 4}}})

    async def go():
        prompts = make_prompts(1)
        rows = rows_at(prompts, [0.0], max_tokens=4)
        async with mock_server.running(mc) as (base, _app):
            return await loadgen.run_open_loop(cfg_for(base), rows, prompts, window_s=0.3, drain_s=0.4)

    (r,), _man = run(go())
    assert r["finish_reason"] == "length" and r["t_finish"] < 0.7
    assert r["status"] == "success" and r["tail_cut_at_drain"] is True
    assert r["error_kind"] is None and r["error_text"] is None
    assert (r["n_out"], r["n_out_source"]) == (4, "continuous_usage")
    assert r["t_done"] is None and r["t_end"] >= 0.68
    s = metrics.summarize([r], SLO_LOOSE, window_s=0.3, drain_s=0.4, n_gpu=1)
    assert s["n_qualified"] == 1


def test_one_malformed_event_fails_only_its_request():
    mc = mock_server.MockConfig(ttfc_s=0.02, inter_chunk_s=0.01, overrides_by_request_id={
        "r000001": {"error": {"kind": "malformed", "after_chunks": 1}},
        "r000002": {"error": {"kind": "malformed", "after_chunks": 0, "payload": '{"choices":{"0":1}}'}},
    })

    async def go():
        prompts = make_prompts(4)
        rows = rows_at(prompts, [0.0, 0.02, 0.04, 0.06], max_tokens=4)
        async with mock_server.running(mc) as (base, _app):
            return await loadgen.run_open_loop(cfg_for(base), rows, prompts, window_s=0.1, drain_s=2.0)

    recs, man = run(go())
    assert [r["status"] for r in recs] == ["success", "connection_error", "connection_error", "success"]
    for r in recs[1:3]:
        assert r["error_kind"] == "malformed_sse_event" and "MalformedEvent" in r["error_text"]
    assert recs[1]["n_content_events"] == 1  # what arrived before it is kept
    assert man["status_counts"]["connection_error"] == 2


def test_interrupted_run_keeps_completed_and_in_flight_records(tmp_path):
    mc = mock_server.MockConfig(ttfc_s=30.0, inter_chunk_s=0.01,
                                overrides_by_request_id={"r000000": {"ttfc_s": 0.01}})

    async def go():
        prompts = make_prompts(3)
        rows = rows_at(prompts, [0.0, 0.05, 1.0], max_tokens=3)
        sink = loadgen.RecordSink(str(tmp_path / "run"))
        async with mock_server.running(mc) as (base, _app):
            task = asyncio.create_task(loadgen.run_open_loop(
                cfg_for(base), rows, prompts, window_s=2.0, drain_s=60.0, on_record=sink))
            async with asyncio.timeout(10):  # fail, never hang, if nothing reaches the sink
                while sink.n < 1:
                    await asyncio.sleep(0.01)
            await asyncio.sleep(0.1)
            task.cancel()  # what asyncio.run does on Ctrl-C
            with pytest.raises(asyncio.CancelledError):
                await task
        sink.close()
        return sink

    sink = run(go())
    lines = [json.loads(x) for x in open(sink.path)]
    by = {r["request_id"]: r for r in lines}
    assert by["r000000"]["status"] == "success"
    assert by["r000001"]["status"] == "connection_error"
    assert by["r000001"]["error_kind"] == "client_interrupted"
    assert "r000002" not in by  # never dispatched
    assert len(lines) == 2


def check_fail_fast(recs, man):
    assert [r["status"] for r in recs] == ["success", "http_error"]
    assert man["stopped_early"] is True and man["n_not_dispatched"] == 2
    assert man["first_failure"]["request_id"] == "s000001"
    assert man["not_dispatched_request_ids"] == ["s000002", "s000003"]


def test_closed_loop_fail_fast_stops_dispatching_at_first_failure():
    mc = mock_server.MockConfig(ttfc_s=0.01, overrides_by_request_id={
        "s000001": {"error": {"kind": "http", "status": 500}}})

    async def go(ff):
        prompts = make_prompts(4)
        rows = rows_at(prompts, [0] * 4, max_tokens=3, prefix="s")
        async with mock_server.running(mc) as (base, app):
            out = await loadgen.run_closed_loop(cfg_for(base), rows, prompts, fail_fast=ff)
            return out, len(app[mock_server.STATS_KEY].received)

    (recs, man), n_received = run(go(True))
    check_fail_fast(recs, man)
    assert n_received == 2
    (recs_all, man_all), n_all = run(go(False))
    assert len(recs_all) == 4 and n_all == 4 and man_all["fail_fast"] is False
    with pytest.raises(AssertionError):
        check_fail_fast(recs_all, man_all)


def test_closed_loop_fail_fast_lets_in_flight_requests_finish():
    mc = mock_server.MockConfig(ttfc_s=0.01, inter_chunk_s=0.01, overrides_by_request_id={
        "s000000": {"error": {"kind": "http", "status": 500}},
        "s000001": {"ttfc_s": 0.2}})

    async def go():
        prompts = make_prompts(5)
        rows = rows_at(prompts, [0] * 5, max_tokens=3, prefix="s")
        async with mock_server.running(mc) as (base, _app):
            return await loadgen.run_closed_loop(cfg_for(base), rows, prompts, concurrency=2,
                                                 fail_fast=True)

    recs, man = run(go())
    assert [r["request_id"] for r in recs] == ["s000000", "s000001"]
    assert recs[1]["status"] == "success"  # was in flight; not cut
    assert man["n_not_dispatched"] == 3


def test_events_carry_read_indices_end_to_end():
    mc = mock_server.MockConfig(ttfc_s=0.02, inter_chunk_s=0.02)
    (r,) = run(_one(mc, max_tokens=3))
    reads = [e["read"] for e in r["events"]]
    assert all(isinstance(x, int) for x in reads) and reads == sorted(reads)
