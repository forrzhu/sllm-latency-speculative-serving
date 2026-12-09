"""Unit tests: SSE parsing, event classification, compare, promscrape parsing.

The literal payloads below are written from the shapes cited in
interface/client-api.md (pinned vLLM source), not captured from a server.
"""

import json

import pytest

from pilot_client import compare, loadgen, promscrape
from pilot_client.loadgen import RunConfig, SSEParser, build_headers, build_payload, classify_payload

# ------------------------------------------------------------------- SSE


def test_sse_parser_handles_split_reads_crlf_and_comments():
    p = SSEParser()
    assert p.feed(b'data: {"a"') == []  # incomplete message: nothing yet
    out = p.feed(b': 1}\n\n: keep-alive\n\ndata: [DO')
    assert out == [("data", '{"a": 1}'), ("comment", "keep-alive")]
    assert p.feed(b"NE]\r\n\r\n") == [("data", "[DONE]")]
    assert p.flush() == []


def test_sse_parser_two_messages_in_one_read_and_unterminated_tail():
    p = SSEParser()
    out = p.feed(b"data: one\n\ndata: two\n\ndata: tail")
    assert out == [("data", "one"), ("data", "two")]
    assert p.flush() == [("data", "tail")]


def test_sse_parser_ignores_other_fields():
    p = SSEParser()
    assert p.feed(b"event: x\nid: 3\ndata: payload\n\n") == [("data", "payload")]


# ------------------------------------------------------- classification

COMPLETION_CHUNK = json.dumps(
    {"id": "cmpl-abc", "object": "text_completion", "created": 1, "model": "m",
     "choices": [{"index": 0, "text": " hi", "logprobs": None, "finish_reason": None,
                  "stop_reason": None, "prompt_token_ids": None, "token_ids": None}]}
)
COMPLETION_USAGE = json.dumps(
    {"id": "cmpl-abc", "object": "text_completion", "created": 1, "model": "m", "choices": [],
     "usage": {"prompt_tokens": 5, "total_tokens": 8, "completion_tokens": 3}}
)
CHAT_ROLE = json.dumps(
    {"id": "chatcmpl-abc", "object": "chat.completion.chunk", "created": 1, "model": "m",
     "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": None,
                  "finish_reason": None}],
     "prompt_token_ids": None, "prompt_text": None}
)
CHAT_CONTENT = json.dumps(
    {"id": "chatcmpl-abc", "object": "chat.completion.chunk", "created": 1, "model": "m",
     "choices": [{"index": 0, "delta": {"content": "Hel"}, "logprobs": None,
                  "finish_reason": None, "token_ids": [7, 8]}]}
)
CHAT_FINISH_EMPTY = json.dumps(
    {"id": "chatcmpl-abc", "object": "chat.completion.chunk", "created": 1, "model": "m",
     "choices": [{"index": 0, "delta": {"content": ""}, "logprobs": None, "finish_reason": "stop",
                  "stop_reason": None, "token_ids": [2]}]}
)
ERROR_EVENT = json.dumps(
    {"error": {"message": "Internal server error", "type": "InternalServerError",
               "param": None, "code": 500}}
)


def test_classify_completion_content_and_usage():
    c = classify_payload(COMPLETION_CHUNK)
    assert c["kind"] == "content" and c["text"] == " hi" and c["text_len"] == 3
    assert "token_ids" not in c  # null in the payload: the server did not provide them
    assert c["server_id"] == "cmpl-abc"
    u = classify_payload(COMPLETION_USAGE)
    assert u["kind"] == "usage_only" and u["usage"]["completion_tokens"] == 3


def test_classify_chat_role_only_is_not_content():
    r = classify_payload(CHAT_ROLE)
    assert r["kind"] == "role_only" and r["text_len"] == 0


def test_classify_chat_content_with_token_ids_and_empty_finish():
    c = classify_payload(CHAT_CONTENT)
    assert c["kind"] == "content" and c["token_ids"] == [7, 8]
    f = classify_payload(CHAT_FINISH_EMPTY)
    assert f["kind"] == "empty"  # carries a token and finish_reason but no text
    assert f["finish_reason"] == "stop" and f["token_ids"] == [2]


def test_classify_reasoning_counts_as_generated_text():
    payload = json.dumps({"choices": [{"index": 0, "delta": {"reasoning": "hmm"}}]})
    c = classify_payload(payload)
    assert c["kind"] == "content" and c["text_len"] == 3 and c["text"] == ""


def test_classify_whitespace_only_text_is_content():
    payload = json.dumps({"choices": [{"index": 0, "text": "\n"}]})
    assert classify_payload(payload)["kind"] == "content"


def test_classify_error_done_and_garbage():
    e = classify_payload(ERROR_EVENT)
    assert e["kind"] == "error" and e["error"]["code"] == 500
    assert classify_payload("[DONE]")["kind"] == "done"
    assert classify_payload("{not json")["kind"] == "unparsed"
    assert classify_payload('{"object": "x"}')["kind"] == "other"


# ------------------------------------------------------ request building

ROW = {"request_id": "r000003", "max_tokens": 64}
PROMPT = {"prompt_id": "p", "prompt_token_ids": [11, 12, 99], "messages": [{"role": "user", "content": "q"}]}


def test_build_payload_completions_sends_token_ids_and_explicit_fields():
    cfg = RunConfig(base_url="http://h:1", run_id="run7", payload_template={"temperature": 0})
    p = build_payload(cfg, ROW, PROMPT)
    assert p["prompt"] == [11, 12, 99]
    assert p["max_tokens"] == 64 and p["stream"] is True and p["temperature"] == 0
    assert p["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}
    assert "return_token_ids" not in p
    assert p["request_id"] == "run7-r000003"
    assert build_headers(cfg, ROW)["X-Request-Id"] == "run7-r000003"
    assert cfg.endpoint() == "http://h:1/v1/completions"


def test_build_payload_chat_uses_max_completion_tokens_and_kwargs():
    cfg = RunConfig(base_url="http://h:1/", api="chat", return_token_ids=True,
                    continuous_usage=False, chat_template_kwargs={"enable_thinking": False})
    p = build_payload(cfg, ROW, PROMPT)
    assert p["messages"] == PROMPT["messages"] and "prompt" not in p
    assert p["max_completion_tokens"] == 64 and "max_tokens" not in p
    assert p["chat_template_kwargs"] == {"enable_thinking": False}
    assert p["return_token_ids"] is True
    assert p["stream_options"] == {"include_usage": True}
    assert cfg.endpoint() == "http://h:1/v1/chat/completions"


def test_build_payload_text_prompt_requires_raw_rendering():
    cfg = RunConfig(base_url="http://h:1", prompt_as="text")
    with pytest.raises(ValueError):
        build_payload(cfg, ROW, PROMPT)


# ------------------------------------------------------------- compare


def _r(rid, ids=None, text="", status="success", pid="p"):
    return {"request_id": rid, "status": status, "output_token_ids": ids, "output_text": text,
            "n_out": None if ids is None else len(ids), "prompt_id": pid}


def test_first_divergence():
    assert compare.first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert compare.first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert compare.first_divergence([1, 2], [1, 2, 3]) == 2  # strict prefix
    assert compare.first_divergence("abc", "abd") == 2


def test_compare_runs_token_ids_then_text_fallback():
    a = [_r("1", [5, 6, 7]), _r("2", [5, 6, 7]), _r("3", None, "hello"), _r("4", [1]),
         _r("5", [1], status="http_error"), _r("only_a", [1])]
    b = [_r("1", [5, 6, 7]), _r("2", [5, 9, 7, 8]), _r("3", None, "help"), _r("4", [1]),
         _r("5", [1]), _r("only_b", [1])]
    res = compare.compare_runs(a, b)
    assert res["n_common"] == 5 and res["only_in_a"] == ["only_a"] and res["only_in_b"] == ["only_b"]
    assert res["n_comparable"] == 4 and res["n_not_comparable"] == 1
    assert res["n_exact_match"] == 2 and res["exact_match_rate"] == pytest.approx(0.5)
    pairs = {p["request_id"]: p for p in res["pairs"]}
    assert pairs["2"]["unit"] == "token_ids"
    assert pairs["2"]["first_divergence"] == 1 and pairs["2"]["length_difference"] == 1
    assert pairs["3"]["unit"] == "text_chars" and pairs["3"]["first_divergence"] == 3
    assert pairs["5"]["comparable"] is False
    assert res["mixed_units"] is True and res["min_first_divergence"] == 1
    assert res["n_length_differs"] == 2  # pair 2 (3 vs 4 ids) and pair 3 ("hello" vs "help")


def test_compare_flags_different_prompts():
    res = compare.compare_runs([_r("1", [1], pid="p1")], [_r("1", [1], pid="p2")])
    assert res["n_prompt_id_mismatch"] == 1


# ---------------------------------------------------------- promscrape

METRICS_BEFORE = """\
# HELP vllm:generation_tokens_total Number of generation tokens processed.
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{engine="0",model_name="m"} 100.0
# TYPE vllm:request_success_total counter
vllm:request_success_total{engine="0",finished_reason="length",model_name="m"} 4.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="m"} 1.0
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 2.0
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{engine="0",le="0.1",model_name="m"} 3.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="+Inf",model_name="m"} 5.0
vllm:time_to_first_token_seconds_count{engine="0",model_name="m"} 5.0
vllm:time_to_first_token_seconds_sum{engine="0",model_name="m"} 1.25
some_untyped_total 7
process_start_time_seconds 1.7e9
"""

METRICS_AFTER = """\
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{model_name="m",engine="0"} 164.0
# TYPE vllm:request_success_total counter
vllm:request_success_total{engine="0",finished_reason="length",model_name="m"} 6.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="m"} 1.0
vllm:request_success_total{engine="0",finished_reason="abort",model_name="m"} 1.0
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 0.0
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{engine="0",le="0.1",model_name="m"} 4.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="+Inf",model_name="m"} 8.0
vllm:time_to_first_token_seconds_count{engine="0",model_name="m"} 8.0
vllm:time_to_first_token_seconds_sum{engine="0",model_name="m"} 2.0
some_untyped_total 3
process_start_time_seconds 1.7e9
"""

GEN = 'vllm:generation_tokens_total{engine="0",model_name="m"}'
SUCC_LEN = 'vllm:request_success_total{engine="0",finished_reason="length",model_name="m"}'
SUCC_STOP = 'vllm:request_success_total{engine="0",finished_reason="stop",model_name="m"}'
SUCC_ABORT = 'vllm:request_success_total{engine="0",finished_reason="abort",model_name="m"}'
H = "vllm:time_to_first_token_seconds"


def check_promscrape_diff(diff_fn):
    b, a = promscrape.parse_text(METRICS_BEFORE), promscrape.parse_text(METRICS_AFTER)
    d = diff_fn(b, a)
    c = d["counters"]
    assert c[GEN]["delta"] == 64.0  # label order in the text does not matter
    assert c[SUCC_LEN]["delta"] == 2.0 and c[SUCC_STOP]["delta"] == 0.0
    assert c[SUCC_ABORT]["delta"] == 1.0 and c[SUCC_ABORT]["new_series"] is True
    # a counter that went down is a reset, never a negative delta
    assert c["some_untyped_total"]["reset"] is True and c["some_untyped_total"]["delta"] is None
    assert d["any_reset"] is True
    h = d["histograms"]
    assert h[f'{H}_count{{engine="0",model_name="m"}}']["delta"] == 3.0
    assert h[f'{H}_sum{{engine="0",model_name="m"}}']["delta"] == pytest.approx(0.75)
    assert h[f'{H}_bucket{{engine="0",le="+Inf",model_name="m"}}']["delta"] == 3.0
    # gauges are reported, with no delta claimed
    g = d["other"]['vllm:num_requests_running{engine="0",model_name="m"}']
    assert g == {"kind": "gauge", "before": 2.0, "after": 0.0}
    assert d["other"]["process_start_time_seconds"]["kind"] == "unknown"
    return d


def test_promscrape_diff_counters_histograms_gauges():
    d = check_promscrape_diff(promscrape.diff)
    nz = promscrape.nonzero(d)
    assert SUCC_STOP not in nz["counters"] and GEN in nz["counters"]
    assert "some_untyped_total" in nz["counters"]  # resets are kept visible


def test_broken_promscrape_diff_with_swapped_snapshots_is_detected():
    """Broken variant: before/after swapped. The oracle must notice."""
    with pytest.raises(AssertionError):
        check_promscrape_diff(lambda b, a: promscrape.diff(a, b))


def test_promscrape_parse_values_and_errors():
    p = promscrape.parse_text('a_total 1\nb{x="y \\" z"} +Inf\nc NaN 1700000000000\n')
    assert p["samples"]["a_total"] == 1.0
    assert p["samples"]['b{x="y \\" z"}'] == float("inf")
    assert p["samples"]["c"] != p["samples"]["c"]  # NaN
    with pytest.raises(ValueError):
        promscrape.parse_text("this is not a sample line at all !!\n")


def test_promscrape_family_type_rules():
    types = {"f_total": "counter", "g": "counter", "h": "histogram", "q": "gauge"}
    assert promscrape.family_type("f_total", types) == ("counter", "f_total")
    assert promscrape.family_type("g_total", types) == ("counter", "g")
    assert promscrape.family_type("h_bucket", types) == ("histogram", "h")
    assert promscrape.family_type("h_sum", types) == ("histogram", "h")
    assert promscrape.family_type("q", types) == ("gauge", "q")
    assert promscrape.family_type("x_total", {}) == ("counter", "x_total")
    assert promscrape.family_type("x_count", {}) == ("unknown", "x_count")
    assert promscrape.family_type("g_created", types)[0] == "created"


# ------------------------------------- stream finalisation (review fixes)


def _cmpl(text, ids=None, finish=None, cum=None, prompt=5):
    ch = {"index": 0, "text": text, "logprobs": None, "finish_reason": finish, "stop_reason": None,
          "prompt_token_ids": None, "token_ids": ids}
    o = {"id": "cmpl-r-q", "object": "text_completion", "created": 1, "model": "m", "choices": [ch]}
    if cum is not None:
        o["usage"] = {"prompt_tokens": prompt, "completion_tokens": cum, "total_tokens": prompt + cum}
    return json.dumps(o)


def _usage(n, chat=False):
    return json.dumps({"id": "x", "object": "chat.completion.chunk" if chat else "text_completion",
                       "created": 1, "model": "m", "choices": [],
                       "usage": {"prompt_tokens": 5, "completion_tokens": n, "total_tokens": 5 + n}})


def _feed(messages):
    cfg = RunConfig(base_url="http://x", run_id="r")
    rec = loadgen._new_record(cfg, {"request_id": "q", "max_tokens": 8, "class": "c"}, {}, "open_loop")
    st = loadgen._StreamState(rec, cfg)
    for i, (t, payload) in enumerate(messages):
        st.on_message(t, "data", payload, i + 1)
    st.finalize(False)
    return rec


def test_zero_token_stream_in_pinned_shape_is_invalid_zero_tokens():
    """The pinned server never streams the empty finish output when no token
    was sent (completion/serving.py:373-379; chat_completion/serving.py:656-662):
    only usage(0) and [DONE] arrive."""
    r = _feed([(1.0, _usage(0)), (1.0, "[DONE]")])
    assert (r["status"], r["error_kind"], r["n_out"]) == ("invalid_zero_tokens", "usage_zero_tokens", 0)
    role = json.dumps({"id": "chatcmpl-r-q", "object": "chat.completion.chunk", "created": 1,
                       "model": "m", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                                  "logprobs": None, "finish_reason": None}],
                       "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5}})
    rc = _feed([(1.0, role), (1.1, _usage(0, chat=True)), (1.1, "[DONE]")])
    assert rc["status"] == "invalid_zero_tokens"
    # the older shape (empty finish chunk) is still recognised
    old = _feed([(1.0, _cmpl("", finish="stop", cum=0)), (1.0, _usage(0)), (1.0, "[DONE]")])
    assert old["status"] == "invalid_zero_tokens"


def test_truncated_stream_with_only_continuous_usage_zero_is_not_zero_tokens():
    role = json.dumps({"id": "c", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}],
                       "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5}})
    r = _feed([(1.0, role)])
    assert (r["status"], r["error_kind"]) == ("connection_error", "stream_incomplete")


def test_events_keep_the_network_read_index():
    r = _feed([(1.0, _cmpl(" a", cum=1)), (1.1, _cmpl(" b", finish="length", cum=2)), (1.1, _usage(2))])
    assert [e["read"] for e in r["events"]] == [1, 2, 3]


@pytest.mark.parametrize("payload", ['{"choices":["x"]}', '{"choices":{"0":1}}',
                                     '{"choices":[{"delta":"x"}]}'])
def test_malformed_choices_raise_a_named_error(payload):
    with pytest.raises(loadgen.MalformedEvent):
        classify_payload(payload)
