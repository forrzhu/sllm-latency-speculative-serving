"""Unit tests of every metric against hand-computed values.

Each oracle is a function taking the implementation under test, so the same
assertions can be pointed at a deliberately broken variant; the "broken ...
is detected" tests assert that the oracle then FAILS. If an oracle could not
fail, those tests would fail instead.
"""

import pytest
from pilot_test_helpers import ev, rec

from pilot_client import metrics

approx = pytest.approx


# ---------------------------------------------------------------- percentile


def test_percentile_linear_interpolation_hand_computed():
    xs = [4.0, 1.0, 3.0, 2.0]
    # sorted 1,2,3,4 ; position (n-1)*q/100
    assert metrics.percentile(xs, 0) == 1.0
    assert metrics.percentile(xs, 50) == approx(2.5)  # pos 1.5
    assert metrics.percentile(xs, 95) == approx(3.85)  # pos 2.85
    assert metrics.percentile(xs, 100) == 4.0
    assert metrics.percentile([7.0], 99) == 7.0
    assert metrics.percentile([], 95) is None
    with pytest.raises(ValueError):
        metrics.percentile(xs, 101)


# ------------------------------------------------- lag is charged to TTFT

# a=1.0 scheduled, s=1.25 dispatched (lag 0.25), content at 1.5, 1.7, 2.1
# carrying 2+1+3 = 6 tokens.
REC_A = rec(
    "A", "c", 1.0, 1.25,
    [ev(1.5, n_tokens=2), ev(1.7, n_tokens=1), ev(2.1, n_tokens=3)],
    6, t_finish=2.1, t_end=2.15,
)


def check_lag_charged_to_ttft(request_metrics):
    m = request_metrics(REC_A, {"c": {"ttft_s": 0.4, "tpot_s": 1.0}})
    assert m["lag"] == approx(0.25)
    assert m["ttft"] == approx(0.5)  # f - a = 1.5 - 1.0
    assert m["ttft_dispatch"] == approx(0.25)  # f - s = 1.5 - 1.25
    assert m["qualifies"] is False  # 0.5 > 0.4 although f - s = 0.25 would pass
    assert m["fail_reasons"] == ["ttft"]
    ok = request_metrics(REC_A, {"c": {"ttft_s": 0.5, "tpot_s": 1.0}})
    assert ok["qualifies"] is True  # threshold is inclusive


def test_lag_charged_to_ttft():
    check_lag_charged_to_ttft(metrics.request_metrics)


def test_broken_dispatch_origin_ttft_is_detected():
    """Broken variant: TTFT measured from dispatch (the native-benchmark
    origin), silently dropping generator lag."""

    def broken(record, slo=None, rule=metrics.DEFAULT_CONTENT_RULE, deadline_s=None):
        return metrics.request_metrics(dict(record, a=record["s"]), slo, rule, deadline_s)

    with pytest.raises(AssertionError):
        check_lag_charged_to_ttft(broken)


# --------------------------------------------------- multi-token chunks


def check_tpot_multi_token_chunks(request_metrics):
    m = request_metrics(REC_A, {"c": {"ttft_s": 9.0, "tpot_s": 0.2}})
    # (l - f)/(n - 1) = (2.1 - 1.5)/(6 - 1) = 0.12 ; a per-request mean
    assert m["tpot"] == approx(0.12)
    assert m["tpot_defined"] is True
    assert m["qualifies"] is True
    assert m["n_content_events"] == 3
    # gaps are between content EVENTS only: 0.2 and 0.4, never per token
    assert m["gaps"] == approx([0.2, 0.4])
    assert m["max_gap"] == approx(0.4)
    assert m["first_to_second_event_delay"] == approx(0.2)
    assert m["tokens_in_first_event"] == 2  # first and second token arrived together
    tight = request_metrics(REC_A, {"c": {"ttft_s": 9.0, "tpot_s": 0.1}})
    assert tight["qualifies"] is False and tight["fail_reasons"] == ["tpot"]


def test_tpot_with_multi_token_chunks():
    check_tpot_multi_token_chunks(metrics.request_metrics)


def test_broken_tpot_counting_events_as_tokens_is_detected():
    """Broken variant: treats each SSE event as one token (n := number of
    content events), i.e. 0.6/2 = 0.3 instead of 0.6/5 = 0.12."""

    def broken(record, slo=None, rule=metrics.DEFAULT_CONTENT_RULE, deadline_s=None):
        n_events = sum(1 for e in record["events"] if e["kind"] == "content")
        return metrics.request_metrics(dict(record, n_out=n_events), slo, rule, deadline_s)

    with pytest.raises(AssertionError):
        check_tpot_multi_token_chunks(broken)


def test_no_per_token_timestamps_are_synthesised():
    m = metrics.request_metrics(REC_A)
    # 6 tokens in 3 events: exactly 2 gaps exist, not 5
    assert len(m["gaps"]) == 2
    assert m["gap_later_tokens"] == [1, 3]


# ---------------------------------------------------------- one token


def check_one_token(request_metrics):
    r = rec("O", "c", 0.0, 0.0, [ev(0.3, n_tokens=1)], 1, t_finish=0.3)
    m = request_metrics(r, {"c": {"ttft_s": 0.5, "tpot_s": 1e-9}})
    assert m["tpot"] is None and m["tpot_defined"] is False  # undefined, not 0
    assert m["qualifies"] is True  # TPOT condition vacuously satisfied
    late = request_metrics(r, {"c": {"ttft_s": 0.2, "tpot_s": 1e-9}})
    assert late["qualifies"] is False and late["fail_reasons"] == ["ttft"]  # TTFT must still pass


def test_one_token_tpot_undefined_and_vacuous():
    check_one_token(metrics.request_metrics)


def test_broken_one_token_tpot_reported_as_zero_is_detected():
    """Broken variant: reports TPOT 0 for one-token output (what the native
    tool does for goodput) instead of 'undefined'."""

    def broken(record, slo=None, rule=metrics.DEFAULT_CONTENT_RULE, deadline_s=None):
        m = metrics.request_metrics(record, slo, rule, deadline_s)
        if m["n"] == 1:
            m["tpot"], m["tpot_defined"] = 0.0, True
        return m

    with pytest.raises(AssertionError):
        check_one_token(broken)


# ---------------------------------------------------------- zero tokens


def test_zero_token_completion_is_invalid():
    slo = {"c": {"ttft_s": 99.0, "tpot_s": 99.0}}
    z = rec("Z", "c", 0.0, 0.0, [ev(0.2, kind="empty", n_tokens=0)], 0, status="invalid_zero_tokens")
    m = metrics.request_metrics(z, slo)
    assert m["qualifies"] is False
    assert m["fail_reasons"] == ["status:invalid_zero_tokens"]
    # defensive: even if something upstream called it a success
    z2 = rec("Z2", "c", 0.0, 0.0, [ev(0.2, kind="empty", n_tokens=0)], 0, status="success")
    m2 = metrics.request_metrics(z2, slo)
    assert m2["qualifies"] is False and m2["fail_reasons"] == ["zero_tokens"]


def test_success_without_token_count_cannot_qualify():
    r = rec("N", "c", 0.0, 0.0, [ev(0.1), ev(0.2)], None)
    m = metrics.request_metrics(r, {"c": {"ttft_s": 99.0, "tpot_s": 99.0}})
    assert m["qualifies"] is False and m["fail_reasons"] == ["token_count_missing"]


# ------------------------------------------------- failed / unfinished


@pytest.mark.parametrize(
    "status",
    ["http_error", "client_timeout", "cancelled_by_client", "unfinished_at_drain", "connection_error"],
)
def test_non_success_never_qualifies_even_with_fast_content(status):
    r = rec("F", "c", 0.0, 0.0, [ev(0.1, n_tokens=1), ev(0.2, n_tokens=1)], 2, status=status)
    m = metrics.request_metrics(r, {"c": {"ttft_s": 99.0, "tpot_s": 99.0}})
    assert m["qualifies"] is False
    assert m["fail_reasons"] == [f"status:{status}"]
    assert m["ttft"] == approx(0.1)  # still reported for diagnosis


def test_status_outside_closed_set_is_rejected():
    r = rec("B", "c", 0.0, 0.0, [], None, status="ok")
    with pytest.raises(ValueError):
        metrics.request_metrics(r)


def test_success_after_drain_deadline_does_not_qualify():
    r = rec("L", "c", 14.0, 14.0, [ev(14.5, n_tokens=1), ev(15.5, n_tokens=1)], 2, t_finish=15.5)
    slo = {"c": {"ttft_s": 99.0, "tpot_s": 99.0}}
    assert metrics.request_metrics(r, slo, deadline_s=16.0)["qualifies"] is True
    m = metrics.request_metrics(r, slo, deadline_s=15.0)
    assert m["qualifies"] is False and m["fail_reasons"] == ["after_drain_deadline"]


# ------------------------------------------------------ class thresholds


def test_class_thresholds_both_must_pass():
    slo = {"tight": {"ttft_s": 0.2, "tpot_s": 0.05}, "loose": {"ttft_s": 1.0, "tpot_s": 0.5}}
    events = [ev(1.5, n_tokens=2), ev(1.7, n_tokens=1), ev(2.1, n_tokens=3)]  # ttft 0.5, tpot 0.12
    loose = metrics.request_metrics(rec("1", "loose", 1.0, 1.0, events, 6), slo)
    tight = metrics.request_metrics(rec("2", "tight", 1.0, 1.0, events, 6), slo)
    assert loose["qualifies"] is True
    assert tight["qualifies"] is False and tight["fail_reasons"] == ["ttft", "tpot"]
    # only TTFT passes
    only_ttft = metrics.request_metrics(
        rec("3", "k", 1.0, 1.0, events, 6), {"k": {"ttft_s": 0.6, "tpot_s": 0.1}}
    )
    assert only_ttft["fail_reasons"] == ["tpot"]
    # only TPOT passes
    only_tpot = metrics.request_metrics(
        rec("4", "k", 1.0, 1.0, events, 6), {"k": {"ttft_s": 0.4, "tpot_s": 0.2}}
    )
    assert only_tpot["fail_reasons"] == ["ttft"]
    with pytest.raises(KeyError):
        metrics.request_metrics(rec("5", "unknown", 1.0, 1.0, events, 6), slo)


def test_slo_file_validation():
    assert metrics.load_slo({"classes": {"c": {"ttft_s": 1, "tpot_s": 0.05}}}) == {
        "c": {"ttft_s": 1.0, "tpot_s": 0.05}
    }
    for bad in ({}, {"classes": {}}, {"classes": {"c": {"ttft_s": 1}}},
                {"classes": {"c": {"ttft_s": 0, "tpot_s": 1}}}):
        with pytest.raises(ValueError):
            metrics.load_slo(bad)


# ------------------------------ role-only / empty / usage-only exclusion

REC_ROLE = rec(
    "R", "c", 0.0, 0.0,
    [ev(0.1, kind="role_only"), ev(0.5, n_tokens=1), ev(0.8, n_tokens=1), ev(0.9, kind="usage_only")],
    2, t_finish=0.8,
)


def check_role_and_usage_events_excluded(request_metrics):
    m = request_metrics(REC_ROLE, {"c": {"ttft_s": 0.6, "tpot_s": 0.35}})
    assert m["f"] == approx(0.5)  # not the role-only event at 0.1
    assert m["l"] == approx(0.8)  # not the usage-only event at 0.9
    assert m["ttft"] == approx(0.5)
    assert m["tpot"] == approx(0.3)  # (0.8 - 0.5)/(2 - 1)
    assert m["gaps"] == approx([0.3])
    assert m["qualifies"] is True


def test_role_only_and_usage_only_events_excluded():
    check_role_and_usage_events_excluded(metrics.request_metrics)


def test_broken_classifier_counting_role_chunk_is_detected():
    """Broken variant: every message with ``choices`` is content, which is
    what the pinned native chat parser does
    (vllm/benchmarks/lib/endpoint_request_func.py:433-438)."""

    def broken(record, slo=None, rule=metrics.DEFAULT_CONTENT_RULE, deadline_s=None):
        evs = [dict(e, kind="content") if e["kind"] == "role_only" else e for e in record["events"]]
        return metrics.request_metrics(dict(record, events=evs), slo, rule, deadline_s)

    with pytest.raises(AssertionError):
        check_role_and_usage_events_excluded(broken)


def test_native_style_times_differ_from_contract_on_chat_role_chunk():
    nat = metrics.native_style_times(REC_ROLE)
    assert nat["ttft"] == approx(0.1)  # role chunk
    assert nat["latency"] == approx(0.8)
    assert nat["itl"] == approx([0.4, 0.3])  # role->content gap is in the native ITL list
    assert nat["tpot"] == approx(0.7)  # (0.8 - 0.1)/(2 - 1)
    ours = metrics.request_metrics(REC_ROLE)
    assert ours["ttft_dispatch"] == approx(0.5)
    assert nat["ttft"] != approx(ours["ttft_dispatch"])


# ------------------------------------------------------------ content rule


def test_content_rule_text_vs_token():
    # second token arrives with empty text: at the pin this is the stop token,
    # counted in usage but not detokenized (vllm/v1/engine/detokenizer.py:107-127)
    r = rec("T", "c", 0.5, 0.5, [ev(1.0, n_tokens=1), ev(1.2, kind="empty", n_tokens=1)], 2)
    text = metrics.request_metrics(r, rule="text")
    token = metrics.request_metrics(r, rule="token")
    # text rule: l excludes the EOS event, so n counts only the tokens up to l
    # (1 token): TPOT undefined, not the old biased 0.0
    assert text["l"] == approx(1.0) and text["n_tpot"] == 1
    assert text["tpot"] is None and text["tpot_defined"] is False
    assert token["l"] == approx(1.2) and token["tpot"] == approx(0.2)
    assert metrics.request_metrics(r)["l"] == approx(1.2)  # default rule is token
    # token rule needs server-reported counts on every choices event
    r2 = rec("T2", "c", 0.5, 0.5, [ev(1.0, n_tokens=None), ev(1.2, n_tokens=None)], 2)
    m = metrics.request_metrics(r2, {"c": {"ttft_s": 9, "tpot_s": 9}}, rule="token")
    assert m["evaluable"] is False and m["fail_reasons"] == ["not_evaluable_under_rule"]
    assert metrics.request_metrics(r2, {"c": {"ttft_s": 9, "tpot_s": 9}}, rule="text")["qualifies"]
    with pytest.raises(ValueError):
        metrics.content_events(r, "bytes")


def test_success_whose_only_token_has_no_text_under_text_rule():
    r = rec("E", "c", 0.0, 0.0, [ev(0.2, kind="empty", n_tokens=1)], 1)
    slo = {"c": {"ttft_s": 9, "tpot_s": 9}}
    assert metrics.request_metrics(r, slo, rule="text")["fail_reasons"] == ["no_content_event"]
    assert metrics.request_metrics(r, slo, rule="token")["qualifies"] is True


# ----------------------------------------------------------------- summary

SLO = {"x": {"ttft_s": 1.0, "tpot_s": 0.25}, "y": {"ttft_s": 0.5, "tpot_s": 0.05}}
T, D, NGPU = 10.0, 5.0, 2


def _summary_fixture():
    one = lambda t: ev(t, n_tokens=1)  # noqa: E731
    records = [
        # r1 x: ttft .4, tpot (.8-.4)/2 = .2 <= .25 -> qualifies
        rec("r1", "x", 0.0, 0.0, [one(0.4), one(0.6), one(0.8)], 3, t_finish=0.8, t_end=0.85),
        # r2 x: ttft .5, tpot .1 -> qualifies
        rec("r2", "x", 1.0, 1.0, [one(1.5), one(1.6)], 2, t_finish=1.6, t_end=1.65),
        # r3 x: lag .3 ; ttft 1.2 > 1.0 -> fails ttft (dispatch-based .9 would pass)
        rec("r3", "x", 2.0, 2.3, [one(3.2), one(3.3)], 2, t_finish=3.3, t_end=3.35),
        # r4 y: one token, ttft .2 <= .5 -> qualifies (tpot vacuous)
        rec("r4", "y", 3.0, 3.0, [one(3.2)], 1, t_finish=3.2, t_end=3.25),
        # r5 y: ttft .1, tpot .4 > .05 -> fails tpot
        rec("r5", "y", 4.0, 4.0, [one(4.1), one(4.5)], 2, t_finish=4.5, t_end=4.55),
        rec("r6", "y", 4.2, 4.2, [], None, status="http_error", t_end=4.25),
        rec("r7", "x", 5.0, 5.0, [one(5.5)], None, status="unfinished_at_drain", t_end=15.0),
        rec("r8", "y", 6.0, 6.0, [ev(6.1, kind="empty", n_tokens=0)], 0,
            status="invalid_zero_tokens", t_end=6.15),
    ]
    schedule_rows = [{"request_id": r["request_id"], "class": r["class"]} for r in records]
    schedule_rows.append({"request_id": "r9", "class": "x"})  # scheduled, never launched
    return records, schedule_rows


def check_goodput(summarize):
    records, sched = _summary_fixture()
    s = summarize(records, SLO, window_s=T, drain_s=D, n_gpu=NGPU, schedule_rows=sched)
    assert s["n_qualified"] == 3  # r1, r2, r4
    assert s["denominator_s"] == 15.0  # T_arrival + T_drain
    assert s["G"] == approx(3 / 15)  # 0.2 requests/s
    assert s["G_per_gpu"] == approx(0.1)
    return s


def test_goodput_and_accounting_hand_computed():
    s = check_goodput(metrics.summarize)
    assert s["n_scheduled"] == 9 and s["n_records"] == 8
    assert s["offered_rate"] == approx(0.9)  # 9 / T
    assert s["qualification_fraction"] == approx(3 / 9)
    assert s["status_counts"] == {
        "success": 5, "http_error": 1, "client_timeout": 0, "cancelled_by_client": 0,
        "unfinished_at_drain": 1, "invalid_zero_tokens": 1, "connection_error": 0,
        "missing_record": 1,
    }
    assert s["n_success"] == 5
    assert s["zero_token_count"] == 1
    assert s["one_token_count"] == 1
    assert s["fail_reason_counts"] == {
        "missing_record": 1, "status:http_error": 1, "status:invalid_zero_tokens": 1,
        "status:unfinished_at_drain": 1, "tpot": 1, "ttft": 1,
    }
    # TTFT from arrival over successes: .4 .5 1.2 .2 .1 ; from dispatch: .4 .5 .9 .2 .1
    assert s["ttft_arrival"]["mean"] == approx(0.48)
    assert s["ttft_arrival"]["max"] == approx(1.2)
    assert s["ttft_dispatch"]["mean"] == approx(0.42)
    assert s["lag"]["max"] == approx(0.3)
    # TPOT over successes with n >= 2: .2 .1 .1 .4
    assert s["tpot"]["n"] == 4 and s["tpot"]["mean"] == approx(0.2)
    # pooled content-chunk gaps over successes: .2 .2 .1 .1 .4 -> sorted .1 .1 .2 .2 .4
    g = s["content_gap_pooled"]
    assert g["n"] == 5
    assert g["p95"] == approx(0.36)  # pos 3.8 -> .2 + .8*.2
    assert g["p99"] == approx(0.392)  # pos 3.96 -> .2 + .96*.2
    assert g["max"] == approx(0.4)
    # per-request maximum gap: r1 .2, r2 .1, r3 .1, r5 .4 (r4 has a single event)
    assert s["max_gap_per_request"]["n"] == 4
    assert s["max_gap_per_request"]["max"] == approx(0.4)
    assert s["max_gap_per_request"]["mean"] == approx(0.2)
    assert s["first_to_second_event_delay"]["n"] == 4
    assert s["first_to_second_event_delay"]["mean"] == approx(0.2)
    assert s["first_event_multi_token"] == 0
    assert s["gaps_by_later_chunk_tokens"]["1"]["n"] == 5
    assert s["by_class"]["x"]["n_scheduled"] == 5 and s["by_class"]["x"]["n_qualified"] == 2
    assert s["by_class"]["y"]["n_scheduled"] == 4 and s["by_class"]["y"]["n_qualified"] == 1
    assert s["by_class"]["x"]["fail_ttft"] == 1 and s["by_class"]["y"]["fail_tpot"] == 1
    # the last-completion statistic has its own denominator and is not G
    alt = s["alt_last_completion"]
    assert alt["denominator_s"] == approx(4.55)  # last success end 4.55 - first dispatch 0
    assert alt["rate"] == approx(3 / 4.55)
    assert alt["rate"] != approx(s["G"])


def test_broken_goodput_dividing_by_arrival_window_only_is_detected():
    def broken(records, slo, **kw):
        s = metrics.summarize(records, slo, **kw)
        s["denominator_s"] = kw["window_s"]
        s["G"] = s["n_qualified"] / kw["window_s"]
        s["G_per_gpu"] = s["G"] / kw["n_gpu"]
        return s

    with pytest.raises(AssertionError):
        check_goodput(broken)


def test_broken_goodput_dividing_by_last_completion_is_detected():
    """Broken variant: the native denominator (time to last completion,
    vllm/benchmarks/serve.py:750 and :1090) in place of T + D."""

    def broken(records, slo, **kw):
        s = metrics.summarize(records, slo, **kw)
        d = s["alt_last_completion"]["denominator_s"]
        s["denominator_s"] = d
        s["G"] = s["n_qualified"] / d
        s["G_per_gpu"] = s["G"] / kw["n_gpu"]
        return s

    with pytest.raises(AssertionError):
        check_goodput(broken)


def test_broken_goodput_counting_all_successes_is_detected():
    def broken(records, slo, **kw):
        s = metrics.summarize(records, slo, **kw)
        s["n_qualified"] = s["n_success"]
        s["G"] = s["n_qualified"] / s["denominator_s"]
        s["G_per_gpu"] = s["G"] / kw["n_gpu"]
        return s

    with pytest.raises(AssertionError):
        check_goodput(broken)


def test_summary_without_schedule_counts_only_records():
    records, _ = _summary_fixture()
    s = metrics.summarize(records, SLO, window_s=T, drain_s=D, n_gpu=1)
    assert s["n_scheduled"] == 8 and s["status_counts"]["missing_record"] == 0
    assert s["G"] == approx(0.2) and s["G_per_gpu"] == approx(0.2)


def test_summary_rejects_duplicates_and_unknown_records():
    records, sched = _summary_fixture()
    with pytest.raises(ValueError):
        metrics.summarize(records + [records[0]], SLO, window_s=T, drain_s=D, n_gpu=1)
    with pytest.raises(ValueError):
        metrics.summarize(records, SLO, window_s=T, drain_s=D, n_gpu=1, schedule_rows=sched[:3])
    with pytest.raises(ValueError):
        metrics.summarize(records, SLO, window_s=T, drain_s=D, n_gpu=0)


def test_first_two_tokens_in_first_event_is_reported_not_split():
    r = rec("M", "x", 0.0, 0.0, [ev(0.3, n_tokens=3), ev(0.5, n_tokens=1)], 4, t_finish=0.5, t_end=0.5)
    s = metrics.summarize([r], SLO, window_s=1.0, drain_s=1.0, n_gpu=1)
    assert s["first_event_multi_token"] == 1
    assert s["first_to_second_event_delay"]["max"] == approx(0.2)  # event delay, labelled as such
    assert "token" not in s["gap_label"].split(";")[0]


# ------------------------------------- natural EOS (review finding P1-1)
# At the pin the stop token is counted in usage (completion/serving.py:401,
# :446) but not detokenized (vllm/v1/engine/detokenizer.py:107-127), so a
# natural-EOS reply ends with a token-bearing empty-text finish event.


def _eos_record(n_text, step=0.1, t0=1.0, with_counts=True):
    k = (lambda: 1) if with_counts else (lambda: None)  # noqa: E731
    evs = [ev(t0 + step * i, n_tokens=k()) for i in range(n_text)]
    evs.append(ev(t0 + step * n_text, kind="empty", n_tokens=k()))
    return rec("E", "c", 0.0, 0.0, evs, n_text + 1, t_finish=t0 + step * n_text)


@pytest.mark.parametrize("n_text", [2, 4, 16, 128])
def test_natural_eos_does_not_bias_tpot_under_either_rule(n_text):
    """Uniform 0.1 s per token. Old text rule: (l - f)/(n - 1) with n
    including the EOS gave 0.05 at n = 3 (-50%) ... 0.0992 at n = 129."""
    r = _eos_record(n_text)
    for rule in ("token", "text"):
        m = metrics.request_metrics(r, rule=rule)
        assert m["tpot"] == approx(0.1), rule
    text = metrics.request_metrics(r, rule="text")
    assert text["n_tpot"] == n_text and text["n_tpot_source"] == "events_first_to_last_content"
    token = metrics.request_metrics(r)  # default rule
    assert token["n_tpot"] == n_text + 1 and token["l"] == approx(1.0 + 0.1 * n_text)


def test_eos_bundled_with_accepted_tokens_same_under_both_rules():
    """Speculative decoding can put EOS in the same chunk as accepted tokens;
    then both rules see the same l and the same n."""
    r = rec("B", "c", 0.0, 0.0, [ev(1.0, n_tokens=1), ev(1.1, n_tokens=1), ev(1.4, n_tokens=3)], 5,
            t_finish=1.4)
    a = metrics.request_metrics(r, rule="text")
    b = metrics.request_metrics(r, rule="token")
    assert a["tpot"] == approx(0.1) and b["tpot"] == approx(0.1)


def test_text_rule_without_counts_refuses_when_a_token_event_follows_l():
    # n from usage would include the trailing EOS: not evaluable, not biased
    r = _eos_record(4, with_counts=False)
    m = metrics.request_metrics(r, {"c": {"ttft_s": 9, "tpot_s": 9}}, rule="text")
    assert m["evaluable"] is False and m["fail_reasons"] == ["not_evaluable_under_rule"]
    # with nothing outside [f, l], n_out is exact and is used
    r2 = rec("N", "c", 0.0, 0.0, [ev(0.1), ev(0.2), ev(0.4)], 3, t_finish=0.4)
    m2 = metrics.request_metrics(r2, {"c": {"ttft_s": 9, "tpot_s": 9}}, rule="text")
    assert m2["tpot"] == approx(0.15) and m2["n_tpot_source"] == "n_out" and m2["qualifies"]


def test_one_token_natural_eos_reply_qualifies_on_ttft_under_default_rule():
    r = rec("O", "c", 0.0, 0.0, [ev(0.2, kind="empty", n_tokens=1)], 1, t_finish=0.2)
    m = metrics.request_metrics(r, {"c": {"ttft_s": 0.5, "tpot_s": 1e-9}})
    assert m["qualifies"] is True and m["tpot_defined"] is False and m["ttft"] == approx(0.2)


def test_token_bearing_empty_first_event_sets_f_under_default_rule():
    r = rec("W", "c", 0.0, 0.0,
            [ev(1.0, kind="empty", n_tokens=1), ev(1.5, n_tokens=1), ev(1.6, n_tokens=1)], 3,
            t_finish=1.6)
    assert metrics.request_metrics(r)["ttft"] == approx(1.0)
    # the text rule (sensitivity) starts at the first text and counts from there
    t = metrics.request_metrics(r, rule="text")
    assert t["ttft"] == approx(1.5) and t["n_tpot"] == 2 and t["tpot"] == approx(0.1)


def test_token_rule_role_only_event_needs_no_count():
    # chat role chunk never carries token ids (chat_completion/serving.py:537-589)
    r = rec("R", "c", 0.0, 0.0, [ev(0.1, kind="role_only"), ev(0.3, n_tokens=1), ev(0.5, n_tokens=1)], 2)
    m = metrics.request_metrics(r, {"c": {"ttft_s": 9, "tpot_s": 9}})
    assert m["evaluable"] is True and m["f"] == approx(0.3) and m["qualifies"]


# --------------------------- same-read coalescing (review finding P1-2)


def _coalesced_record(with_read=True):
    def e(t, read, n=1):
        x = ev(t, n_tokens=n)
        if with_read:
            x["read"] = read
        return x

    evs = [e(1.00, 1), e(1.05, 2), e(1.30, 3), e(1.30, 3), e(1.30, 3), e(1.35, 4)]
    return rec("C", "c", 0.0, 0.0, evs, 6, t_finish=1.35)


@pytest.mark.parametrize("with_read", [True, False])
def test_events_from_one_network_read_are_one_arrival(with_read):
    m = metrics.request_metrics(_coalesced_record(with_read))
    assert m["gaps"] == approx([0.05, 0.25, 0.05])  # no fabricated 0.0 gaps
    assert 0.0 not in m["gaps"]
    assert m["gap_later_tokens"] == [1, 3, 1]
    assert m["n_content_events"] == 6 and m["n_content_arrivals"] == 4
    assert m["same_read_merged_events"] == 2
    assert m["tpot"] == approx(0.35 / 5)  # TPOT unaffected


def test_distinct_reads_with_equal_rounded_time_are_not_merged():
    evs = [dict(ev(1.0, n_tokens=1), read=1), dict(ev(1.0, n_tokens=1), read=2)]
    m = metrics.request_metrics(rec("D", "c", 0.0, 0.0, evs, 2, t_finish=1.0))
    assert m["gaps"] == approx([0.0]) and m["same_read_merged_events"] == 0


def test_summary_reports_coalescing_and_pooled_gaps_without_zero():
    s = metrics.summarize([_coalesced_record()], {"c": {"ttft_s": 9, "tpot_s": 9}},
                          window_s=1.0, drain_s=1.0, n_gpu=1)
    assert s["content_gap_pooled"]["n"] == 3
    assert s["content_gap_pooled"]["p95"] == approx(0.23)  # .05 .05 .25: pos 1.9
    assert s["same_read_coalescing"]["merged_events"] == 2
    assert s["same_read_coalescing"]["requests_affected"] == 1
    assert s["first_to_second_event_delay"]["max"] == approx(0.05)
    assert s["gaps_by_later_chunk_tokens"]["3"]["n"] == 1


# ------------------------------------ thresholds and deadline (P2-2, P2-6)


def test_tpot_threshold_is_inclusive():
    r = rec("P", "c", 0.0, 0.0, [ev(1.0, n_tokens=1), ev(1.25, n_tokens=1), ev(1.5, n_tokens=1)], 3,
            t_finish=1.5)
    m = metrics.request_metrics(r, {"c": {"ttft_s": 9.0, "tpot_s": 0.25}})
    assert m["tpot"] == 0.25 and m["qualifies"] is True  # (1.5 - 1.0)/2 exactly
    assert metrics.request_metrics(r, {"c": {"ttft_s": 9.0, "tpot_s": 0.2499}})["fail_reasons"] == ["tpot"]


def test_drain_deadline_uses_finish_event_not_usage_or_done():
    # text rule: the EOS finish event (15.5) is after l (14.8)
    r = rec("L", "c", 14.0, 14.0,
            [ev(14.5, n_tokens=1), ev(14.8, n_tokens=1), ev(15.5, kind="empty", n_tokens=1)], 3,
            t_finish=15.5, t_done=16.5, t_end=16.5)
    slo = {"c": {"ttft_s": 99.0, "tpot_s": 99.0}}
    m = metrics.request_metrics(r, slo, rule="text", deadline_s=15.2)
    assert m["qualifies"] is False and m["fail_reasons"] == ["after_drain_deadline"]
    # finish before the deadline, usage/[DONE] after it: qualifies
    assert metrics.request_metrics(r, slo, rule="text", deadline_s=15.6)["qualifies"] is True


def test_pooled_gaps_are_over_successes_only():
    ok = rec("ok", "c", 0.0, 0.0, [ev(0.1, n_tokens=1), ev(0.2, n_tokens=1)], 2, t_finish=0.2)
    bad = rec("bad", "c", 0.0, 0.0, [ev(0.1, n_tokens=1), ev(0.9, n_tokens=1), ev(1.9, n_tokens=1)],
              None, status="connection_error")
    s = metrics.summarize([ok, bad], {"c": {"ttft_s": 9, "tpot_s": 9}}, window_s=1, drain_s=1, n_gpu=1)
    assert s["content_gap_pooled"]["n"] == 1 and s["content_gap_pooled"]["max"] == approx(0.1)
    assert s["max_gap_per_request"]["n"] == 1


# ----------------------------------- successes-only labelling (P2-3)


def test_distributions_are_labelled_successful_only_with_censored_counts():
    records, sched = _summary_fixture()
    records.append(rec("rc", "x", 7.0, 7.0, [ev(7.2, n_tokens=1)], None, status="cancelled_by_client"))
    records.append(rec("rt", "y", 8.0, 8.0, [], None, status="client_timeout"))
    sched += [{"request_id": "rc", "class": "x"}, {"request_id": "rt", "class": "y"}]
    s = metrics.summarize(records, SLO, window_s=T, drain_s=D, n_gpu=1, schedule_rows=sched)
    want = {"unfinished_at_drain": 1, "cancelled_by_client": 1, "client_timeout": 1}
    for key in ("ttft_arrival", "ttft_dispatch", "tpot", "content_gap_pooled",
                "max_gap_per_request", "first_to_second_event_delay"):
        assert s[key]["population"] == "successful requests only", key
        assert s[key]["censored"] == want, key
        assert s[key]["other_failed_excluded"] == 2, key  # http_error, invalid_zero_tokens
        assert s[key]["missing_record_excluded"] == 1, key
    assert s["by_class"]["x"]["ttft"]["censored"] == {
        "unfinished_at_drain": 1, "cancelled_by_client": 1, "client_timeout": 0}
    assert s["by_class"]["y"]["tpot"]["censored"]["client_timeout"] == 1
    assert s["by_class"]["y"]["tpot"]["population"] == "successful requests only"
