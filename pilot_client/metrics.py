"""Frozen metric definitions from pilot-plan.md, "Measurement contract".

Quoted from the contract (Execution-2026-10-30/pilot-plan.md):

  "TTFT_i = f_i - a_i, including generator lag. Also retain dispatch-based
   f_i - s_i to reconcile native benchmark output."
  "For n_i >= 2, TPOT_i = (l_i - f_i)/(n_i - 1), a per-request mean. It is not
   a token-gap percentile. For a successful one-token completion, TPOT is
   undefined and its TPOT condition is vacuously satisfied; TTFT must still
   pass. Treat zero-token completions as invalid."
  "A successful eligible request qualifies only if both frozen class
   thresholds pass. ... G = sum_i 1[success_i and TTFT_i <= T_c(i) and
   TPOT_i <= P_c(i)] / (T_arrival + T_drain) ... Requests unfinished at the
   drain deadline fail."
  "Report first-to-next-content delay ..., plus per-request maximum and pooled
   p95/p99 content-chunk arrival gaps. SSE chunks can contain multiple tokens."
  "do not reconstruct individual arrival times by uniform spacing."

Inputs are the per-request records written by pilot_client.loadgen. All
times are seconds on the single client clock relative to the run origin.

No per-token timestamp is ever derived here: gaps are differences between
arrival times of consecutive content ARRIVALS, nothing finer. Content events
completed by the same network read (same ``read`` index, or the same ``t``
when a record has no read index) are one arrival: their gap is not observed,
so it is not reported as 0.0 ("Do not fabricate intra-chunk token timestamps
or insert zero gaps", experiment-review.md "Metric specification"). The raw
per-event data stay in the records; the number of merged events is reported.

content_rule (README decision 13; default "token" pending user confirmation;
see interface/client-api.md sections 8 and 10):
  "token"  content-bearing = event on which the server reported >= 1 token.
           n for TPOT is the authoritative n_out (final usage), exactly as in
           the contract. Needs per-event counts (run requests
           continuous_usage_stats); otherwise the request is not evaluable.
  "text"   content-bearing = event with non-empty generated text. At the pin
           the stop token is counted in usage but never detokenized, so a
           natural-EOS reply ends with a token-bearing empty-text event after
           l. Under this rule n for TPOT counts only the tokens of the events
           from the first content event up to and including the event at l,
           so numerator and denominator cover the same span. Without
           per-event counts that is only possible when no token-capable
           event lies outside [f, l]; otherwise not evaluable.

Drain rule: a success qualifies only if max(l, t_finish) <= T + D, where
t_finish is the arrival of the event carrying finish_reason. The trailing
usage chunk and [DONE] do not count (pilot-plan "Requests unfinished at the
drain deadline fail"; experiment-review "Use the last content arrival, not a
later usage or DONE message").

Distributions (TTFT, TPOT, gaps) are over successful requests only; each one
carries the counts of requests censored out of it (unfinished at the drain,
cancelled, timed out) so the survivorship is visible.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from . import TERMINAL_STATUSES

CONTENT_RULES = ("text", "token")
DEFAULT_CONTENT_RULE = "token"
CHOICE_KINDS = ("content", "role_only", "empty")
CENSORED_STATUSES = ("unfinished_at_drain", "cancelled_by_client", "client_timeout")
SUCCESS_ONLY = "successful requests only"
PERCENTILE_METHOD = "linear interpolation between closest ranks (numpy default)"


def percentile(values: Iterable[float], q: float) -> float | None:
    """q in [0, 100]. Linear interpolation: position (n-1)*q/100."""
    xs = sorted(values)
    n = len(xs)
    if n == 0:
        return None
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    pos = (n - 1) * q / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def dist(values: Iterable[float]) -> dict:
    xs = list(values)
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "n": len(xs),
        "mean": sum(xs) / len(xs),
        "p50": percentile(xs, 50),
        "p95": percentile(xs, 95),
        "p99": percentile(xs, 99),
        "max": max(xs),
    }


def load_slo(obj: dict) -> dict[str, dict[str, float]]:
    """SLO file: {"classes": {"<class>": {"ttft_s": x, "tpot_s": y}}}."""
    classes = obj.get("classes")
    if not isinstance(classes, dict) or not classes:
        raise ValueError('SLO file must contain a non-empty "classes" object')
    out = {}
    for name, v in classes.items():
        try:
            t, p = float(v["ttft_s"]), float(v["tpot_s"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"SLO class {name!r} needs numeric ttft_s and tpot_s") from e
        if not (t > 0 and p > 0):
            raise ValueError(f"SLO class {name!r}: thresholds must be positive")
        out[name] = {"ttft_s": t, "tpot_s": p}
    return out


def content_events(record: dict, rule: str = DEFAULT_CONTENT_RULE) -> list[dict] | None:
    """Content-bearing events in arrival order, or None when the rule cannot
    be evaluated for this record ("token" rule without per-event counts).

    Role-only, empty and usage-only events are never content under "text".
    """
    if rule not in CONTENT_RULES:
        raise ValueError(f"content_rule must be one of {CONTENT_RULES}")
    evs = [e for e in record.get("events", []) if e.get("kind") in CHOICE_KINDS]
    if rule == "text":
        return [e for e in evs if e["kind"] == "content"]
    # The chat role-only chunk is built before any generated token and never
    # carries token ids (chat_completion/serving.py:537-589), so it needs no count.
    if any(e.get("n_tokens") is None for e in evs if e["kind"] != "role_only"):
        return None
    return [e for e in evs if (e.get("n_tokens") or 0) > 0]


def content_arrivals(evs: list[dict]) -> list[dict]:
    """Merge consecutive content events completed by one network read.

    Key: the event's ``read`` index when present, else its time ``t``.
    Returns [{"t", "n_tokens" (sum, or None if any is None), "n_events"}].
    """
    out: list[dict] = []
    prev_key: Any = object()
    for e in evs:
        key = ("read", e["read"]) if e.get("read") is not None else ("t", e["t"])
        k = e.get("n_tokens")
        if out and key == prev_key:
            a = out[-1]
            a["n_events"] += 1
            a["n_tokens"] = None if (a["n_tokens"] is None or k is None) else a["n_tokens"] + k
        else:
            out.append({"t": e["t"], "n_tokens": k, "n_events": 1})
        prev_key = key
    return out


def _tpot_count(record: dict, evs: list[dict], rule: str) -> tuple[int | None, str]:
    """Token count n used in (l - f)/(n - 1), and where it came from."""
    n = record.get("n_out")
    if rule == "token":
        return n, "n_out"
    choice = [e for e in record.get("events", []) if e.get("kind") in CHOICE_KINDS]
    i_f = next(i for i, e in enumerate(choice) if e is evs[0])
    i_l = next(i for i, e in enumerate(choice) if e is evs[-1])
    span = choice[i_f : i_l + 1]
    if all(e.get("n_tokens") is not None for e in span):
        return sum(e["n_tokens"] for e in span), "events_first_to_last_content"
    outside = [e for e in choice[:i_f] + choice[i_l + 1 :] if e.get("kind") != "role_only"]
    if not outside:
        return n, "n_out"
    return None, "unknown"


def request_metrics(
    record: dict,
    slo: dict[str, dict[str, float]] | None = None,
    rule: str = DEFAULT_CONTENT_RULE,
    deadline_s: float | None = None,
) -> dict:
    """Per-request values and the qualification verdict.

    deadline_s is T_arrival + T_drain; a success whose last content or finish
    arrival is later than that does not qualify.
    """
    status = record.get("status")
    if status not in TERMINAL_STATUSES:
        raise ValueError(f"record {record.get('request_id')}: status {status!r} not in the closed set")
    a, s = record.get("a"), record.get("s")
    n = record.get("n_out")
    out: dict[str, Any] = {
        "request_id": record.get("request_id"),
        "class": record.get("class"),
        "status": status,
        "success": status == "success",
        "n": n,
        "n_tpot": None,
        "n_tpot_source": None,
        "lag": None if a is None or s is None else s - a,
        "f": None,
        "l": None,
        "ttft": None,
        "ttft_dispatch": None,
        "tpot": None,
        "tpot_defined": False,
        "n_content_events": 0,
        "n_content_arrivals": 0,
        "same_read_merged_events": 0,
        "gaps": [],
        "gap_later_tokens": [],
        "max_gap": None,
        "first_to_second_event_delay": None,
        "tokens_in_first_event": None,
        "tokens_in_first_arrival": None,
        "evaluable": True,
        "qualifies": False,
        "fail_reasons": [],
    }
    evs = content_events(record, rule)
    if evs is None:
        out["evaluable"] = False
        evs = []
    if evs:
        f, l = evs[0]["t"], evs[-1]["t"]
        out["f"], out["l"] = f, l
        out["n_content_events"] = len(evs)
        if a is not None:
            out["ttft"] = f - a
        if s is not None:
            out["ttft_dispatch"] = f - s
        arr = content_arrivals(evs)
        times = [x["t"] for x in arr]
        out["n_content_arrivals"] = len(arr)
        out["same_read_merged_events"] = len(evs) - len(arr)
        gaps = [t1 - t0 for t0, t1 in zip(times, times[1:])]
        out["gaps"] = gaps
        out["gap_later_tokens"] = [x["n_tokens"] for x in arr[1:]]
        if gaps:
            out["max_gap"] = max(gaps)
            out["first_to_second_event_delay"] = gaps[0]
        out["tokens_in_first_event"] = evs[0].get("n_tokens")
        out["tokens_in_first_arrival"] = arr[0]["n_tokens"]
        n_tpot, src = _tpot_count(record, evs, rule)
        out["n_tpot"], out["n_tpot_source"] = n_tpot, src
        if src == "unknown":
            out["evaluable"] = False
        if isinstance(n_tpot, int) and n_tpot >= 2:
            out["tpot"] = (l - f) / (n_tpot - 1)
            out["tpot_defined"] = True

    reasons: list[str] = out["fail_reasons"]
    if status != "success":
        reasons.append(f"status:{status}")
    elif n is None:
        reasons.append("token_count_missing")
    elif n <= 0:
        reasons.append("zero_tokens")
    elif not out["evaluable"]:
        reasons.append("not_evaluable_under_rule")
    elif out["f"] is None:
        reasons.append("no_content_event")
    else:
        # completion time for the drain rule: the finish event, not usage/[DONE]
        end = out["l"]
        if record.get("t_finish") is not None:
            end = max(end, record["t_finish"])
        if deadline_s is not None and end > deadline_s:
            reasons.append("after_drain_deadline")
        if slo is not None:
            cls = record.get("class")
            if cls not in slo:
                raise KeyError(f"no SLO for class {cls!r} (request {record.get('request_id')})")
            if out["ttft"] is None or out["ttft"] > slo[cls]["ttft_s"]:
                reasons.append("ttft")
            # one-token success: TPOT undefined, condition vacuously satisfied
            if out["tpot_defined"] and out["tpot"] > slo[cls]["tpot_s"]:
                reasons.append("tpot")
    out["qualifies"] = (not reasons) and slo is not None
    return out


def native_style_times(record: dict) -> dict:
    """What the pinned native benchmark parser would compute from the same
    events, for reconciliation only (never used for qualification).

    Native rule: every SSE data message with non-empty ``choices`` counts,
    including the chat role-only chunk and an empty finish chunk; origin is
    dispatch. vllm/benchmarks/lib/endpoint_request_func.py:258-287 and
    :433-462; TPOT at vllm/benchmarks/serve.py:625-631.
    """
    s = record.get("s")
    ts = [e["t"] for e in record.get("events", []) if e.get("kind") in CHOICE_KINDS]
    n = record.get("n_out")
    if not ts or s is None:
        return {"success": False, "ttft": None, "latency": None, "itl": [], "tpot": None}
    ttft = ts[0] - s
    latency = ts[-1] - s
    tpot = (latency - ttft) / (n - 1) if isinstance(n, int) and n > 1 else 0.0
    return {
        "success": True,
        "ttft": ttft,
        "latency": latency,
        "itl": [t1 - t0 for t0, t1 in zip(ts, ts[1:])],
        "tpot": tpot,
    }


def summarize(
    records: list[dict],
    slo: dict[str, dict[str, float]],
    *,
    window_s: float,
    drain_s: float,
    n_gpu: int,
    rule: str = DEFAULT_CONTENT_RULE,
    schedule_rows: list[dict] | None = None,
) -> dict:
    """Run-level summary. G = qualified / (T_arrival + T_drain)."""
    if window_s <= 0 or drain_s < 0:
        raise ValueError("window_s must be > 0 and drain_s >= 0")
    if n_gpu < 1:
        raise ValueError("n_gpu must be >= 1")
    denom = window_s + drain_s
    by_id: dict[str, dict] = {}
    for r in records:
        if r["request_id"] in by_id:
            raise ValueError(f"duplicate record for request {r['request_id']!r}")
        by_id[r["request_id"]] = r

    # Every scheduled request is in the accounting. A scheduled request with
    # no record (never launched) fails and is counted as missing_record.
    if schedule_rows is not None:
        sched_ids = [r["request_id"] for r in schedule_rows]
        extra = set(by_id) - set(sched_ids)
        if extra:
            raise ValueError(f"records not in the schedule: {sorted(extra)[:5]}")
        sched_class = {r["request_id"]: r["class"] for r in schedule_rows}
    else:
        sched_ids = list(by_id)
        sched_class = {rid: by_id[rid].get("class") for rid in sched_ids}
    n_sched = len(sched_ids)
    missing = [rid for rid in sched_ids if rid not in by_id]

    per = [request_metrics(by_id[rid], slo, rule, deadline_s=denom) for rid in sched_ids if rid in by_id]
    status_counts = {st: 0 for st in TERMINAL_STATUSES}
    for m in per:
        status_counts[m["status"]] += 1
    status_counts["missing_record"] = len(missing)

    succ = [m for m in per if m["success"]]
    qual = [m for m in per if m["qualifies"]]
    fail_reason_counts: dict[str, int] = {}
    for m in per:
        for fr in m["fail_reasons"]:
            fail_reason_counts[fr] = fail_reason_counts.get(fr, 0) + 1
    if missing:
        fail_reason_counts["missing_record"] = len(missing)

    def censoring(ms: list[dict]) -> dict:
        """Who is NOT in a successes-only distribution, and why."""
        c = {st: sum(1 for m in ms if m["status"] == st) for st in CENSORED_STATUSES}
        other = sum(1 for m in ms if not m["success"] and m["status"] not in CENSORED_STATUSES)
        return {"population": SUCCESS_ONLY, "censored": c, "other_failed_excluded": other}

    def sdist(values: Iterable[float], ms: list[dict]) -> dict:
        return dict(dist(values), **censoring(ms))

    cens_all = censoring(per)
    cens_all["missing_record_excluded"] = len(missing)
    pooled_gaps = [g for m in succ for g in m["gaps"]]
    by_chunk: dict[str, list[float]] = {}
    for m in succ:
        for g, k in zip(m["gaps"], m["gap_later_tokens"]):
            by_chunk.setdefault("unknown" if k is None else str(k), []).append(g)

    classes = sorted({c for c in sched_class.values() if c is not None} | set(slo))
    by_class: dict[str, dict] = {}
    for c in classes:
        ids = [rid for rid in sched_ids if sched_class[rid] == c]
        ms = [m for m in per if m["class"] == c]
        q = [m for m in ms if m["qualifies"]]
        sc = [m for m in ms if m["success"]]
        by_class[c] = {
            "slo": slo.get(c),
            "n_scheduled": len(ids),
            "n_success": len(sc),
            "n_qualified": len(q),
            "qualification_fraction": (len(q) / len(ids)) if ids else None,
            "ttft": sdist((m["ttft"] for m in sc if m["ttft"] is not None), ms),
            "tpot": sdist((m["tpot"] for m in sc if m["tpot_defined"]), ms),
            "fail_ttft": sum(1 for m in ms if "ttft" in m["fail_reasons"]),
            "fail_tpot": sum(1 for m in ms if "tpot" in m["fail_reasons"]),
        }

    # Supplementary statistic with its own denominator; never the contract G.
    ends = [by_id[m["request_id"]].get("t_end") for m in succ]
    ends = [e for e in ends if e is not None]
    starts = [r.get("s") for r in records if r.get("s") is not None]
    alt = {"label": "qualified / (last successful completion - first dispatch); NOT the contract G"}
    if ends and starts and max(ends) > min(starts):
        d = max(ends) - min(starts)
        alt.update({"denominator_s": d, "rate": len(qual) / d})
    else:
        alt.update({"denominator_s": None, "rate": None})

    first_tok = [m["tokens_in_first_event"] for m in succ if m["f"] is not None]
    g = len(qual) / denom
    return {
        "content_rule": rule,
        "percentile_method": PERCENTILE_METHOD,
        "gap_label": "content-chunk arrival gaps between network arrivals of SSE "
        "content events (events completed by one read merged); not token gaps",
        "window_s": window_s,
        "drain_s": drain_s,
        "denominator_s": denom,
        "n_gpu": n_gpu,
        "n_scheduled": n_sched,
        "n_records": len(records),
        "offered_rate": n_sched / window_s,
        "status_counts": status_counts,
        "n_success": len(succ),
        "n_qualified": len(qual),
        "qualification_fraction": (len(qual) / n_sched) if n_sched else None,
        "G": g,
        "G_per_gpu": g / n_gpu,
        "zero_token_count": status_counts["invalid_zero_tokens"],
        "one_token_count": sum(1 for m in succ if m["n"] == 1),
        "success_without_content_event": sum(
            1 for m in succ if "no_content_event" in m["fail_reasons"]
        ),
        "token_count_missing": sum(1 for m in succ if "token_count_missing" in m["fail_reasons"]),
        "not_evaluable_under_rule": sum(
            1 for m in succ if "not_evaluable_under_rule" in m["fail_reasons"]
        ),
        "fail_reason_counts": dict(sorted(fail_reason_counts.items())),
        "lag": dist(m["lag"] for m in per if m["lag"] is not None),
        "distribution_population": cens_all,
        "ttft_arrival": dict(
            dist(m["ttft"] for m in succ if m["ttft"] is not None), **cens_all
        ),
        "ttft_dispatch": dict(
            dist(m["ttft_dispatch"] for m in succ if m["ttft_dispatch"] is not None), **cens_all
        ),
        "tpot": dict(dist(m["tpot"] for m in succ if m["tpot_defined"]), **cens_all),
        "content_gap_pooled": dict(
            {
                "pooled_over": SUCCESS_ONLY,
                "n": len(pooled_gaps),
                "p95": percentile(pooled_gaps, 95),
                "p99": percentile(pooled_gaps, 99),
                "max": max(pooled_gaps) if pooled_gaps else None,
            },
            **cens_all,
        ),
        "same_read_coalescing": {
            "label": "content events completed by one network read, merged into one "
            "arrival for gap statistics (their gap is unobserved, not 0.0); raw "
            "events are kept in the records",
            "population": SUCCESS_ONLY,
            "merged_events": sum(m["same_read_merged_events"] for m in succ),
            "requests_affected": sum(1 for m in succ if m["same_read_merged_events"] > 0),
            "content_events": sum(m["n_content_events"] for m in succ),
            "content_arrivals": sum(m["n_content_arrivals"] for m in succ),
        },
        "max_gap_per_request": dict(
            dist(m["max_gap"] for m in succ if m["max_gap"] is not None), **cens_all
        ),
        "first_to_second_event_delay": dict(
            dist(
                m["first_to_second_event_delay"]
                for m in succ
                if m["first_to_second_event_delay"] is not None
            ),
            label="first-to-second content ARRIVAL delay (same-read events merged)",
            **cens_all,
        ),
        "first_event_multi_token": sum(1 for k in first_tok if k is not None and k >= 2),
        "first_event_token_count_unknown": sum(1 for k in first_tok if k is None),
        "first_arrival_multi_token": sum(
            1 for m in succ
            if m["f"] is not None and m["tokens_in_first_arrival"] is not None
            and m["tokens_in_first_arrival"] >= 2
        ),
        "gaps_by_later_chunk_tokens": {
            k: {"n": len(v), "p95": percentile(v, 95), "max": max(v)}
            for k, v in sorted(by_chunk.items())
        },
        "by_class": by_class,
        "alt_last_completion": alt,
    }
