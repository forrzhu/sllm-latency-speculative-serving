"""Open-loop replay, closed-loop smoke and cancellation runs over an
OpenAI-compatible streaming endpoint.

Event shapes follow interface/client-api.md (pinned vLLM v0.32.0 source).
Status: tested locally against tools/mock_server.py; untested until GPU.

One client clock: asyncio's ``loop.time()`` (``time.monotonic``). Every
timestamp in a record is seconds on that clock relative to the run origin t0.

Per request the record keeps
    a   scheduled arrival            s   actual dispatch (just before the POST)
    lag = s - a                      events[]  every SSE data message with its
                                               arrival time
    first_content_t / last_content_t under the "text" rule
    first_token_event_t / last_token_event_t under the "token" rule
    n_out  authoritative output-token count (final usage if present)
    status one of pilot_client.TERMINAL_STATUSES

The arrival time of an SSE message is the time the network read that
completed it returned. Messages completed by the same read share a time and
a read index (``events[].read``); metrics.py merges them into one arrival
for gap statistics instead of reporting a fabricated 0.0 gap. Per-token
times are never synthesised.

Records can be streamed to a sink (``on_record``) as each request reaches a
terminal state, so an interrupted run keeps what it had (see RecordSink).
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import aiohttp

from . import TERMINAL_STATUSES, __version__
from .util import canonical_json, write_bytes_atomic, write_json

NORMAL_FINISH_EXCLUDED = ("error", "abort")
ERROR_TEXT_LIMIT = 4000
TIME_DIGITS = 6


# --------------------------------------------------------------------------
# SSE parsing and event classification (pure functions, unit-tested)
# --------------------------------------------------------------------------


class SSEParser:
    """Incremental SSE splitter.

    feed(bytes) returns a list of (kind, payload): kind is "data" or
    "comment". Comment lines start with ":" (the pinned server's keep-alive is
    ``: keep-alive``, vllm/entrypoints/serve/utils/sse_keep_alive.py:18).
    """

    def __init__(self) -> None:
        self._buf = b""

    def feed(self, data: bytes) -> list[tuple[str, str]]:
        # normalise on the whole buffer so a CRLF split across reads is handled
        self._buf = (self._buf + data).replace(b"\r\n", b"\n")
        out: list[tuple[str, str]] = []
        while True:
            i = self._buf.find(b"\n\n")
            if i < 0:
                break
            block, self._buf = self._buf[:i], self._buf[i + 2 :]
            out.extend(self._parse_block(block))
        return out

    def flush(self) -> list[tuple[str, str]]:
        block, self._buf = self._buf, b""
        return self._parse_block(block) if block.strip() else []

    @staticmethod
    def _parse_block(block: bytes) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        data_lines: list[str] = []
        for raw in block.split(b"\n"):
            line = raw.decode("utf-8", errors="replace")
            if not line:
                continue
            if line.startswith(":"):
                out.append(("comment", line[1:].strip()))
            elif line.startswith("data:"):
                v = line[5:]
                data_lines.append(v[1:] if v.startswith(" ") else v)
            # other SSE fields (event:, id:, retry:) are not used by the server
        if data_lines:
            out.append(("data", "\n".join(data_lines)))
        return out


class MalformedEvent(ValueError):
    """A JSON SSE payload whose ``choices`` is not the documented shape."""


def classify_payload(payload: str) -> dict:
    """Classify one SSE data payload. No timing here.

    kind:
      content     choices[0] carries non-empty generated text
      role_only   chat delta with a role, no text, no token ids
      empty       choices present, no text (may carry token_ids/finish_reason)
      usage_only  no choices, usage present (final usage chunk)
      error       {"error": {...}}
      done        [DONE]
      other       parsed JSON of none of the above
      unparsed    not JSON

    Raises MalformedEvent when ``choices`` / ``choices[0]`` / ``delta`` has
    the wrong JSON type; do_request turns that into a failed request.
    """
    if payload.strip() == "[DONE]":
        return {"kind": "done"}
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return {"kind": "unparsed"}
    if not isinstance(obj, dict):
        return {"kind": "other"}
    ev: dict[str, Any] = {}
    if obj.get("id") is not None:
        ev["server_id"] = obj["id"]
    if obj.get("error"):
        ev["kind"] = "error"
        ev["error"] = obj["error"]
        return ev
    usage = obj.get("usage")
    if isinstance(usage, dict):
        ev["usage"] = usage
    if obj.get("metrics") is not None:
        ev["server_metrics"] = obj["metrics"]
    if obj.get("prompt_token_ids") is not None:
        ev["prompt_token_ids"] = obj["prompt_token_ids"]
    choices = obj.get("choices")
    if choices is not None and not isinstance(choices, list):
        raise MalformedEvent(f"choices is {type(choices).__name__}, not a list")
    if choices:
        ch = choices[0] or {}
        if not isinstance(ch, dict):
            raise MalformedEvent(f"choices[0] is {type(ch).__name__}, not an object")
        role = None
        if "delta" in ch:
            delta = ch.get("delta") or {}
            if not isinstance(delta, dict):
                raise MalformedEvent(f"delta is {type(delta).__name__}, not an object")
            content = delta.get("content") or ""
            reasoning = delta.get("reasoning") or ""
            role = delta.get("role")
        else:
            content = ch.get("text") or ""
            reasoning = ""
        token_ids = ch.get("token_ids")
        if ch.get("prompt_token_ids") is not None:
            ev["prompt_token_ids"] = ch["prompt_token_ids"]
        ev["text"] = content
        if reasoning:
            ev["reasoning"] = reasoning
        ev["text_len"] = len(content) + len(reasoning)
        if isinstance(token_ids, list):
            ev["token_ids"] = token_ids
        if ch.get("finish_reason") is not None:
            ev["finish_reason"] = ch["finish_reason"]
        if ch.get("stop_reason") is not None:
            ev["stop_reason"] = ch["stop_reason"]
        if ev["text_len"] > 0:
            ev["kind"] = "content"
        elif role is not None and not token_ids:
            ev["kind"] = "role_only"
        else:
            ev["kind"] = "empty"
        return ev
    ev["kind"] = "usage_only" if "usage" in ev else "other"
    return ev


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


@dataclass
class RunConfig:
    base_url: str
    api: str = "completions"  # "completions" | "chat"
    model: str | None = None
    run_id: str = "run"
    payload_template: dict = field(default_factory=dict)
    prompt_as: str = "token_ids"  # "token_ids" | "text" (completions only)
    chat_template_kwargs: dict | None = None  # chat only
    return_token_ids: bool = False
    continuous_usage: bool = True
    send_request_id: bool = True
    save_raw_events: bool = True
    request_timeout_s: float | None = None
    connect_timeout_s: float = 10.0
    extra_headers: dict = field(default_factory=dict)
    start_delay_s: float = 0.2

    def endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        if self.api == "completions":
            return base + "/v1/completions"
        if self.api == "chat":
            return base + "/v1/chat/completions"
        raise ValueError(f"api must be 'completions' or 'chat', got {self.api!r}")

    def id_prefix(self) -> str:
        return "cmpl-" if self.api == "completions" else "chatcmpl-"


def client_request_id(cfg: RunConfig, request_id: str) -> str:
    return f"{cfg.run_id}-{request_id}"


def build_payload(cfg: RunConfig, row: dict, prompt: dict) -> dict:
    """Request body. Everything sent is explicit; nothing relies on defaults."""
    p = dict(cfg.payload_template)
    if cfg.model is not None:
        p["model"] = cfg.model
    p["stream"] = True
    so: dict[str, Any] = {"include_usage": True}
    if cfg.continuous_usage:
        so["continuous_usage_stats"] = True
    p["stream_options"] = so
    if cfg.return_token_ids:
        p["return_token_ids"] = True
    if cfg.api == "completions":
        if cfg.prompt_as == "token_ids":
            p["prompt"] = prompt["prompt_token_ids"]
        elif cfg.prompt_as == "text":
            if "prompt_text" not in prompt:
                raise ValueError(
                    f"prompt {prompt.get('prompt_id')} has no prompt_text; it was "
                    "rendered through the chat template. Use prompt_as='token_ids'."
                )
            p["prompt"] = prompt["prompt_text"]
        else:
            raise ValueError("prompt_as must be 'token_ids' or 'text'")
        p["max_tokens"] = int(row["max_tokens"])
    else:
        if "messages" not in prompt:
            raise ValueError(f"prompt {prompt.get('prompt_id')} has no messages")
        p["messages"] = prompt["messages"]
        p["max_completion_tokens"] = int(row["max_tokens"])
        if cfg.chat_template_kwargs is not None:
            p["chat_template_kwargs"] = cfg.chat_template_kwargs
    if cfg.send_request_id:
        p["request_id"] = client_request_id(cfg, row["request_id"])
    return p


def build_headers(cfg: RunConfig, row: dict) -> dict:
    h = {"Content-Type": "application/json"}
    h.update(cfg.extra_headers)
    if cfg.send_request_id:
        h["X-Request-Id"] = client_request_id(cfg, row["request_id"])
    return h


# --------------------------------------------------------------------------
# One request
# --------------------------------------------------------------------------


def _r(t: float | None) -> float | None:
    return None if t is None else round(t, TIME_DIGITS)


def _new_record(cfg: RunConfig, row: dict, prompt: dict, mode: str) -> dict:
    return {
        "request_id": row["request_id"],
        "client_request_id": client_request_id(cfg, row["request_id"]),
        "index": row.get("index"),
        "class": row.get("class"),
        "prompt_id": row.get("prompt_id"),
        "mode": mode,
        "phase": row.get("phase"),
        "run_id": cfg.run_id,
        "max_tokens_requested": row.get("max_tokens"),
        "prompt_tokens_expected": prompt.get("achieved_tokens"),
        "a": None,
        "s": None,
        "lag": None,
        "http_status": None,
        "t_headers": None,
        "events": [],
        "n_comments": 0,
        "first_content_t": None,
        "last_content_t": None,
        "n_content_events": 0,
        "first_token_event_t": None,
        "last_token_event_t": None,
        "n_token_events": 0,
        "per_event_token_counts": None,
        "n_out": None,
        "n_out_source": None,
        "token_count_mismatch": None,
        "prompt_tokens": None,
        "prompt_tokens_match": None,
        "usage": None,
        "finish_reason": None,
        "stop_reason": None,
        "t_finish": None,
        "t_done": None,
        "t_cancel": None,
        "t_end": None,
        "tail_cut_at_drain": False,
        "status": None,
        "error_kind": None,
        "error_code": None,
        "error_text": None,
        "output_text": "",
        "output_reasoning": "",
        "output_token_ids": None,
        "server_id": None,
        "server_id_matches_client": None,
        "server_metrics": None,
    }


class _StreamState:
    """Accumulates one response stream into a record."""

    def __init__(self, rec: dict, cfg: RunConfig) -> None:
        self.rec = rec
        self.cfg = cfg
        self.cum_usage_tokens: int | None = None  # last cumulative completion_tokens
        self.saw_continuous_usage = False
        self.final_usage: dict | None = None
        self.token_ids: list[int] = []
        self.choice_events = 0
        self.choice_events_with_ids = 0
        self.choice_events_with_count = 0
        self.error_event: dict | None = None

    def on_message(self, t: float, kind: str, payload: str, read: int | None = None) -> None:
        rec = self.rec
        if kind == "comment":
            rec["n_comments"] += 1
            return
        ev = classify_payload(payload)
        ev["t"] = _r(t)
        if read is not None:
            ev["read"] = read  # index of the network read that completed it
        k = ev["kind"]
        if "server_id" in ev and rec["server_id"] is None:
            rec["server_id"] = ev["server_id"]
        if "server_metrics" in ev:
            rec["server_metrics"] = ev.pop("server_metrics")
        if "prompt_token_ids" in ev:
            # large and already known to the client; keep only its length
            ev["n_prompt_token_ids"] = len(ev.pop("prompt_token_ids"))
        if k == "done":
            rec["t_done"] = _r(t)
        elif k == "error":
            self.error_event = ev["error"] if isinstance(ev["error"], dict) else {
                "message": str(ev["error"])
            }
        elif k in ("content", "role_only", "empty"):
            self.choice_events += 1
            n_tokens: int | None = None
            source: str | None = None
            usage = ev.get("usage")
            if "token_ids" in ev:
                n_tokens = len(ev["token_ids"])
                source = "token_ids"
                self.token_ids.extend(ev["token_ids"])
                self.choice_events_with_ids += 1
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                self.saw_continuous_usage = True
                cum = usage["completion_tokens"]
                prev = self.cum_usage_tokens or 0
                if n_tokens is None:
                    n_tokens = cum - prev
                    source = "continuous_usage"
                self.cum_usage_tokens = cum
            ev["n_tokens"] = n_tokens
            ev["n_tokens_source"] = source
            if n_tokens is not None:
                self.choice_events_with_count += 1
            if k == "content":
                rec["output_text"] += ev.get("text", "")
                rec["output_reasoning"] += ev.get("reasoning", "")
                if rec["first_content_t"] is None:
                    rec["first_content_t"] = _r(t)
                rec["last_content_t"] = _r(t)
                rec["n_content_events"] += 1
            if n_tokens is not None and n_tokens > 0:
                if rec["first_token_event_t"] is None:
                    rec["first_token_event_t"] = _r(t)
                rec["last_token_event_t"] = _r(t)
                rec["n_token_events"] += 1
            if "finish_reason" in ev:
                rec["finish_reason"] = ev["finish_reason"]
                rec["stop_reason"] = ev.get("stop_reason")
                rec["t_finish"] = _r(t)
        elif k == "usage_only":
            self.final_usage = ev["usage"]
        # The text itself is kept once, in output_text / raw; events keep lengths.
        ev.pop("text", None)
        if "reasoning" in ev:
            ev["reasoning_len"] = len(ev.pop("reasoning"))
        if self.cfg.save_raw_events:
            ev["raw"] = payload
        rec["events"].append(ev)

    def finalize(self, cancelled: bool) -> None:
        """Set n_out and the terminal status after a stream that ended
        without a client-side exception."""
        rec = self.rec
        rec["per_event_token_counts"] = (
            self.choice_events > 0 and self.choice_events_with_count == self.choice_events
        )
        if self.choice_events and self.choice_events_with_ids == self.choice_events:
            rec["output_token_ids"] = self.token_ids
        # authoritative count
        if self.final_usage is not None and isinstance(
            self.final_usage.get("completion_tokens"), int
        ):
            rec["usage"] = self.final_usage
            rec["n_out"] = self.final_usage["completion_tokens"]
            rec["n_out_source"] = "final_usage"
            rec["prompt_tokens"] = self.final_usage.get("prompt_tokens")
        elif self.saw_continuous_usage and self.cum_usage_tokens is not None:
            rec["n_out"] = self.cum_usage_tokens
            rec["n_out_source"] = "continuous_usage"
        elif rec["output_token_ids"] is not None:
            rec["n_out"] = len(self.token_ids)
            rec["n_out_source"] = "token_ids"
        checks = []
        if rec["n_out"] is not None:
            if rec["output_token_ids"] is not None:
                checks.append(len(self.token_ids) == rec["n_out"])
            if self.saw_continuous_usage and self.cum_usage_tokens is not None:
                checks.append(self.cum_usage_tokens == rec["n_out"])
        rec["token_count_mismatch"] = (not all(checks)) if checks else None
        if rec["prompt_tokens"] is not None and rec["prompt_tokens_expected"] is not None:
            rec["prompt_tokens_match"] = rec["prompt_tokens"] == rec["prompt_tokens_expected"]
        if rec["server_id"] is not None and self.cfg.send_request_id:
            rec["server_id_matches_client"] = (
                rec["server_id"] == self.cfg.id_prefix() + rec["client_request_id"]
            )

        if cancelled:
            rec["status"] = "cancelled_by_client"
            return
        if self.error_event is not None:
            rec["status"] = "http_error"
            rec["error_kind"] = "sse_error_event"
            rec["error_code"] = self.error_event.get("code")
            rec["error_text"] = canonical_json(self.error_event)[:ERROR_TEXT_LIMIT]
            return
        fr = rec["finish_reason"]
        if fr is None and rec["n_out_source"] == "final_usage" and rec["n_out"] == 0:
            # Pinned server: an output with no text and no token ids is not
            # streamed while no token has been sent (completion/serving.py:373-379,
            # chat_completion/serving.py:656-662), so a zero-token completion
            # arrives as usage(completion_tokens=0) then [DONE], with no finish chunk.
            rec["status"] = "invalid_zero_tokens"
            rec["error_kind"] = "usage_zero_tokens"
            return
        if fr is None:
            rec["status"] = "connection_error"
            rec["error_kind"] = "stream_incomplete"
            rec["error_text"] = "stream ended without a finish_reason"
            return
        if fr == "error":
            rec["status"] = "http_error"
            rec["error_kind"] = "finish_reason_error"
            rec["error_text"] = "finish_reason=error"
            return
        if fr == "abort":
            rec["status"] = "connection_error"
            rec["error_kind"] = "finish_reason_abort"
            rec["error_text"] = "finish_reason=abort"
            return
        if rec["n_out"] == 0:
            rec["status"] = "invalid_zero_tokens"
            rec["error_kind"] = "usage_zero_tokens"
            return
        if rec["n_out"] is None and rec["n_content_events"] == 0:
            rec["status"] = "invalid_zero_tokens"
            rec["error_kind"] = "no_tokens_observed"
            return
        rec["status"] = "success"


async def do_request(
    session: aiohttp.ClientSession,
    cfg: RunConfig,
    row: dict,
    prompt: dict,
    *,
    t0: float,
    scheduled_abs: float | None,
    drain_deadline_abs: float | None,
    mode: str,
    cancel_after: int | None = None,
    body: bytes | None = None,
    on_record: Any = None,
) -> dict:
    """Send one request and return its record. Never raises for request-level
    failures; they become terminal statuses. Any unexpected client-side
    exception (e.g. a malformed SSE payload) fails this request only, as
    connection_error with the exception text.

    on_record(rec), if given, is called once with the final record, also when
    the task is cancelled from outside (run interrupted, e.g. Ctrl-C); the
    record is then connection_error / client_interrupted and the
    cancellation is re-raised."""
    loop = asyncio.get_running_loop()
    rec = _new_record(cfg, row, prompt, mode)
    state = _StreamState(rec, cfg)
    if body is None:
        body = json.dumps(build_payload(cfg, row, prompt)).encode("utf-8")
    headers = build_headers(cfg, row)
    parser = SSEParser()
    cancelled = False
    stream_ended = False
    drain_cm = asyncio.timeout_at(drain_deadline_abs)
    req_cm = asyncio.timeout(cfg.request_timeout_s)
    n_reads = 0
    s_abs = loop.time()
    rec["s"] = _r(s_abs - t0)
    rec["a"] = _r((scheduled_abs if scheduled_abs is not None else s_abs) - t0)
    rec["lag"] = _r(rec["s"] - rec["a"])
    try:
        async with drain_cm:
            async with req_cm:
                async with session.post(cfg.endpoint(), data=body, headers=headers) as resp:
                    rec["http_status"] = resp.status
                    rec["t_headers"] = _r(loop.time() - t0)
                    if resp.status != 200:
                        text = await resp.text(errors="replace")
                        rec["status"] = "http_error"
                        rec["error_kind"] = "http_status"
                        rec["error_text"] = text[:ERROR_TEXT_LIMIT]
                        try:
                            err = json.loads(text).get("error")
                            if isinstance(err, dict):
                                rec["error_code"] = err.get("code")
                        except (json.JSONDecodeError, AttributeError):
                            pass
                    elif cancel_after is not None and cancel_after <= 0:
                        cancelled = True
                        rec["t_cancel"] = _r(loop.time() - t0)
                        resp.close()
                    else:
                        async for chunk in resp.content.iter_any():
                            t = loop.time() - t0
                            n_reads += 1
                            for kind, payload in parser.feed(chunk):
                                state.on_message(t, kind, payload, n_reads)
                            if (
                                cancel_after is not None
                                and rec["n_content_events"] >= cancel_after
                            ):
                                cancelled = True
                                rec["t_cancel"] = _r(loop.time() - t0)
                                resp.close()
                                break
                        if not cancelled:
                            t = loop.time() - t0
                            n_reads += 1
                            for kind, payload in parser.flush():
                                state.on_message(t, kind, payload, n_reads)
                        stream_ended = True
        if rec["status"] is None:
            state.finalize(cancelled)
    except TimeoutError as e:
        if drain_cm.expired() and rec["finish_reason"] is not None:
            # The finish event (t_finish) arrived before T + D; only the
            # trailing usage chunk and/or [DONE] were cut. Completion is
            # decided by t_finish, so this is finalized like a whole stream;
            # n_out then comes from continuous usage / token ids if present.
            rec["tail_cut_at_drain"] = True
            state.finalize(False)
        else:
            if drain_cm.expired():
                rec["status"] = "unfinished_at_drain"
                rec["error_kind"] = "drain_deadline"
            elif req_cm.expired():
                rec["status"] = "client_timeout"
                rec["error_kind"] = "request_timeout"
            else:
                rec["status"] = "connection_error"
                rec["error_kind"] = type(e).__name__
            rec["error_text"] = (str(e) or type(e).__name__)[:ERROR_TEXT_LIMIT]
    except (aiohttp.ClientError, ConnectionError, OSError) as e:
        if cancelled:
            state.finalize(True)
        else:
            rec["status"] = "connection_error"
            rec["error_kind"] = type(e).__name__
            rec["error_text"] = (str(e) or type(e).__name__)[:ERROR_TEXT_LIMIT]
    except asyncio.CancelledError:
        # cancelled from outside (run interrupted): keep the partial record
        rec["status"] = "connection_error"
        rec["error_kind"] = "client_interrupted"
        rec["error_text"] = "run interrupted while this request was in flight"
        _close_record(rec, state, stream_ended, loop.time() - t0)
        if on_record is not None:
            on_record(rec)
        raise
    except Exception as e:  # noqa: BLE001 - one bad stream must not end the run
        rec["status"] = "connection_error"
        rec["error_kind"] = (
            "malformed_sse_event" if isinstance(e, MalformedEvent) else "client_exception"
        )
        rec["error_text"] = f"{type(e).__name__}: {e}"[:ERROR_TEXT_LIMIT]
    _close_record(rec, state, stream_ended, loop.time() - t0)
    if on_record is not None:
        on_record(rec)
    return rec


def _close_record(rec: dict, state: "_StreamState", stream_ended: bool, t_end: float) -> None:
    rec["stream_ended"] = stream_ended
    rec["t_end"] = _r(t_end)
    if rec["status"] not in TERMINAL_STATUSES:
        raise AssertionError(f"non-terminal status {rec['status']!r}")
    if rec["status"] != "success":
        _fill_partial_counts(rec, state)


def _fill_partial_counts(rec: dict, state: _StreamState) -> None:
    """For failed requests keep whatever counts were observed, labelled
    "partial_*" so they are never mistaken for a completed output length."""
    if rec["status"] != "invalid_zero_tokens" and rec["n_out_source"] in (
        "continuous_usage",
        "token_ids",
    ):
        rec["n_out_source"] = "partial_" + rec["n_out_source"]
    if rec["n_out"] is None:
        if state.saw_continuous_usage and state.cum_usage_tokens is not None:
            rec["n_out"] = state.cum_usage_tokens
            rec["n_out_source"] = "partial_continuous_usage"
        elif state.choice_events and state.choice_events_with_ids == state.choice_events:
            rec["n_out"] = len(state.token_ids)
            rec["n_out_source"] = "partial_token_ids"
    if rec["output_token_ids"] is None and state.choice_events and (
        state.choice_events_with_ids == state.choice_events
    ):
        rec["output_token_ids"] = state.token_ids
    if rec["per_event_token_counts"] is None:
        rec["per_event_token_counts"] = (
            state.choice_events > 0
            and state.choice_events_with_count == state.choice_events
        )


# --------------------------------------------------------------------------
# Runners
# --------------------------------------------------------------------------


class LoopLagMonitor:
    """Client self-check: how late does the event loop wake a periodic sleeper?

    Every arrival timestamp is taken when the loop resumes the reading
    coroutine, so a busy loop (many concurrent streams, large JSON bodies)
    delays timestamps by up to this lag. The summary goes into the run
    manifest; a large value means the client, not the server, is the
    bottleneck and the latencies of that run are inflated.
    """

    def __init__(self, interval_s: float = 0.01) -> None:
        self.interval_s = interval_s
        self.samples: list[float] = []
        self._task: asyncio.Task | None = None

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            t = loop.time()
            await asyncio.sleep(self.interval_s)
            self.samples.append(loop.time() - t - self.interval_s)

    async def __aenter__(self) -> "LoopLagMonitor":
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    def summary(self) -> dict:
        xs = sorted(self.samples)
        n = len(xs)
        if not n:
            return {"interval_s": self.interval_s, "n": 0, "mean": None, "p99": None, "max": None}
        return {
            "interval_s": self.interval_s,
            "n": n,
            "mean": round(sum(xs) / n, TIME_DIGITS),
            "p99": round(xs[min(n - 1, int(0.99 * (n - 1) + 0.5))], TIME_DIGITS),
            "max": round(xs[-1], TIME_DIGITS),
        }


def _session(cfg: RunConfig) -> aiohttp.ClientSession:
    # limit=0: no client-side connection cap, so an open-loop dispatch is
    # never queued behind outstanding responses.
    connector = aiohttp.TCPConnector(limit=0, limit_per_host=0)
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=cfg.connect_timeout_s)
    return aiohttp.ClientSession(connector=connector, timeout=timeout)


def _prompt_for(row: dict, prompts: dict[str, dict]) -> dict:
    try:
        return prompts[row["prompt_id"]]
    except KeyError:
        raise ValueError(f"schedule refers to unknown prompt_id {row['prompt_id']!r}") from None


def _versions() -> dict:
    def v(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "python": sys.version,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "pilot_client": __version__,
        "aiohttp": v("aiohttp"),
        "multidict": v("multidict"),
        "yarl": v("yarl"),
    }


def _clock_pair() -> tuple[float, float]:
    """(loop.time(), time.time()) read back to back, so a wall time can be
    attached to the run origin when t0 is chosen, not when the run ends."""
    return asyncio.get_running_loop().time(), time.time()


def _manifest(cfg: RunConfig, mode: str, start_wall_time: float, extra: dict) -> dict:
    """start_wall_time: time.time() of the run origin t0, computed at t0."""
    ci = time.get_clock_info("monotonic")
    m = {
        "mode": mode,
        "config": asdict(cfg),
        "endpoint": cfg.endpoint(),
        "start_wall_time": start_wall_time,
        "start_wall_time_iso": time.strftime(
            "%Y-%m-%dT%H:%M:%S%z", time.localtime(start_wall_time)
        ),
        "clock": {
            "name": "asyncio loop.time() == time.monotonic()",
            "implementation": ci.implementation,
            "resolution": ci.resolution,
            "monotonic": ci.monotonic,
        },
        "versions": _versions(),
        "argv": list(sys.argv),
        "terminal_statuses": list(TERMINAL_STATUSES),
        "tested": "locally against tools/mock_server.py only unless the endpoint "
        "above is a real server; this file does not prove which it was",
    }
    m.update(extra)
    return m


def _status_counts(records: list[dict]) -> dict:
    out = {s: 0 for s in TERMINAL_STATUSES}
    for r in records:
        out[r["status"]] += 1
    return out


async def _gather_or_cancel(tasks: list[asyncio.Task]) -> list:
    """gather(); if this coroutine is cancelled (run interrupted), cancel and
    await the outstanding tasks so each one hands its partial record to the
    sink before the session closes."""
    try:
        return list(await asyncio.gather(*tasks)) if tasks else []
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def run_open_loop(
    cfg: RunConfig,
    rows: list[dict],
    prompts: dict[str, dict],
    *,
    window_s: float,
    drain_s: float,
    schedule_sha256: str | None = None,
    cancel_after: dict[str, int] | None = None,
    on_record: Any = None,
) -> tuple[list[dict], dict]:
    """Replay a schedule open-loop.

    Each request is dispatched at t0 + arrival_s whatever is outstanding.
    At t0 + window_s + drain_s every outstanding request is closed and
    recorded as unfinished_at_drain, unless its finish event had already
    arrived (then only the usage chunk / [DONE] were cut; see do_request).
    on_record is called with each record as it reaches a terminal state.
    """
    if window_s <= 0 or drain_s < 0:
        raise ValueError("window_s must be > 0 and drain_s >= 0")
    for r in rows:
        if not (0 <= r["arrival_s"] < window_s):
            raise ValueError(
                f"request {r['request_id']} arrival {r['arrival_s']} is outside "
                f"the arrival window [0, {window_s})"
            )
    # Serialise every body before the clock starts so dispatch does no work.
    bodies = [
        json.dumps(build_payload(cfg, r, _prompt_for(r, prompts))).encode("utf-8")
        for r in rows
    ]
    cancel_after = cancel_after or {}
    loop = asyncio.get_running_loop()
    async with _session(cfg) as session, LoopLagMonitor() as lag_monitor:
        loop_now, wall_now = _clock_pair()
        t0 = loop_now + cfg.start_delay_s
        start_wall = wall_now + cfg.start_delay_s
        deadline = t0 + window_s + drain_s
        tasks: list[asyncio.Task] = []
        try:
            for r, body in zip(rows, bodies):
                target = t0 + r["arrival_s"]
                delay = target - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                tasks.append(
                    asyncio.create_task(
                        do_request(
                            session,
                            cfg,
                            r,
                            prompts[r["prompt_id"]],
                            t0=t0,
                            scheduled_abs=target,
                            drain_deadline_abs=deadline,
                            mode="open_loop",
                            cancel_after=cancel_after.get(r["request_id"]),
                            body=body,
                            on_record=on_record,
                        )
                    )
                )
        except BaseException:
            # interrupted while still dispatching: close the started requests
            # so each hands its partial record to the sink, then re-raise
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        records = await _gather_or_cancel(tasks)
        # The goodput denominator is the fixed T + D whether or not every
        # request reached a terminal state earlier than that.
        t_all_done = loop.time() - t0
    manifest = _manifest(
        cfg,
        "open_loop",
        start_wall,
        {
            "window_s": window_s,
            "drain_s": drain_s,
            "schedule_sha256": schedule_sha256,
            "n_scheduled": len(rows),
            "n_records": len(records),
            "status_counts": _status_counts(records),
            "max_lag_s": max((r["lag"] for r in records), default=None),
            "t_all_requests_terminal_s": round(t_all_done, TIME_DIGITS),
            "goodput_denominator_s": window_s + drain_s,
            "event_loop_lag": lag_monitor.summary(),
        },
    )
    return records, manifest


async def run_closed_loop(
    cfg: RunConfig,
    rows: list[dict],
    prompts: dict[str, dict],
    *,
    concurrency: int = 1,
    cancel_after: dict[str, int] | None = None,
    mode: str = "closed_loop",
    fail_fast: bool = False,
    on_record: Any = None,
) -> tuple[list[dict], dict]:
    """Smoke mode: at most `concurrency` requests outstanding; the next one
    is sent when a slot frees. Scheduled arrival is defined as the dispatch
    time (a == s), so lag is 0 by construction and says nothing.

    fail_fast: after the first request whose terminal status is not
    "success", dispatch nothing more. Requests already in flight (at most
    concurrency - 1) run to their own terminal state and are recorded; the
    rows never dispatched have no record and are counted in the manifest as
    n_not_dispatched."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    cancel_after = cancel_after or {}
    loop = asyncio.get_running_loop()
    sem = asyncio.Semaphore(concurrency)
    stop = asyncio.Event()
    first_failure: dict | None = None
    async with _session(cfg) as session, LoopLagMonitor() as lag_monitor:
        t0, start_wall = _clock_pair()

        async def one(r: dict) -> dict | None:
            nonlocal first_failure
            async with sem:
                if stop.is_set():
                    return None
                rec = await do_request(
                    session,
                    cfg,
                    r,
                    _prompt_for(r, prompts),
                    t0=t0,
                    scheduled_abs=None,
                    drain_deadline_abs=None,
                    mode=mode,
                    cancel_after=cancel_after.get(r["request_id"]),
                    on_record=on_record,
                )
                if fail_fast and rec["status"] != "success" and not stop.is_set():
                    stop.set()
                    first_failure = {
                        "request_id": rec["request_id"],
                        "status": rec["status"],
                        "error_kind": rec["error_kind"],
                    }
                return rec

        tasks = [asyncio.create_task(one(r)) for r in rows]
        results = await _gather_or_cancel(tasks)
        records = [x for x in results if x is not None]
        t_end = loop.time() - t0
    extra: dict[str, Any] = {
        "concurrency": concurrency,
        "n_requests": len(rows),
        "n_records": len(records),
        "status_counts": _status_counts(records),
        "elapsed_s": round(t_end, TIME_DIGITS),
        "event_loop_lag": lag_monitor.summary(),
        "fail_fast": fail_fast,
    }
    if fail_fast:
        extra.update(
            {
                "stopped_early": len(records) < len(rows),
                "first_failure": first_failure,
                "n_not_dispatched": len(rows) - len(records),
                "not_dispatched_request_ids": [
                    r["request_id"] for r, x in zip(rows, results) if x is None
                ],
            }
        )
    manifest = _manifest(cfg, mode, start_wall, extra)
    return records, manifest


async def run_cancel_test(
    cfg: RunConfig,
    rows: list[dict],
    prompts: dict[str, dict],
    *,
    cancel_after_events: int,
    cancel_request_ids: list[str] | None = None,
    settle_s: float = 1.0,
    concurrency: int = 1,
    on_record: Any = None,
) -> tuple[list[dict], dict]:
    """Phase "cancel": send rows, aborting the chosen ones after k content
    events. Phase "after_cancel": after settle_s, send every row again without
    cancellation (request ids suffixed "-again"). The second phase shows the
    server still answers the same prompts; it does not by itself show that
    blocks were reclaimed -- that needs server-side counters."""
    chosen = set(cancel_request_ids) if cancel_request_ids is not None else {
        r["request_id"] for r in rows
    }
    unknown = chosen - {r["request_id"] for r in rows}
    if unknown:
        raise ValueError(f"cancel ids not in the request list: {sorted(unknown)}")
    phase1 = [dict(r, phase="cancel") for r in rows]
    rec1, man1 = await run_closed_loop(
        cfg,
        phase1,
        prompts,
        concurrency=concurrency,
        cancel_after={rid: cancel_after_events for rid in chosen},
        mode="cancel_test",
        on_record=on_record,
    )
    await asyncio.sleep(settle_s)
    phase2 = [
        dict(r, phase="after_cancel", request_id=r["request_id"] + "-again") for r in rows
    ]
    rec2, man2 = await run_closed_loop(
        cfg, phase2, prompts, concurrency=concurrency, mode="cancel_test", on_record=on_record
    )
    manifest = dict(man1)
    manifest.update(
        {
            "mode": "cancel_test",
            "cancel_after_events": cancel_after_events,
            "cancel_request_ids": sorted(chosen),
            "settle_s": settle_s,
            "phase_cancel_status_counts": man1["status_counts"],
            "phase_after_cancel_status_counts": man2["status_counts"],
            "n_records": len(rec1) + len(rec2),
        }
    )
    manifest.pop("status_counts", None)
    return rec1 + rec2, manifest


class RecordSink:
    """Append-only JSONL written while a run is in progress, one flushed line
    per record as each request reaches a terminal state (completion order).

    The path is ``<prefix>.partial.jsonl``: it is not the final records file,
    so nothing reads an interrupted run as a complete one. After a run that
    returns normally, write_run writes ``<prefix>.jsonl`` (input order) and
    the manifest, and the partial file is removed. If the run is interrupted
    the partial file stays and holds every record that reached a terminal
    state, plus in-flight requests as connection_error / client_interrupted.
    """

    def __init__(self, out_prefix: str) -> None:
        self.path = out_prefix + ".partial.jsonl"
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, exist_ok=True)
        self._f = open(self.path, "w", encoding="ascii")
        self.n = 0

    def __call__(self, rec: dict) -> None:
        self._f.write(canonical_json(rec) + "\n")
        self._f.flush()
        self.n += 1

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def discard(self) -> None:
        self.close()
        with contextlib.suppress(FileNotFoundError):
            os.remove(self.path)


def write_run(out_prefix: str, records: list[dict], manifest: dict) -> dict:
    """Write <prefix>.jsonl and <prefix>.manifest.json."""
    data = "".join(canonical_json(r) + "\n" for r in records).encode("ascii")
    write_bytes_atomic(out_prefix + ".jsonl", data)
    write_json(out_prefix + ".manifest.json", manifest)
    return {"records": out_prefix + ".jsonl", "manifest": out_prefix + ".manifest.json"}
