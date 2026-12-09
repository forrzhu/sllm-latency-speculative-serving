#!/usr/bin/env python3
"""aiohttp mock of the OpenAI-compatible endpoints the pilot client uses.

LOCAL TESTING ONLY. This is not vLLM. It has no model, tokenizer, chat
template, sampler, scheduler or KV transfer. It exists so the measurement
client can be exercised on a machine with no GPU.

Event shapes follow interface/client-api.md, which cites the pinned vLLM
v0.32.0 source (commit 5df63a7203cdb9328d824a27b682e77c7b9928be):
  completions chunk          vllm/entrypoints/openai/completion/serving.py:404-443
  completions usage chunk    vllm/entrypoints/openai/completion/serving.py:480-492
  chat role-only first chunk vllm/entrypoints/openai/chat_completion/serving.py:537-589
  chat content/finish chunk  vllm/entrypoints/openai/chat_completion/serving.py:752-830
  chat usage chunk           vllm/entrypoints/openai/chat_completion/serving.py:841-893
  in-stream error + [DONE]   vllm/entrypoints/openai/completion/serving.py:497-503
  HTTP error body            vllm/entrypoints/serve/engine/protocol.py:79-87
  request id from header     vllm/entrypoints/serve/engine/serving.py:132-142
  /tokenize, /detokenize     vllm/entrypoints/serve/tokenize/protocol.py:20-180
  keep-alive comment         vllm/entrypoints/serve/utils/sse_keep_alive.py:18
  natural EOS                the stop token is counted (completion/serving.py:401,
                             :446) but not detokenized (vllm/v1/engine/detokenizer.py:107-127,
                             called with stop_terminated at vllm/v1/engine/output_processor.py:768-769),
                             so with one token per chunk it arrives as an empty-text
                             finish chunk carrying the EOS id
  zero tokens                no finish chunk: an output with no text and no ids is not
                             streamed before any token (completion/serving.py:373-379,
                             chat_completion/serving.py:656-662); usage(0) then [DONE]

Per-request behaviour can be overridden with a body field "mock" (the real
request models ignore unknown fields) or with MockConfig.overrides_by_request_id.

Standalone:  python tools/mock_server.py --port 8100 --ttfc 0.2 --inter-chunk 0.02
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import uuid
import zlib
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web

CHAT_PREFIX = [11, 12, 13]
CHAT_SUFFIX = [14, 15]
CHAT_SUFFIX_NO_THINK = [14, 15, 16, 17]
RAW_BOS = [1]
TTFT_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)


@dataclass
class MockConfig:
    ttfc_s: float = 0.05  # request receipt -> first generated chunk
    inter_chunk_s: float = 0.01  # between generated chunks
    tokens_per_chunk: Any = 1  # int, or list cycled per chunk (multi-token chunks)
    role_first: bool = True  # chat: send the role-only first event
    role_delay_s: float | None = None  # None: together with the first chunk
    force_usage: bool = False  # like --enable-force-include-usage
    keep_alive_s: float = 0.0  # >0: ": keep-alive" comments while idle
    model: str = "mock-model"
    max_model_len: int = 8192
    content_type: str = "text/event-stream"
    empty_text_finish_chunk: bool = False  # whole last chunk has empty text (any finish)
    # finish_reason "stop" (natural EOS): the last token is the stop token and
    # contributes no text, as at the pin. True restores the old, unrealistic
    # shape in which the EOS token has visible text.
    stop_token_text: bool = False
    overrides_by_request_id: dict = field(default_factory=dict)  # suffix match


# ------------------------------------------------------------------ tokenizer


def word_pieces(text: str) -> list[str]:
    out: list[str] = []
    for w in re.findall(r"\S+", text):
        out.extend(w[i : i + 5] for i in range(0, len(w), 5))
    return out


def piece_id(piece: str) -> int:
    return 100 + zlib.crc32(piece.encode("utf-8")) % 50000


def tokenize_text(text: str) -> list[int]:
    return [piece_id(p) for p in word_pieces(text)]


def tokenize_chat(messages: list[dict], chat_template_kwargs: dict | None) -> list[int]:
    content = "\n".join(
        m.get("content", "") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
        for m in messages
    )
    suffix = (
        CHAT_SUFFIX_NO_THINK
        if (chat_template_kwargs or {}).get("enable_thinking") is False
        else CHAT_SUFFIX
    )
    return CHAT_PREFIX + tokenize_text(content) + suffix


def gen_token_ids(seed_obj: Any, n: int, diverge_at: int | None) -> list[int]:
    base = zlib.crc32(json.dumps(seed_obj, sort_keys=True).encode("utf-8")) % 1000
    out = []
    for i in range(n):
        tid = 1000 + (base * 7 + i * 13) % 5000
        if diverge_at is not None and i >= diverge_at:
            tid += 1
        out.append(tid)
    return out


def token_text(tid: int) -> str:
    return f" w{tid}"


# --------------------------------------------------------------------- server


def _error_body(message: str, code: int, err_type: str = "BadRequestError") -> dict:
    return {"error": {"message": message, "type": err_type, "param": None, "code": code}}


class Stats:
    def __init__(self) -> None:
        self.received: list[dict] = []
        self.completed: list[str] = []
        self.aborted: list[str] = []
        self.prompt_tokens = 0
        self.generation_tokens = 0
        self.success_by_reason: dict[str, int] = {}
        self.ttft_obs: list[float] = []
        self.running = 0
        self.tokenize_calls = 0

    def as_dict(self) -> dict:
        return {
            "received": self.received,
            "completed": self.completed,
            "aborted": self.aborted,
            "prompt_tokens": self.prompt_tokens,
            "generation_tokens": self.generation_tokens,
            "success_by_reason": self.success_by_reason,
            "running": self.running,
            "tokenize_calls": self.tokenize_calls,
        }


CONFIG_KEY = web.AppKey("config", MockConfig)
STATS_KEY = web.AppKey("stats", Stats)


def _settings(cfg: MockConfig, body: dict, rid: str) -> dict:
    s: dict[str, Any] = {
        "ttfc_s": cfg.ttfc_s,
        "inter_chunk_s": cfg.inter_chunk_s,
        "tokens_per_chunk": cfg.tokens_per_chunk,
        "role_first": cfg.role_first,
        "role_delay_s": cfg.role_delay_s,
        "keep_alive_s": cfg.keep_alive_s,
        "empty_text_finish_chunk": cfg.empty_text_finish_chunk,
        "stop_token_text": cfg.stop_token_text,
        "n_tokens": None,
        "diverge_at": None,
        "finish_reason": None,
        "error": None,
        "hang": None,
        "suppress_usage": False,  # behave like a server that never reports usage
    }
    for suffix, ov in cfg.overrides_by_request_id.items():
        if rid.endswith(suffix):
            s.update(ov)
    if isinstance(body.get("mock"), dict):
        s.update(body["mock"])
    return s


def _chunk_sizes(pattern: Any, n: int) -> list[int]:
    pat = [int(pattern)] if isinstance(pattern, int) else [int(x) for x in pattern]
    if not pat or any(x < 1 for x in pat):
        raise ValueError("tokens_per_chunk must be a positive int or a list of them")
    sizes, i = [], 0
    while sum(sizes) < n:
        sizes.append(min(pat[i % len(pat)], n - sum(sizes)))
        i += 1
    return sizes


async def _generate(request: web.Request, is_chat: bool) -> web.StreamResponse:
    cfg: MockConfig = request.app[CONFIG_KEY]
    stats: Stats = request.app[STATS_KEY]
    t_recv = time.monotonic()
    if request.content_type != "application/json":
        return web.json_response(
            _error_body("Unsupported Media Type: Only 'application/json' is allowed", 400),
            status=400,
        )
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return web.json_response(_error_body("invalid JSON", 400), status=400)

    base_id = request.headers.get("X-Request-Id") or body.get("request_id") or uuid.uuid4().hex
    rid = ("chatcmpl-" if is_chat else "cmpl-") + base_id
    s = _settings(cfg, body, base_id)
    stats.received.append({"id": rid, "path": request.path, "t": t_recv})

    err = s["error"] or {}
    if err.get("kind") == "http":
        code = int(err.get("status", 500))
        return web.json_response(
            _error_body(err.get("message", "injected error"), code, "InternalServerError"),
            status=code,
        )

    # prompt accounting
    if is_chat:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return web.json_response(_error_body("messages required", 400), status=400)
        prompt_ids = tokenize_chat(messages, body.get("chat_template_kwargs"))
        seed_obj: Any = messages
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or 16
    else:
        prompt = body.get("prompt")
        if isinstance(prompt, list) and prompt and all(isinstance(x, int) for x in prompt):
            prompt_ids = list(prompt)
        elif isinstance(prompt, str) and prompt:
            prompt_ids = RAW_BOS + tokenize_text(prompt)
        else:
            return web.json_response(
                _error_body("Either prompt or prompt_embeds must be provided and non-empty.", 400),
                status=400,
            )
        seed_obj = prompt_ids
        max_tokens = body.get("max_tokens") or 16
    if len(prompt_ids) > cfg.max_model_len:
        return web.json_response(
            _error_body("This model's maximum context length is exceeded", 400), status=400
        )
    if not body.get("stream"):
        return web.json_response(_error_body("mock supports stream=true only", 400), status=400)
    if body.get("stream_options") and not body.get("stream"):
        return web.json_response(_error_body("Stream options can only be defined when `stream=True`.", 400), status=400)

    so = body.get("stream_options") or {}
    include_usage = bool(so.get("include_usage")) or cfg.force_usage
    continuous = (include_usage and bool(so.get("continuous_usage_stats"))) or cfg.force_usage
    if s["suppress_usage"]:
        include_usage = continuous = False
    return_ids = bool(body.get("return_token_ids"))

    zero = err.get("kind") == "zero_tokens"
    n_tokens = 0 if zero else int(s["n_tokens"] if s["n_tokens"] is not None else max_tokens)
    n_tokens = max(0, min(n_tokens, int(max_tokens), cfg.max_model_len - len(prompt_ids)))
    out_ids = gen_token_ids(seed_obj, n_tokens, s["diverge_at"])
    sizes = _chunk_sizes(s["tokens_per_chunk"], n_tokens) if n_tokens else []
    finish_reason = s["finish_reason"] or ("length" if n_tokens >= int(max_tokens) else "stop")
    created = int(time.time())
    model = body.get("model") or cfg.model
    n_prompt = len(prompt_ids)

    resp = web.StreamResponse(status=200, headers={"Content-Type": cfg.content_type})
    await resp.prepare(request)
    stats.running += 1
    sent_tokens = 0
    sent_chunks = 0
    last_write = time.monotonic()

    async def send(obj: dict | str) -> None:
        nonlocal last_write
        payload = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
        await resp.write(f"data: {payload}\n\n".encode("utf-8"))
        last_write = time.monotonic()

    def client_gone() -> bool:
        tr = request.transport
        return tr is None or tr.is_closing()

    async def wait_until(target: float) -> None:
        """Sleep until target in short slices so a client disconnect is
        noticed promptly; emit keep-alive comments while idle if enabled."""
        nonlocal last_write
        ka = float(s["keep_alive_s"] or 0)
        while True:
            now = time.monotonic()
            if now >= target:
                return
            if client_gone():
                raise ConnectionResetError("client disconnected while waiting")
            nxt = target
            if ka > 0 and last_write + ka < target:
                nxt = last_write + ka
                if now >= nxt:
                    await resp.write(b": keep-alive\n\n")
                    last_write = time.monotonic()
                    continue
            await asyncio.sleep(min(nxt - now, 0.02))

    async def hang() -> None:
        """Send nothing more; return only when the client goes away."""
        while not client_gone():
            await asyncio.sleep(0.02)
        raise ConnectionResetError("client disconnected during hang")

    def usage_obj(completion: int) -> dict:
        return {
            "prompt_tokens": n_prompt,
            "total_tokens": n_prompt + completion,
            "completion_tokens": completion,
        }

    def chunk(text: str, ids: list[int], finish: str | None, first: bool) -> dict:
        if is_chat:
            choice: dict[str, Any] = {
                "index": 0,
                "delta": {"content": text},
                "logprobs": None,
                "finish_reason": finish,
                "token_ids": ids if return_ids else None,
            }
            if finish is not None:
                choice["stop_reason"] = None
            obj: dict[str, Any] = {
                "id": rid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [choice],
            }
        else:
            obj = {
                "id": rid,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "text": text,
                        "logprobs": None,
                        "finish_reason": finish,
                        "stop_reason": None,
                        "prompt_token_ids": prompt_ids if (return_ids and first) else None,
                        "token_ids": ids if return_ids else None,
                    }
                ],
            }
        return obj

    try:
        t_first = t_recv + float(s["ttfc_s"])
        if is_chat and s["role_first"]:
            role_at = t_recv + float(s["role_delay_s"]) if s["role_delay_s"] is not None else t_first
            await wait_until(role_at)
            role_chunk: dict[str, Any] = {
                "id": rid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "logprobs": None,
                        "finish_reason": None,
                    }
                ],
                "prompt_token_ids": prompt_ids if return_ids else None,
                "prompt_text": None,
            }
            if continuous:
                role_chunk["usage"] = usage_obj(0)
            await send(role_chunk)

        if zero:
            # pinned shape: the empty finish output is suppressed while no
            # token has been sent; only usage(0) (if requested) and [DONE] follow
            await wait_until(t_first)
            finish_reason = "stop"
        else:
            pos = 0
            malformed_sent = False
            for ci, size in enumerate(sizes):
                if s["hang"] is not None and sent_chunks >= int(s["hang"].get("after_chunks", 0)):
                    await hang()
                if err.get("kind") == "stream" and sent_chunks >= int(err.get("after_chunks", 0)):
                    await send(_error_body("Internal server error", 500, "InternalServerError"))
                    await send("[DONE]")
                    stats.aborted.append(rid)
                    return resp
                if (
                    err.get("kind") == "malformed"
                    and sent_chunks == int(err.get("after_chunks", 0))
                    and not malformed_sent
                ):
                    # a JSON payload of the wrong shape (not something the pin emits)
                    malformed_sent = True
                    await send(err.get("payload", '{"choices":["x"]}'))
                if err.get("kind") == "truncate" and sent_chunks >= int(err.get("after_chunks", 0)):
                    # end the HTTP response cleanly, with no finish chunk, usage or [DONE]
                    stats.aborted.append(rid)
                    await resp.write_eof()
                    return resp
                if err.get("kind") == "disconnect" and sent_chunks >= int(err.get("after_chunks", 0)):
                    stats.aborted.append(rid)
                    if request.transport is not None:
                        request.transport.abort()
                    return resp
                await wait_until(t_first + ci * float(s["inter_chunk_s"]))
                ids = out_ids[pos : pos + size]
                pos += size
                last = pos >= n_tokens
                text_ids = ids
                if last and finish_reason == "stop" and not s["stop_token_text"]:
                    text_ids = ids[:-1]  # the stop token is not detokenized
                text = "".join(token_text(t) for t in text_ids)
                if last and s["empty_text_finish_chunk"]:
                    text = ""
                c = chunk(text, ids, finish_reason if last else None, ci == 0)
                sent_tokens += size
                if continuous:
                    c["usage"] = usage_obj(sent_tokens)
                await send(c)
                sent_chunks += 1
                if ci == 0:
                    stats.ttft_obs.append(time.monotonic() - t_recv)
            if s["hang"] is not None and sent_chunks >= int(s["hang"].get("after_chunks", 0)):
                await hang()

        if include_usage:
            await send(
                {
                    "id": rid,
                    "object": "chat.completion.chunk" if is_chat else "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [],
                    "usage": usage_obj(sent_tokens),
                }
            )
        await send("[DONE]")
        await resp.write_eof()
        stats.completed.append(rid)
        stats.prompt_tokens += n_prompt
        stats.generation_tokens += sent_tokens
        stats.success_by_reason[finish_reason] = stats.success_by_reason.get(finish_reason, 0) + 1
    except ConnectionError:
        # client went away (cancellation, drain or timeout on the client side)
        stats.aborted.append(rid)
    except asyncio.CancelledError:
        stats.aborted.append(rid)
        raise
    finally:
        stats.running -= 1
    return resp


async def handle_completions(request: web.Request) -> web.StreamResponse:
    return await _generate(request, is_chat=False)


async def handle_chat(request: web.Request) -> web.StreamResponse:
    return await _generate(request, is_chat=True)


async def handle_tokenize(request: web.Request) -> web.Response:
    cfg: MockConfig = request.app[CONFIG_KEY]
    request.app[STATS_KEY].tokenize_calls += 1
    body = await request.json()
    if "messages" in body:
        toks = tokenize_chat(body["messages"], body.get("chat_template_kwargs"))
    elif isinstance(body.get("prompt"), str):
        toks = (RAW_BOS if body.get("add_special_tokens", True) else []) + tokenize_text(
            body["prompt"]
        )
    else:
        return web.json_response(_error_body("prompt or messages required", 400), status=400)
    out = {
        "count": len(toks),
        "max_model_len": cfg.max_model_len,
        "tokens": toks,
        "token_strs": None,
    }
    return web.json_response(out)


async def handle_detokenize(request: web.Request) -> web.Response:
    body = await request.json()
    toks = body.get("tokens")
    if not isinstance(toks, list):
        return web.json_response(_error_body("tokens required", 400), status=400)
    return web.json_response({"prompt": "".join(token_text(t) for t in toks)})


def render_metrics(cfg: MockConfig, stats: Stats) -> str:
    lab = f'engine="0",model_name="{cfg.model}"'
    lines = [
        "# HELP vllm:prompt_tokens_total Number of prefill tokens processed.",
        "# TYPE vllm:prompt_tokens_total counter",
        f"vllm:prompt_tokens_total{{{lab}}} {float(stats.prompt_tokens)}",
        "# HELP vllm:generation_tokens_total Number of generation tokens processed.",
        "# TYPE vllm:generation_tokens_total counter",
        f"vllm:generation_tokens_total{{{lab}}} {float(stats.generation_tokens)}",
        "# HELP vllm:request_success_total Count of successfully processed requests.",
        "# TYPE vllm:request_success_total counter",
    ]
    for reason in ("stop", "length", "abort", "error", "repetition"):
        v = float(stats.success_by_reason.get(reason, 0))
        lines.append(f'vllm:request_success_total{{{lab},finished_reason="{reason}"}} {v}')
    lines += [
        "# HELP vllm:num_requests_running Number of requests in model execution batches.",
        "# TYPE vllm:num_requests_running gauge",
        f"vllm:num_requests_running{{{lab}}} {float(stats.running)}",
        "# HELP vllm:time_to_first_token_seconds Histogram of time to first token in seconds.",
        "# TYPE vllm:time_to_first_token_seconds histogram",
    ]
    for b in TTFT_BUCKETS:
        c = sum(1 for x in stats.ttft_obs if x <= b)
        lines.append(f'vllm:time_to_first_token_seconds_bucket{{{lab},le="{b}"}} {float(c)}')
    lines.append(
        f'vllm:time_to_first_token_seconds_bucket{{{lab},le="+Inf"}} {float(len(stats.ttft_obs))}'
    )
    lines.append(f"vllm:time_to_first_token_seconds_count{{{lab}}} {float(len(stats.ttft_obs))}")
    lines.append(f"vllm:time_to_first_token_seconds_sum{{{lab}}} {sum(stats.ttft_obs)!r}")
    return "\n".join(lines) + "\n"


async def handle_metrics(request: web.Request) -> web.Response:
    text = render_metrics(request.app[CONFIG_KEY], request.app[STATS_KEY])
    return web.Response(text=text, content_type="text/plain", charset="utf-8")


async def handle_stats(request: web.Request) -> web.Response:
    return web.json_response(request.app[STATS_KEY].as_dict())


async def handle_health(request: web.Request) -> web.Response:
    return web.Response(status=200)


async def handle_models(request: web.Request) -> web.Response:
    cfg: MockConfig = request.app[CONFIG_KEY]
    return web.json_response(
        {
            "object": "list",
            "data": [
                {"id": cfg.model, "object": "model", "owned_by": "mock", "max_model_len": cfg.max_model_len}
            ],
        }
    )


def create_app(config: MockConfig | None = None) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app[CONFIG_KEY] = config or MockConfig()
    app[STATS_KEY] = Stats()
    app.router.add_post("/v1/completions", handle_completions)
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_post("/tokenize", handle_tokenize)
    app.router.add_post("/detokenize", handle_detokenize)
    app.router.add_get("/metrics", handle_metrics)
    app.router.add_get("/mock/stats", handle_stats)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_models)
    return app


@asynccontextmanager
async def running(config: MockConfig | None = None, host: str = "127.0.0.1", port: int = 0):
    """Run the mock inside the current event loop. Yields (base_url, app)."""
    app = create_app(config)
    try:
        runner = web.AppRunner(app, shutdown_timeout=0.1)
    except TypeError:  # older aiohttp: no shutdown_timeout on the runner
        runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    actual_port = runner.addresses[0][1]
    try:
        yield f"http://{host}:{actual_port}", app
    finally:
        await runner.cleanup()


def main() -> None:
    ap = argparse.ArgumentParser(description="Mock OpenAI-compatible server (local testing only)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--ttfc", type=float, default=0.05, help="seconds to first generated chunk")
    ap.add_argument("--inter-chunk", type=float, default=0.01)
    ap.add_argument(
        "--tokens-per-chunk", default="1", help="int or comma list cycled per chunk, e.g. 1,3,2"
    )
    ap.add_argument("--no-role-first", action="store_true")
    ap.add_argument("--role-delay", type=float, default=None)
    ap.add_argument("--force-usage", action="store_true")
    ap.add_argument("--keep-alive", type=float, default=0.0)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--content-type", default="text/event-stream")
    args = ap.parse_args()
    tpc = [int(x) for x in str(args.tokens_per_chunk).split(",")]
    cfg = MockConfig(
        ttfc_s=args.ttfc,
        inter_chunk_s=args.inter_chunk,
        tokens_per_chunk=tpc if len(tpc) > 1 else tpc[0],
        role_first=not args.no_role_first,
        role_delay_s=args.role_delay,
        force_usage=args.force_usage,
        keep_alive_s=args.keep_alive,
        max_model_len=args.max_model_len,
        content_type=args.content_type,
    )
    web.run_app(create_app(cfg), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
