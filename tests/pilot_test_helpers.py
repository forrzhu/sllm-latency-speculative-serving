"""Shared test helpers. Everything here is local: the only server is
tools/mock_server.py running on 127.0.0.1."""

from __future__ import annotations

import asyncio
import random
import threading

import mock_server


def run(coro):
    return asyncio.run(coro)


def ev(t, kind="content", text_len=3, n_tokens=None, **extra):
    e = {"t": t, "kind": kind, "text_len": text_len if kind == "content" else 0, "n_tokens": n_tokens}
    e.update(extra)
    return e


def rec(rid, cls, a, s, events, n_out, status="success", **extra):
    """A hand-written record in the loadgen schema (only the fields the
    metrics read)."""
    r = {
        "request_id": rid,
        "class": cls,
        "a": a,
        "s": s,
        "lag": s - a,
        "events": events,
        "n_out": n_out,
        "status": status,
        "t_finish": None,
        "t_end": None,
    }
    r.update(extra)
    return r


def make_prompts(n, cls="p", n_tokens=24, start=0):
    """Prompt rows with distinct token IDs, built without any server."""
    out = {}
    for i in range(start, start + n):
        ids = [11, 12, 13] + [1000 + i * 100 + k for k in range(n_tokens - 5)] + [14, 15]
        pid = f"{cls}-{i:04d}"
        out[pid] = {
            "prompt_id": pid,
            "class": cls,
            "target_tokens": n_tokens,
            "achieved_tokens": len(ids),
            "prompt_token_ids": ids,
            "messages": [{"role": "user", "content": f"prompt number {i} " + "x" * i}],
        }
    return out


def rows_at(prompts, arrivals, max_tokens=4, cls="c", prefix="r"):
    pids = list(prompts)
    return [
        {
            "index": i,
            "request_id": f"{prefix}{i:06d}",
            "arrival_s": a,
            "class": cls,
            "prompt_id": pids[i],
            "max_tokens": max_tokens,
        }
        for i, a in enumerate(arrivals)
    ]


def make_text(n_words, seed=7):
    rng = random.Random(seed)
    syll = ["ka", "to", "mi", "ren", "sol", "va", "zu", "pe", "lin", "dor", "ash", "ex", "qui", "bo"]
    words = ["".join(rng.choice(syll) for _ in range(rng.randint(1, 4))) for _ in range(n_words)]
    return " ".join(words)


class ThreadedMock:
    """Run the mock in a background thread with its own event loop, for tests
    that call the synchronous CLI entry point."""

    def __init__(self, config=None):
        self.config = config or mock_server.MockConfig()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.base_url = None
        self.app = None
        self._cm = None

    async def _start(self):
        self._cm = mock_server.running(self.config)
        return await self._cm.__aenter__()

    async def _stop(self):
        await self._cm.__aexit__(None, None, None)

    def __enter__(self):
        self.thread.start()
        fut = asyncio.run_coroutine_threadsafe(self._start(), self.loop)
        self.base_url, self.app = fut.result(10)
        return self

    def __exit__(self, *exc):
        asyncio.run_coroutine_threadsafe(self._stop(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(10)
        self.loop.close()
        return False
