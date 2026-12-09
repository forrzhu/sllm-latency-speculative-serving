"""Build prompt sets of target token lengths with the SERVER's /tokenize.

The served tokenizer and chat template define the lengths: every length in
the output comes from a /tokenize response, never from a local tokenizer.
Request/response shapes follow interface/client-api.md section 5
(vllm/entrypoints/serve/tokenize/protocol.py:20-36, :46-114, :157-161).

Guarantees checked before anything is written (ValueError otherwise):
  * each prompt is a slice of one source file; slices do not overlap;
  * every prompt starts with exactly the same template prefix (length P,
    measured from probe renderings) and no two prompts share more than
    P + max_extra_shared_tokens leading token IDs (default 0 extra);
  * no two prompts have identical token IDs;
  * target - tolerance <= achieved <= target.

Status: tested locally against the mock /tokenize (a word-level stand-in).
The real tokenizer and chat template are untested until GPU.
"""

from __future__ import annotations

import os
import time
from typing import Any

import aiohttp

from . import __version__
from .util import (
    canonical_json,
    read_jsonl,
    sha256_bytes,
    write_bytes_atomic,
    write_json,
    write_jsonl_bytes,
)

PROBES = (
    "alpha bravo charlie delta",
    "zulu yankee xray whiskey",
    "0123 4567 89 probe",
)


class TokenizeError(RuntimeError):
    pass


class TokenizeClient:
    """Thin client for POST /tokenize. Counts calls."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        tokenize_url: str,
        *,
        model: str | None = None,
        render: str = "chat",
        chat_template_kwargs: dict | None = None,
        add_generation_prompt: bool = True,
        add_special_tokens: bool | None = None,
    ) -> None:
        if render not in ("chat", "raw"):
            raise ValueError("render must be 'chat' or 'raw'")
        self.session = session
        self.url = tokenize_url
        self.model = model
        self.render = render
        self.chat_template_kwargs = chat_template_kwargs
        self.add_generation_prompt = add_generation_prompt
        self.add_special_tokens = add_special_tokens
        self.n_calls = 0
        self.max_model_len: int | None = None

    def request_body(self, text: str) -> dict:
        body: dict[str, Any] = {}
        if self.model is not None:
            body["model"] = self.model
        if self.render == "chat":
            body["messages"] = [{"role": "user", "content": text}]
            body["add_generation_prompt"] = self.add_generation_prompt
            if self.chat_template_kwargs is not None:
                body["chat_template_kwargs"] = self.chat_template_kwargs
        else:
            body["prompt"] = text
        if self.add_special_tokens is not None:
            body["add_special_tokens"] = self.add_special_tokens
        return body

    async def tokens(self, text: str) -> list[int]:
        self.n_calls += 1
        async with self.session.post(
            self.url,
            json=self.request_body(text),
            headers={"Content-Type": "application/json"},
        ) as resp:
            raw = await resp.text()
            if resp.status != 200:
                raise TokenizeError(f"/tokenize HTTP {resp.status}: {raw[:500]}")
            try:
                data = await resp.json(content_type=None)
            except Exception as e:  # noqa: BLE001
                raise TokenizeError(f"/tokenize returned non-JSON: {raw[:200]}") from e
        toks = data.get("tokens")
        if not isinstance(toks, list) or not all(isinstance(t, int) for t in toks):
            raise TokenizeError("/tokenize response lacks an integer 'tokens' list")
        if "count" in data and data["count"] != len(toks):
            raise TokenizeError(
                f"/tokenize count {data['count']} != len(tokens) {len(toks)}"
            )
        if isinstance(data.get("max_model_len"), int):
            self.max_model_len = data["max_model_len"]
        return toks


def lcp_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def lcs_len(a: list[int], b: list[int]) -> int:
    """Longest common suffix length."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[-1 - i] == b[-1 - i]:
        i += 1
    return i


def max_pairwise_lcp(seqs: list[list[int]]) -> int:
    """Largest common-prefix length over all pairs.

    After lexicographic sorting, the maximum over all pairs is attained by
    some adjacent pair, so one pass suffices.
    """
    if len(seqs) < 2:
        return 0
    s = sorted(seqs)
    return max(lcp_len(s[i], s[i + 1]) for i in range(len(s) - 1))


def verify_prompt_set(
    rows: list[dict],
    template_prefix_ids: list[int],
    max_extra_shared_tokens: int = 0,
    tolerance: int | None = None,
) -> dict:
    """Raise ValueError unless the uniqueness/no-shared-prefix guarantees hold.

    Returns {"max_pairwise_lcp": int, "n": int}.
    """
    p = len(template_prefix_ids)
    seqs = []
    hashes: set[str] = set()
    spans: dict[str, list[tuple[int, int, str]]] = {}
    for r in rows:
        ids = r["prompt_token_ids"]
        if ids[:p] != template_prefix_ids:
            raise ValueError(
                f"prompt {r['prompt_id']}: does not start with the measured "
                f"template prefix ({p} tokens)"
            )
        if len(ids) != r["achieved_tokens"]:
            raise ValueError(f"prompt {r['prompt_id']}: achieved_tokens mismatch")
        if r["achieved_tokens"] > r["target_tokens"]:
            raise ValueError(f"prompt {r['prompt_id']}: longer than target")
        if tolerance is not None and r["target_tokens"] - r["achieved_tokens"] > tolerance:
            raise ValueError(f"prompt {r['prompt_id']}: shorter than target - tolerance")
        h = sha256_bytes(canonical_json(ids).encode())
        if h in hashes:
            raise ValueError(f"prompt {r['prompt_id']}: duplicate token IDs")
        hashes.add(h)
        seqs.append(ids)
        spans.setdefault(r["source_sha256"], []).append(
            (r["char_start"], r["char_end"], r["prompt_id"])
        )
    for src, lst in spans.items():
        lst.sort()
        for (s0, e0, id0), (s1, _e1, id1) in zip(lst, lst[1:]):
            if s1 < e0:
                raise ValueError(f"prompts {id0} and {id1} overlap in source {src[:12]}")
    m = max_pairwise_lcp(seqs)
    if m > p + max_extra_shared_tokens:
        raise ValueError(
            f"two prompts share {m} leading tokens; allowed is template prefix "
            f"{p} + {max_extra_shared_tokens}"
        )
    return {"max_pairwise_lcp": m, "n": len(rows)}


def _skip_ws(text: str, i: int) -> int:
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    return i


def _next_word(text: str, i: int) -> int:
    """Offset of the start of the next word after the word at i."""
    n = len(text)
    while i < n and not text[i].isspace():
        i += 1
    return _skip_ws(text, i)


async def measure_template(tok: TokenizeClient) -> tuple[list[int], int]:
    """Template prefix IDs and suffix length, from probe renderings."""
    outs = [await tok.tokens(p) for p in PROBES]
    p = min(lcp_len(outs[i], outs[j]) for i in range(3) for j in range(i + 1, 3))
    s = min(lcs_len(outs[i], outs[j]) for i in range(3) for j in range(i + 1, 3))
    return outs[0][:p], s


async def _fit_end(
    tok: TokenizeClient,
    text: str,
    start: int,
    target: int,
    cpt: float,
    overhead: int,
    max_iter: int = 60,
) -> tuple[int, list[int]] | None:
    """Largest end offset whose rendered token count is <= target.

    Returns None if the file ends before the target is reachable.
    Assumes the count is non-decreasing in the end offset; the result is
    re-checked by the caller against the tolerance.
    """
    n = len(text)
    lo = start  # count(lo) <= target assumed (overhead only)
    lo_count = overhead
    lo_ids: list[int] | None = None
    hi: int | None = None
    hi_count = 0
    guess = min(n, start + max(1, int((target - overhead) * cpt)))
    for _ in range(max_iter):
        ids = await tok.tokens(text[start:guess])
        c = len(ids)
        if c <= target:
            lo, lo_count, lo_ids = guess, c, ids
            if c == target:
                break
            if guess >= n:
                return None  # ran out of text below target
        else:
            hi, hi_count = guess, c
        if hi is None:
            step = max(1, int((target - lo_count) * cpt * 1.25))
            guess = min(n, lo + step)
        else:
            if hi - lo <= 1:
                break
            frac = (target - lo_count) / max(1, hi_count - lo_count)
            guess = lo + int((hi - lo) * frac)
            guess = max(lo + 1, min(hi - 1, guess))
    if lo_ids is None:
        return None
    return lo, lo_ids


async def build_prompts(
    tok: TokenizeClient,
    sources: list[str],
    specs: list[dict],
    *,
    tolerance: int = 2,
    max_extra_shared_tokens: int = 0,
    max_start_retries: int = 500,
) -> tuple[list[dict], dict]:
    """Build prompts for specs = [{"class": str, "target_tokens": int, "count": int}].

    Returns (rows, manifest). Nothing is written here.
    """
    if not sources:
        raise ValueError("at least one source text file is required")
    texts: list[tuple[str, str, str]] = []  # (path, sha256, text)
    for path in sources:
        with open(path, "rb") as f:
            raw = f.read()
        texts.append((path, sha256_bytes(raw), raw.decode("utf-8")))

    prefix_ids, suffix_len = await measure_template(tok)
    p = len(prefix_ids)
    overhead = p + suffix_len
    key_len = max_extra_shared_tokens + 1
    used_keys: set[tuple[int, ...]] = set()
    cpt = 4.0
    file_i = 0
    cursor = _skip_ws(texts[0][2], 0)
    rows: list[dict] = []

    for spec in specs:
        cls = spec["class"]
        target = int(spec["target_tokens"])
        count = int(spec["count"])
        if target <= overhead + key_len:
            raise ValueError(
                f"class {cls!r}: target {target} is not larger than the template "
                f"overhead ({overhead} tokens)"
            )
        if tok.max_model_len is not None and target > tok.max_model_len:
            raise ValueError(
                f"class {cls!r}: target {target} exceeds server max_model_len "
                f"{tok.max_model_len}"
            )
        made = 0
        retries = 0
        while made < count:
            if file_i >= len(texts):
                raise ValueError(
                    f"source text exhausted while building class {cls!r} "
                    f"({made}/{count} prompts). Add more text; slices are never reused."
                )
            path, src_sha, text = texts[file_i]
            if cursor >= len(text):
                file_i += 1
                cursor = _skip_ws(texts[file_i][2], 0) if file_i < len(texts) else 0
                continue
            fit = await _fit_end(tok, text, cursor, target, cpt, overhead)
            if fit is None:
                file_i += 1
                cursor = _skip_ws(texts[file_i][2], 0) if file_i < len(texts) else 0
                continue
            end, ids = fit
            achieved = len(ids)
            key = tuple(ids[p : p + key_len])
            bad_prefix = ids[:p] != prefix_ids
            if bad_prefix or key in used_keys or target - achieved > tolerance:
                retries += 1
                if retries > max_start_retries:
                    why = (
                        "template prefix changed"
                        if bad_prefix
                        else "first content tokens collide or target not reachable"
                    )
                    raise ValueError(f"class {cls!r}: gave up after {retries} retries ({why})")
                cursor = _next_word(text, cursor)
                continue
            used_keys.add(key)
            content = text[cursor:end]
            content_tokens = max(1, achieved - overhead)
            cpt = 0.5 * cpt + 0.5 * (len(content) / content_tokens)
            row: dict[str, Any] = {
                "prompt_id": f"{cls}-{made:04d}",
                "class": cls,
                "target_tokens": target,
                "achieved_tokens": achieved,
                "source_file": path,
                "source_sha256": src_sha,
                "char_start": cursor,
                "char_end": end,
                "text_sha256": sha256_bytes(content.encode("utf-8")),
                "token_ids_sha256": sha256_bytes(canonical_json(ids).encode()),
                "render": tok.render,
                "prompt_token_ids": ids,
            }
            if tok.render == "chat":
                row["messages"] = [{"role": "user", "content": content}]
            else:
                row["prompt_text"] = content
            rows.append(row)
            made += 1
            cursor = _skip_ws(text, end)
            # do not start the next prompt in the middle of a word
            if end > 0 and end < len(text) and not text[end - 1].isspace() and not text[end].isspace():
                cursor = _next_word(text, end)

    check = verify_prompt_set(rows, prefix_ids, max_extra_shared_tokens, tolerance)
    manifest = {
        "generator": f"pilot_client.workload {__version__}",
        "tokenize_url": tok.url,
        "model": tok.model,
        "render": tok.render,
        "chat_template_kwargs": tok.chat_template_kwargs,
        "add_generation_prompt": tok.add_generation_prompt,
        "add_special_tokens": tok.add_special_tokens,
        "example_tokenize_request": tok.request_body("<content>"),
        "server_max_model_len": tok.max_model_len,
        "template_prefix_len": p,
        "template_prefix_ids": prefix_ids,
        "template_suffix_len": suffix_len,
        "tolerance": tolerance,
        "max_extra_shared_tokens": max_extra_shared_tokens,
        "max_pairwise_lcp": check["max_pairwise_lcp"],
        "n_prompts": len(rows),
        "specs": specs,
        "sources": [
            {"path": pth, "sha256": sha, "chars": len(txt)} for pth, sha, txt in texts
        ],
        "offset_unit": "python str index into the UTF-8 decoded file",
        "n_tokenize_calls": tok.n_calls,
        "status": "lengths come from the server named in tokenize_url; "
        "if that was the mock, they say nothing about the real tokenizer",
    }
    return rows, manifest


def write_prompts(path: str, rows: list[dict], manifest: dict) -> str:
    data = write_jsonl_bytes(rows)
    digest = sha256_bytes(data)
    write_bytes_atomic(path, data)
    write_bytes_atomic(path + ".sha256", (digest + "\n").encode("ascii"))
    write_json(
        path + ".manifest.json",
        dict(manifest, sha256=digest, created_wall_time=time.time()),
    )
    return digest


def load_prompts(path: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in read_jsonl(path):
        if r["prompt_id"] in out:
            raise ValueError(f"{path}: duplicate prompt_id {r['prompt_id']!r}")
        out[r["prompt_id"]] = r
    return out


async def build_from_cli(
    *,
    tokenize_url: str,
    sources: list[str],
    specs: list[dict],
    out: str,
    model: str | None,
    render: str,
    chat_template_kwargs: dict | None,
    tolerance: int,
    max_extra_shared_tokens: int,
) -> dict:
    for s in sources:
        if not os.path.isfile(s):
            raise FileNotFoundError(s)
    timeout = aiohttp.ClientTimeout(total=120)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tok = TokenizeClient(
            session,
            tokenize_url,
            model=model,
            render=render,
            chat_template_kwargs=chat_template_kwargs,
        )
        rows, manifest = await build_prompts(
            tok,
            sources,
            specs,
            tolerance=tolerance,
            max_extra_shared_tokens=max_extra_shared_tokens,
        )
    digest = write_prompts(out, rows, manifest)
    return dict(manifest, sha256=digest, out=out)
