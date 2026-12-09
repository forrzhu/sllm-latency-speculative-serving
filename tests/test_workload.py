"""Workload builder against the mock /tokenize (a word-level stand-in; the
real tokenizer and chat template are untested until GPU)."""

import aiohttp
import mock_server
import pytest
from pilot_test_helpers import make_text, run

from pilot_client import workload

SPECS = [
    {"class": "p64", "target_tokens": 64, "count": 5},
    {"class": "p256", "target_tokens": 256, "count": 3},
]


async def _build(tmp_path, specs=SPECS, n_words=6000, kwargs=None, **build_kw):
    src = tmp_path / "corpus.txt"
    src.write_text(make_text(n_words), encoding="utf-8")
    async with mock_server.running() as (base, app):
        async with aiohttp.ClientSession() as session:
            tok = workload.TokenizeClient(session, base + "/tokenize", chat_template_kwargs=kwargs)
            rows, manifest = await workload.build_prompts(tok, [str(src)], specs, **build_kw)
            # re-tokenize every stored prompt through the server and compare IDs
            again = [await tok.tokens(r["messages"][0]["content"]) for r in rows]
    return rows, manifest, again, src.read_text(encoding="utf-8")


def test_lengths_ids_offsets_and_uniqueness(tmp_path):
    rows, manifest, again, text = run(_build(tmp_path))
    assert [r["prompt_id"] for r in rows] == [
        "p64-0000", "p64-0001", "p64-0002", "p64-0003", "p64-0004",
        "p256-0000", "p256-0001", "p256-0002",
    ]
    for r, ids in zip(rows, again):
        # the stored IDs are exactly what the server returns for the stored text
        assert r["prompt_token_ids"] == ids
        assert r["achieved_tokens"] == len(ids)
        assert r["target_tokens"] - 2 <= r["achieved_tokens"] <= r["target_tokens"]
        # recorded offsets reproduce the content
        assert text[r["char_start"] : r["char_end"]] == r["messages"][0]["content"]
        assert r["source_file"].endswith("corpus.txt") and len(r["source_sha256"]) == 64
    # the mock's word-level tokenizer lets every target be hit exactly
    assert all(r["achieved_tokens"] == r["target_tokens"] for r in rows)
    # template prefix measured from the server: the mock's is 3 tokens, suffix 2
    assert manifest["template_prefix_len"] == 3 and manifest["template_suffix_len"] == 2
    assert manifest["template_prefix_ids"] == mock_server.CHAT_PREFIX
    # no two prompts share anything beyond the template prefix
    assert manifest["max_pairwise_lcp"] == 3
    assert workload.max_pairwise_lcp([r["prompt_token_ids"] for r in rows]) == 3
    # slices do not overlap
    spans = sorted((r["char_start"], r["char_end"]) for r in rows)
    assert all(e0 <= s1 for (_s0, e0), (s1, _e1) in zip(spans, spans[1:]))
    assert manifest["server_max_model_len"] == 8192
    assert manifest["n_tokenize_calls"] > len(rows)


def test_chat_template_kwargs_reach_the_server(tmp_path):
    rows, manifest, _again, _ = run(_build(tmp_path, kwargs={"enable_thinking": False}))
    # the mock appends two extra suffix tokens when enable_thinking is false
    assert manifest["template_suffix_len"] == 4
    assert rows[0]["prompt_token_ids"][-4:] == mock_server.CHAT_SUFFIX_NO_THINK
    assert manifest["example_tokenize_request"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert all(r["achieved_tokens"] == r["target_tokens"] for r in rows)


def test_source_exhaustion_is_an_error_not_a_reuse(tmp_path):
    with pytest.raises(ValueError, match="exhausted"):
        run(_build(tmp_path, specs=[{"class": "big", "target_tokens": 400, "count": 50}], n_words=2000))


def test_target_not_above_template_overhead_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="overhead"):
        run(_build(tmp_path, specs=[{"class": "tiny", "target_tokens": 5, "count": 1}]))


def test_write_and_load_round_trip(tmp_path):
    rows, manifest, _again, _ = run(_build(tmp_path))
    out = str(tmp_path / "prompts.jsonl")
    digest = workload.write_prompts(out, rows, manifest)
    assert (tmp_path / "prompts.jsonl.sha256").read_text().strip() == digest
    loaded = workload.load_prompts(out)
    assert list(loaded) == [r["prompt_id"] for r in rows]
    assert loaded["p64-0000"]["prompt_token_ids"] == rows[0]["prompt_token_ids"]


# --- verify_prompt_set must be able to fail --------------------------------


def _row(pid, ids, start, end, src="s" * 64, target=None):
    return {"prompt_id": pid, "prompt_token_ids": ids, "achieved_tokens": len(ids),
            "target_tokens": target or len(ids), "source_sha256": src,
            "char_start": start, "char_end": end}


PFX = [11, 12, 13]


def test_verify_accepts_a_clean_set():
    rows = [_row("a", PFX + [1, 2, 3], 0, 10), _row("b", PFX + [4, 2, 3], 10, 20)]
    assert workload.verify_prompt_set(rows, PFX) == {"max_pairwise_lcp": 3, "n": 2}


def test_broken_set_with_shared_prefix_beyond_template_is_detected():
    rows = [_row("a", PFX + [1, 2, 3], 0, 10), _row("b", PFX + [1, 9, 9], 10, 20)]
    with pytest.raises(ValueError, match="share 4 leading tokens"):
        workload.verify_prompt_set(rows, PFX)
    # allowed only when explicitly relaxed
    assert workload.verify_prompt_set(rows, PFX, max_extra_shared_tokens=1)["max_pairwise_lcp"] == 4


def test_broken_set_with_duplicate_overlap_or_wrong_prefix_is_detected():
    dup = [_row("a", PFX + [1, 2], 0, 10), _row("b", PFX + [1, 2], 10, 20)]
    with pytest.raises(ValueError, match="duplicate"):
        workload.verify_prompt_set(dup, PFX)
    overlap = [_row("a", PFX + [1, 2], 0, 10), _row("b", PFX + [3, 4], 5, 20)]
    with pytest.raises(ValueError, match="overlap"):
        workload.verify_prompt_set(overlap, PFX)
    wrong = [_row("a", [11, 12, 99, 1], 0, 10)]
    with pytest.raises(ValueError, match="template prefix"):
        workload.verify_prompt_set(wrong, PFX)
    too_long = [_row("a", PFX + [1, 2], 0, 10, target=4)]
    with pytest.raises(ValueError, match="longer than target"):
        workload.verify_prompt_set(too_long, PFX)
    too_short = [_row("a", PFX + [1, 2], 0, 10, target=20)]
    with pytest.raises(ValueError, match="shorter than target"):
        workload.verify_prompt_set(too_short, PFX, tolerance=2)


def test_max_pairwise_lcp_matches_brute_force():
    seqs = [[1, 2, 3, 4], [1, 2, 9], [1, 2, 3, 7, 7], [5], [1, 2, 3, 4, 0]]
    brute = max(
        workload.lcp_len(a, b) for i, a in enumerate(seqs) for b in seqs[i + 1 :]
    )
    assert workload.max_pairwise_lcp(seqs) == brute == 4
    assert workload.lcs_len([1, 2, 3], [9, 2, 3]) == 2


def test_tokenize_http_error_is_surfaced(tmp_path):
    async def go():
        async with mock_server.running() as (base, _app):
            async with aiohttp.ClientSession() as session:
                tok = workload.TokenizeClient(session, base + "/nope")
                await tok.tokens("x")

    with pytest.raises(workload.TokenizeError, match="HTTP 404"):
        run(go())
