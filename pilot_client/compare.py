"""Compare the outputs of two runs request by request.

A diagnostic, not a pass/fail. pilot-plan.md: "Greedy outputs provide a
diagnostic; floating-point/batching differences must be investigated rather
than automatically classified as connector corruption."

Unit of comparison per pair: output token IDs when both records carry them
for every streamed event (server ran with return_token_ids), else characters
of the concatenated output text. The unit is reported per pair and in the
summary; token and character positions are never mixed in one number.
"""

from __future__ import annotations

from typing import Any, Sequence


def first_divergence(a: Sequence, b: Sequence) -> int | None:
    """Index of the first differing position; None if identical. If one is a
    strict prefix of the other, the index is the shorter length."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def compare_pair(ra: dict, rb: dict) -> dict:
    out: dict[str, Any] = {
        "request_id": ra["request_id"],
        "status_a": ra.get("status"),
        "status_b": rb.get("status"),
        "comparable": False,
    }
    if ra.get("status") != "success" or rb.get("status") != "success":
        out["reason"] = "not both success"
        return out
    ia, ib = ra.get("output_token_ids"), rb.get("output_token_ids")
    if ia is not None and ib is not None:
        unit, xa, xb = "token_ids", ia, ib
    else:
        unit, xa, xb = "text_chars", ra.get("output_text", ""), rb.get("output_text", "")
    d = first_divergence(xa, xb)
    out.update(
        {
            "comparable": True,
            "unit": unit,
            "len_a": len(xa),
            "len_b": len(xb),
            "length_difference": len(xb) - len(xa),
            "first_divergence": d,
            "exact_match": d is None,
            "n_out_a": ra.get("n_out"),
            "n_out_b": rb.get("n_out"),
            "prompt_id_a": ra.get("prompt_id"),
            "prompt_id_b": rb.get("prompt_id"),
            "same_prompt_id": ra.get("prompt_id") == rb.get("prompt_id"),
        }
    )
    return out


def compare_runs(records_a: list[dict], records_b: list[dict]) -> dict:
    a = {r["request_id"]: r for r in records_a}
    b = {r["request_id"]: r for r in records_b}
    common = [rid for rid in a if rid in b]
    pairs = [compare_pair(a[rid], b[rid]) for rid in common]
    comp = [p for p in pairs if p["comparable"]]
    exact = [p for p in comp if p["exact_match"]]
    units = sorted({p["unit"] for p in comp})
    div = [p["first_divergence"] for p in comp if p["first_divergence"] is not None]
    return {
        "note": "diagnostic only; a mismatch is something to investigate, not a verdict",
        "n_a": len(a),
        "n_b": len(b),
        "n_common": len(common),
        "only_in_a": sorted(set(a) - set(b)),
        "only_in_b": sorted(set(b) - set(a)),
        "n_comparable": len(comp),
        "n_not_comparable": len(pairs) - len(comp),
        "units": units,
        "mixed_units": len(units) > 1,
        "n_exact_match": len(exact),
        "exact_match_rate": (len(exact) / len(comp)) if comp else None,
        "n_prompt_id_mismatch": sum(1 for p in comp if not p["same_prompt_id"]),
        "min_first_divergence": min(div) if div else None,
        "n_length_differs": sum(1 for p in comp if p["length_difference"] != 0),
        "pairs": pairs,
    }
