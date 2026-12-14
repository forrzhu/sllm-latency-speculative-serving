#!/usr/bin/env python3
"""Logprob quality check (post-review E4). 30 greedy outputs (128 tokens, concurrency 1) per configuration,
with top-5 logprobs. For each prompt and configuration X, find the first token where X's output differs
from the reference (B0) and report, at that position, the reference's logprob margin between its own
choice and X's choice (and vice versa). Small margins = near-tie flips, i.e. numerics, not a method effect.
Usage: qc_logprobs.py REF.jsonl NAME=X.jsonl ...  -> out/qc_logprobs.csv"""
import csv, json, sys, statistics as st

def flatten(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("status") != "success":
            continue
        ids, toks, tops = [], [], []
        for e in r["events"]:
            if not e.get("raw") or not e.get("token_ids"):
                continue
            ch = json.loads(e["raw"])["choices"][0]
            lp = ch.get("logprobs") or {}
            ids += e["token_ids"]; toks += lp.get("tokens") or []; tops += lp.get("top_logprobs") or []
        out[r["prompt_id"]] = (ids, toks, tops)
    return out

ref_path, others = sys.argv[1], sys.argv[2:]
ref = flatten(ref_path)
rows = []
for spec in others:
    name, path = spec.split("=", 1)
    X = flatten(path)
    for pid, (xi, xt, xtop) in X.items():
        if pid not in ref:
            continue
        bi, bt, btop = ref[pid]
        if xi == bi:
            rows.append(dict(cfg=name, prompt=pid, identical=1)); continue
        i = next((k for k, (a, b) in enumerate(zip(xi, bi)) if a != b), min(len(xi), len(bi)))
        if i >= min(len(xi), len(bi)) or i >= len(btop) or i >= len(xtop):
            rows.append(dict(cfg=name, prompt=pid, identical=0, first_div=i, note="length")); continue
        b_tok, x_tok = bt[i], xt[i]
        b_lp_own, b_lp_alt = btop[i].get(b_tok), btop[i].get(x_tok)
        x_lp_own, x_lp_alt = xtop[i].get(x_tok), xtop[i].get(b_tok)
        rank_alt = sorted(btop[i].values(), reverse=True).index(b_lp_alt) + 1 if b_lp_alt is not None else None
        rows.append(dict(cfg=name, prompt=pid, identical=0, first_div=i, ref_token=b_tok, x_token=x_tok,
                         ref_margin=round(b_lp_own - b_lp_alt, 4) if b_lp_alt is not None and b_lp_own is not None else None,
                         x_margin=round(x_lp_own - x_lp_alt, 4) if x_lp_alt is not None and x_lp_own is not None else None,
                         alt_rank_in_ref=rank_alt))
keys = ["cfg", "prompt", "identical", "first_div", "ref_token", "x_token", "ref_margin", "x_margin", "alt_rank_in_ref", "note"]
with open("out/qc_logprobs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
for name in sorted({r["cfg"] for r in rows}):
    rs = [r for r in rows if r["cfg"] == name]
    d = [r for r in rs if not r["identical"]]
    m = [r["ref_margin"] for r in d if r.get("ref_margin") is not None]
    rk = [r.get("alt_rank_in_ref") for r in d]
    print(f"{name:6} identical {sum(r['identical'] for r in rs)}/{len(rs)}; diverging: alt token is ref's #2 in {sum(1 for x in rk if x == 2)}/{len(d)}, "
          f"in ref top-5 {sum(1 for x in rk if x)}/{len(d)}; ref margin median {st.median(m) if m else None} max {max(m) if m else None} nats")
