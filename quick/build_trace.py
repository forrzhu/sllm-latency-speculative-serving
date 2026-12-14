#!/usr/bin/env python3
"""Build the Azure-conversation trace replay (final phase, 2026-12-13).

Arrivals and lengths: AzureLLMInferenceTrace_conv.csv (Azure/AzurePublicDataset, CC-BY-4.0).
For each (rate, rep) a window of K = rate*60 consecutive trace requests is taken, starting at a
seeded offset; inter-arrival gaps keep the trace's shape and are scaled so the window lasts 60 s.
Input length = ContextTokens capped at 4096; output length = GeneratedTokens (max 1000), forced
with ignore_eos at run time.

Prompt text: real multi-turn conversations from HuggingFaceH4/ultrachat_200k (test_sft, MIT).
For a target length L, consecutive conversations are chained as one chat history and cut at the
user turn whose rendered length (Qwen3 chat template, enable_thinking=False, generation prompt
added) is closest to L. Every request gets its own prompt.

Usage: build_trace.py RAW_DIR OUT_DIR RATES(comma) REPS(comma)
Writes OUT_DIR/prompts.jsonl, OUT_DIR/sched_r{rate}_rep{rep}.jsonl (+ .meta.json/.sha256),
OUT_DIR/build_stats.json.
"""
import csv
import glob
import hashlib
import json
import random
import sys
from datetime import datetime

sys.path.insert(0, "/workspace/pilot")
from pilot_client import schedule as S  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

RAW, OUT, RATES, REPS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
RATES = [float(x) for x in RATES.split(",")]
REPS = [int(x) for x in REPS.split(",")]
WINDOW = 60.0
IN_CAP = 4096
SNAP = glob.glob("/root/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218")[0]
tok = AutoTokenizer.from_pretrained(SNAP)

rows = list(csv.DictReader(open(f"{RAW}/AzureLLMInferenceTrace_conv.csv")))
ts = [datetime.strptime(r["TIMESTAMP"][:26], "%Y-%m-%d %H:%M:%S.%f").timestamp() for r in rows]
lin = [min(int(r["ContextTokens"]), IN_CAP) for r in rows]
lout = [max(1, int(r["GeneratedTokens"])) for r in rows]
convs = [json.loads(l)["messages"] for l in open(f"{RAW}/ultrachat_test_sft_0_1500.jsonl")]
convs = [[{"role": m["role"], "content": m["content"]} for m in c if m["role"] in ("user", "assistant")] for c in convs]


def render(msgs):
    # Render to text, then encode without special tokens: the same two steps the server's
    # chat rendering performs. (tokenize=True returns a BatchEncoding in this transformers.)
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                   enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def prompt_for(target, rng):
    """Chain conversations from a random start; cut at the user turn closest to target."""
    start = rng.randrange(len(convs))
    hist, best = [], None
    j = start
    while True:
        for m in convs[j % len(convs)]:
            hist.append(m)
            if m["role"] != "user":
                continue
            ids = render(hist)
            n = len(ids)
            if best is None or abs(n - target) < abs(best[0] - target):
                best = (n, list(hist), ids)
            if n >= target:
                return best
        j += 1
        if j - start > 40:
            return best


prompts, stats = [], {}
for rate in RATES:
    for rep in REPS:
        K = int(round(rate * WINDOW))
        seed = int(rate * 1000) + 7919 * rep
        rng = random.Random(seed)
        s0 = rng.randrange(0, len(rows) - K - 2)
        t0, tend = ts[s0], ts[s0 + K]
        scale = WINDOW / (tend - t0)
        sched = []
        ins, outs, errs = [], [], []
        for i in range(K):
            k = s0 + i
            n, msgs, ids = prompt_for(lin[k], rng)
            pid = f"tr-r{rate:g}-rep{rep}-{i:04d}"
            prompts.append({
                "prompt_id": pid, "class": "trace", "render": "chat", "messages": msgs,
                "prompt_token_ids": ids, "achieved_tokens": n, "target_tokens": lin[k],
                "source": "ultrachat_200k test_sft rows 0-1499 (chained)",
            })
            sched.append({"index": i, "request_id": f"t{i:06d}", "arrival_s": round((ts[k] - t0) * scale, 6),
                          "class": "trace", "max_tokens": lout[k], "prompt_id": pid,
                          "trace_row": k, "trace_in": int(rows[k]["ContextTokens"]), "trace_out": lout[k]})
            ins.append(n); outs.append(lout[k]); errs.append(n - lin[k])
        meta = {"generator": "quick/build_trace.py", "rate": rate, "window_s": WINDOW,
                "process": "azure-conv-trace-replay", "seed": seed, "trace_start_row": s0,
                "time_scale": scale, "n_requests": K, "in_cap": IN_CAP,
                "classes": {"trace": {"weight": 1, "prompt_class": "trace", "max_tokens": max(outs)}},
                "allow_prompt_reuse": False, "id_prefix": "t", "n_prompt_reused": 0,
                "realized_rate": K / WINDOW}
        S.write_schedule(f"{OUT}/sched_r{rate:g}_rep{rep}.jsonl", sched, meta)
        q = lambda x, p: sorted(x)[int(p * (len(x) - 1))]
        stats[f"r{rate:g}_rep{rep}"] = {
            "n": K, "trace_start_row": s0, "time_scale": round(scale, 3),
            "in_p50": q(ins, .5), "in_mean": round(sum(ins) / K), "out_p50": q(outs, .5),
            "out_mean": round(sum(outs) / K), "len_err_p50": q(errs, .5),
            "len_err_abs_p90": q([abs(e) for e in errs], .9)}
        print(f"r{rate:g} rep{rep}: {stats[f'r{rate:g}_rep{rep}']}", flush=True)

with open(f"{OUT}/prompts.jsonl", "w") as f:
    for p in prompts:
        f.write(json.dumps(p) + "\n")
json.dump(stats, open(f"{OUT}/build_stats.json", "w"), indent=1)
print("prompts", len(prompts), "sha256", hashlib.sha256(open(f"{OUT}/prompts.jsonl", "rb").read()).hexdigest())
