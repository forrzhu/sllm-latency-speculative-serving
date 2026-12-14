#!/usr/bin/env python3
"""PyTorch-profiler breakdown of one engine step, EAGLE-3 engine at fixed K (0 or 3) and closed-loop
concurrency C (quick/prof_spec.sh). GPU kernel time inside the 2 s capture is split into attention,
GEMM (dense matmuls) and other kernels, then divided by the engine steps in the capture (from the
vllm:iteration_tokens_total histogram count, scraped just before and after). Writes out/profile.csv."""
import csv, glob, gzip, json, os, re
ROOT = "../pod/final/supp/prof"

def metric(fn, name):
    tot = 0.0
    for line in open(fn):
        if line.startswith(name):
            try: tot += float(line.rsplit(" ", 1)[1])
            except ValueError: pass
    return tot

def cat(n):
    l = n.lower()
    if any(k in l for k in ("flash", "attn", "attention", "fmha", "paged")): return "attention"
    if any(k in l for k in ("gemm", "cutlass", "xmma", "cublas", "nvjet", "matmul", "sm80_", "sm86_", "ampere_")): return "gemm"
    return "other"

rows = []
for K in (0, 3):
    port = 8101 if K == 3 else 8102
    for C in (1, 8, 32, 64):
        files = glob.glob(f"{ROOT}/k{K}/c{C}/**/*.json*", recursive=True)
        if not files: continue
        b, a = f"{ROOT}/metrics_c{C}_{port}_before.txt", f"{ROOT}/metrics_c{C}_{port}_after.txt"
        steps = metric(a, "vllm:iteration_tokens_total_count") - metric(b, "vllm:iteration_tokens_total_count")
        gen = metric(a, "vllm:generation_tokens_total") - metric(b, "vllm:generation_tokens_total")
        acc = metric(a, "vllm:spec_decode_num_accepted_tokens_total") - metric(b, "vllm:spec_decode_num_accepted_tokens_total")
        dr = metric(a, "vllm:spec_decode_num_drafts_total") - metric(b, "vllm:spec_decode_num_drafts_total")
        t_kern = {"attention": 0.0, "gemm": 0.0, "other": 0.0}; nk = 0; tmin, tmax = None, None
        for fn in files:
            op = gzip.open if fn.endswith(".gz") else open
            try:
                d = json.load(op(fn, "rt"))
            except Exception:
                continue
            for e in d.get("traceEvents", []):
                if e.get("ph") == "X" and e.get("cat") == "kernel":
                    t_kern[cat(e.get("name", ""))] += e.get("dur", 0) / 1000.0; nk += 1
                    ts = e.get("ts", 0); tmin = ts if tmin is None else min(tmin, ts); tmax = ts if tmax is None else max(tmax, ts + e.get("dur", 0))
        span_ms = (tmax - tmin) / 1000.0 if tmin is not None else None
        tot = sum(t_kern.values())
        rows.append(dict(K=K, C=C, trace_files=len(files), kernels=nk, span_ms=round(span_ms, 1) if span_ms else None,
                         kernel_ms=round(tot, 1), gpu_busy_frac=round(tot / span_ms, 3) if span_ms else None,
                         attention_ms=round(t_kern["attention"], 1), gemm_ms=round(t_kern["gemm"], 1), other_ms=round(t_kern["other"], 1),
                         steps_in_metrics_window=int(steps), gen_tokens_per_step=round(gen / steps, 2) if steps else None,
                         tokens_per_seq_step=round(1 + acc / dr, 3) if dr else None))
if rows:
    with open("out/profile.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
