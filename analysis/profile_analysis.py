"""Summarize torch-profiler traces captured from vLLM (B0 and M3, light vs heavy decode load)."""
import collections, glob, gzip, json, os, re, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for cfg in ("B0", "M3"):
    fs = sorted(glob.glob(os.path.join(HERE, "profile", cfg, "rank0.*.pt.trace.json.gz")))
    for phase, f in zip(("light (2 req/s)", "heavy (8 req/s)"), fs):
        d = json.load(gzip.open(f)); ev = d["traceEvents"] if isinstance(d, dict) else d
        steps = [e for e in ev if e.get("cat") == "user_annotation" and e.get("name", "").startswith("execute_context_0(0)_generation")]
        kern = [e for e in ev if e.get("cat") == "kernel"]
        t0 = min(e["ts"] for e in kern); t1 = max(e["ts"] + e["dur"] for e in kern)
        # union of kernel intervals = GPU busy time
        iv = sorted((e["ts"], e["ts"] + e["dur"]) for e in kern); busy = 0; cs, ce = iv[0]
        for s, e_ in iv[1:]:
            if s > ce: busy += ce - cs; cs, ce = s, e_
            else: ce = max(ce, e_)
        busy += ce - cs
        seqs = [int(re.search(r"generation_(\d+)\((\d+)\)", e["name"]).group(1)) for e in steps]
        toks = [int(re.search(r"generation_(\d+)\((\d+)\)", e["name"]).group(2)) for e in steps]
        allsteps = sorted({e["ts"] for e in ev if e.get("cat") == "user_annotation" and e.get("name", "").startswith("execute_context")})
        gaps = [(b - a) / 1000 for a, b in zip(allsteps, allsteps[1:])]
        durs = gaps
        cat = collections.Counter()
        for e in kern:
            n = e["name"].lower()
            k = ("attention" if ("flash" in n or "attn" in n or "fwd_kernel" in n) else
                 "gemm" if ("gemm" in n or "cutlass" in n or "xmma" in n or "sm80" in n or "ampere" in n or "matmul" in n) else "other")
            cat[k] += e["dur"]
        tot = sum(cat.values())
        rows.append(dict(cfg=cfg, phase=phase, n_steps=len(steps), batch_seqs=st.median(seqs), tokens_per_step=st.median(toks),
                         step_ms=st.median(durs), gpu_busy=busy / (t1 - t0),
                         gemm=cat["gemm"] / tot, attn=cat["attention"] / tot, other=cat["other"] / tot))
lines = ["cfg | load | decode steps | median seqs/step | median tokens verified/step | median step period (ms) | GPU busy | GEMM / attention / other share of kernel time"]
for r in rows:
    lines.append(f"{r['cfg']} | {r['phase']} | {r['n_steps']} | {r['batch_seqs']:.0f} | {r['tokens_per_step']:.0f} | {r['step_ms']:.1f} | {100*r['gpu_busy']:.0f}% | "
                 f"{100*r['gemm']:.0f}% / {100*r['attn']:.0f}% / {100*r['other']:.0f}%")
print("\n".join(lines)); open(os.path.join(HERE, "profile_summary.txt"), "w").write("\n".join(lines) + "\n")
json.dump(rows, open(os.path.join(HERE, "profile_summary.json"), "w"), indent=1)
