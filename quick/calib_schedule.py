#!/usr/bin/env python3
"""Turn the closed-loop calibration (quick/calib_k.sh) into a draft-length schedule.

For every concurrency C and draft length K: median per-request TPOT (first to last content
token / (n-1)), output-token throughput, and success count. The schedule picks, for each C,
the K with the lowest median TPOT; range boundaries sit halfway between measured C values;
the last range extends to max_num_seqs (256). Writes calib_table.csv, calib_choice.json and
m3d_spec.json (the speculative-config used by the M3D cell).
Usage: calib_schedule.py CALIB_DIR
"""
import csv
import glob
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, "/workspace/pilot")
from pilot_client import metrics as M  # noqa: E402

D = sys.argv[1]
rows = []
for p in sorted(glob.glob(f"{D}/k*_c*.jsonl")):
    m = re.search(r"k(\d+)_c(\d+)\.jsonl$", p)
    if not m:
        continue
    k, c = int(m.group(1)), int(m.group(2))
    recs = [json.loads(l) for l in open(p)]
    tp, ok, toks, t0, t1 = [], 0, 0, [], []
    for r in recs:
        rm = M.request_metrics(r)
        if rm["success"]:
            ok += 1
            if rm["tpot_defined"]:
                tp.append(rm["tpot"])
            toks += r.get("n_out") or 0
        if r.get("s") is not None:
            t0.append(r["s"])
        if r.get("t_done") is not None:
            t1.append(r["t_done"])
    dur = (max(t1) - min(t0)) if t0 and t1 else float("nan")
    rows.append({"K": k, "C": c, "n": len(recs), "ok": ok,
                 "tpot_med_ms": round(1000 * st.median(tp), 2) if tp else None,
                 "tpot_p90_ms": round(1000 * sorted(tp)[int(0.9 * (len(tp) - 1))], 2) if tp else None,
                 "out_tok_per_s": round(toks / dur, 1) if dur == dur and dur > 0 else None})
with open(f"{D}/calib_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

Cs = sorted({r["C"] for r in rows})
choice = {}
for c in Cs:
    cand = [r for r in rows if r["C"] == c and r["tpot_med_ms"] is not None and r["ok"] == r["n"]]
    best = min(cand, key=lambda r: r["tpot_med_ms"])
    choice[c] = {"K": best["K"], "tpot_med_ms": best["tpot_med_ms"],
                 "all": {r["K"]: r["tpot_med_ms"] for r in sorted(cand, key=lambda r: r["K"])}}
ranges = []
for i, c in enumerate(Cs):
    lo = 1 if i == 0 else (Cs[i - 1] + c) // 2 + 1
    hi = 256 if i == len(Cs) - 1 else (c + Cs[i + 1]) // 2
    k = choice[c]["K"]
    if ranges and ranges[-1][2] == k:
        ranges[-1][1] = hi
    else:
        ranges.append([lo, hi, k])
spec = {"method": "eagle3", "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
        "revision": "08610ffa01dd9f16731fe8f627b85905b6aa51c4",
        "num_speculative_tokens": max(3, max(r[2] for r in ranges)),
        "draft_tensor_parallel_size": 1,
        "num_speculative_tokens_per_batch_size": ranges}
json.dump({"choice": choice, "ranges": ranges}, open(f"{D}/calib_choice.json", "w"), indent=1)
json.dump(spec, open(f"{D}/m3d_spec.json", "w"))
for r in rows:
    print(r)
print("schedule:", ranges)
