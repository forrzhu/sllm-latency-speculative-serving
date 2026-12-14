#!/usr/bin/env python3
"""Speculation speed-up vs decode batch on one GPU, from every source we have (post-review).

ratio = baseline median per-request TPOT / speculative median TPOT (>1 = speculation faster).
x     = decode batch on one GPU under the baseline: closed loop -> concurrency C;
        open loop -> mean number of baseline requests between first and last token, per decoding GPU,
        over the steady-state arrival range (from client token timestamps; E1 also has the server gauge).
Sources: calib (closed loop, K=1..3 vs K=0, same engine), main decode (M3 and M3D vs B0, two replicas,
60 s window, arrivals 20-50 s), main decode M4 vs M2 (one decode GPU), E1 (240 s window, arrivals 60-210 s).
Writes out/spec_speedup.csv."""
import csv, json, os, statistics as st
from common import load, by_point, q
rows_out = []
cal = list(csv.DictReader(open("../pod/final/calib/calib_table.csv")))
k0 = {int(r["C"]): float(r["tpot_med_ms"]) for r in cal if r["K"] == "0"}
for r in cal:
    K, C = int(r["K"]), int(r["C"])
    if K == 0:
        continue
    rows_out.append(dict(source="closed-loop calibration", spec=f"K={K}", base="K=0", seed="", rate="", x_batch_per_gpu=C,
                         tpot_base_ms=k0[C], tpot_spec_ms=float(r["tpot_med_ms"]), ratio=round(k0[C] / float(r["tpot_med_ms"]), 3)))
pts, rows = load(["main", "E1"])
g = by_point(rows)
W = {"main": (20.0, 50.0), "E1": (60.0, 210.0)}

def batch(rs, lo, hi, ngpu):
    ts = [lo + i * (hi - lo) / 30 for i in range(31)]
    v = [sum(1 for r in rs if r["d"]["ok"] and r["tok_t"] and r["tok_t"][0] <= t < r["tok_t"][-1]) for t in ts]
    return st.mean(v) / ngpu

def med_tpot(rs, lo, hi):
    return q([r["d"]["tpot"] for r in rs if r["d"]["ok"] and r["d"]["tpot"] and lo <= r["a"] < hi], .5)

for exp, pairs, ngpu in (("main", (("M3", "B0"), ("M3D", "B0")), 2), ("main", (("M4", "M2"),), 1), ("E1", (("M3", "B0"), ("M3D", "B0")), 2)):
    lo, hi = W[exp]
    for spec, base in pairs:
        for (e, cfg, rep, wl, rate), rs in sorted(g.items()):
            if e != exp or wl != "decode" or cfg != spec:
                continue
            bs = g.get((e, base, rep, wl, rate))
            if not bs:
                continue
            if exp == "main" and base == "M2" and rate == 8.0:
                continue  # M2 decode@8 points are leftover-contaminated (review §3.2-a)
            tb, tsp = med_tpot(bs, lo, hi), med_tpot(rs, lo, hi)
            if not (tb and tsp):
                continue
            rows_out.append(dict(source={"main": "open loop, 60 s window", "E1": "open loop, 240 s window"}[exp] + (" (P/D decode GPU)" if base == "M2" else ""),
                                 spec=spec, base=base, seed=rep, rate=rate, x_batch_per_gpu=round(batch(bs, lo, hi, ngpu), 1),
                                 tpot_base_ms=round(1000 * tb, 2), tpot_spec_ms=round(1000 * tsp, 2), ratio=round(tb / tsp, 3)))
with open("out/spec_speedup.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
for r in rows_out:
    if r["spec"] in ("K=3", "M3", "M3D", "M4"):
        print(f'{r["source"][:34]:34} {r["spec"]:4}/{r["base"]:3} seed={r["seed"]!s:2} rate={r["rate"]!s:4} batch/GPU={r["x_batch_per_gpu"]:6} ratio={r["ratio"]}')
