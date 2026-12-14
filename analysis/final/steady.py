#!/usr/bin/env python3
"""Steady-state check from the 1 Hz server time series (ts.jsonl; supplementary runs only).
Per point and server: mean running batch and waiting queue over [60, 210] s, and the slope of
(running + waiting) over that range (requests/s; ~0 = stationary, >0 = load exceeds capacity).
Writes out/steady.csv."""
import csv, glob, json, os, re, statistics as st
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pod", "final", "supp")
out = []
for ts in sorted(glob.glob(f"{ROOT}/*/*/rep*/*_r*/ts.jsonl")):
    m = re.search(r"supp/([^/]+)/([^/]+)/rep(\d+)/(\w+)_r([\d.]+)/ts.jsonl$", ts)
    exp, cfg, rep, wl, rate = m.group(1), m.group(2), int(m.group(3)), m.group(4), float(m.group(5))
    recs = [json.loads(l) for l in open(ts) if l.strip()]
    if not recs: continue
    t0 = recs[0]["t"]
    win = (60.0, 210.0) if exp in ("E1", "E2b") else (20.0, 50.0)
    for port in recs[0]["ports"]:
        xs, run, wait, tot, kv = [], [], [], [], []
        for r in recs:
            t = r["t"] - t0; p = r["ports"].get(port, {})
            if "error" in p or not (win[0] <= t < win[1]): continue
            xs.append(t); run.append(p.get("num_requests_running", 0)); wait.append(p.get("num_requests_waiting", 0))
            tot.append(run[-1] + wait[-1]); kv.append(p.get("kv_cache_usage_perc", 0))
        if len(xs) < 10: continue
        mx, my = st.mean(xs), st.mean(tot)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, tot)) / sum((x - mx) ** 2 for x in xs)
        out.append(dict(exp=exp, cfg=cfg, rep=rep, wl=wl, rate=rate, port=port, mean_running=round(st.mean(run), 1),
                        mean_waiting=round(st.mean(wait), 1), max_kv_usage=round(max(kv), 3),
                        slope_req_per_s=round(slope, 3), stationary=int(abs(slope) < 0.1 and st.mean(wait) < 1)))
with open("out/steady.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for r in out:
    print(r)
