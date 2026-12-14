#!/usr/bin/env python3
"""SLO sensitivity (post-review M5). For a grid of (TTFT target, mean-TPOT target), per-seed capacity@90
of every configuration on every workload (whole-window, main grid; E1 steady-state if present).
Capacity is interpolated between measured rates and printed as "<r" / ">=r" outside the tested range.
Writes out/slo_sweep.csv and prints the median-over-seeds table."""
import csv, statistics as st
from common import load, by_point
TTFT = (0.5, 1.0, 2.0, 5.0)
TPOT = (0.025, 0.035, 0.050, 0.075, 0.100, 0.150)
pts, rows = load(["main", "E1"])
g = by_point(rows)
nsched = {(p["exp"], p["cfg"], p["rep"], p["wl"], p["rate"]): p["n_sched"] for p in pts if not p["leftover"]}

def att(rs, n, t1, t2, lo=None, hi=None):
    if lo is not None:
        rs = [r for r in rs if lo <= r["a"] < hi]; n = len(rs)
    k = sum(1 for r in rs if r["d"]["ok"] and r["d"]["ttft"] is not None and r["d"]["ttft"] <= t1 and (r["d"]["tpot"] is None or r["d"]["tpot"] <= t2))
    return k / n if n else None

def cap(a):
    rs = sorted(a); best = None
    for r in rs:
        if a[r] >= .9: best = r
        else: break
    if best is None: return f"<{rs[0]:g}", rs[0] * 0.5
    nxt = [r for r in rs if r > best]
    if not nxt: return f">={best:g}", best
    r2 = nxt[0]; a1, a2 = a[best], a[r2]
    v = best + (r2 - best) * (a1 - .9) / (a1 - a2)
    return f"{v:.2f}", v

out = []
for exp, wl, ss in (("main", "decode", None), ("main", "prefill", None), ("main", "trace", None), ("E1", "decode", (60.0, 210.0))):
    cfgs = sorted({k[1] for k in nsched if k[0] == exp and k[3] == wl})
    for cfg in cfgs:
        for t1 in TTFT:
            for t2 in TPOT:
                caps = []
                for rep in (0, 1, 2):
                    a = {}
                    for (e, c, rp, w, rate), n in nsched.items():
                        if (e, c, rp, w) == (exp, cfg, rep, wl):
                            a[rate] = att(g.get((e, c, rp, w, rate), []), n, t1, t2, *(ss or (None, None)))
                    if len(a) >= 2:
                        caps.append(cap(a))
                if caps:
                    vals = sorted(caps, key=lambda x: x[1])
                    out.append(dict(exp=exp, wl=wl, cfg=cfg, ttft_s=t1, tpot_ms=round(1000 * t2), per_seed=" ".join(c[0] for c in caps),
                                    median=vals[len(vals) // 2][0]))
with open("out/slo_sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for exp, wl in (("main", "decode"), ("main", "prefill"), ("main", "trace"), ("E1", "decode")):
    sub = [r for r in out if r["exp"] == exp and r["wl"] == wl]
    if not sub: continue
    cfgs = sorted({r["cfg"] for r in sub})
    print(f"\n{exp} {wl}: median per-seed capacity@90 (req/s); rows = (TTFT s, TPOT ms)")
    print("            " + "".join(f"{c:>8}" for c in cfgs))
    for t1 in TTFT:
        for t2 in TPOT:
            cells = [next((r["median"] for r in sub if r["cfg"] == c and r["ttft_s"] == t1 and r["tpot_ms"] == round(1000 * t2)), "") for c in cfgs]
            print(f"({t1:>3g},{round(1000*t2):>4}) " + "".join(f"{x:>8}" for x in cells))
