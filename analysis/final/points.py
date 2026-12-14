#!/usr/bin/env python3
"""Per-point table, whole window and steady-state arrivals, every seed separately.
Usage: points.py [exp ...]  -> out/points2.csv"""
import csv, os, sys, statistics as st
from common import load, by_point, qualifies, q, COLOC
os.makedirs("out", exist_ok=True)
pts, rows = load(sys.argv[1:] or None)
g = by_point(rows)
out = []
for p in sorted(pts, key=lambda p: (p["exp"], p["wl"], p["rate"], p["cfg"], p["rep"])):
    k = (p["exp"], p["cfg"], p["rep"], p["wl"], p["rate"])
    rs = g.get(k, [])
    lo, hi = p["ss"]
    for scope, sel in (("all", rs), ("ss", [r for r in rs if r["a"] is not None and lo <= r["a"] < hi])):
        ok = [r for r in sel if r["d"]["ok"]]
        gaps = [x for r in ok for x in r["d"]["gaps"]]
        gtok = [x for r in ok for x in r["d"]["gap_tok"]]
        per_tok = [x / max(1, n) for x, n in zip(gaps, gtok)]
        n_sched = p["n_sched"] if scope == "all" else len(sel)
        row = dict(exp=p["exp"], cfg=p["cfg"], rep=p["rep"], wl=p["wl"], rate=p["rate"], scope=scope,
                   window=p["window"], leftover=int(p["leftover"]), coloc=int(p["cfg"] in COLOC),
                   n=n_sched, realized_rate=round(p["n_sched"] / p["window"], 3),
                   success=round(len(ok) / n_sched, 4) if n_sched else None,
                   ttft_p50_ms=q([r["d"]["ttft"] for r in ok], .5), ttft_p90_ms=q([r["d"]["ttft"] for r in ok], .9),
                   tpot_p50_ms=q([r["d"]["tpot"] for r in ok if r["d"]["tpot"]], .5),
                   tpot_mean_ms=st.mean([r["d"]["tpot"] for r in ok if r["d"]["tpot"]]) if any(r["d"]["tpot"] for r in ok) else None,
                   chunkgap_p90_ms=q(gaps, .9), chunkgap_p99_ms=q(gaps, .99), maxgap_p50_ms=q([max(r["d"]["gaps"]) for r in ok if r["d"]["gaps"]], .5),
                   tokgap_p90_ms=q(per_tok, .9), tok_per_chunk=(sum(gtok) / len(gtok)) if gtok else None,
                   srv_queue_p50_ms=q([r["srv_queue_ms"] for r in ok if r["srv_queue_ms"] is not None], .5),
                   att_server=round(sum(qualifies(r, "server") for r in sel) / n_sched, 4) if n_sched else None,
                   att_interactive=round(sum(qualifies(r, "interactive") for r in sel) / n_sched, 4) if n_sched else None)
        for kk in ("ttft_p50_ms", "ttft_p90_ms", "tpot_p50_ms", "tpot_mean_ms", "chunkgap_p90_ms", "chunkgap_p99_ms", "maxgap_p50_ms", "tokgap_p90_ms"):
            if row[kk] is not None:
                row[kk] = round(1000 * row[kk], 2)
        if row["tok_per_chunk"] is not None:
            row["tok_per_chunk"] = round(row["tok_per_chunk"], 3)
        out.append(row)
fn = "out/points2.csv" if not sys.argv[1:] else f"out/points2_{'_'.join(sys.argv[1:])}.csv"
with open(fn, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)
print(fn, len(out), "rows")
