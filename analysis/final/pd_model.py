#!/usr/bin/env python3
"""P/D transfer-bandwidth model (post-review). demand = realised rate x mean prompt tokens x KV bytes/token
/ B, with KV = 147,456 B/token (Qwen3-8B bf16: 36 layers x 8 KV heads x 128 dims x 2 x 2 B) and
B = 350 MB/s (sequential isolated NIXL transfers on this host: 310-374 MB/s). Writes out/pd_model.csv."""
import csv, statistics as st
from common import load, by_point, qualifies, q
KV, B = 147456, 350e6
pts, rows = load(["main", "E2a", "E2b"])
g = by_point(rows)
out = []
for p in pts:
    if p["cfg"] not in ("M2", "M4"):
        continue
    rs = g.get((p["exp"], p["cfg"], p["rep"], p["wl"], p["rate"]), [])
    ptoks = [r["prompt_tokens"] for r in rs if r["prompt_tokens"]]
    rr = p["n_sched"] / p["window"]
    out.append(dict(exp=p["exp"], cfg=p["cfg"], rep=p["rep"], wl=p["wl"], rate=p["rate"], realized_rate=round(rr, 3),
                    leftover=int(p["leftover"]), mean_prompt_tokens=round(st.mean(ptoks)) if ptoks else None,
                    kv_mb_per_req=round(st.mean(ptoks) * KV / 1e6, 1) if ptoks else None,
                    demand=round(rr * st.mean(ptoks) * KV / B, 3) if ptoks else None,
                    success=round(sum(r["d"]["ok"] for r in rs) / p["n_sched"], 3),
                    att_server=round(sum(qualifies(r, "server") for r in rs) / p["n_sched"], 3),
                    ttft_p50_s=round(q([r["d"]["ttft"] for r in rs if r["d"]["ok"]], .5), 2),
                    chunkgap_p90_ms=round(1000 * q([x for r in rs if r["d"]["ok"] for x in r["d"]["gaps"]], .9), 1)))
out.sort(key=lambda r: (r["leftover"], r["demand"] or 0))
with open("out/pd_model.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for r in out:
    print(f'{r["exp"]:4} {r["cfg"]} s{r["rep"]} {r["wl"]:7} {r["rate"]:>4g} demand={r["demand"]:5.2f} att={r["att_server"]:.2f} ttft50={r["ttft_p50_s"]:6.2f}s {"LEFTOVER" if r["leftover"] else ""}')
