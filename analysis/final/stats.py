#!/usr/bin/env python3
"""Per-seed capacity, paired per-seed differences and the A/A noise floor (post-review, 2026-12-14).
Reads out/points2.csv. Writes out/capacity_perseed.csv, out/paired.csv, out/aa_floor.csv."""
import csv, collections
P = list(csv.DictReader(open("out/points2.csv")))
for r in P:
    for k, v in r.items():
        if k not in ("exp", "cfg", "wl", "scope"):
            try: r[k] = float(v)
            except (TypeError, ValueError): r[k] = None
    r["rep"] = int(r["rep"])
idx = {(r["exp"], r["cfg"], r["rep"], r["wl"], r["rate"], r["scope"]): r for r in P}

def cap(att):  # att: {rate: attainment}; capacity@90 by linear interpolation, with bound flags
    rs = sorted(att)
    ok = [r for r in rs if att[r] >= 0.9]
    if not ok:
        return f"<{rs[0]:g}", None
    # lowest rate at which attainment falls below 0.9, above the last passing rate below it
    best = None
    for r in rs:
        if att[r] >= 0.9: best = r
        else: break
    nxt = [r for r in rs if r > best]
    if not nxt:
        return f">={best:g}", best
    r2 = nxt[0]; a1, a2 = att[best], att[r2]
    v = best + (r2 - best) * (a1 - 0.9) / (a1 - a2)
    return f"{v:.2f}", v

rows = []
for exp, wl in (("main", "prefill"), ("main", "decode"), ("main", "trace"), ("E1", "decode"), ("E3", "prefill"), ("E3", "trace"), ("E2b", "prefill")):
    cfgs = sorted({r["cfg"] for r in P if r["exp"] == exp and r["wl"] == wl})
    for cfg in cfgs:
        for rep in (0, 1, 2):
            for scope in ("all", "ss"):
                for tier in ("server", "interactive"):
                    att = {r["rate"]: r[f"att_{tier}"] for r in P if r["exp"] == exp and r["cfg"] == cfg and r["rep"] == rep
                           and r["wl"] == wl and r["scope"] == scope and not r["leftover"]}
                    if len(att) < 2:
                        continue
                    s, v = cap(att)
                    rows.append(dict(exp=exp, wl=wl, cfg=cfg, rep=rep, scope=scope, tier=tier, capacity90=s,
                                     rates=" ".join(f"{k:g}:{att[k]:.2f}" for k in sorted(att))))
with open("out/capacity_perseed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# A/A floor: B0 and M1 are the same system on the long-answer workload (256-token prompts never chunk)
aa = []
for rate in (2.0, 4.0, 6.0, 8.0):
    for rep in (0, 1, 2):
        for scope in ("all", "ss"):
            a, b = idx.get(("main", "B0", rep, "decode", rate, scope)), idx.get(("main", "M1", rep, "decode", rate, scope))
            if not (a and b): continue
            aa.append(dict(rate=rate, rep=rep, scope=scope,
                           ttft_p50_ratio=round(b["ttft_p50_ms"] / a["ttft_p50_ms"], 4),
                           tpot_p50_ratio=round(b["tpot_p50_ms"] / a["tpot_p50_ms"], 4),
                           chunkgap_p90_ratio=round(b["chunkgap_p90_ms"] / a["chunkgap_p90_ms"], 4),
                           att_server_diff=round(b["att_server"] - a["att_server"], 4)))
# second A/A pair for attainment near a knee: M3 and M3D run the same K=3 whenever the batch stays
# below 57 (long-prompt at every rate, trace at 3 and 5 req/s; verified by equal tokens per chunk)
for wl, rates in (("prefill", (1.0, 2.0, 3.0, 4.0)), ("trace", (3.0, 5.0))):
    for rate in rates:
        for rep in (0, 1, 2):
            for scope in ("all", "ss"):
                a, b = idx.get(("main", "M3", rep, wl, rate, scope)), idx.get(("main", "M3D", rep, wl, rate, scope))
                if not (a and b): continue
                aa.append(dict(pair="M3D/M3", wl=wl, rate=rate, rep=rep, scope=scope,
                               ttft_p50_ratio=round(b["ttft_p50_ms"] / a["ttft_p50_ms"], 4),
                               tpot_p50_ratio=round(b["tpot_p50_ms"] / a["tpot_p50_ms"], 4),
                               chunkgap_p90_ratio=round(b["chunkgap_p90_ms"] / a["chunkgap_p90_ms"], 4),
                               att_server_diff=round(b["att_server"] - a["att_server"], 4),
                               tok_per_chunk=f'{a["tok_per_chunk"]}/{b["tok_per_chunk"]}'))
for x in aa:
    x.setdefault("pair", "M1/B0 decode"); x.setdefault("wl", "decode"); x.setdefault("tok_per_chunk", "")
with open("out/aa_floor.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["pair", "wl", "rate", "rep", "scope", "ttft_p50_ratio", "tpot_p50_ratio", "chunkgap_p90_ratio", "att_server_diff", "tok_per_chunk"])
    w.writeheader(); w.writerows(aa)
floor = {k: max(abs(x[k] - (1 if "ratio" in k else 0)) for x in aa if x["scope"] == "all") for k in ("ttft_p50_ratio", "tpot_p50_ratio", "chunkgap_p90_ratio", "att_server_diff")}

# paired per-seed comparisons (co-located cells and the trace share arrivals within a seed)
COMP = [("main", "decode", "M3", "B0"), ("main", "decode", "M3D", "B0"), ("main", "decode", "M3D", "M3"),
        ("main", "prefill", "M1", "B0"), ("main", "prefill", "M3", "M1"), ("main", "prefill", "M3", "B0"),
        ("main", "trace", "M1", "B0"), ("main", "trace", "M3", "M1"), ("main", "trace", "M3", "B0"), ("main", "trace", "M3D", "M3"),
        ("main", "decode", "M4", "M2"),
        ("E1", "decode", "M3", "B0"), ("E1", "decode", "M3D", "B0"), ("E1", "decode", "M3D", "M3"),
        ("E3", "prefill", "M1C512", "M1C1024"), ("E2b", "prefill", "M1", "B0"), ("E2b", "prefill", "M2", "B0"), ("E2b", "prefill", "M2", "M1")]
pr = []
for exp, wl, x, ref in COMP:
    rates = sorted({r["rate"] for r in P if r["exp"] == exp and r["wl"] == wl and r["cfg"] == x})
    for rate in rates:
        for scope in ("all", "ss"):
            vals = collections.defaultdict(list)
            for rep in (0, 1, 2):
                a, b = idx.get((exp, ref, rep, wl, rate, scope)), idx.get((exp, x, rep, wl, rate, scope))
                if not (a and b) or a["leftover"] or b["leftover"]:
                    continue
                for k in ("ttft_p50_ms", "tpot_p50_ms", "chunkgap_p90_ms", "maxgap_p50_ms"):
                    if a[k] and b[k]:
                        vals[k + "_ratio_ref_over_x"].append(round(a[k] / b[k], 3))
                vals["att_server_diff"].append(round(b["att_server"] - a["att_server"], 3))
            if not vals:
                continue
            row = dict(exp=exp, wl=wl, x=x, ref=ref, rate=rate, scope=scope, n_seeds=len(vals["att_server_diff"]))
            for k, v in vals.items():
                row[k] = " ".join(f"{t:g}" for t in v)
            d = vals["att_server_diff"]
            row["att_consistent_beyond_floor"] = int(len(d) >= 2 and (all(t > floor["att_server_diff"] for t in d) or all(t < -floor["att_server_diff"] for t in d)))
            t = vals.get("tpot_p50_ms_ratio_ref_over_x", [])
            row["tpot_consistent_beyond_floor"] = int(len(t) >= 2 and (all(v > 1 + floor["tpot_p50_ratio"] for v in t) or all(v < 1 - floor["tpot_p50_ratio"] for v in t)))
            pr.append(row)
keys = sorted({k for r in pr for k in r}, key=lambda k: list(pr[0]).index(k) if k in pr[0] else 99)
with open("out/paired.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(pr)
print("A/A floor (whole window, max |deviation| over seeds and rates, two same-system pairs):", {k: round(v, 3) for k, v in floor.items()})
print(len(rows), "capacity rows;", len(pr), "paired rows")
