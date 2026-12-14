#!/usr/bin/env python3
"""Long-window test (E1): per-seed paired table at 6, 7 and 8 req/s -> out/E1_paired.csv.

Reads out/points2.csv (run points.py first) and out/steady.csv (run steady.py first).
  tpot_<cfg>   median TPOT (ms) over steady-state arrivals (60-210 s)
  att_<cfg>    share of steady-state requests meeting the Server SLO (TTFT <= 2 s, mean TPOT <= 100 ms)
  slope_<cfg>  growth of requests in flight during the steady range (req/s), larger of the two replicas
  ratio_A_over_B = tpot_A / tpot_B, so > 1 means B is faster
Seed 0 ran on the first machine ("old"), seeds 1-2 and the M1 control on the second ("new").
The seed-0 M3D point at 7 req/s is excluded (load client froze) and is not in points2.csv.
"""
import csv

CFGS = ("B0", "M1", "M3", "M3D")
pts = {}
for r in csv.DictReader(open("out/points2.csv")):
    if r["exp"] == "E1" and r["wl"] == "decode" and r["scope"] == "ss":
        pts[(r["cfg"], int(r["rep"]), float(r["rate"]))] = r
slope = {}
for r in csv.DictReader(open("out/steady.csv")):
    if r["exp"] == "E1" and r["wl"] == "decode":
        k = (r["cfg"], int(r["rep"]), float(r["rate"]))
        slope[k] = max(slope.get(k, float("-inf")), float(r["slope_req_per_s"]))


def val(cfg, seed, rate, col):
    r = pts.get((cfg, seed, rate))
    return float(r[col]) if r and r[col] != "" else None


def ratio(a, b):
    return a / b if a is not None and b is not None else None


rows = []
for rate in (6.0, 7.0, 8.0):
    for seed in (0, 1, 2):
        t = {c: val(c, seed, rate, "tpot_p50_ms") for c in CFGS}
        row = dict(rate=rate, seed=seed, machine="old" if seed == 0 else "new",
                   **{f"tpot_{c}": t[c] for c in CFGS},
                   ratio_B0_over_M3=ratio(t["B0"], t["M3"]), ratio_B0_over_M3D=ratio(t["B0"], t["M3D"]),
                   ratio_M3D_over_M1=ratio(t["M3D"], t["M1"]),
                   **{f"att_{c}": val(c, seed, rate, "att_server") for c in CFGS},
                   **{f"slope_{c}": (slope.get((c, seed, rate)) if (c, seed, rate) in pts else None)
                      for c in ("B0", "M3", "M3D", "M1")})
        rows.append(row)
with open("out/E1_paired.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("out/E1_paired.csv", len(rows), "rows")
