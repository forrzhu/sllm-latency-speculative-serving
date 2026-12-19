#!/usr/bin/env python3
"""Recompute the headline comparison (baseline vs EAGLE-3, long answers, 240 s runs) from the
per-request records in results/final/requests/. CPU only, standard library only, under a second.

Usage: python3 analysis/final/headline.py
"""
import csv, gzip, os
from collections import defaultdict
from statistics import median

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RECORDS = os.path.join(REPO, "results", "final", "requests", "requests_E1.csv.gz")
NAMES = {"B0": "baseline", "M3": "EAGLE-3"}

points = defaultdict(list)
with gzip.open(RECORDS, "rt", newline="") as f:
    for r in csv.DictReader(f):
        if r["cfg"] in NAMES and r["in_steady_range"] == "1":
            points[float(r["nominal_rate"]), int(r["seed"]), r["cfg"]].append(r)

print("req/s  seed  configuration  median TPOT  on target")
for (rate, seed, cfg), rows in sorted(points.items()):
    tpot = median(float(r["tpot_ms"]) for r in rows if r["ok"] == "1" and r["tpot_ms"])
    share = sum(r["meets_server"] == "1" for r in rows) / len(rows)  # failures count as misses
    print(f"{rate:5.0f}  {seed:4d}  {NAMES[cfg]:13s}  {tpot:8.1f} ms  {share:9.1%}")
