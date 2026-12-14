"""Shared loading for the post-review analysis (2026-12-14).

Data: per-request pickles written by review/extract.py (one per experiment root). Metric definitions
follow review/lib.py: TTFT from the scheduled arrival; mean TPOT = (last - first token time)/(n-1);
inter-chunk gaps after merging events delivered by the same network read; failures count as violations.
"""
import math, os, pickle, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "review"))
from lib import derive, q  # noqa: E402

# experiment -> (pickle, window_s, steady-state arrival range)
EXPS = {
    "main": ("../review/requests.pkl", 60.0, (20.0, 50.0)),
    "E1":   ("pkl/E1.pkl", 240.0, (60.0, 210.0)),
    "E2a":  ("pkl/E2a.pkl", 60.0, (20.0, 50.0)),
    "E2b":  ("pkl/E2b.pkl", 240.0, (60.0, 210.0)),
    "E3":   ("pkl/E3.pkl", 60.0, (20.0, 50.0)),
}
# P/D points of the main grid that started while the decode worker was still pulling KV for requests
# abandoned by the previous point (review §3.2-a; bytes moved >> bytes of the point's own requests).
LEFTOVER = {("M2", 0, "decode", 8.0), ("M2", 1, "decode", 8.0), ("M2", 2, "decode", 8.0),
            ("M2", 0, "trace", 3.0), ("M4", 1, "prefill", 2.0)}
TIERS = {"server": (2.0, 0.100), "interactive": (0.5, 0.030)}
COLOC = ("B0", "M1", "M3", "M3D", "M5N", "M1C512", "M1C1024")


def load(exps=None):
    pts, rows = [], []
    for e, (p, w, ss) in EXPS.items():
        if exps and e not in exps:
            continue
        fp = os.path.join(HERE, p)
        if not os.path.exists(fp):
            continue
        D = pickle.load(open(fp, "rb"))
        for pt in D["points"]:
            if pt["contaminated"] or not pt["done"]:
                continue
            pt.update(exp=e, window=w, ss=ss,
                      leftover=(e == "main" and (pt["cfg"], pt["rep"], pt["wl"], pt["rate"]) in LEFTOVER))
            pts.append(pt)
        keep = {(p_["cfg"], p_["rep"], p_["wl"], p_["rate"]) for p_ in pts if p_["exp"] == e}
        for r in D["rows"]:
            if r["contaminated"] or (r["cfg"], r["rep"], r["wl"], r["rate"]) not in keep:
                continue
            r["exp"] = e
            r["d"] = derive(r)
            rows.append(r)
    return pts, rows


def by_point(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["exp"], r["cfg"], r["rep"], r["wl"], r["rate"])].append(r)
    return g


def qualifies(r, tier):
    ttft_t, tpot_t = TIERS[tier]
    d = r["d"]
    return bool(d["ok"] and d["ttft"] is not None and d["ttft"] <= ttft_t and
                (d["tpot"] is None or d["tpot"] <= tpot_t))
