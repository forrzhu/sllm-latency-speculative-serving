"""Shared helpers for the review recomputation (independent of pilot_client)."""
import math, pickle, collections
WINDOW, DRAIN = 60.0, 90.0
TIERS = {"server": (2.0, 0.100), "interactive": (0.5, 0.030)}
def load():
    D = pickle.load(open("requests.pkl", "rb"))
    pts = [p for p in D["points"] if not p["contaminated"]]
    rows = [r for r in D["rows"] if not r["contaminated"]]
    return pts, rows
def q(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs: return None
    k = (len(xs) - 1) * p; f = math.floor(k)
    return xs[f] if f == len(xs) - 1 else xs[f] + (xs[f + 1] - xs[f]) * (k - f)
def derive(r):
    """Per-request derived values from token-bearing events only."""
    ok = r["status"] == "success" and not r["tail_cut"]
    tt = r["tok_t"]
    ttft = (tt[0] - r["a"]) if tt and r["a"] is not None else None
    n = r["n_out"]
    tpot = (tt[-1] - tt[0]) / (n - 1) if tt and isinstance(n, int) and n >= 2 else None
    # merge events completed by the same network read (gap unobserved)
    arr = []
    last = object()
    for t, k, rd in zip(tt, r["tok_n"], r["tok_read"]):
        if arr and rd == last: arr[-1][1] += k
        else: arr.append([t, k])
        last = rd
    gaps = [b[0] - a[0] for a, b in zip(arr, arr[1:])]
    gap_tok = [b[1] for b in arr[1:]]
    natgaps = [b - a for a, b in zip(r["nat_t"], r["nat_t"][1:])] if r["status"] == "success" else []
    e2e = (tt[-1] - r["a"]) if tt else None
    return dict(ok=ok, ttft=ttft, tpot=tpot, gaps=gaps, gap_tok=gap_tok, natgaps=natgaps, e2e=e2e, n=n or 0)
def group(rows, keys):
    g = collections.defaultdict(list)
    for r in rows: g[tuple(r[k] for k in keys)].append(r)
    return g
