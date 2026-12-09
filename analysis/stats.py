"""Bootstrap CIs and rank tests on per-request data for the midpoint comparisons."""
import glob, json, os, sys
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "Pilot-2026-11-17"))
from pilot_client import metrics

SLO = {"prefill": {"ttft_s": 2.0, "tpot_s": 0.100}, "decode": {"ttft_s": 1.0, "tpot_s": 0.050}}
rng = np.random.default_rng(0)

def per_request(root, cfg, wl, rate):
    ms = []
    for run in glob.glob(os.path.join(root, f"mid-{cfg}-*")):
        d = os.path.join(run, f"{wl}_r{rate}")
        for f in glob.glob(os.path.join(d, "rec_*.jsonl")):
            if f.endswith(".partial.jsonl"):
                continue
            for line in open(f):
                if line.strip():
                    ms.append(metrics.request_metrics(json.loads(line), {wl: SLO[wl]}, metrics.DEFAULT_CONTENT_RULE, deadline_s=150))
    return ms

def tpot(ms):
    return np.array([m["tpot"] for m in ms if m["success"] and m["tpot_defined"]])

def boot_ratio(a, b, n=5000):
    ra = rng.choice(a, (n, len(a))).mean(1); rb = rng.choice(b, (n, len(b))).mean(1)
    r = ra / rb
    return a.mean() / b.mean(), np.percentile(r, 2.5), np.percentile(r, 97.5)

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)

out = []
R = os.path.join(HERE, "runs/results")
out.append("TPOT speedup of M3 (K=3) over B0, decode-heavy: mean ratio [95% bootstrap CI], Mann-Whitney p")
for rate in (2, 4, 6, 8):
    b, m = tpot(per_request(R, "B0", "decode", rate)), tpot(per_request(R, "M3", "decode", rate))
    r, lo, hi = boot_ratio(b, m)
    p = stats.mannwhitneyu(b, m).pvalue
    out.append(f"  {rate} req/s: {r:.2f}x [{lo:.2f}, {hi:.2f}]  n={len(b)}/{len(m)}  p={p:.1e}")
out.append("TPOT speedup over B0 by draft length, decode-heavy")
for k, root in ((1, "runs-k1"), (3, "runs/results"), (5, "runs-k5")):
    for rate in (2, 6, 8):
        b, m = tpot(per_request(R, "B0", "decode", rate)), tpot(per_request(os.path.join(HERE, root), "M3", "decode", rate))
        r, lo, hi = boot_ratio(b, m)
        out.append(f"  K={k} {rate} req/s: {r:.2f}x [{lo:.2f}, {hi:.2f}]")
out.append("SLO attainment with 95% Wilson interval")
for wl, rate in (("prefill", 3), ("decode", 8)):
    for cfg in ("B0", "M1", "M3"):
        ms = per_request(R, cfg, wl, rate); k = sum(m["qualifies"] for m in ms)
        p, lo, hi = wilson(k, len(ms))
        out.append(f"  {wl} {rate} req/s {cfg}: {p:.0f}% [{lo:.0f}, {hi:.0f}]  ({k}/{len(ms)})")
b, m1 = per_request(R, "B0", "prefill", 3), per_request(R, "M1", "prefill", 3)
m3 = per_request(R, "M3", "prefill", 3)
for name, x in (("M1", m1), ("M3", m3)):
    t = np.array([[sum(mm["qualifies"] for mm in b), len(b) - sum(mm["qualifies"] for mm in b)],
                  [sum(mm["qualifies"] for mm in x), len(x) - sum(mm["qualifies"] for mm in x)]])
    out.append(f"  prefill 3 req/s B0 vs {name}: Fisher exact p={stats.fisher_exact(t).pvalue:.1e}")
print("\n".join(out)); open(os.path.join(HERE, "stats.txt"), "w").write("\n".join(out) + "\n")
