"""Story figures for the midpoint report: SLO attainment vs load, and K sweep."""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
C = {"B0": "#7f7f7f", "M1": "#1f77b4", "M3": "#d62728"}
LBL = {"B0": "B0 continuous batching", "M1": "M1 chunked prefill", "M3": "M3 chunked + EAGLE-3"}
rows = [r for r in csv.DictReader(open(os.path.join(HERE, "agg/midpoint_results.csv"))) if r["config"] != "M2"]
plt.rcParams.update({"font.size": 9})

fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.8))
ax = axes[0]
for cfg in ("B0", "M1", "M3"):
    pts = sorted((float(r["offered_rps"]), 1000 * float(r["tpot_mean"]))
                 for r in rows if r["workload"] == "decode" and r["config"] == cfg)
    ax.plot(*zip(*pts), marker="o", ms=4, color=C[cfg], label=LBL[cfg], lw=1.5,
            ls="--" if cfg == "M1" else "-")
ax.axhline(50, color="k", ls=":", lw=.8); ax.text(2.05, 51.5, "TPOT target", fontsize=7)
ax.set_title("(a) Decode-heavy: mean TPOT", fontsize=9); ax.set_xlabel("Offered load (req/s)")
ax.set_ylabel("Mean TPOT (ms)"); ax.set_ylim(0, 60); ax.grid(alpha=.3); ax.legend(fontsize=7, loc="lower right")
ax = axes[1]
for cfg in ("B0", "M1", "M3"):
    pts = sorted((float(r["offered_rps"]), 100 * float(r["n_qualified"]) / float(r["n_scheduled"]))
                 for r in rows if r["workload"] == "prefill" and r["config"] == cfg)
    ax.plot(*zip(*pts), marker="o", ms=4, color=C[cfg], label=LBL[cfg], lw=1.5)
ax.set_title("(b) Prefill-heavy: requests meeting SLO", fontsize=9); ax.set_xlabel("Offered load (req/s)")
ax.set_ylabel("Requests meeting SLO (%)"); ax.set_ylim(-5, 105); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_main.pdf"))

# K sweep (decode-heavy): TPOT speedup over B0 vs load for K = 1, 3, 5
kcsv = {k: os.path.join(HERE, f"agg-k{k}/midpoint_results.csv") for k in (1, 5)}
if all(os.path.exists(p) for p in kcsv.values()):
    b0 = {float(r["offered_rps"]): float(r["tpot_mean"]) for r in rows if r["workload"] == "decode" and r["config"] == "B0"}
    series = {3: {float(r["offered_rps"]): (float(r["tpot_mean"]), float(r["mean_accept_len"]))
                  for r in rows if r["workload"] == "decode" and r["config"] == "M3"}}
    for k, p in kcsv.items():
        series[k] = {float(r["offered_rps"]): (float(r["tpot_mean"]), float(r["mean_accept_len"]))
                     for r in csv.DictReader(open(p)) if r["workload"] == "decode"}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.6))
    kc = {1: "#fdae6b", 3: "#d62728", 5: "#67000d"}
    for k in (1, 3, 5):
        xs = sorted(x for x in series[k] if x in b0 and x in (2, 6, 8))
        axes[0].plot(xs, [b0[x] / series[k][x][0] for x in xs], marker="o", ms=4, color=kc[k], label=f"K={k}")
        axes[1].plot(xs, [series[k][x][0] * 1000 for x in xs], marker="o", ms=4, color=kc[k], label=f"K={k}")
    axes[1].plot(sorted(x for x in b0 if x in (2, 6, 8)), [b0[x] * 1000 for x in sorted(x for x in b0 if x in (2, 6, 8))],
                 marker="s", ms=4, color="#7f7f7f", ls="--", label="no speculation")
    axes[0].axhline(1, color="k", lw=.7)
    axes[0].set_ylabel("TPOT speedup over B0"); axes[1].set_ylabel("Mean TPOT (ms)")
    axes[1].axhline(50, color="k", ls=":", lw=.8)
    for a in axes:
        a.set_xlabel("Offered load (req/s)"); a.grid(alpha=.3); a.set_xticks([2, 6, 8])
    axes[0].legend(fontsize=7.5); axes[1].legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_k.pdf"))
    with open(os.path.join(HERE, "k_values.txt"), "w") as f:
        for k in (1, 3, 5):
            for x in sorted(series[k]):
                f.write(f"K={k} load={x} tpot_ms={series[k][x][0]*1000:.1f} tokens_per_step={series[k][x][1]:.2f} speedup={b0.get(x, float('nan'))/series[k][x][0]:.2f}\n")
    print(open(os.path.join(HERE, "k_values.txt")).read())
