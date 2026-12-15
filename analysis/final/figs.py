#!/usr/bin/env python3
"""Figures for the final report (post-review). Static PNG + PDF via matplotlib.
Colour follows the configuration (fixed slots, validated palette); every series also has a marker
and a direct label, because four of the six hues sit below 3:1 contrast on white."""
import csv, json, os, sys, glob, re, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

COL = {"B0": "#257de0", "M1": "#f47230", "M3": "#00b894", "M3D": "#f2a600", "M2": "#ee7fac", "M4": "#008a17", "M5N": "#6a4ce2"}
MK = {"B0": "o", "M1": "s", "M3": "^", "M3D": "D", "M2": "v", "M4": "P", "M5N": "X"}
NAME = {"B0": "Baseline (no chunking)", "M1": "Chunked prefill", "M3": "EAGLE-3, K=3", "M3D": "EAGLE-3, load-aware K",
        "M2": "P/D split (NIXL)", "M4": "P/D + EAGLE-3", "M5N": "n-gram, K=3"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})

def rd(fn):
    rows = list(csv.DictReader(open(fn)))
    for r in rows:
        for k, v in list(r.items()):
            try: r[k] = float(v)
            except (TypeError, ValueError): pass
    return rows

def save(fig, name):
    fig.savefig(f"figs/{name}.png"); fig.savefig(f"figs/{name}.pdf"); plt.close(fig); print("figs/" + name)

def fig_spec_speedup():
    S = rd("out/spec_speedup.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.axhline(1.0, color=INK2, lw=1, zorder=1)
    cl = sorted([r for r in S if r["source"].startswith("closed") and r["spec"] == "K=3"], key=lambda r: r["x_batch_per_gpu"])
    ax.plot([r["x_batch_per_gpu"] for r in cl], [r["ratio"] for r in cl], "-", color=COL["M3"], lw=2, zorder=3)
    ax.plot([r["x_batch_per_gpu"] for r in cl], [r["ratio"] for r in cl], "o", ms=5, mfc="white", mec=COL["M3"], mew=1.5, zorder=4)
    ax.annotate("closed loop, K=3 vs K=0\n(same engine, fixed concurrency)", (cl[4]["x_batch_per_gpu"], cl[4]["ratio"]),
                xytext=(-125, -26), textcoords="offset points", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    groups = [("open loop, 60 s window", "M3", "B0", "M3", "two replicas, EAGLE-3 K=3 vs baseline (60 s)"),
              ("open loop, 60 s window", "M3D", "B0", "M3D", "two replicas, load-aware K vs baseline (60 s)"),
              ("open loop, 240 s window", "M3", "B0", "M3", "two replicas, K=3 vs baseline (240 s, steady state)"),
              ("open loop, 240 s window", "M3D", "B0", "M3D", "two replicas, load-aware K vs baseline (240 s)"),
              ("open loop, 60 s window (P/D decode GPU)", "M4", "M2", "M4", "one decode GPU (P/D), K=3 vs none")]
    for src, sp, base, c, lab in groups:
        pts = [r for r in S if r["source"] == src and r["spec"] == sp and r["base"] == base]
        if not pts: continue
        filled = "240" in src
        ax.scatter([r["x_batch_per_gpu"] for r in pts], [r["ratio"] for r in pts], marker=MK[c], s=34,
                   facecolors=COL[c] if filled else "white", edgecolors=COL[c], linewidths=1.4, zorder=5, label=lab)
    # Liu et al. (MLSys 2026), Llama-3.1-8B, EAGLE, GSM8K, H100: 1.73x at batch 1, 1.21x at batch 128
    ax.scatter([1, 128], [1.73, 1.21], marker="*", s=70, color=INK2, zorder=5, label="Liu et al. 2026 (H100, Llama-3.1-8B, EAGLE)")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32, 64, 128]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
    ax.set_xlabel("Decode batch per GPU (requests between first and last token)")
    ax.set_ylabel("Per-token speed-up\n(baseline TPOT / speculative TPOT)")
    ax.set_ylim(0.5, 2.25)
    ax.text(1.05, 1.02, "faster with speculation", fontsize=8, color=INK2, va="bottom")
    ax.text(1.05, 0.98, "slower", fontsize=8, color=INK2, va="top")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "fig_spec_speedup")

def fig_attainment():
    """Server attainment on the three workloads, steady-state arrivals only (the same numbers as the text and
    capacity_perseed.csv). Long answers come from the 240 s runs, because in 60 s windows every configuration
    stays near 1.0 and the panel shows nothing."""
    R = rd("out/points2.csv")
    main = [r for r in R if r["exp"] == "main" and r["scope"] == "ss" and r["coloc"] == 1]
    e1 = [r for r in R if r["exp"] == "E1" and r["scope"] == "ss" and r["coloc"] == 1 and r["rate"] <= 8]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    panels = ((e1, "decode", "Long answers (240 s runs)"), (main, "prefill", "Long prompts (60 s runs)"),
              (main, "trace", "Conversation trace (60 s runs)"))
    for ax, (P, wl, title) in zip(axs, panels):
        for c in ("B0", "M1", "M3", "M3D"):
            pts = [r for r in P if r["wl"] == wl and r["cfg"] == c]
            if not pts: continue
            ax.scatter([r["realized_rate"] for r in pts], [r["att_server"] for r in pts], marker=MK[c], s=16,
                       facecolors="white", edgecolors=COL[c], linewidths=1.1, zorder=4, label=NAME[c])
            rates = sorted({r["rate"] for r in pts})
            xs = [st.mean(r["realized_rate"] for r in pts if r["rate"] == k) for k in rates]
            ys = [st.mean(r["att_server"] for r in pts if r["rate"] == k) for k in rates]
            ax.plot(xs, ys, "-", color=COL[c], lw=1.5, zorder=3)
        ax.axhline(0.9, color=INK2, lw=0.8, ls="--")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("Realised arrival rate (req/s)")
    axs[0].set_xlim(4.6, 8.4)
    axs[0].set_ylabel("Share of requests meeting\nTTFT 2 s and TPOT 100 ms")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.09))
    fig.text(0.0, -0.17, "Steady-state arrivals only: 60-210 s of the 240 s runs (long answers; chunked prefill only seed 1 at 7-8 req/s)\n"
             "and 20-50 s of the 60 s runs (long prompts, trace). Each point is one seed; lines join seed means.",
             fontsize=7, color=INK2)
    save(fig, "fig_attainment_main")

def fig_pd():
    R = rd("out/pd_model.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.axvline(1.0, color=INK2, lw=1, ls="--")
    for c in ("M2", "M4"):
        for wl, mk in (("decode", "o"), ("prefill", "s"), ("trace", "^")):
            pts = [r for r in R if r["cfg"] == c and r["wl"] == wl and r["leftover"] == 0]
            if not pts: continue
            ax.scatter([r["demand"] for r in pts], [r["att_server"] for r in pts], marker=mk, s=26,
                       facecolors=COL[c] if c == "M2" else "white", edgecolors=COL[c], linewidths=1.3, zorder=4,
                       label=f"{NAME[c]} - {dict(decode='long answers', prefill='long prompts', trace='trace')[wl]}")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([0.125, 0.25, 0.5, 1, 2, 4]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["1/8", "1/4", "1/2", "1", "2", "4"])
    ax.set_xlabel("KV-transfer demand = arrival rate x KV bytes per request / 350 MB/s")
    ax.set_ylabel("Share meeting TTFT 2 s\nand TPOT 100 ms")
    ax.text(1.05, 0.55, "demand exceeds\nmeasured link rate", fontsize=8, color=INK2)
    ax.legend(fontsize=6.5, loc="lower left")
    save(fig, "fig_pd_model")

def fig_steady():
    """In-flight requests per server vs time, E1 (240 s window), one panel per rate, seed 0."""
    import json as _j
    root = "../pod/final/supp/E1"
    rates = [r for r in (5.0, 6.0, 7.0, 8.0) if glob.glob(f"{root}/*/rep0/decode_r{r:g}/ts.jsonl")]
    if not rates: return
    fig, axs = plt.subplots(1, len(rates), figsize=(1.9 * len(rates) + 0.6, 2.4), sharey=True, squeeze=False)
    for ax, rate in zip(axs[0], rates):
        for c in ("B0", "M3", "M3D"):
            fn = f"{root}/{c}/rep0/decode_r{rate:g}/ts.jsonl"
            if not os.path.exists(fn): continue
            recs = [_j.loads(l) for l in open(fn) if l.strip()]
            t0 = recs[0]["t"]
            xs = [r["t"] - t0 for r in recs]
            ys = [st.mean([(p.get("num_requests_running", 0) + p.get("num_requests_waiting", 0)) for p in r["ports"].values() if "error" not in p] or [0]) for r in recs]
            ax.plot(xs, ys, color=COL[c], lw=1.5, label=NAME[c])
        ax.axvspan(60, 210, color=GRID, alpha=0.5, lw=0)
        ax.set_title(f"{rate:g} req/s", fontsize=9, color=INK)
        ax.set_xlabel("Time (s)")
    axs[0][0].set_ylabel("Requests in flight\nper server")
    axs[0][0].legend(fontsize=7, loc="upper left")
    fig.text(0.0, -0.1, "Long-answer mix, 240 s arrival window, seed 0. Shaded: arrivals used for steady-state metrics. A line still rising at the end has not settled within 240 s.", fontsize=7, color=INK2)
    save(fig, "fig_steady_inflight")

def fig_chunk():
    """Chunk budget trade-off on long prompts: worst stall vs TTFT, per seed (main B0/M1 + E3 512/1024)."""
    P = [r for r in rd("out/points2.csv") if r["scope"] == "all" and r["wl"] == "prefill"]
    lab = {"B0": "no chunking", "M1C512": "512-token chunks", "M1C1024": "1024-token chunks", "M1": "2048-token chunks"}
    shade = {"B0": COL["B0"], "M1C512": "#fbc4a6", "M1C1024": "#f79a68", "M1": COL["M1"]}
    rates = [r for r in (1.0, 2.0, 3.0) if any(p["rate"] == r and p["cfg"] == "M1C512" for p in P)]
    if not rates: return
    fig, axs = plt.subplots(1, len(rates), figsize=(2.4 * len(rates) + 0.5, 2.6), squeeze=False)
    for ax, rate in zip(axs[0], rates):
        for c in ("B0", "M1", "M1C1024", "M1C512"):
            pts = [p for p in P if p["cfg"] == c and p["rate"] == rate and p["exp"] in ("main", "E3") and p["rep"] in (0, 1)]
            ax.scatter([p["ttft_p50_ms"] / 1000 for p in pts], [p["chunkgap_p99_ms"] for p in pts], s=30, marker=MK["M1"] if c != "B0" else MK["B0"],
                       facecolors=shade[c], edgecolors=INK2 if c != "B0" else COL["B0"], linewidths=0.6, zorder=4, label=lab[c])
        ax.set_title(f"long prompts, {rate:g} req/s", fontsize=9, color=INK)
        ax.set_xlabel("Median TTFT (s)")
    axs[0][0].set_ylabel("p99 gap between streamed\nchunks (ms)")
    axs[0][0].legend(fontsize=7, loc="upper right")
    save(fig, "fig_chunk_budget")

def fig_e1_crossover():
    """E1 (long answers, 240 s window, steady state): median TPOT and Server attainment vs rate, every seed shown."""
    P = [r for r in rd("out/points2.csv") if r["exp"] == "E1" and r["scope"] == "ss"]
    if not P: return
    cfgs = ("B0", "M1", "M3", "M3D")
    dx = {"B0": -0.09, "M1": -0.03, "M3": 0.03, "M3D": 0.09}
    rates = (5.0, 6.0, 7.0, 8.0)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for ax, key, scale, ref, reflab, ylab in (
            (axs[0], "tpot_p50_ms", 1.0, 100, "Server target 100 ms", "Median time per output token (ms)"),
            (axs[1], "att_server", 1.0, 0.9, "90% attainment", "Share of requests meeting\nServer SLO (2 s / 100 ms)")):
        ax.axhline(ref, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.text(5.0 - 0.15, ref, reflab, fontsize=7, color=INK2, va="bottom", ha="left")
        for c in cfgs:
            pts = [p for p in P if p["cfg"] == c and p["rate"] in rates]
            if not pts: continue
            xs = [p["rate"] + dx[c] for p in pts]
            ax.scatter(xs, [p[key] * scale for p in pts], marker=MK[c], s=22, facecolors="white", edgecolors=COL[c],
                       linewidths=1.2, zorder=4)
            med = []
            for r in rates:
                v = [p[key] * scale for p in pts if p["rate"] == r]
                if v: med.append((r + dx[c], st.median(v)))
            if len(med) > 1:
                ax.plot([m[0] for m in med], [m[1] for m in med], "-", color=COL[c], lw=2, zorder=3)
            ax.scatter([], [], marker=MK[c], s=22, facecolors="white", edgecolors=COL[c], linewidths=1.2,
                       label=NAME[c] + (" (seed 1 only)" if c == "M1" else ""))
        ax.set_xticks(list(rates))
        ax.set_xticklabels([f"{r:g}" for r in rates])
        ax.set_xlim(4.7, 8.3)
        ax.set_xlabel("Arrival rate (req/s, two GPUs)")
        ax.set_ylabel(ylab)
    axs[0].set_ylim(0, 135)
    axs[1].set_ylim(0, 1.05)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.0, -0.1, "Long-answer mix, 240 s arrival window, steady-state arrivals (60-210 s). Markers: one per seed (seeds 0-2);\n"
             "5 req/s and the chunked-prefill control are single-seed. Lines: median over seeds.", fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, "fig_e1_crossover")

if __name__ == "__main__":
    which = sys.argv[1:] or ["spec", "att", "pd"]
    if "e1" in which: fig_e1_crossover()
    if "spec" in which: fig_spec_speedup()
    if "att" in which: fig_attainment()
    if "pd" in which: fig_pd()
    if "steady" in which: fig_steady()
    if "chunk" in which: fig_chunk()
