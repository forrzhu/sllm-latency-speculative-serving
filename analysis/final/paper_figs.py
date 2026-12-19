#!/usr/bin/env python3
"""Data figures of the final paper, drawn at their printed size from the public tables.

Reads results/final/ only; writes figures/final/paper_*.pdf and .png.
Usage: python3 analysis/final/paper_figs.py [overview heatmap batch workloads target inflight pd]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DATA = os.path.join(ROOT, "results", "final")
OUT = os.path.join(ROOT, "figures", "final")
INK, INK2, GRID, LIGHT = "#191919", "#5f6368", "#e8e8e8", "#b9bdc2"
COL = {"B0": "#257de0", "M1": "#f47230", "M3": "#00b894", "M3D": "#f2a600", "M2": "#ee7fac", "M4": "#008a17"}
MK = {"B0": "o", "M1": "s", "M3": "^", "M3D": "D", "M2": "v", "M4": "P"}
LS = {"M3D": (0, (3.5, 1.5))}  # dashed, because it often lies on top of EAGLE-3
NAME = {"B0": "Baseline", "M1": "Chunked prefill", "M3": "EAGLE-3", "M3D": "Load-aware EAGLE-3",
        "M5N": "n-gram", "M2": "P/D", "M4": "P/D + EAGLE-3"}
WL = {"decode": "Long answers", "prefill": "Long prompts", "trace": "Conversation trace"}
FULL, COLUMN = 7.16, 3.5  # IEEE text width and column width, inches

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5,
    "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
    "axes.edgecolor": "#8a8f94", "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": "#8a8f94", "ytick.color": "#8a8f94", "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "legend.handletextpad": 0.4, "legend.columnspacing": 1.6, "pdf.fonttype": 42, "figure.dpi": 150})


def overview():
    """Concept figure. Schematic: block widths are illustrative, the quoted numbers are measured (RESULTS.md)."""
    pre, dec, draft, ver, kv = "#e8a87c", "#9db8d9", "#bfe8dc", "#00b894", "#c0392b"
    w, h = FULL, 2.3
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    x0, bh, notes = 1.42, 0.2, 5.02

    def block(x, y, bw, fc, text="", tc=INK):
        ax.add_patch(FancyBboxPatch((x, y), bw - 0.02, bh, boxstyle="round,pad=0,rounding_size=0.025", fc=fc, ec="none"))
        if text:
            ax.text(x + (bw - 0.02) / 2, y + bh / 2 - 0.005, text, ha="center", va="center", fontsize=6.5, color=tc)
        return x + bw

    def steps(x, y, n):
        for _ in range(n):
            x = block(x, y, 0.135, dec)
        return x

    def row(y, name, sub, note, color=INK):
        ax.text(0.04, y + 0.155, name, fontsize=7.8, fontweight="bold", va="center")
        ax.text(0.04, y + 0.02, sub, fontsize=6.5, color=INK2, va="center")
        ax.text(notes, y + bh / 2, note, fontsize=7, color=color, va="center", linespacing=1.25)

    top = 2.1
    ax.text(x0, top + 0.03, "Work on the GPU over time", fontsize=7, color=INK2, va="center")
    ax.add_patch(FancyArrowPatch((x0 + 1.27, top + 0.03), (notes - 0.15, top + 0.03), arrowstyle="-|>", mutation_scale=6, lw=0.6, color=INK2))
    ax.text(notes, top + 0.03, "Measured in our setup", fontsize=7, color=INK2, va="center")
    ax.plot([0.04, w - 0.04], [top - 0.1] * 2, color="#c9ccd0", lw=0.6)
    y = 1.67
    row(y, "Baseline", "one full engine per GPU", "long prompts pause running\nrequests for about 1 s")
    steps(block(steps(x0, y, 3), y, 1.5, pre, "whole 3,000-token prompt"), y, 9)
    y = 1.27
    row(y, "Chunked prefill", "Sarathi-Serve style", "longest pause about 0.5 s")
    x = steps(x0, y, 3)
    for i in range(2):
        x = steps(block(x, y, 0.75 if i == 0 else 0.4, pre, ("2,048 tokens", "rest")[i]), y, 1)
    steps(x, y, 10)
    y = 0.87
    row(y, "Speculative decoding", "EAGLE-3 draft model", "about 2.3 tokens per step with\nthree draft tokens")
    x = x0
    for i in range(10):
        x = block(block(x, y, 0.07, draft), y, 0.27, ver)
    y = 0.2
    ax.text(0.04, y + 0.31, "P/D disaggregation", fontsize=7.8, fontweight="bold", va="center")
    ax.text(0.04, y + 0.175, "one GPU per phase", fontsize=6.5, color=INK2, va="center")
    yp, yd = y + 0.29, y - 0.05
    for yy, g in ((yp, "GPU 0"), (yd, "GPU 1")):
        ax.text(x0 - 0.04, yy + bh / 2, g, fontsize=6.5, color=INK2, ha="right", va="center")
    for i in range(3):
        xp = x0 + i * 1.12
        block(xp, yp, 0.8, pre, "prefill")
        ax.add_patch(FancyArrowPatch((xp + 0.79, yp + 0.02), (xp + 1.13, yd + bh), arrowstyle="-|>", mutation_scale=7, lw=1, color=kv))
    steps(x0 + 0.135, yd, 24)
    ax.text(notes, y + 0.23, "no long pauses, but copying the KV\ncache of a 3,000-token prompt takes\nabout 1.3 s (350 MB/s)", fontsize=7,
            va="center", linespacing=1.25)
    fig.canvas.draw()
    save(fig, "overview")


def points():
    p = pd.read_csv(os.path.join(DATA, "points2.csv"))
    return p[(p.scope == "ss") & (p.leftover == 0)]


def requests(exp):
    return pd.read_csv(os.path.join(DATA, "requests", f"requests_{exp}.csv.gz"), low_memory=False)


def title(ax, text):
    ax.set_title(text, loc="left", fontweight="bold", pad=5)


def reference(ax, y, text=None, x=0.0, va="bottom", ha="left"):
    ax.axhline(y, color=INK2, lw=0.8, ls=(0, (5, 3)), zorder=1.5)
    if text:
        ax.text(x, y, text, transform=ax.get_yaxis_transform(), fontsize=6.5, color=INK2, va=va, ha=ha)


def handles(cfgs):
    return [Line2D([], [], color=COL[c], marker=MK[c], ms=4.5, lw=1.6, ls=LS.get(c, "-"), mec="none" if c == "M4" else "white",
                   mew=0.5, label=NAME[c], markerfacecolor=COL[c]) for c in cfgs]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"paper_{name}.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"figures/final/paper_{name}")


def seed_lines(ax, d, key, cfgs, scale=1.0, dodge=0.0):
    """One small marker per seed, a line through the seed medians."""
    for i, c in enumerate(cfgs):
        g = d[d.cfg == c]
        if g.empty:
            continue
        off = (i - (len(cfgs) - 1) / 2) * dodge
        med = g.groupby("rate")[key].median() * scale
        ax.plot(med.index + off, med.values, color=COL[c], lw=1.5, ls=LS.get(c, "-"), zorder=3 + i * 0.1)
        ax.scatter(g.rate + off, g[key] * scale, marker=MK[c], s=13, color=COL[c], edgecolors="none" if c == "M4" else "white",
                   linewidths=0.4, zorder=4 + i * 0.1)


def heatmap():
    p = points()
    main, e1, e2 = p[p.exp == "main"], p[p.exp == "E1"], p[p.exp == "E2a"]
    rows = ["B0", "M1", "M3", "M3D", "M5N", "M2", "M4"]
    cols = [("decode", r) for r in (2, 4, 6, 8, "8*")] + [("prefill", r) for r in (1, 2, 3, 4)] + [("trace", r) for r in (3, 5, 7)]

    def value(c, wl, r):
        src = main
        if r == "8*":
            src, r = e1, 8  # 240 s runs
        elif c == "M2":
            src = pd.concat([main, e2])  # reruns with fresh servers replace the excluded P/D runs
        return 100 * src[(src.cfg == c) & (src.wl == wl) & (src.rate == r)].att_server.median()

    cmap = LinearSegmentedColormap.from_list("blue", ["#f3f6fa", "#cfe0f5", "#8fb9ea", "#3f86d6", "#1c5fae"])
    fig = plt.figure(figsize=(COLUMN, 1.95))
    ax = fig.add_axes([0.262, 0.02, 0.733, 0.79])
    gapx = {"decode": 0, "prefill": 0.25, "trace": 0.5}
    for j, (wl, r) in enumerate(cols):
        x = j + gapx[wl]
        for i, c in enumerate(rows):
            y = i + (0.25 if i >= 5 else 0)
            v = value(c, wl, r)
            if np.isnan(v):
                ax.text(x + 0.5, y + 0.53, "–", ha="center", va="center", fontsize=6.8, color=INK2)
                continue
            ax.add_patch(Rectangle((x + 0.03, y + 0.04), 0.94, 0.92, fc=cmap(v / 100), ec="none"))
            ax.text(x + 0.5, y + 0.53, f"{v:.0f}", ha="center", va="center", fontsize=6.8,
                    color="white" if v > 75 else INK, fontweight="bold" if v >= 90 else "normal")
        ax.text(x + 0.5, -0.12, f"{r}", ha="center", va="bottom", fontsize=6.8, color=INK2)
    for wl, a, b in (("decode", 0, 5), ("prefill", 5.25, 9.25), ("trace", 9.5, 12.5)):
        ax.text((a + b) / 2, -1.0, {"trace": "Trace"}.get(wl, WL[wl]), ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for i, c in enumerate(rows):
        ax.text(-0.15, i + (0.25 if i >= 5 else 0) + 0.53, {"M3D": "Load-aware"}.get(c, NAME[c]), ha="right", va="center", fontsize=7.2)
    ax.text(-0.15, -0.12, "req/s", ha="right", va="bottom", fontsize=6.8, color=INK2)
    ax.set_xlim(0, 12.5); ax.set_ylim(7.25, 0); ax.axis("off")
    save(fig, "heatmap")


def log2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def batch():
    s = pd.read_csv(os.path.join(DATA, "spec_speedup.csv"))
    cl = s[s.source == "closed-loop calibration"].sort_values("x_batch_per_gpu")
    k3 = cl[cl.spec == "K=3"]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.15), layout="constrained", width_ratios=[1, 1, 1.15])
    ticks = [1, 2, 4, 8, 16, 32, 64, 128]
    ax = axs[0]
    title(ax, "(a) Token time, fixed batch")
    for c, key in (("B0", "tpot_base_ms"), ("M3", "tpot_spec_ms")):
        ax.plot(k3.x_batch_per_gpu, k3[key], color=COL[c], lw=1.6, marker=MK[c], ms=4.5, mec="white", mew=0.5, zorder=3)
    ax.annotate("no speculation", (4, 31.34), xytext=(0, 5), textcoords="offset points", fontsize=7, ha="center")
    ax.annotate("EAGLE-3,\n3 draft tokens", (4, 17.12), xytext=(0, -5), textcoords="offset points", fontsize=7, ha="center", va="top")
    ax.set_ylim(0, 80); ax.set_ylabel("TPOT (ms)")
    ax = axs[1]
    title(ax, "(b) Speed-up, fixed batch")
    reference(ax, 1.0)
    for k, color, mk in ((1, "#9fe0d1", "o"), (2, "#4fcbb0", "s"), (3, "#00957a", "^")):
        d = cl[cl.spec == f"K={k}"]
        ax.plot(d.x_batch_per_gpu, d.ratio, color=color, lw=1.6, marker=mk, ms=4.2, mec="white", mew=0.5, zorder=3 + k * 0.1,
                label=f"{k} draft token" + ("s" if k > 1 else ""))
    ax.plot([1, 128], [1.73, 1.21], ls="none", marker="*", ms=7, color=INK2, mec="white", mew=0.5, zorder=5, label="Liu et al. (H100)")
    ax.set_ylim(0.3, 2.15); ax.set_yticks([0.5, 1, 1.5, 2]); ax.set_ylabel("Speed-up (×)")
    ax.legend(loc="lower left", fontsize=6.8, labelspacing=0.25, borderaxespad=0.1)
    ax = axs[2]
    title(ax, "(c) Speed-up, arriving requests")
    reference(ax, 1.0)
    ax.plot(k3.x_batch_per_gpu, k3.ratio, color=LIGHT, lw=1.6, zorder=2)
    ax.annotate("fixed batch", (8, 1.76), xytext=(-2, -4), textcoords="offset points", fontsize=7, color=INK2, ha="right", va="top")
    for src, spec, c, fill, lab in (("open loop, 60 s window", "M3", "M3", False, "two replicas, 60 s runs"),
                                    ("open loop, 240 s window", "M3", "M3", True, "two replicas, 240 s runs"),
                                    ("open loop, 60 s window (P/D decode GPU)", "M4", "M4", True, "P/D decode GPU")):
        d = s[(s.source == src) & (s.spec == spec)]
        ax.scatter(d.x_batch_per_gpu, d.ratio, marker=MK[c], s=22, facecolors=COL[c] if fill else "white",
                   edgecolors="none" if c == "M4" else "white" if fill else COL[c], linewidths=0.5 if fill else 1.1, zorder=4, label=lab)
    ax.set_ylim(0.3, 2.15); ax.set_yticks([0.5, 1, 1.5, 2]); ax.set_ylabel("Speed-up (×)")
    ax.legend(loc="lower left", fontsize=6.8, labelspacing=0.25, borderaxespad=0.1, handletextpad=0.2)
    for a in axs:
        log2_axis(a, ticks); a.set_xlim(0.85, 190); a.set_xlabel("Requests decoding per GPU")
    save(fig, "batch")


def workloads():
    p = points()
    cfgs = ("B0", "M1", "M3", "M3D")
    sets = (("decode", p[(p.exp == "E1") & (p.rate <= 8)]), ("prefill", p[p.exp == "main"]), ("trace", p[p.exp == "main"]))
    metrics = (("tpot_p50_ms", 1, "Median TPOT (ms)"), ("ttft_p50_ms", 1e-3, "Median TTFT (s)"),
               ("maxgap_p50_ms", 1e-3, "Median longest pause (s)"), ("att_server", 100, "Requests on target (%)"))
    ylim = {("decode", 0): 135, ("decode", 1): 0.8, ("decode", 2): 0.8, ("prefill", 0): 360, ("prefill", 1): 22,
            ("prefill", 2): 1.25, ("trace", 0): 360, ("trace", 1): 9, ("trace", 2): 1.45}
    fig, axs = plt.subplots(3, 4, figsize=(FULL, 4.35), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.03, w_pad=0.03, hspace=0.04, wspace=0.03, rect=(0, 0, 1, 0.95))
    for i, (wl, d) in enumerate(sets):
        d = d[d.wl == wl]
        rates = sorted(d.rate.unique())
        for j, (key, scale, lab) in enumerate(metrics):
            ax = axs[i][j]
            seed_lines(ax, d, key, cfgs, scale, dodge=0.05 * (rates[-1] - rates[0]) / 3)
            ax.set_xticks(rates); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_ylim(0, ylim.get((wl, j), 105))
            if i == 0:
                title(ax, lab)
            if i == 2:
                ax.set_xlabel("Arrival rate (req/s)")
            if j == 0:
                ax.set_ylabel(WL[wl], fontweight="bold")
            if j == 0:
                reference(ax, 100, "target 100 ms" if i == 0 else None, x=0.02)
            if j == 1 and i > 0:
                reference(ax, 2, "target 2 s" if i == 1 else None, x=0.02)
            if j == 3:
                ax.set_yticks([0, 25, 50, 75, 100]); reference(ax, 90, "90%" if i == 0 else None, x=0.02, va="top")
    fig.legend(handles=handles(cfgs), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    save(fig, "workloads")


def target():
    r = requests("E1")
    r = r[(r.in_steady_range == 1) & (r.nominal_rate <= 8)]
    xs = np.arange(15, 166, 0.5)
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.85), layout="constrained", sharey=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    for ax, rate in zip(axs, (6, 7, 8)):
        for t in (50, 75, 100):
            ax.axvline(t, color=GRID, lw=0.8, zorder=1)
        reference(ax, 90, "90%" if rate == 6 else None, x=0.995, ha="right")
        for c in ("B0", "M3", "M3D"):
            seeds = []
            for _, g in r[(r.cfg == c) & (r.nominal_rate == rate)].groupby("seed"):
                ok = np.sort(g[(g.ok == 1) & (g.ttft_ms <= 2000)].tpot_ms.values)
                seeds.append(100 * np.searchsorted(ok, xs, side="right") / len(g))
            a = np.array(seeds)
            ax.fill_between(xs, a.min(0), a.max(0), color=COL[c], alpha=0.16, lw=0, zorder=2)
            ax.plot(xs, np.median(a, 0), color=COL[c], lw=1.6, ls=LS.get(c, "-"), zorder=3)
        title(ax, f"({'abc'[rate - 6]}) {rate} req/s")
        ax.set_xticks([25, 50, 75, 100, 125, 150]); ax.set_xlim(15, 165); ax.set_ylim(0, 104); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("TPOT target (ms)")
    axs[0].set_ylabel("Requests on target (%)")
    fig.legend(handles=[Line2D([], [], color=COL[c], lw=1.8, ls=LS.get(c, "-"), label=NAME[c]) for c in ("B0", "M3", "M3D")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    save(fig, "target")


def inflight():
    r = requests("E1")
    ts = np.arange(0, 281, 2.0)
    panels = ((6, 1), (7, 0), (7, 1), (7, 2), (8, 1))
    fig, axs = plt.subplots(1, 5, figsize=(FULL, 1.75), layout="constrained", sharey=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9), wspace=0.02)
    for i, (ax, (rate, seed)) in enumerate(zip(axs, panels)):
        ax.axvspan(60, 210, color="#f4f5f6", lw=0, zorder=0)
        for c in ("B0", "M3", "M3D"):
            g = r[(r.cfg == c) & (r.nominal_rate == rate) & (r.seed == seed) & (r.ok == 1)]
            if g.empty:
                continue
            a, e = np.sort(g.arrival_s.values), np.sort((g.arrival_s + g.e2e_s).values)
            n = (np.searchsorted(a, ts, side="right") - np.searchsorted(e, ts, side="right")) / g.server.nunique()
            ax.plot(ts, n, color=COL[c], lw=1.3, ls=LS.get(c, "-"), zorder=3)
        title(ax, f"({'abcde'[i]}) {rate} req/s, seed {seed}")
        ax.set_xticks([0, 120, 240]); ax.set_xlim(0, 280); ax.set_ylim(0, 290); ax.set_xlabel("Time (s)")
    axs[0].set_ylabel("Requests in flight\nper GPU")
    fig.legend(handles=[Line2D([], [], color=COL[c], lw=1.8, ls=LS.get(c, "-"), label=NAME[c]) for c in ("B0", "M3", "M3D")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    save(fig, "inflight")


def pd_split():
    m, p = pd.read_csv(os.path.join(DATA, "pd_model.csv")), points()
    m = m[m.leftover == 0]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.25), layout="constrained", width_ratios=[1, 1.35, 1.05])
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.92))
    ax = axs[0]
    title(ax, "(a) First token, idle server")
    # medians quoted in RESULTS.md section 4: 0.55 s co-located; 1.84-1.95 s with P/D (midpoint 1.9 s)
    pre, total = 0.55, 1.9
    ax.bar([0, 1], [pre, pre], width=0.5, color="#e8a87c", zorder=3)
    ax.bar([1], [total - pre - 0.015], bottom=pre + 0.015, width=0.5, color="#c0392b", zorder=3)
    ax.text(0, pre + 0.04, "0.55 s", ha="center", va="bottom", fontsize=7)
    ax.text(1.29, total - 0.02, "1.9 s", ha="left", va="top", fontsize=7)
    ax.text(1, pre / 2, "prefill", ha="center", va="center", fontsize=6.8)
    ax.text(1, (pre + total) / 2, "KV copy\n≈1.3 s", ha="center", va="center", fontsize=6.8, color="white")
    ax.text(0, pre / 2, "prefill", ha="center", va="center", fontsize=6.8)
    reference(ax, 2.0, "target 2 s", x=0.02)
    ax.set_xticks([0, 1], ["Co-located", "P/D"]); ax.set_xlim(-0.5, 1.7); ax.set_ylim(0, 2.4); ax.set_ylabel("TTFT, 3k-token prompt (s)")
    ax = axs[1]
    title(ax, "(b) On target against KV-link load")
    ax.axvspan(1, 6.5, color="#f4f5f6", lw=0, zorder=0)
    ax.text(6.2, 97, "more KV than the\nlink can move", fontsize=6.8, color=INK2, ha="right", va="top")
    shapes = {"decode": "o", "trace": "^", "prefill": "s"}
    for c in ("M2", "M4"):
        for wl, mk in shapes.items():
            d = m[(m.cfg == c) & (m.wl == wl)]
            ax.scatter(d.demand, 100 * d.att_server, marker=mk, s=18, color=COL[c], edgecolors="white", linewidths=0.5, zorder=4)
    log2_axis(ax, [0.25, 0.5, 1, 2, 4]); ax.set_xlim(0.18, 6.5); ax.set_ylim(-4, 106); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("KV demand ÷ link speed"); ax.set_ylabel("Requests on target (%)")
    ax.legend(handles=[Line2D([], [], ls="none", marker=mk, ms=4.5, color=INK2, label=WL[w].replace("Conversation trace", "Trace"))
                       for w, mk in shapes.items()], loc="center right", fontsize=6.8, labelspacing=0.25, bbox_to_anchor=(1.0, 0.5))
    ax = axs[2]
    title(ax, "(c) Long answers, one decode GPU")
    d = p[(p.wl == "decode") & (((p.exp == "main") & (p.rate < 8)) | ((p.exp == "E2a") & (p.cfg == "M2")) | ((p.exp == "main") & (p.cfg == "M4")))]
    reference(ax, 100, "target 100 ms", x=0.02)
    seed_lines(ax, d, "tpot_p50_ms", ("M2", "M4"))
    ax.set_xticks([2, 4, 6, 8]); ax.set_ylim(0, 135); ax.set_xlabel("Arrival rate (req/s)"); ax.set_ylabel("Median TPOT (ms)")
    fig.legend(handles=handles(("M2", "M4")), loc="upper right", ncol=2, bbox_to_anchor=(0.86, 1.02))
    save(fig, "pd")


FIGS = {"overview": overview, "heatmap": heatmap, "batch": batch, "workloads": workloads, "target": target, "inflight": inflight, "pd": pd_split}
if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
