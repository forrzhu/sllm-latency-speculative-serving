#!/usr/bin/env python3
"""Concept figure for the README: the configurations compared on one 2x A40 machine.
Writes figures/final/fig_overview.png and .pdf. No data is read; the numbers shown are the setup."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

COL = {"B0": "#257de0", "M1": "#f47230", "M3": "#00b894", "M3D": "#f2a600", "M2": "#ee7fac", "M4": "#008a17", "M5N": "#6a4ce2"}
TXT = {"B0": "white", "M1": "#191919", "M3": "#191919", "M3D": "#191919", "M2": "#191919", "M4": "white", "M5N": "white"}
INK, INK2, PANEL, GPU = "#191919", "#666666", "#f4f6f8", "#ffffff"
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "figures", "final", "fig_overview")

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")


def box(x, y, w, h, fc, ec="none", lw=0.0, r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def arrow(x0, y0, x1, y1, lw=1.2, color=INK2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=lw, color=color))


def chips(x, y, codes):
    for c in codes:
        w = 4.6 if len(c) > 2 else 3.6
        box(x, y, w, 2.3, COL[c], r=0.4)
        ax.text(x + w / 2, y + 1.15, c, ha="center", va="center", fontsize=8, fontweight="bold", color=TXT[c])
        x += w + 0.7
    return x


# ---- left: co-located replicas
box(1, 4, 49, 41, PANEL)
ax.text(3, 42.3, "Co-located: one full replica per GPU", fontsize=10.5, fontweight="bold", color=INK)
ax.text(3, 39.6, "each GPU serves half of the requests, prefill and decode", fontsize=8.5, color=INK2)
ax.text(3, 24.5, "requests", fontsize=8.5, color=INK2, ha="left", va="center")
for k, y in enumerate((27.5, 15.5)):
    box(16, y, 32, 8, GPU, ec="#c9d1d9", lw=0.8)
    ax.text(18, y + 5.5, f"GPU {k}  ·  Qwen3-8B", fontsize=9, fontweight="bold", color=INK)
    ax.text(18, y + 2.6, "prefill + decode in the same step", fontsize=8.5, color=INK2)
    arrow(11.5, 24.5, 15.7, y + 4)
chips(3, 10.3, ["B0", "M1", "M3", "M3D", "M5N"])
ax.text(3, 7.6, "B0 baseline · M1 chunked prefill · M3 EAGLE-3, 3 drafts", fontsize=7.8, color=INK2, va="center")
ax.text(3, 5.5, "M3D drafts set by load · M5N n-gram drafts", fontsize=7.8, color=INK2, va="center")

# ---- right: prefill/decode disaggregation
box(52, 4, 47, 41, PANEL)
ax.text(54, 42.3, "Disaggregated (P/D): one GPU per phase", fontsize=10.5, fontweight="bold", color=INK)
ax.text(54, 39.6, "KV cache moves from GPU 0 to GPU 1", fontsize=8.5, color=INK2)
for x, name, role in ((55, "GPU 0", "prefill only"), (80, "GPU 1", "decode only")):
    box(x, 21, 16, 10, GPU, ec="#c9d1d9", lw=0.8)
    ax.text(x + 8, 27.8, name, ha="center", fontsize=9, fontweight="bold", color=INK)
    ax.text(x + 8, 24.6, role, ha="center", fontsize=8.5, color=INK2)
arrow(71.3, 26, 79.7, 26, lw=1.6, color="#c0392b")
ax.text(75.5, 19.3, "KV cache over NIXL\n≈350 MB/s measured", ha="center", va="top", fontsize=8, color="#c0392b")
chips(54, 10.3, ["M2", "M4"])
ax.text(54, 7.6, "M2 P/D · M4 P/D + EAGLE-3 on both GPUs", fontsize=7.8, color=INK2, va="center")

ax.text(1, 1.2, "Same model, prompts and arrival times for every configuration. Target per request: first token ≤ 2 s, "
                "then ≤ 100 ms per token (MLPerf Server).", fontsize=8.3, color=INK)

fig.savefig(OUT + ".png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(OUT + ".pdf", bbox_inches="tight", facecolor="white")
print("wrote", os.path.normpath(OUT) + ".png")
