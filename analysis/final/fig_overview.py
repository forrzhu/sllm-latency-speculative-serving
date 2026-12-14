#!/usr/bin/env python3
"""Concept figure for the README: what each compared method changes in the GPU's sequence of steps.
Writes figures/final/fig_overview.png and .pdf. Schematic only: no data is read and block widths are
illustrative; the numbers in the labels are measured values quoted from results/final/."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, INK2 = "#191919", "#5f6368"
PRE, DEC, DRAFT, VER, KV = "#e8a87c", "#9db8d9", "#bfe8dc", "#00b894", "#c0392b"
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "figures", "final", "fig_overview")

fig, ax = plt.subplots(figsize=(9, 5.8))
ax.set_xlim(0, 90); ax.set_ylim(0, 62); ax.axis("off")
X0 = 30          # timeline starts here
H = 4.2          # block height


def block(x, y, w, fc, text="", tc=INK, fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, H, boxstyle="round,pad=0,rounding_size=0.5", fc=fc, ec="white", lw=1.2))
    if text:
        ax.text(x + w / 2, y + H / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def decodes(x, y, n, w=2.6, gap=0.35):
    for _ in range(n):
        block(x, y, w, DEC)
        x += w + gap
    return x


def row_label(y, title, sub):
    ax.text(0.5, y + H / 2 + 1.3, title, fontsize=10, fontweight="bold", color=INK, va="center")
    ax.text(0.5, y + H / 2 - 1.6, sub, fontsize=8, color=INK2, va="center")


def note(x, y, text, color=INK2):
    ax.text(x, y, text, fontsize=8, color=color, va="center")


# legend + time arrow
block(X0, 57, 4, PRE); note(X0 + 4.8, 59.1, "prompt processing (prefill)")
block(X0 + 26, 57, 2.6, DEC); note(X0 + 29.4, 59.1, "one step: one new token for every running request")
ax.add_patch(FancyArrowPatch((X0, 54.2), (89, 54.2), arrowstyle="-|>", mutation_scale=10, lw=0.8, color=INK2))
ax.text(89, 52.6, "time on the GPU", fontsize=7.5, color=INK2, ha="right", va="center")

# 1. baseline
y = 44.5
row_label(y, "Baseline", "one full engine per GPU")
x = decodes(X0, y, 2)
block(x, y, 22, PRE, "whole 3k-token prompt")
ax.annotate("", xy=(x, y + H + 1.2), xytext=(x + 22, y + H + 1.2),
            arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8))
ax.text(x + 11, y + H + 2.4, "everyone else waits ≈1 s for the next token", fontsize=7.5, color=INK2, ha="center")
x = decodes(x + 22.35, y, 6)

# 2. chunked prefill
y = 33
row_label(y, "Chunked prefill", "Sarathi-Serve style")
x = decodes(X0, y, 2)
for i in range(3):
    block(x, y, 6.6, PRE, f"chunk {i + 1}")
    block(x + 6.6, y, 1.4, DEC)
    x += 8.35
x = decodes(x, y, 3)
note(x + 0.8, y + H / 2, "longest pause ≈0.5 s")

# 3. speculative decoding
y = 21.5
row_label(y, "Speculative decoding", "EAGLE-3 draft model")
x = X0
for i in range(6):
    block(x, y, 1.3, DRAFT)
    block(x + 1.3, y, 4.4, VER, "≈2.3", tc="white", fs=7)
    x += 6.05
note(x + 0.8, y + H / 2 + 1.1, "draft guesses 3 tokens, the model")
note(x + 0.8, y + H / 2 - 1.1, "checks them: ≈2.3 tokens per step")

# 4. P/D disaggregation
y = 6.5
row_label(y + 3.6, "Prefill/decode split", "one GPU per phase")
yp, yd = y + 7.2, y
ax.text(X0 - 0.8, yp + H / 2, "GPU 0", fontsize=7.5, color=INK2, ha="right", va="center")
ax.text(X0 - 0.8, yd + H / 2, "GPU 1", fontsize=7.5, color=INK2, ha="right", va="center")
xs = [X0, X0 + 17, X0 + 34]
for xp in xs:
    block(xp, yp, 9, PRE, "prefill")
    ax.add_patch(FancyArrowPatch((xp + 9, yp - 0.2), (xp + 15, yd + H + 0.2), arrowstyle="-|>",
                                 mutation_scale=9, lw=1.2, color=KV))
x = decodes(X0 + 3, yd, 15)
note(x + 0.8, yd + H / 2, "decode only: no long pauses")
note(X0 + 45, yp + H / 2 + 1.1, "KV cache copied to GPU 1:", color=KV)
note(X0 + 45, yp + H / 2 - 1.1, "≈350 MB/s here, ≈1.3 s for 3k tokens", color=KV)

ax.text(0.5, 1.6, "Schematic. Same model (Qwen3-8B), two A40 GPUs and prompts for every method.\nGoal: the highest request "
                  "rate with the first token ≤ 2 s and ≤ 100 ms per later token (MLPerf Server target).",
        fontsize=8.3, color=INK, va="center", linespacing=1.5)

fig.savefig(OUT + ".png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(OUT + ".pdf", bbox_inches="tight", facecolor="white")
print("wrote", os.path.normpath(OUT) + ".png")
