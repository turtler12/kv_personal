#!/usr/bin/env python3
"""Frontier v9 — publication-style single-panel figure.

Changes vs v8: numbered points with a side legend-table (TL;DR per point) instead of
on-plot text soup; consistent typography; clean Pareto band; caption block baked in.
All numbers from committed round 3-5 artifacts (see SUMMARY-TABLE.md / ROUND5-*.md).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

N72 = 12180.0  # native 72B TTFT @32k, ms

# id, label, ttft_ms, quality, class, tldr
PTS = [
    # natives
    ("A", "72B native",  12180, .824, "native", "Target model prefills itself — quality ceiling, speed reference (1×)."),
    ("B", "32B native",   5805, .794, "native", "Mid-size native baseline."),
    ("C", "14B native",   3267, .765, "native", "Native baseline matched by point 2."),
    ("D", "7B native",    1453, .616, "native", "Native baseline beaten by point 1."),
    ("E", "1.5B native",   497, .510, "native", "Fastest native; weak on long docs."),
    # transfer: original recipe
    ("F", "1.5B→72B (orig. recipe)", 900, .550, "orig", "Round-0 KVLingo recipe; the starting point."),
    # transfer: iterated knobs (rounds 1-2)
    ("G", "7B→72B ν4",          1706, .684, "knob", "Best single training knob for 7B (wider layer bands)."),
    ("H", "14B→72B r64",        3530, .690, "knob", "Best single knob for 14B (rank-64 adapter)."),
    ("I", "32B→72B r64s480",    6571, .713, "knob", "32B source, rank 64 + longer training."),
    # + inference-time repairs (rounds 2-3)
    ("J", "7B ν4 +anchor",       2720, .717, "anchor", "72B natively recomputes last 1k ctx tokens (~1s)."),
    ("K", "7B ν4 +sink+anchor",  2720, .726, "anchor", "+ native token-0 splice (sink fix, ~free)."),
    ("L", "14B r64 +anchor",     4448, .740, "anchor", "Round-2 champion."),
    ("M", "32B r64s480 +anchor", 7482, .750, "anchor", "Best pre-G2n8 quality (TTFT est.)."),
    ("N", "3B ν4 +anchor128",    1377, .640, "anchor", "Micro-anchor (128 tok); first point past 7B native."),
    ("O", "3B ν4 +sink+anchor",  2144, .682, "anchor", "CI-solid quality win over 7B native, but slower."),
    # G2n8 arms (rounds 4-5)
    ("1", "3B G2n8-XL +sink+anc128", 1402, .695, "g2n8", "HEADLINE: strictly dominates 7B native — quality +.078 [+.042,+.115] AND faster (1402 vs 1453 ms, 2 rigs)."),
    ("2", "7B G2n8-long +sink+anc1k", 2803, .757, "g2n8", "Matches 14B-native quality (Δ −.008 n.s.) at 1.17× its speed."),
    ("3", "14B G2n8-r64 +sink+anc1k", 4679, .740, "g2n8", "Ties round-2 champion; fixes the LongHealth collapse."),
]

STYLE = {
    "native": dict(marker="o", s=170, color="#4d4d4d", zorder=3),
    "orig":   dict(marker="D", s=120, color="#c23b22", zorder=3),
    "knob":   dict(marker="s", s=120, color="#7b5aa6", zorder=3),
    "anchor": dict(marker="^", s=150, color="#2e7d52", zorder=4),
    "g2n8":   dict(marker="*", s=420, color="#0b6e4f", zorder=6),
}

fig = plt.figure(figsize=(15.5, 9.2))
ax = fig.add_axes([0.065, 0.20, 0.60, 0.72])

# Pareto frontier over transfer arms only
tr = [(N72/ms, q) for _, _, ms, q, c, _ in PTS if c != "native"]
par, best = [], -1
for sp, q in sorted(tr, key=lambda t: -t[0]):
    if q > best:
        par.append((sp, q)); best = q
par = sorted(par)
ax.plot([p[0] for p in par], [p[1] for p in par], drawstyle="steps-post",
        color="#d4a017", lw=3, alpha=.55, zorder=2, solid_capstyle="round")

# guides
ax.axhline(.824, color="k", ls=":", lw=1, alpha=.5)
ax.text(1.04, .8275, "native 72B quality", fontsize=9, color="#333")

# points + id labels
OFF = {  # manual nudges (dx pts, dy pts)
    "A": (10, -14), "B": (10, 4), "C": (10, 6), "D": (10, -16), "E": (-14, 6),
    "F": (8, -16), "G": (8, -16), "H": (-16, -6), "I": (-16, -4),
    "J": (8, -16), "K": (-18, 4), "L": (10, -18), "M": (-6, 12),
    "N": (8, 6), "O": (-20, -4),
    "1": (12, 8), "2": (10, 10), "3": (-24, 10),
}
for pid, label, ms, q, cls, _ in PTS:
    sp = N72 / ms
    st = dict(STYLE[cls])
    ax.scatter(sp, q, **st, edgecolors="white", linewidths=1.2)
    dx, dy = OFF[pid]
    ax.annotate(pid, (sp, q), xytext=(dx, dy), textcoords="offset points",
                fontsize=11, fontweight="bold",
                color=st["color"] if cls != "native" else "#333")

# highlight ring on the headline
sp1 = N72/1402
ax.scatter([sp1], [.695], s=800, facecolors="none", edgecolors="#0b6e4f", lw=2, zorder=5)

ax.set_xscale("log")
ticks = [1, 2, 4, 8, 16, 24]
ax.set_xticks(ticks); ax.set_xticklabels([f"{t}×" for t in ticks])
ax.set_xlim(.92, 28)
ax.set_ylim(.49, .845)
ax.set_xlabel("TTFT speedup vs. native 72B prefill (32k-token context, log scale)")
ax.set_ylabel("Long-context accuracy (mean of QuALITY, ContractNLI; letters)")
ax.set_title("KV-cache transfer to Qwen2.5-72B: quality–latency frontier", pad=12)
ax.grid(alpha=.2, which="major")

class_handles = [
    Line2D([], [], marker="o", ls="", color="#4d4d4d", ms=11, label="native model (baseline)"),
    Line2D([], [], marker="D", ls="", color="#c23b22", ms=9,  label="transfer, original recipe"),
    Line2D([], [], marker="s", ls="", color="#7b5aa6", ms=9,  label="transfer, best training knob"),
    Line2D([], [], marker="^", ls="", color="#2e7d52", ms=11, label="+ inference repairs (anchor / sink)"),
    Line2D([], [], marker="*", ls="", color="#0b6e4f", ms=17, label="G2n8 recipe (final)"),
    Line2D([], [], ls="-", color="#d4a017", lw=3, alpha=.55,  label="transfer Pareto frontier"),
]
ax.legend(handles=class_handles, loc="lower left", fontsize=9.5, framealpha=.95)

# ------- side table: per-point TL;DRs -------
tbl = fig.add_axes([0.675, 0.045, 0.315, 0.91]); tbl.axis("off")
tbl.text(0, 1.0, "Point guide", fontsize=12, fontweight="bold", va="top")
y = 0.965
groups = [("Natives", ["A","B","C","D","E"]), ("Transfer arms (rounds 0–3)", ["F","G","H","I","J","K","L","M","N","O"]),
          ("G2n8 arms (rounds 4–5)", ["1","2","3"])]
lut = {p[0]: p for p in PTS}
import textwrap
for gname, ids in groups:
    tbl.text(0, y, gname, fontsize=10, fontweight="bold", color="#222", va="top"); y -= 0.026
    for pid in ids:
        _, label, ms, q, cls, tldr = lut[pid]
        col = STYLE[cls]["color"]
        head = f"{pid}  {label} — {q:.3f} @ {N72/ms:.1f}×"
        tbl.text(0.0, y, head, fontsize=8.8, fontweight="bold", color=col, va="top")
        y -= 0.0205
        for line in textwrap.wrap(tldr, 58):
            tbl.text(0.025, y, line, fontsize=8.2, color="#333", va="top")
            y -= 0.0185
        y -= 0.006
    y -= 0.008

# ------- caption -------
cap = ("Figure: Quality vs. prefill-latency frontier for KV-cache transfer into Qwen2.5-72B at 32k-token context. "
       "A small source model prefills the prompt; a learned per-token linear map (KVLingo family) converts its KV cache into 72B format; the 72B decodes. "
       "Quality: letters-mode accuracy, n=150–500 paired examples/bench; TTFT measured end-to-end on 3×H100 (point M estimated). "
       "Gold line: Pareto frontier over transfer arms. Point 1 strictly dominates 7B native (paired Δ=+.078, 95% CI [+.042,+.115], P>0=1.00, n=300; TTFT confirmed on two rigs); "
       "point 2 matches 14B-native quality at 1.17× its speed. Repairs: anchor = 72B natively recomputes the final m context tokens; sink = native cache for token 0 "
       "(attention-sink outlier that linear maps fit worst). G2n8: generic-mix ridge base (ν=8 source layers/target layer) + rank-16 adapter distilled on 72B self-generated answers.")
fig.text(0.065, 0.015, "\n".join(textwrap.wrap(cap, 118)), fontsize=8.6, color="#222", va="bottom")

fig.savefig("frontier-v9-paper.png", dpi=200)
print("wrote frontier-v9-paper.png")
