#!/usr/bin/env python3
"""Frontier v8: quality vs TTFT speedup @32k — rounds 1-5 FINAL, Pareto emphasized.

v7 over v6: adds the round-4 G2n8 arms (generic-mix ν8 base + 72B self-study stage-2):
3B G2n8 m128+sink1 = FIRST STRICT DOMINANCE (pooled +.062 CI[+.027,+.097] vs 7B native,
1401 < 1453ms, two-rig confirmed); 7B G2n8 m1024+sink1 = 14B-native parity at 1.17x speed;
14B G2n8-r64 ties its old champion with the LongHealth collapse fixed.

This script only draws.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


NATIVE_72B_32K_MS = 12180.0

# arm -> (TTFT ms @32k, mean long-probe acc, kind)
ARMS = {
    # native ladder: quality at full n (W-D n=500), TTFT = measured native prefill p50 @32k
    "1.5B native":   (497.0,  (0.553 + 0.467) / 2, "native"),
    "7B native":     (1453.0, (0.710 + 0.522) / 2, "native"),
    "14B native":    (3267.0, (0.830 + 0.700) / 2, "native"),
    "32B native":    (5805.0, (0.872 + 0.716) / 2, "native"),
    "72B native":    (12180.0, (0.880 + 0.776) / 2, "target"),
    # transfer arms: optimized packed path TTFT (ROUND3-WB.md), n=150 qualities unless noted
    "1.5B→72B":      (900.0,  (0.473 + 0.627) / 2, "transfer"),
    "7B→72B nu4":    (1706.0, (0.680 + 0.687) / 2, "transfer2"),
    "14B→72B r64":   (3530.0, (0.720 + 0.660) / 2, "transfer2"),
    "32B r64s480":   (6571.0, (0.733 + 0.693) / 2, "transfer2"),
    "7B nu4 +anchor1k":  (2720.0, (0.753 + 0.680) / 2, "anchor"),
    "7B nu4+sink1+anc1k": (2720.0, (0.780 + 0.673) / 2, "anchor"),   # n=300 rows
    "14B r64 +anchor1k": (4448.0, (0.767 + 0.713) / 2, "anchor"),
    "32B r64s480 +anc1k (est.)": (7482.0, (0.753 + 0.747) / 2, "anchor"),
    # round-3: the 3B line (n=500 qualities, measured TTFT on nipun)
    "3B nu4":            (1102.0, (0.560 + 0.593) / 2, "new3b"),
    "3B nu4+anc128":     (1377.0, (0.644 + 0.636) / 2, "new3b"),
    "3B nu4+sink1+anc1k": (2144.0, (0.700 + 0.664) / 2, "new3b"),
    # round-4: G2n8 arms (n=300 qualities for 3B/7B; 14B n=150)
    "3B G2n8-XL m128+sink1":  (1401.8, (0.7033 + 0.6867) / 2, "g2n8"),
    "7B G2n8-long m1024+sink1": (2803.0, (0.790 + 0.723) / 2, "g2n8"),
    "14B G2n8-r64 m1024+sink1": (4679.0, (0.760 + 0.720) / 2, "g2n8"),
}
QONLY_FLOOR = (0.456 + 0.468) / 2

PER_BENCH = {
    "QuALITY": {"B": 0.880, "floor": 0.456,
                "3B": (0.660, 0.644), "3B s+a1k": (0.660, 0.700),
                "3B G2n8": (0.660, 0.7033), "7B G2n8": (0.707, 0.790), "14B G2n8r64": (0.807, 0.760),
                "1.5B": (0.553, 0.473), "7B": (0.707, 0.520), "7B nu4": (0.707, 0.680),
                "7B nu4+anc": (0.707, 0.753),
                "14B": (0.807, 0.633), "14B r64": (0.807, 0.720),
                "14B r64+anc": (0.807, 0.767), "32B": (0.880, 0.580),
                "7B sink+anc": (0.707, 0.760), "32B s480+anc": (0.880, 0.753)},
    "ContractNLI": {"B": 0.767, "floor": 0.468,
                    "3B": (0.287, 0.636), "3B s+a1k": (0.287, 0.664),
                    "3B G2n8": (0.287, 0.6867), "7B G2n8": (0.507, 0.723), "14B G2n8r64": (0.680, 0.720),
                    "1.5B": (0.467, 0.627), "7B": (0.507, 0.533), "7B nu4": (0.507, 0.687),
                    "7B nu4+anc": (0.507, 0.680),
                    "14B": (0.680, 0.507), "14B r64": (0.680, 0.660),
                    "14B r64+anc": (0.680, 0.713), "32B": (0.720, 0.667),
                    "7B sink+anc": (0.507, 0.720), "32B s480+anc": (0.720, 0.747)},
    "ARC-C (full-prompt)": {"B": 0.960, "floor": None,
                            "1.5B": (0.767, 0.240), "7B": (0.887, 0.673),
                            "14B": (0.947, 0.900), "32B": (0.967, 0.933)},
}

STYLE = {"native": dict(marker="o", color="#555555"),
         "new3b": dict(marker="P", color="#e6550d", s=170),
         "g2n8": dict(marker="*", color="#1a9850", s=300),
         "transfer": dict(marker="D", color="#d62728"),
         "transfer2": dict(marker="D", color="#9467bd"),
         "anchor": dict(marker="^", color="#2ca02c", s=170),
         "target": dict(marker="*", color="#000000", s=360)}

FRONTIER_LEGEND = [
    Line2D([], [], marker="o", ls="", color="#555555", label="native small model"),
    Line2D([], [], marker="D", ls="", color="#d62728", label="KVLingo transfer →72B (1013 recipe)"),
    Line2D([], [], marker="D", ls="", color="#9467bd", label="iterated transfer (best knob)"),
    Line2D([], [], marker="^", ls="", color="#2ca02c", label="+ anchor recompute m=1024 (measured)"),
    Line2D([], [], marker="P", ls="", color="#e6550d", label="3B→72B line (round 3)"),
    Line2D([], [], marker="*", ls="", color="k", markersize=14, label="native 72B"),
]


def plot_frontier(ax, xscale, show_legend=False):
    # label placement in POINTS relative to each marker (dx, dy, ha, va);
    # a thin grey leader line ties displaced labels to their marker.
    OFFSETS = {
        "1.5B native":        (-10, 8, "right", "bottom"),
        "7B native":          (9, -14, "left", "top"),
        "14B native":         (9, 6, "left", "bottom"),
        "32B native":         (9, 2, "left", "center"),
        "72B native":         (8, -16, "left", "top"),
        "1.5B\u219272B":      (9, 4, "left", "bottom"),
        "7B\u219272B nu4":    (-10, -12, "right", "top"),
        "14B\u219272B r64":   (-10, -6, "right", "top"),
        "32B r64s480":        (-10, -8, "right", "top"),
        "7B nu4 +anchor1k":   (-14, -12, "right", "top"),
        "7B nu4+sink1+anc1k": (12, 10, "left", "bottom"),
        "14B r64 +anchor1k":  (-10, 6, "right", "bottom"),
        "32B r64s480 +anc1k (est.)": (8, -18, "left", "top"),
        "3B nu4":             (9, -12, "left", "top"),
        "3B nu4+anc128": (10, 8, "left", "bottom"),
        "3B nu4+sink1+anc1k": (6, -16, "left", "top"),
        "3B G2n8-XL m128+sink1\nSTRICT DOMINANCE vs 7B native\n+.078 [+.042,+.115], 2-rig TTFT": (26, 22, "left", "bottom"),
        "7B G2n8-long m1024+sink1\n14B-native parity @ 1.17\u00d7 speed": (12, 12, "left", "bottom"),
        "14B G2n8-r64 m1024+sink1": (-14, 30, "right", "bottom"),
    }
    # display label -> ARMS key (two labels carry their note text)
    DISPLAY = {
        "3B G2n8-XL m128+sink1\nSTRICT DOMINANCE vs 7B native\n+.078 [+.042,+.115], 2-rig TTFT": "3B G2n8-XL m128+sink1",
        "7B G2n8-long m1024+sink1\n14B-native parity @ 1.17\u00d7 speed": "7B G2n8-long m1024+sink1",
    }
    arm_keys = {v: k for k, v in DISPLAY.items()}
    # ---- transfer-arm Pareto frontier (gold) ----
    transfer_pts = sorted((NATIVE_72B_32K_MS / ms, acc) for label, (ms, acc, kind) in ARMS.items()
                          if kind in ("transfer", "transfer2", "anchor", "new3b", "g2n8"))
    pareto = []
    best = -1
    for sp, acc in sorted(transfer_pts, key=lambda t: -t[0]):  # fastest first
        if acc > best:
            pareto.append((sp, acc)); best = acc
    pareto = sorted(pareto)
    ax.plot([p[0] for p in pareto], [p[1] for p in pareto], color="#b8860b", lw=2.5, alpha=0.65,
            zorder=2, label="_nolegend_", drawstyle="steps-post")
    for label, (ms, acc, kind) in ARMS.items():
        speed = NATIVE_72B_32K_MS / ms
        kw = dict(STYLE[kind]); s = kw.pop("s", 130)
        ax.scatter(speed, acc, s=s, zorder=4 if kind == "anchor" else 3, **kw)
        disp = arm_keys.get(label, label)
        dx, dy, ha, va = OFFSETS.get(disp, (9, 2, "left", "center"))
        needs_leader = (dx * dx + dy * dy) ** 0.5 > 14
        ax.annotate(
            disp, (speed, acc), xytext=(dx, dy), textcoords="offset points",
            fontsize=10, ha=ha, va=va, color=STYLE[kind]["color"], zorder=6,
            fontweight="bold" if kind != "native" else "normal",
            arrowprops=(dict(arrowstyle="-", color="#aaaaaa", lw=0.8, shrinkA=2, shrinkB=4)
                        if needs_leader else None),
        )
    ax.axhline(ARMS["72B native"][1], color="k", ls=":", lw=1, alpha=0.6)
    ax.axhline(QONLY_FLOOR, color="#8899aa", ls="--", lw=1)
    ax.text(1.03, QONLY_FLOOR + 0.004, "72B no-document floor", fontsize=8.5, color="#667788")
    ax.text(1.35, ARMS["72B native"][1] + 0.004, "native 72B quality", fontsize=8.5, color="k")
    ax.set_xscale(xscale)
    if xscale == "log":
        ticks = [1, 2, 4, 8, 16, 24]
    else:
        ticks = [1, 4, 8, 12, 16, 20, 24]
        ax.set_xlim(0, 25.5)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{tick}×" for tick in ticks])
    ax.set_xlabel(f"TTFT speedup vs native 72B at 32k context ({xscale} scale)")
    ax.set_ylabel("mean accuracy, long probes (QuALITY + ContractNLI, letters, n=150)")
    ax.set_title(f"Quality vs speed, all arms @32k ({xscale} x-axis)")
    ax.grid(alpha=0.25, which="both")
    if show_legend:
        ax.legend(handles=FRONTIER_LEGEND, loc="lower left", fontsize=9)


fig = plt.figure(figsize=(16, 7.6), layout="constrained")
grid = fig.add_gridspec(1, 2, width_ratios=[1.3, 1])
ax_log = fig.add_subplot(grid[0, 0])
ax2 = fig.add_subplot(grid[0, 1])

plot_frontier(ax_log, "log", show_legend=True)

srcs = ("1.5B", "3B", "3B s+a1k", "3B G2n8", "7B", "7B nu4", "7B sink+anc", "7B G2n8", "14B", "14B r64+anc", "14B G2n8r64", "32B s480+anc")
colors = {"1.5B": "#1f77b4", "3B": "#e6550d", "3B s+a1k": "#a63603", "3B G2n8": "#1a9850", "7B G2n8": "#66bd63", "14B G2n8r64": "#006837", "7B": "#ff7f0e", "7B nu4": "#9467bd", "7B nu4+anc": "#2ca02c",
          "14B": "#2ca02c", "14B r64": "#17becf", "14B r64+anc": "#d62728", "32B": "#8c564b"}
colors["14B"] = "#8ab52a"
colors["7B sink+anc"] = "#e377c2"
colors["32B s480+anc"] = "#7f3fbf"
markers = {s: ("^" if s.endswith("+anc") else "D") for s in srcs}
for bi, (bench, d) in enumerate(PER_BENCH.items()):
    for si, src in enumerate(srcs):
        if src not in d:
            continue
        a, ab = d[src]
        xpos = bi + (si - 5.5) * 0.078
        ax2.plot([xpos, xpos], [a, ab], color=colors[src], lw=1.4, alpha=0.8)
        ax2.scatter([xpos], [a], marker="o", color=colors[src], s=40)
        ax2.scatter([xpos], [ab], marker=markers[src], color=colors[src], s=52)
    ax2.hlines(d["B"], bi - 0.42, bi + 0.42, color="k", ls=":", lw=1.4)
    if d["floor"] is not None:
        ax2.hlines(d["floor"], bi - 0.42, bi + 0.42, color="#8899aa", ls="--", lw=1.2)
ax2.set_xticks(range(len(PER_BENCH)))
ax2.set_xticklabels(list(PER_BENCH))
ax2.set_ylabel("accuracy")
ax2.set_title("Per bench: ● native source → ◆/▲ its transfer\n(▲ = + anchor m=1024; dotted = native 72B, dashed = no-doc floor)")
ax2.grid(axis="y", alpha=0.25)
ax2.legend(handles=[Line2D([], [], marker=markers[s], ls="", color=colors[s], label=s) for s in srcs],
           loc="lower left", fontsize=8.5)

fig.suptitle("Qwen2.5 \u2192 72B KV-cache transfer \u2014 FINAL frontier, rounds 1-5 (2026-10-18): best arms + transfer Pareto",
             fontsize=13)
out = "frontier-quality-vs-speedup-v8.png"
fig.savefig(out, dpi=180)
print(f"wrote {out}")
