#!/usr/bin/env python3
"""Frontier v3: quality vs TTFT speedup @32k, including the manifold-campaign arms
(anchor-tail recompute m=1024 on the 7B nu4 and 14B rank64 mappers).

v3 layout fixes over v2: single log-scale frontier (the linear panel added little),
per-point label placement table (no collisions), highlight box on the campaign-best
arm (14B r64 + anchor1k .767/.713 = mean .740, ~= 14B native .744 at ~3x its speed).

Measured sources:
- Base arms: results/qwen72b-source-sweep-20261015/REPORT.md + make_frontier.py (2026-10-15).
- Anchor accuracies: WORKER1-RESULTS.md (7B nu4 + m=1024: QuALITY .753 / ContractNLI .680)
  and WORKER5-RESULTS.md (14B r64 + m=1024: QuALITY .767 / ContractNLI .713), letters n=150, ctx, seed 0.
- Anchor TTFT: W1B measured ~0.23 ms per recomputed token of B prefill (3xH100) at ~6.6k ctx
  => +~235 ms at m=1024. The 32k points add this to the measured transfer TTFT and are marked
  as estimates (the tail attends over 32k, so true cost is slightly higher).

This script only draws.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NATIVE_72B_32K_MS = 12180.0
ANCHOR_1024_MS = 235.0  # estimated B prefill cost of recomputing 1024 tail tokens

# arm -> (TTFT ms @32k, mean long-probe acc, kind)
ARMS = {
    "1.5B native":   (497.0,  (0.553 + 0.467) / 2, "native"),
    "7B native":     (1453.0, (0.707 + 0.507) / 2, "native"),
    "14B native":    (3267.0, (0.807 + 0.680) / 2, "native"),
    "32B native":    (5805.0, (0.880 + 0.720) / 2, "native"),
    "72B native":    (12180.0, (0.880 + 0.767) / 2, "target"),
    "1.5B→72B":      (900.0,  (0.473 + 0.627) / 2, "transfer"),
    "7B→72B v0":     (1975.0, (0.520 + 0.533) / 2, "transfer"),
    "7B→72B nu4":    (2214.0, (0.680 + 0.687) / 2, "transfer2"),
    "14B→72B v0":    (4003.0, (0.633 + 0.507) / 2, "transfer"),
    "14B→72B r64":   (4003.0, (0.720 + 0.660) / 2, "transfer2"),
    "32B→72B":       (6571.0, (0.580 + 0.667) / 2, "transfer"),
    # NEW (manifold campaign 2026-10-15/16): anchor-tail recompute m=1024
    "7B nu4 +anchor1k":  (2214.0 + ANCHOR_1024_MS, (0.753 + 0.680) / 2, "anchor"),
    "14B r64 +anchor1k": (4003.0 + ANCHOR_1024_MS, (0.767 + 0.713) / 2, "anchor"),
}
QONLY_FLOOR = (0.456 + 0.468) / 2

PER_BENCH = {
    "QuALITY": {"B": 0.880, "floor": 0.456,
                "1.5B": (0.553, 0.473), "7B": (0.707, 0.520), "7B nu4": (0.707, 0.680),
                "7B nu4+anc": (0.707, 0.753),
                "14B": (0.807, 0.633), "14B r64": (0.807, 0.720),
                "14B r64+anc": (0.807, 0.767), "32B": (0.880, 0.580)},
    "ContractNLI": {"B": 0.767, "floor": 0.468,
                    "1.5B": (0.467, 0.627), "7B": (0.507, 0.533), "7B nu4": (0.507, 0.687),
                    "7B nu4+anc": (0.507, 0.680),
                    "14B": (0.680, 0.507), "14B r64": (0.680, 0.660),
                    "14B r64+anc": (0.680, 0.713), "32B": (0.720, 0.667)},
    "ARC-C (full-prompt)": {"B": 0.960, "floor": None,
                            "1.5B": (0.767, 0.240), "7B": (0.887, 0.673),
                            "14B": (0.947, 0.900), "32B": (0.967, 0.933)},
}

STYLE = {"native": dict(marker="o", color="#555555"),
         "transfer": dict(marker="D", color="#d62728"),
         "transfer2": dict(marker="D", color="#9467bd"),
         "anchor": dict(marker="^", color="#2ca02c", s=170),
         "target": dict(marker="*", color="#000000", s=360)}

FRONTIER_LEGEND = [
    Line2D([], [], marker="o", ls="", color="#555555", label="native small model"),
    Line2D([], [], marker="D", ls="", color="#d62728", label="KVLingo transfer →72B (1013 recipe)"),
    Line2D([], [], marker="D", ls="", color="#9467bd", label="iterated transfer (best knob)"),
    Line2D([], [], marker="^", ls="", color="#2ca02c", label="+ anchor recompute m=1024 (TTFT est.)"),
    Line2D([], [], marker="*", ls="", color="k", markersize=14, label="native 72B"),
]


def plot_frontier(ax, xscale, show_legend=False):
    # explicit label placement: (dx multiplier for log, dy, ha)
    LABEL_POS = {
        "1.5B native":        (1.07, -0.004, "left"),
        "7B native":          (1.07, 0.002, "left"),
        "14B native":         (1.06, 0.006, "left"),
        "32B native":         (1.07, 0.004, "left"),
        "72B native":         (1.05, -0.018, "left"),
        "1.5B\u219272B":      (1.07, 0.008, "left"),
        "7B\u219272B v0":     (1.07, -0.014, "left"),
        "7B\u219272B nu4":    (1.07, -0.012, "left"),
        "14B\u219272B v0":    (1.07, -0.004, "left"),
        "14B\u219272B r64":   (0.93, -0.022, "right"),
        "32B\u219272B":       (1.07, -0.004, "left"),
        "7B nu4 +anchor1k":   (1.06, 0.010, "left"),
        "14B r64 +anchor1k":  (0.94, 0.012, "right"),
    }
    for label, (ms, acc, kind) in ARMS.items():
        speed = NATIVE_72B_32K_MS / ms
        kw = dict(STYLE[kind]); s = kw.pop("s", 130)
        ax.scatter(speed, acc, s=s, zorder=4 if kind == "anchor" else 3, **kw)
        mult, dy, ha = LABEL_POS.get(label, (1.07, 0.006, "left"))
        ax.annotate(label, (speed * mult, acc + dy), fontsize=10,
                    ha=ha, color=STYLE[kind]["color"],
                    fontweight="bold" if kind != "native" else "normal")
    # native -> best transfer arrows
    for src, tname in (("1.5B", "1.5B→72B"), ("7B", "7B→72B nu4"),
                       ("14B", "14B→72B r64"), ("32B", "32B→72B")):
        n_ms, n_acc, _ = ARMS[f"{src} native"]; t_ms, t_acc, _ = ARMS[tname]
        ax.annotate("", xy=(NATIVE_72B_32K_MS / t_ms, t_acc),
                    xytext=(NATIVE_72B_32K_MS / n_ms, n_acc),
                    arrowprops=dict(arrowstyle="->", color="#bbbbbb", lw=1.2))
    # transfer -> anchored arrows (the campaign's delta)
    for base, anc in (("7B→72B nu4", "7B nu4 +anchor1k"), ("14B→72B r64", "14B r64 +anchor1k")):
        b_ms, b_acc, _ = ARMS[base]; a_ms, a_acc, _ = ARMS[anc]
        ax.annotate("", xy=(NATIVE_72B_32K_MS / a_ms, a_acc),
                    xytext=(NATIVE_72B_32K_MS / b_ms, b_acc),
                    arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.6))
    ax.axhline(ARMS["72B native"][1], color="k", ls=":", lw=1, alpha=0.6)
    ax.axhline(QONLY_FLOOR, color="#8899aa", ls="--", lw=1)
    ax.text(1.03, QONLY_FLOOR + 0.004, "72B no-document floor", fontsize=8.5, color="#667788")
    ax.text(1.35, ARMS["72B native"][1] + 0.004, "native 72B quality", fontsize=8.5, color="k")
    # highlight the campaign-best arm
    bx = NATIVE_72B_32K_MS / ARMS["14B r64 +anchor1k"][0]
    by = ARMS["14B r64 +anchor1k"][1]
    ax.scatter([bx], [by], s=420, facecolors="none", edgecolors="#2ca02c", lw=2.2, zorder=5)
    ax.annotate("campaign best: .767/.713\n\u2248 14B-native quality, ~3\u00d7 faster",
                (bx, by), xytext=(bx * 0.47, by - 0.052), fontsize=9.5, color="#1a7a1a",
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2))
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
    ax.set_title(f"Quality vs speed, all arms @32k ({xscale} x-axis)\n"
                 "grey arrows: native → transfer; green arrows: + anchor recompute")
    ax.grid(alpha=0.25, which="both")
    if show_legend:
        ax.legend(handles=FRONTIER_LEGEND, loc="lower left", fontsize=9)


fig = plt.figure(figsize=(16, 7.6), layout="constrained")
grid = fig.add_gridspec(1, 2, width_ratios=[1.3, 1])
ax_log = fig.add_subplot(grid[0, 0])
ax2 = fig.add_subplot(grid[0, 1])

plot_frontier(ax_log, "log", show_legend=True)

srcs = ("1.5B", "7B", "7B nu4", "7B nu4+anc", "14B", "14B r64", "14B r64+anc", "32B")
colors = {"1.5B": "#1f77b4", "7B": "#ff7f0e", "7B nu4": "#9467bd", "7B nu4+anc": "#2ca02c",
          "14B": "#2ca02c", "14B r64": "#17becf", "14B r64+anc": "#d62728", "32B": "#8c564b"}
colors["14B"] = "#8ab52a"  # avoid clashing with the anchor green
markers = {s: ("^" if s.endswith("+anc") else "D") for s in srcs}
for bi, (bench, d) in enumerate(PER_BENCH.items()):
    for si, src in enumerate(srcs):
        if src not in d:
            continue
        a, ab = d[src]
        xpos = bi + (si - 3.5) * 0.105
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

fig.suptitle("Qwen2.5 source ladder \u2192 72B KV-cache transfer + manifold-campaign anchor arms (2026-10-16)",
             fontsize=13)
out = "frontier-quality-vs-speedup-v3.png"
fig.savefig(out, dpi=180)
print(f"wrote {out}")
