#!/usr/bin/env python3
"""Performance vs TTFT-speedup frontier: every arm (native ladder + transfer pairs) at 32k context.

Quality axis = mean letters accuracy over the two LONG probe benches (QuALITY, ContractNLI),
n=150 paired rows (the long benches are where transfer is meant to be used; ARC's full-prompt
transfer is a different regime, shown in the companion panel).
Speed axis = TTFT speedup vs native 72B at 32k (p50; sources: native prefill+1tok on one H100,
transfer: A prefill + map + B 1-token decode on the same 3xH100 B instance as native B).

All numbers measured 2026-10-15 (REPORT.md); this script only draws.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NATIVE_72B_32K_MS = 12180.0

# arm -> (TTFT ms @32k, mean long-probe acc, kind)
ARMS = {
    "1.5B native":   (497.0,  (0.553 + 0.467) / 2, "native"),
    "7B native":     (1453.0, (0.707 + 0.507) / 2, "native"),
    "14B native":    (3267.0, (0.807 + 0.680) / 2, "native"),
    "32B native":    (5805.0, (0.880 + 0.720) / 2, "native"),
    "72B native":    (12180.0, (0.880 + 0.767) / 2, "target"),
    "1.5B→72B":      (900.0,  (0.473 + 0.627) / 2, "transfer"),
    "7B→72B v0":     (1975.0, (0.520 + 0.533) / 2, "transfer"),
    "7B→72B nu4":    (2214.0, (0.680 + 0.687) / 2, "transfer2"),  # champion TTFT re-measured (x5.46)
    "14B→72B v0":    (4003.0, (0.633 + 0.507) / 2, "transfer"),
    "14B→72B r64":   (4003.0, (0.720 + 0.660) / 2, "transfer2"),
    "32B→72B":       (6571.0, (0.580 + 0.667) / 2, "transfer"),
}
QONLY_FLOOR = (0.456 + 0.468) / 2  # 72B without the document

PER_BENCH = {
    "QuALITY": {"B": 0.880, "floor": 0.456,
                "1.5B": (0.553, 0.473), "7B": (0.707, 0.520), "7B nu4": (0.707, 0.680),
                "14B": (0.807, 0.633), "14B r64": (0.807, 0.720), "32B": (0.880, 0.580)},
    "ContractNLI": {"B": 0.767, "floor": 0.468,
                    "1.5B": (0.467, 0.627), "7B": (0.507, 0.533), "7B nu4": (0.507, 0.687),
                    "14B": (0.680, 0.507), "14B r64": (0.680, 0.660), "32B": (0.720, 0.667)},
    "ARC-C (full-prompt)": {"B": 0.960, "floor": None,
                            "1.5B": (0.767, 0.240), "7B": (0.887, 0.673),
                            "14B": (0.947, 0.900), "32B": (0.967, 0.933)},
}

STYLE = {"native": dict(marker="o", color="#555555"), "transfer": dict(marker="D", color="#d62728"),
         "transfer2": dict(marker="D", color="#9467bd"), "target": dict(marker="*", color="#000000", s=360)}

FRONTIER_LEGEND = [
    Line2D([], [], marker="o", ls="", color="#555555", label="native small model"),
    Line2D([], [], marker="D", ls="", color="#d62728", label="KVLingo transfer →72B (1013 recipe)"),
    Line2D([], [], marker="D", ls="", color="#9467bd", label="iterated transfer (best knob)"),
    Line2D([], [], marker="*", ls="", color="k", markersize=14, label="native 72B"),
]


def plot_frontier(ax, xscale, show_legend=False):
    """Draw the same quality/speed frontier with the requested x-axis scale."""
    for label, (ms, acc, kind) in ARMS.items():
        speed = NATIVE_72B_32K_MS / ms
        kw = dict(STYLE[kind]); s = kw.pop("s", 130)
        ax.scatter(speed, acc, s=s, zorder=3, label=None, **kw)
        label_x = speed * 1.07 if xscale == "log" else speed + 0.45
        ax.annotate(label, (label_x, acc + 0.006), fontsize=10,
                    color=STYLE[kind]["color"], fontweight="bold" if kind != "native" else "normal")
    # Connect each source's native result to its best 72B transfer.
    for src, tname in (("1.5B", "1.5B→72B"), ("7B", "7B→72B nu4"),
                       ("14B", "14B→72B r64"), ("32B", "32B→72B")):
        n_ms, n_acc, _ = ARMS[f"{src} native"]; t_ms, t_acc, _ = ARMS[tname]
        ax.annotate("", xy=(NATIVE_72B_32K_MS / t_ms, t_acc),
                    xytext=(NATIVE_72B_32K_MS / n_ms, n_acc),
                    arrowprops=dict(arrowstyle="->", color="#bbbbbb", lw=1.2))
    ax.axhline(ARMS["72B native"][1], color="k", ls=":", lw=1, alpha=0.6)
    ax.axhline(QONLY_FLOOR, color="#8899aa", ls="--", lw=1)
    ax.text(1.03, QONLY_FLOOR + 0.004, "72B no-document floor", fontsize=8.5, color="#667788")
    ax.text(1.03, ARMS["72B native"][1] + 0.004, "native 72B quality", fontsize=8.5, color="k")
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
                 "arrows: source native → its 72B transfer")
    ax.grid(alpha=0.25, which="both")
    if show_legend:
        ax.legend(handles=FRONTIER_LEGEND, loc="lower left", fontsize=9)


fig = plt.figure(figsize=(14.5, 11), layout="constrained")
grid = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.28)
ax_log = fig.add_subplot(grid[0, 0])
ax_linear = fig.add_subplot(grid[1, 0])
ax2 = fig.add_subplot(grid[:, 1])

plot_frontier(ax_log, "log", show_legend=True)
plot_frontier(ax_linear, "linear")

x = range(3); width = 0.35
srcs = ("1.5B", "7B", "7B nu4", "14B", "14B r64", "32B")
colors = {"1.5B": "#1f77b4", "7B": "#ff7f0e", "7B nu4": "#9467bd", "14B": "#2ca02c", "14B r64": "#17becf", "32B": "#8c564b"}
for bi, (bench, d) in enumerate(PER_BENCH.items()):
    for si, src in enumerate(srcs):
        if src not in d:
            continue
        a, ab = d[src]
        xpos = bi + (si - 2.5) * 0.14
        ax2.plot([xpos, xpos], [a, ab], color=colors[src], lw=1.4, alpha=0.8)
        ax2.scatter([xpos], [a], marker="o", color=colors[src], s=46)
        ax2.scatter([xpos], [ab], marker="D", color=colors[src], s=52)
    ax2.hlines(d["B"], bi - 0.38, bi + 0.38, color="k", ls=":", lw=1.4)
    if d["floor"] is not None:
        ax2.hlines(d["floor"], bi - 0.38, bi + 0.38, color="#8899aa", ls="--", lw=1.2)
ax2.set_xticks(list(x))
ax2.set_xticklabels(list(PER_BENCH))
ax2.set_ylabel("accuracy")
ax2.set_title("Per bench: ● native source → ◆ its transfer\n(dotted = native 72B, dashed = no-doc floor)")
ax2.grid(axis="y", alpha=0.25)
ax2.legend(handles=[Line2D([], [], marker="s", ls="", color=colors[s], label=s) for s in srcs],
           loc="lower left", fontsize=9)

fig.suptitle("Qwen2.5 source ladder → 72B KV-cache transfer (KVLingo generic + iterations, 2026-10-15)", fontsize=13)
fig.savefig("frontier-quality-vs-speedup.png", dpi=180)
print("wrote frontier-quality-vs-speedup.png")
