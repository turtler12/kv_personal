#!/usr/bin/env python3
"""Frontier v5: quality vs TTFT speedup @32k — full campaign (rounds 1+2).

v5 over v4: adds the round-2 arms — 32B→72B r64_s480 (± anchor1024, TTFT estimated
from the v0 32B transfer measurement) and 7B ν4+sink1+anchor1024 (best 7B arm;
sink splice cost ≈ 0). Measured anchor TTFT for 7B/14B from ttft_bench --anchor-m.

This script only draws.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RAW = Path(__file__).resolve().parent.parent / "raw"


def _anchor_ms(name: str) -> dict:
    d = json.loads((RAW / name).read_text())["lengths"]["32768"]["anchor"]
    return {int(m): v["transfer_ms_p50"] for m, v in d.items()}


TTFT_7B = _anchor_ms("ttft-anchor-7b.json")    # {0: ..., 1024: ...} measured ms
TTFT_14B = _anchor_ms("ttft-anchor-14b.json")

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
    "7B→72B nu4":    (2214.0, (0.680 + 0.687) / 2, "transfer2"),
    "14B→72B v0":    (4003.0, (0.633 + 0.507) / 2, "transfer"),
    "14B→72B r64":   (4003.0, (0.720 + 0.660) / 2, "transfer2"),
    "32B→72B":       (6571.0, (0.580 + 0.667) / 2, "transfer"),
    # NEW in v4: MEASURED end-to-end anchor TTFT (ttft_bench --anchor-m, p50 of 10)
    "7B nu4 +anchor1k":  (TTFT_7B[1024], (0.753 + 0.680) / 2, "anchor"),
    "14B r64 +anchor1k": (TTFT_14B[1024], (0.767 + 0.713) / 2, "anchor"),
    # NEW in v5 (round 2): best 7B arm (sink1 cost ~0 on top of anchor); 32B r64_s480 line.
    # 32B anchor TTFT estimated: v0 transfer 6571 ms + measured 14B anchor delta ~911 ms.
    "7B nu4+sink1+anc1k": (TTFT_7B[1024], (0.760 + 0.720) / 2, "anchor"),
    "32B r64s480":        (6571.0, (0.733 + 0.693) / 2, "transfer2"),
    "32B r64s480 +anc1k (est.)": (6571.0 + 911.0, (0.753 + 0.747) / 2, "anchor"),
}
QONLY_FLOOR = (0.456 + 0.468) / 2

PER_BENCH = {
    "QuALITY": {"B": 0.880, "floor": 0.456,
                "1.5B": (0.553, 0.473), "7B": (0.707, 0.520), "7B nu4": (0.707, 0.680),
                "7B nu4+anc": (0.707, 0.753),
                "14B": (0.807, 0.633), "14B r64": (0.807, 0.720),
                "14B r64+anc": (0.807, 0.767), "32B": (0.880, 0.580),
                "7B sink+anc": (0.707, 0.760), "32B s480+anc": (0.880, 0.753)},
    "ContractNLI": {"B": 0.767, "floor": 0.468,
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
         "transfer": dict(marker="D", color="#d62728"),
         "transfer2": dict(marker="D", color="#9467bd"),
         "anchor": dict(marker="^", color="#2ca02c", s=170),
         "target": dict(marker="*", color="#000000", s=360)}

FRONTIER_LEGEND = [
    Line2D([], [], marker="o", ls="", color="#555555", label="native small model"),
    Line2D([], [], marker="D", ls="", color="#d62728", label="KVLingo transfer →72B (1013 recipe)"),
    Line2D([], [], marker="D", ls="", color="#9467bd", label="iterated transfer (best knob)"),
    Line2D([], [], marker="^", ls="", color="#2ca02c", label="+ anchor recompute m=1024 (measured)"),
    Line2D([], [], marker="*", ls="", color="k", markersize=14, label="native 72B"),
]


def plot_frontier(ax, xscale, show_legend=False):
    # explicit label placement: (dx multiplier for log, dy, ha)
    LABEL_POS = {
        "1.5B native":        (1.07, -0.004, "left"),
        "7B native":          (1.07, 0.002, "left"),
        "14B native":         (1.06, -0.022, "left"),
        "32B native":         (1.07, 0.004, "left"),
        "72B native":         (1.05, -0.018, "left"),
        "1.5B\u219272B":      (1.07, 0.008, "left"),
        "7B\u219272B v0":     (1.07, -0.014, "left"),
        "7B\u219272B nu4":    (1.07, -0.012, "left"),
        "14B\u219272B v0":    (1.07, -0.004, "left"),
        "14B\u219272B r64":   (0.93, -0.022, "right"),
        "32B\u219272B":       (1.07, -0.004, "left"),
        "7B nu4 +anchor1k":   (1.06, -0.016, "left"),
        "14B r64 +anchor1k":  (0.94, 0.012, "right"),
        "7B nu4+sink1+anc1k": (1.08, 0.016, "left"),
        "32B r64s480":        (1.06, -0.016, "left"),
        "32B r64s480 +anc1k (est.)": (1.00, 0.022, "center"),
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
    for base, anc in (("7B→72B nu4", "7B nu4+sink1+anc1k"), ("14B→72B r64", "14B r64 +anchor1k"),
                      ("32B r64s480", "32B r64s480 +anc1k (est.)")):
        b_ms, b_acc, _ = ARMS[base]; a_ms, a_acc, _ = ARMS[anc]
        ax.annotate("", xy=(NATIVE_72B_32K_MS / a_ms, a_acc),
                    xytext=(NATIVE_72B_32K_MS / b_ms, b_acc),
                    arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.6))
    ax.axhline(ARMS["72B native"][1], color="k", ls=":", lw=1, alpha=0.6)
    ax.axhline(QONLY_FLOOR, color="#8899aa", ls="--", lw=1)
    ax.text(1.03, QONLY_FLOOR + 0.004, "72B no-document floor", fontsize=8.5, color="#667788")
    ax.text(1.35, ARMS["72B native"][1] + 0.004, "native 72B quality", fontsize=8.5, color="k")
    # highlight the two best arms
    for name, note, tx, ty in (("32B r64s480 +anc1k (est.)", "best quality: .753/.747 (mean .750)", 0.72, -0.062),
                               ("7B nu4+sink1+anc1k", "best tradeoff: .760/.720 @ 3.8\u00d7 (measured)", 1.45, -0.075)):
        bx = NATIVE_72B_32K_MS / ARMS[name][0]
        by = ARMS[name][1]
        ax.scatter([bx], [by], s=420, facecolors="none", edgecolors="#2ca02c", lw=2.2, zorder=5)
        ax.annotate(note, (bx, by), xytext=(bx * tx, by + ty), fontsize=9.5, color="#1a7a1a",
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

srcs = ("1.5B", "7B", "7B nu4", "7B nu4+anc", "7B sink+anc", "14B", "14B r64", "14B r64+anc", "32B", "32B s480+anc")
colors = {"1.5B": "#1f77b4", "7B": "#ff7f0e", "7B nu4": "#9467bd", "7B nu4+anc": "#2ca02c",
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
        xpos = bi + (si - 4.5) * 0.09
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

fig.suptitle("Qwen2.5 source ladder \u2192 72B KV-cache transfer + manifold-campaign full campaign rounds 1+2 (2026-10-16)",
             fontsize=13)
out = "frontier-quality-vs-speedup-v5.png"
fig.savefig(out, dpi=180)
print(f"wrote {out}")
