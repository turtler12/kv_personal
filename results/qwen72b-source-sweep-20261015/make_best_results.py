#!/usr/bin/env python3
"""Best-results plot: for each source, only its BEST transfer config vs the native ladder.

Left: quality-vs-TTFT-speedup frontier @32k (best arms only, iteration deltas as arrows).
Right: grouped bars per probe bench — source native vs best transfer vs 72B native.
All numbers measured 2026-10-15 (per-question records in the kvt eval caches; see ITERATION-REPORT.md).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NATIVE_72B_MS = 12180.0

# label -> (ttft_ms@32k, quality mean of QuALITY+ContractNLI, kind)
ARMS = {
    "1.5B native": (497.0,  0.510, "native"),
    "7B native":   (1453.0, 0.607, "native"),
    "14B native":  (3267.0, 0.744, "native"),
    "32B native":  (5805.0, 0.800, "native"),
    "72B native":  (12180.0, 0.824, "target"),
    "1.5B→72B (best: v0)":     (900.0,  0.550, "best"),
    "7B→72B (best: ν4)":       (2214.0, 0.684, "best"),
    "14B→72B (best: rank64)":  (4003.0, 0.690, "best"),
    "32B→72B (best: v0)":      (6571.0, 0.623, "best"),
}
BASELINES = {  # pre-iteration transfer quality, for the improvement arrows
    "7B→72B (best: ν4)": 0.527,
    "14B→72B (best: rank64)": 0.570,
}

BENCH = {
    "QuALITY\n(B=.880)": {
        "native": {"1.5B": 0.553, "7B": 0.707, "14B": 0.807, "32B": 0.880},
        "best":   {"1.5B": 0.473, "7B": 0.680, "14B": 0.720, "32B": 0.580},
    },
    "ContractNLI\n(B=.767)": {
        "native": {"1.5B": 0.467, "7B": 0.507, "14B": 0.680, "32B": 0.720},
        "best":   {"1.5B": 0.627, "7B": 0.687, "14B": 0.660, "32B": 0.667},
    },
}
B_NATIVE = {"QuALITY\n(B=.880)": 0.880, "ContractNLI\n(B=.767)": 0.767}
FLOOR = {"QuALITY\n(B=.880)": 0.456, "ContractNLI\n(B=.767)": 0.468}

fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.2, 1]})

ax = axes[0]
STYLE = {"native": dict(marker="o", color="#555555", s=140),
         "best": dict(marker="D", color="#7b2d8b", s=170),
         "target": dict(marker="*", color="k", s=400)}
for label, (ms, q, kind) in ARMS.items():
    sp = NATIVE_72B_MS / ms
    ax.scatter(sp, q, zorder=3, **STYLE[kind])
    off = -0.025 if "32B→72B" in label else 0.008
    ha = "center" if kind == "target" else "left"
    ax.annotate(label, (sp * 1.05, q + off), fontsize=9.5,
                color=STYLE[kind]["color"], fontweight="bold" if kind == "best" else "normal", ha="left")
for label, q0 in BASELINES.items():
    ms, q1, _ = ARMS[label]
    sp = NATIVE_72B_MS / ms
    ax.annotate("", xy=(sp, q1 - 0.006), xytext=(sp, q0),
                arrowprops=dict(arrowstyle="-|>", color="#2ca02c", lw=2))
    ax.scatter([sp], [q0], marker="D", s=60, facecolor="none", edgecolor="#bbbbbb", zorder=2)
    ax.text(sp * 1.04, (q0 + q1) / 2, f"+{q1 - q0:.2f}\niterated", fontsize=8.5, color="#2ca02c")
ax.axhline(0.824, color="k", ls=":", lw=1, alpha=0.6)
ax.axhline(0.462, color="#8899aa", ls="--", lw=1)
ax.text(1.02, 0.826, "native 72B", fontsize=8.5)
ax.text(1.02, 0.465, "72B no-document floor", fontsize=8.5, color="#667788")
ax.set_xscale("log")
ax.set_xticks([1, 2, 4, 8, 16, 24]); ax.set_xticklabels(["1×", "2×", "4×", "8×", "16×", "24×"])
ax.set_xlabel("TTFT speedup vs native 72B @32k (log)")
ax.set_ylabel("mean accuracy (QuALITY + ContractNLI, n=150)")
ax.set_title("Best transfer per source vs the native ladder\n(green arrows = gain from today's iteration)")
ax.grid(alpha=0.25, which="both")
ax.legend(handles=[
    Line2D([], [], marker="o", ls="", color="#555555", label="native model"),
    Line2D([], [], marker="D", ls="", color="#7b2d8b", label="best KV transfer →72B"),
    Line2D([], [], marker="*", ls="", color="k", markersize=14, label="native 72B"),
], loc="lower left", fontsize=9)

ax2 = axes[1]
srcs = ["1.5B", "7B", "14B", "32B"]
w = 0.11
for bi, (bench, d) in enumerate(BENCH.items()):
    for si, s in enumerate(srcs):
        x0 = bi + (si - 1.5) * (2.3 * w)
        ax2.bar(x0 - w / 2, d["native"][s], w, color="#999999",
                label="source native" if bi == 0 and si == 0 else None)
        ax2.bar(x0 + w / 2, d["best"][s], w, color="#7b2d8b",
                label="best transfer →72B" if bi == 0 and si == 0 else None)
        ax2.text(x0, max(d["native"][s], d["best"][s]) + 0.012, s, ha="center", fontsize=8.5)
    ax2.hlines(B_NATIVE[bench], bi - 0.42, bi + 0.42, color="k", ls=":", lw=1.6,
               label="native 72B" if bi == 0 else None)
    ax2.hlines(FLOOR[bench], bi - 0.42, bi + 0.42, color="#8899aa", ls="--", lw=1.2,
               label="72B no-doc floor" if bi == 0 else None)
ax2.set_xticks(range(len(BENCH))); ax2.set_xticklabels(list(BENCH))
ax2.set_ylim(0.4, 0.95)
ax2.set_ylabel("accuracy")
ax2.set_title("Per bench: native source vs its best transfer")
ax2.grid(axis="y", alpha=0.25)
ax2.legend(loc="upper left", fontsize=9)

fig.suptitle("Qwen2.5 → 72B KV-cache transfer: BEST RESULTS after iteration (2026-10-15)", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("best-results.png", dpi=180)
print("wrote best-results.png")
