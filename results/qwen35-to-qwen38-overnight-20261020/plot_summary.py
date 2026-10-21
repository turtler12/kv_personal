#!/usr/bin/env python3
"""Plot canonical Qwen3.5-9B -> Qwen3.8-27B benchmark and TTFT results.

The benchmarked mapped arm is the overnight attention-only stage-2 artifact,
not the later DeltaNet-aware artifacts trained on 2026-10-21.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent

# section, label, native 9B, mapped, native 27B, chance, mapped deployment
ROWS = [
    ("short context · reasoning off", "HellaSwag\nn=500", .850, .622, .892, .25, "M0"),
    ("short context · reasoning off", "PIQA\nn=500", .882, .786, .888, .50, "M0"),
    ("short context · reasoning off", "ARC-Challenge\nn=500", .952, .890, .984, .25, "M0"),
    ("short context · reasoning on", "ZebraLogic\nn=40", .600, .150, .525, .25, "M0"),
    ("long context · reasoning off", "QuALITY\nn=500", .824, .496, .864, .25, "M0"),
    ("long context · reasoning off", "ContractNLI\nn=500", .690, .452, .750, 1 / 3, "M0"),
    ("long context · reasoning off", "BAMBOO PaperQA\nn=84", .857, .726, .881, .25, "M0"),
    ("long context · reasoning off", "LongHealth\nn=200", .855, .450, .855, .20, "M0"),
    ("long context · reasoning off", "LongBench v2\nn=97", .505, .268, .557, .25, "M0"),
    ("long context · reasoning on", "QuALITY\nn=100", .660, .450, .670, .25, "replay 2,048"),
    ("long context · reasoning on", "ContractNLI\nn=100", .530, .600, .560, 1 / 3, "replay 2,048"),
    ("long context · reasoning on", "BAMBOO PaperQA\nn=84", .655, .583, .631, .25, "replay 2,048"),
    ("long context · reasoning on", "LongHealth\nn=100", .600, .450, .630, .20, "replay 2,048"),
    ("long context · reasoning on", "LongBench v2\nn=30", .267, .400, .667, .25, "replay 2,048"),
    ("generation · reasoning off", "DevEval\nn=500", .410, .260, .518, 0, "M0"),
    ("generation · reasoning off", "QMSum recall\nn=100", .456, .184, .475, 0, "replay 2,048"),
    ("generation · reasoning off", "MATH-500\nn=500", .890, .820, .936, 0, "M0"),
    ("generation · reasoning off", "BigCodeBench\nn=500", .494, .212, .614, 0, "M0"),
]

SECTION_LABELS = {
    "short context · reasoning off": "short context\nreasoning off",
    "short context · reasoning on": "short context\nreasoning on",
    "long context · reasoning off": "long context\nreasoning off",
    "long context · reasoning on": "long context\nreasoning on",
    "generation · reasoning off": "generation\nreasoning off",
}

SECTION_COLORS = {
    "short context · reasoning off": "#e7f4e8",
    "short context · reasoning on": "#f9e9e6",
    "long context · reasoning off": "#e7f4e8",
    "long context · reasoning on": "#f9e9e6",
    "generation · reasoning off": "#f9e9e6",
}


def section_spans() -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    start = 0
    current = ROWS[0][0]
    for index, row in enumerate(ROWS[1:], start=1):
        if row[0] != current:
            spans.append((current, start, index - 1))
            current = row[0]
            start = index
    spans.append((current, start, len(ROWS) - 1))
    return spans


def plot_accuracy() -> None:
    n = len(ROWS)
    x = np.arange(n)
    width = 0.24
    source = np.array([row[2] for row in ROWS])
    mapped = np.array([row[3] for row in ROWS])
    target = np.array([row[4] for row in ROWS])

    fig, ax = plt.subplots(figsize=(25, 10.5), constrained_layout=False)
    for section, left, right in section_spans():
        ax.axvspan(left - .55, right + .55, color=SECTION_COLORS[section], zorder=0)
        ax.text(
            (left + right) / 2,
            1.018,
            SECTION_LABELS[section],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
        if right < n - 1:
            ax.axvline(right + .5, color="#444", linestyle="--", linewidth=1.1)

    ax.bar(x - width, source, width, color="white", edgecolor="black", linewidth=1.0, label="Qwen3.5-9B native", zorder=3)
    ax.bar(x, mapped, width, color="#2ca52c", edgecolor="black", linewidth=1.0, label="9B→27B attention-stage-2 transfer", zorder=3)
    ax.bar(x + width, target, width, color="black", edgecolor="black", linewidth=1.0, label="Qwen3.8-27B native", zorder=3)

    for index, row in enumerate(ROWS):
        chance = row[5]
        if chance > 0:
            ax.hlines(chance, index - .42, index + .42, color="#aaa", linewidth=2.0, zorder=4)
        ax.text(index, -.075, row[6], rotation=90, ha="center", va="top", fontsize=7.5, color="#555")

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("accuracy / pass@1 / key-fact recall", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([row[1] for row in ROWS], rotation=90, ha="center", fontsize=9)
    ax.tick_params(axis="x", pad=58)
    ax.grid(axis="y", color="#cfd8dc", linewidth=.7, alpha=.8)
    ax.set_axisbelow(True)
    ax.set_title(
        "Qwen3.5-9B → Qwen3.8-27B hybrid-cache transfer: canonical overnight benchmarks",
        fontsize=18,
        pad=72,
    )
    ax.text(
        .5,
        1.12,
        "Green bars use the benchmarked attention-only stage-2 mapper. M0 = pure cache handoff; replay = final receiver tokens recomputed natively.",
        transform=ax.transAxes,
        ha="center",
        fontsize=10.5,
        color="#333",
    )
    ax.text(
        .5,
        1.085,
        "The newly trained DeltaNet-aware mapper variants are not included yet because their matched downstream evaluation has not run.",
        transform=ax.transAxes,
        ha="center",
        fontsize=10.5,
        color="#8b1e1e",
        fontweight="bold",
    )
    chance_handle = plt.Line2D([0], [0], color="#aaa", linewidth=2, label="chance, where defined")
    ax.legend(
        handles=[
            Patch(facecolor="white", edgecolor="black", label="Qwen3.5-9B native"),
            Patch(facecolor="#2ca52c", edgecolor="black", label="9B→27B mapped"),
            Patch(facecolor="black", edgecolor="black", label="Qwen3.8-27B native"),
            chance_handle,
        ],
        loc="upper center",
        bbox_to_anchor=(.5, 1.19),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.subplots_adjust(left=.055, right=.995, top=.76, bottom=.30)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"qwen35-to-qwen38-benchmark-bars.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_timing() -> None:
    labels = ["Pure handoff\nM0", "Replay\n1,024", "Replay\n2,048", "Replay\n4,096"]
    mapped = np.array([392.2, 501.6, 598.5, 789.4])
    native = np.array([750.0, 765.4, 757.7, 760.9])
    speedup = native / mapped
    saved = native - mapped
    x = np.arange(len(labels))
    width = .34

    fig, ax = plt.subplots(figsize=(12.5, 7.2))
    ax.bar(x - width / 2, mapped, width, color="#2ca52c", edgecolor="black", label="mapped transfer TTFT")
    ax.bar(x + width / 2, native, width, color="black", edgecolor="black", label="native Qwen3.8-27B TTFT")
    for index, (m, n, s, delta) in enumerate(zip(mapped, native, speedup, saved, strict=True)):
        label_box = {"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.4}
        ax.text(
            index - width / 2,
            m + 14,
            f"{m:.1f} ms",
            ha="center",
            fontsize=9,
            fontweight="bold",
            bbox=label_box,
            zorder=5,
        )
        ax.text(
            index + width / 2,
            n + 14,
            f"{n:.1f} ms",
            ha="center",
            fontsize=9,
            bbox=label_box,
            zorder=5,
        )
        color = "#176b17" if s >= 1 else "#9b1c1c"
        ax.text(index, 875, f"{s:.2f}×", ha="center", fontsize=15, fontweight="bold", color=color)
        delta_text = f"{delta:.1f} ms saved" if delta >= 0 else f"{-delta:.1f} ms slower"
        ax.text(index, 835, delta_text, ha="center", fontsize=9, color=color)

    ax.set_ylim(0, 940)
    ax.set_ylabel("time to first token (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.grid(axis="y", color="#d4dce0", linewidth=.8)
    ax.set_axisbelow(True)
    ax.set_title("Qwen3.5-9B → Qwen3.8-27B transfer latency frontier", fontsize=18, pad=20)
    ax.text(
        .5,
        1.01,
        "Two H100 80GB GPUs · median QuALITY context 7,157.5 tokens · 3 warmups + 30 repetitions",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        color="#444",
    )
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"qwen35-to-qwen38-ttft.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_accuracy()
    plot_timing()
    print(OUT / "qwen35-to-qwen38-benchmark-bars.png")
    print(OUT / "qwen35-to-qwen38-ttft.png")
