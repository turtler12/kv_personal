#!/usr/bin/env python3
"""Plot the matched Qwen3.5-9B -> Qwen3.8-27B quality/speed frontier.

Quality uses the five long-context benchmarks with complete M0, replay-1024,
replay-2048, and replay-4096 results. Speed uses the matched two-H100 QuALITY
TTFT protocol reported by the overnight campaign.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent

BENCHMARKS = ["QuALITY", "ContractNLI", "LongHealth", "LongBench v2", "BAMBOO PaperQA"]
NATIVE_9B = np.array([0.824, 0.690, 0.855, 0.505, 0.8571])
M0 = np.array([0.496, 0.452, 0.450, 0.268, 0.7262])
REPLAY_1024 = np.array([0.658, 0.624, 0.550, 0.423, 0.7381])
REPLAY_2048 = np.array([0.720, 0.706, 0.560, 0.454, 0.8095])
REPLAY_4096 = np.array([0.816, 0.756, 0.635, 0.474, 0.8333])
NATIVE_27B = np.array([0.864, 0.750, 0.855, 0.557, 0.8810])

ARMS = [
    ("M0", 1.91, M0, "#167a35"),
    ("Replay 1,024", 1.53, REPLAY_1024, "#35a853"),
    ("Replay 2,048", 1.27, REPLAY_2048, "#7bc96f"),
    ("Replay 4,096", 0.96, REPLAY_4096, "#e59f2a"),
]


def plot() -> None:
    fig = plt.figure(figsize=(18, 11.5))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.25], hspace=0.32)
    ax = fig.add_subplot(grid[0])

    native9_mean = float(NATIVE_9B.mean())
    native27_mean = float(NATIVE_27B.mean())
    means = np.array([values.mean() for _, _, values, _ in ARMS])

    ax.axvspan(1.5, 2.05, color="#e8f5e9", alpha=0.9, label="pre-registered ≥1.5× speed region")
    ax.axhline(native9_mean, color="#666", linestyle="--", linewidth=1.7)
    ax.text(2.035, native9_mean + 0.005, f"9B native mean {native9_mean:.3f}", ha="right", color="#555", fontsize=10)

    # The true nondominated curve includes native 27B and excludes replay 4096,
    # which is slower and less accurate than native 27B on this macro mean.
    frontier_x = [1.0, 1.27, 1.53, 1.91]
    frontier_y = [native27_mean, means[2], means[1], means[0]]
    ax.plot(frontier_x, frontier_y, color="#174f2a", linewidth=2.6, zorder=2)
    ax.scatter([1.0], [native27_mean], s=180, color="black", edgecolor="black", zorder=4)
    ax.annotate(
        f"Native 27B\n{native27_mean:.3f}",
        (1.0, native27_mean),
        xytext=(10, -4),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
    )

    for index, (label, speedup, _, color) in enumerate(ARMS):
        quality = means[index]
        dominated = label == "Replay 4,096"
        marker = "X" if dominated else "o"
        ax.scatter(
            [speedup],
            [quality],
            s=210,
            marker=marker,
            color=color,
            edgecolor="black",
            linewidth=1.2,
            zorder=5,
        )
        offset = (8, -8) if label == "Replay 4,096" else (8, 8)
        note = f"{label}\n{speedup:.2f}×, {quality:.3f}"
        if dominated:
            note += "\ndominated"
        ax.annotate(note, (speedup, quality), xytext=offset, textcoords="offset points", fontsize=10)

    ax.set_xlim(0.90, 2.06)
    ax.set_ylim(0.43, 0.82)
    ax.set_xlabel("TTFT speedup versus native Qwen3.8-27B  →  faster")
    ax.set_ylabel("unweighted mean accuracy across five benchmarks")
    ax.set_title("Quality–speed Pareto frontier", fontsize=17, fontweight="bold", pad=10)
    ax.grid(color="#d7dee2", linewidth=0.8)
    ax.set_axisbelow(True)

    # Bottom panel: the complete matched benchmark matrix behind the macro frontier.
    bars = fig.add_subplot(grid[1])
    x = np.arange(len(BENCHMARKS))
    width = 0.13
    series = [
        ("Qwen3.5-9B native", NATIVE_9B, "white"),
        ("M0 · 1.91×", M0, "#167a35"),
        ("Replay 1,024 · 1.53×", REPLAY_1024, "#35a853"),
        ("Replay 2,048 · 1.27×", REPLAY_2048, "#7bc96f"),
        ("Replay 4,096 · 0.96×", REPLAY_4096, "#e59f2a"),
        ("Qwen3.8-27B native · 1.00×", NATIVE_27B, "black"),
    ]
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * width
    for offset, (label, values, color) in zip(offsets, series, strict=True):
        bars.bar(x + offset, values, width, color=color, edgecolor="black", linewidth=0.8, label=label, zorder=3)

    bars.set_ylim(0.20, 0.93)
    bars.set_ylabel("accuracy")
    bars.set_xticks(x)
    bars.set_xticklabels(BENCHMARKS, fontsize=11)
    bars.set_title("All benchmarks with complete matched replay-length results", fontsize=16, fontweight="bold", pad=10)
    bars.grid(axis="y", color="#d7dee2", linewidth=0.8)
    bars.set_axisbelow(True)
    bars.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=10)

    fig.suptitle(
        "Qwen3.5-9B → Qwen3.8-27B hybrid-cache transfer",
        fontsize=22,
        y=0.985,
    )
    fig.text(
        0.5,
        0.952,
        "Quality uses full canonical long-context screens; speed uses two H100s and the 7,157.5-token median QuALITY timing protocol.",
        ha="center",
        fontsize=11,
        color="#333",
    )
    fig.text(
        0.5,
        0.928,
        "The common TTFT speed for each deployment arm is applied across benchmark bars; it was not remeasured independently per dataset.",
        ha="center",
        fontsize=10,
        color="#8b1e1e",
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.12)

    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"qwen35-to-qwen38-pareto-frontier.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot()
    print(OUT / "qwen35-to-qwen38-pareto-frontier.png")
