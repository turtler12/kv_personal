#!/usr/bin/env python3
"""Plot the current Qwen3.5-9B -> Qwen3.8-27B quality/TTFT frontier."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
BENCHMARKS = ["QuALITY", "ContractNLI", "LongHealth", "LongBench v2", "BAMBOO PaperQA"]
NATIVE_9B = np.array([0.83, 0.76, 0.85, 0.5051546392, 0.8571428571])
STAGE1 = np.array([0.69, 0.56, 0.72, 0.3711340206, 0.8928571429])
TASK_CHOICE = np.array([0.81, 0.79, 0.86, 0.4226804124, 0.8928571429])
NATIVE_27B = np.array([0.83, 0.77, 0.90, 0.5567010309, 0.8809523810])

NATIVE_9B_TTFT_MS = 264.555
NATIVE_27B_TTFT_MS = 809.3
TTFT_MS = {
    "cold": 449.877,
    "source-cache hit": 202.986,
    "mapped-cache hit": 51.941,
}


def speed(ms: float) -> float:
    return NATIVE_9B_TTFT_MS / ms


def plot() -> None:
    fig = plt.figure(figsize=(18, 11.5))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.33)
    ax = fig.add_subplot(grid[0])

    native9_mean = float(NATIVE_9B.mean())
    native27_mean = float(NATIVE_27B.mean())
    stage1_mean = float(STAGE1.mean())
    task_mean = float(TASK_CHOICE.mean())

    ax.axhspan(native9_mean, 0.81, color="#e8f5e9", alpha=0.8)
    ax.axvspan(1.0, 5.35, color="#eef7ee", alpha=0.45)
    ax.axhline(native9_mean, color="#666", linestyle="--", linewidth=1.7)
    ax.axvline(1.0, color="#666", linestyle="--", linewidth=1.4)
    ax.text(5.25, native9_mean + 0.004, f"native 9B mean {native9_mean:.3f}", ha="right", color="#555")

    native27_speed = speed(NATIVE_27B_TTFT_MS)
    ax.scatter(native27_speed, native27_mean, s=190, color="black", edgecolor="black", zorder=5)
    ax.annotate(f"Native 27B\n{native27_speed:.2f}×, {native27_mean:.3f}",
                (native27_speed, native27_mean), xytext=(10, -4), textcoords="offset points", fontsize=10)
    ax.scatter(1.0, native9_mean, s=190, color="white", edgecolor="black", linewidth=1.5, zorder=5)
    ax.annotate(f"Native 9B\n1.00×, {native9_mean:.3f}",
                (1.0, native9_mean), xytext=(10, 8), textcoords="offset points", fontsize=10, fontweight="bold")

    deployment = [
        ("Cold grouped map", speed(TTFT_MS["cold"]), task_mean, "#e59f2a", "X"),
        ("Source-cache hit", speed(TTFT_MS["source-cache hit"]), task_mean, "#56b870", "o"),
        ("Mapped-cache hit", speed(TTFT_MS["mapped-cache hit"]), task_mean, "#167a35", "o"),
    ]
    frontier_x = [1.0, speed(TTFT_MS["source-cache hit"]), speed(TTFT_MS["mapped-cache hit"])]
    frontier_y = [native9_mean, task_mean, task_mean]
    ax.plot(frontier_x, frontier_y, color="#174f2a", linewidth=2.6, zorder=2)
    for label, x, y, color, marker in deployment:
        ax.scatter(x, y, s=220, marker=marker, color=color, edgecolor="black", linewidth=1.2, zorder=6)
        offset = (10, -22) if label == "Cold grouped map" else (10, 8)
        ax.annotate(f"{label}\n{x:.2f}×, {y:.3f}", (x, y), xytext=offset,
                    textcoords="offset points", fontsize=10)

    # Show the superseded stage-1 quality at the same exact mapped-cache-hit deployment speed.
    ax.scatter(speed(TTFT_MS["mapped-cache hit"]), stage1_mean, s=170, marker="D",
               color="#9bcf93", edgecolor="black", zorder=5)
    ax.annotate(f"Stage-1 mapped-cache hit\n5.09×, {stage1_mean:.3f}\ndominated",
                (speed(TTFT_MS["mapped-cache hit"]), stage1_mean), xytext=(-12, -48),
                textcoords="offset points", ha="right", fontsize=9)

    ax.set_xlim(0.2, 5.45)
    ax.set_ylim(0.62, 0.81)
    ax.set_xlabel("TTFT speedup versus native Qwen3.5-9B  →  faster")
    ax.set_ylabel("unweighted mean accuracy across five benchmarks")
    ax.set_title("Quality-speed Pareto frontier after grouped task-matched training", fontsize=17, fontweight="bold")
    ax.grid(color="#d7dee2", linewidth=0.8)
    ax.set_axisbelow(True)

    bars = fig.add_subplot(grid[1])
    x = np.arange(len(BENCHMARKS))
    width = 0.19
    series = [
        ("Qwen3.5-9B native", NATIVE_9B, "white"),
        ("Stage-1 mapped", STAGE1, "#9bcf93"),
        ("Grouped task-choice", TASK_CHOICE, "#2faa54"),
        ("Qwen3.8-27B native", NATIVE_27B, "black"),
    ]
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * width
    for offset, (label, values, color) in zip(offsets, series, strict=True):
        bars.bar(x + offset, values, width, color=color, edgecolor="black", linewidth=0.9, label=label, zorder=3)
    bars.set_ylim(0.30, 0.94)
    bars.set_ylabel("accuracy")
    bars.set_xticks(x)
    bars.set_xticklabels(BENCHMARKS, fontsize=11)
    bars.set_title("Canonical five-benchmark screen", fontsize=16, fontweight="bold", pad=10)
    bars.grid(axis="y", color="#d7dee2", linewidth=0.8)
    bars.set_axisbelow(True)
    bars.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, frameon=False, fontsize=10)

    fig.suptitle("Qwen3.5-9B → Qwen3.8-27B hybrid-cache transfer", fontsize=22, y=0.985)
    fig.text(0.5, 0.951,
             "Grouped recurrent coordinates plus task-choice training map the document boundary and optimize answer-choice KL.",
             ha="center", fontsize=11, color="#333")
    fig.text(0.5, 0.927,
             "Mapped-cache-hit TTFT is 51.9 ms versus 264.6 ms native 9B; 32-token generation remains slower on the 27B receiver.",
             ha="center", fontsize=10, color="#8b1e1e", fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.12)

    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"qwen35-task-choice-pareto.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot()
    print(OUT / "qwen35-task-choice-pareto.png")
