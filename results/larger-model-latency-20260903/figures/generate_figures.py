#!/usr/bin/env python3
"""Generate publication-style figures for the two-H100 70B latency campaign."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VLLM = ROOT / "vllm"

NAVY = "#24476B"
BLUE = "#3D7EA6"
TEAL = "#2A9D8F"
ORANGE = "#E76F51"
GOLD = "#E9C46A"
GRAY = "#6B7280"


def load(name: str) -> dict:
    with (VLLM / name).open() as handle:
        return json.load(handle)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.7,
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "svg.hashsalt": "larger-model-latency-20260903",
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(HERE / f"{stem}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(
        HERE / f"{stem}.svg",
        bbox_inches="tight",
        facecolor="white",
        metadata={"Date": None},
    )
    plt.close(fig)


def final_latency() -> None:
    data = load("fp8-confirmed-analysis.json")
    rows = data["per_prompt"]
    labels = ["Prompt 1", "Prompt 2", "Prompt 3", "Long context", "Aggregate"]
    native = [row["native_median_ms"] for row in rows] + [data["aggregate"]["native_median_ms"]]
    spec = [row["speculative_median_ms"] for row in rows] + [data["aggregate"]["speculative_median_ms"]]
    speedups = [row["speedup"] for row in rows] + [data["aggregate"]["paired_median_speedup"]]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    bars_native = ax.bar(x - width / 2, native, width, color=NAVY, label="Native FP8 70B")
    bars_spec = ax.bar(x + width / 2, spec, width, color=TEAL, label="FP8 70B + AWQ 8B, k=4")
    for index, ratio in enumerate(speedups):
        ax.text(index, max(native[index], spec[index]) + 85, f"{ratio:.2f}×", ha="center", weight="bold")
    ax.bar_label(bars_native, labels=[f"{value / 1000:.2f}s" for value in native], padding=3, fontsize=8)
    ax.bar_label(bars_spec, labels=[f"{value / 1000:.2f}s" for value in spec], padding=3, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("End-to-end latency (ms, lower is better)")
    ax.set_ylim(0, 3350)
    ax.set_title("Confirmed 70B latency reduction on two H100s")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.text(
        0.99,
        0.97,
        "128 forced tokens · 3 repeats/prompt\nExact to native FP8: 12/12",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=GRAY,
    )
    fig.text(
        0.01,
        0.01,
        "Bars are per-prompt medians. Aggregate is the median across all timed requests. Labels show paired speedup.",
        fontsize=8,
        color=GRAY,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "figure_1_confirmed_latency")


def width_frontier() -> None:
    data = load("fp8-width-screen-analysis.json")
    rows = data["rows"]
    widths = [row["draft_width"] for row in rows]
    latency = [row["aggregate_median_ms"] for row in rows]
    geomean = [row["paired_geometric_mean_speedup"] for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    axes[0].plot(widths, latency, marker="o", linewidth=2.2, color=BLUE)
    axes[0].scatter([4], [latency[widths.index(4)]], s=110, color=TEAL, zorder=3, label="selected")
    for x, y in zip(widths, latency):
        axes[0].annotate(f"{y:.0f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center")
    axes[0].set_xticks(widths)
    axes[0].set_xlabel("Draft proposal width k")
    axes[0].set_ylabel("Aggregate median latency (ms)")
    axes[0].set_title("Latency frontier")
    axes[0].legend(frameon=False)

    axes[1].axhline(1.0, color=GRAY, linestyle="--", linewidth=1)
    axes[1].plot(widths, geomean, marker="o", linewidth=2.2, color=ORANGE)
    axes[1].scatter([4], [geomean[widths.index(4)]], s=110, color=TEAL, zorder=3)
    for x, y in zip(widths, geomean):
        axes[1].annotate(f"{y:.3f}×", (x, y), xytext=(0, 8), textcoords="offset points", ha="center")
    axes[1].set_xticks(widths)
    axes[1].set_xlabel("Draft proposal width k")
    axes[1].set_ylabel("Paired geometric-mean speedup")
    axes[1].set_title("Prompt-balanced speedup")
    axes[1].set_ylim(1.25, 1.7)

    fig.suptitle("Proposal-width tuning: wider is not always faster", fontsize=14, weight="bold")
    fig.text(
        0.01,
        0.01,
        "One post-warmup screen run per prompt. All 16 outputs exactly matched native FP8. k=4 was separately confirmed over 12 runs.",
        fontsize=8,
        color=GRAY,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    save(fig, "figure_2_width_frontier")


def optimization_path() -> None:
    bf16 = load("confirmed-analysis.json")
    fp8 = load("fp8-confirmed-analysis.json")
    eager_fp8 = load("native-70b-fp8-screen.json")
    prompt_lookup = load("prompt-lookup-fp8-k4-graph-u85-screen.json")

    labels = [
        "BF16 native\n(eager)",
        "BF16 + draft\n(eager, k=4)",
        "FP8 native\n(eager)",
        "FP8 native\n(compiled)",
        "FP8 prompt\nlookup",
        "FP8 + draft\n(compiled, k=4)",
    ]
    values = [
        bf16["aggregate_median_ms"]["native"],
        bf16["aggregate_median_ms"]["speculative"],
        eager_fp8["median_ms"],
        fp8["aggregate"]["native_median_ms"],
        prompt_lookup["median_ms"],
        fp8["aggregate"]["speculative_median_ms"],
    ]
    colors = [NAVY, BLUE, GRAY, GOLD, ORANGE, TEAL]

    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    bars = ax.bar(np.arange(len(labels)), values, color=colors, width=0.72)
    ax.bar_label(bars, labels=[f"{value / 1000:.2f}s" for value in values], padding=4, fontsize=9, weight="bold")
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylabel("Aggregate median latency (ms, lower is better)")
    ax.set_ylim(0, 5200)
    ax.set_title("Experiment path: quantization only helped after execution-mode tuning")
    ax.annotate(
        "Best: 2.43× vs eager BF16 native*",
        xy=(5, values[5]),
        xytext=(3.7, 900),
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.6},
        color=TEAL,
        weight="bold",
    )
    fig.text(
        0.01,
        0.01,
        "Confirmed bars use 4 prompts × 3 repeats. Screen bars use 4 prompts × 1 run. *FP8 and BF16 are different target precision contracts.",
        fontsize=8,
        color=GRAY,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "figure_3_optimization_path")


def throughput_and_ttft() -> None:
    data = load("fp8-confirmed-analysis.json")
    rows = data["per_prompt"]
    aggregate = data["aggregate"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    throughput = [aggregate["native_generated_tokens_per_second"], aggregate["speculative_generated_tokens_per_second"]]
    bars = axes[0].bar([0, 1], throughput, color=[NAVY, TEAL], width=0.62)
    axes[0].bar_label(bars, labels=[f"{value:.1f}" for value in throughput], padding=4, weight="bold")
    axes[0].set_xticks([0, 1], ["Native FP8", "Speculative k=4"])
    axes[0].set_ylabel("Effective generated tokens/s")
    axes[0].set_ylim(0, 95)
    axes[0].set_title("Throughput improves 51%")

    x = np.arange(4)
    width = 0.36
    native_ttft = [row["native_ttft_median_ms"] for row in rows]
    spec_ttft = [row["speculative_ttft_median_ms"] for row in rows]
    axes[1].bar(x - width / 2, native_ttft, width, color=NAVY, label="Native FP8")
    axes[1].bar(x + width / 2, spec_ttft, width, color=TEAL, label="Speculative k=4")
    axes[1].set_xticks(x, ["P1", "P2", "P3", "Long"])
    axes[1].set_ylabel("TTFT (ms, lower is better)")
    axes[1].set_title("Trade-off: time to first token regresses")
    axes[1].legend(frameon=False)

    fig.suptitle("The winner accelerates decode, not prefill", fontsize=14, weight="bold")
    fig.text(
        0.01,
        0.01,
        "Same confirmed workload: 128 forced tokens, 4 disjoint prompts, 3 timed repetitions after warmup.",
        fontsize=8,
        color=GRAY,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    save(fig, "figure_4_throughput_ttft")


def main() -> None:
    style()
    HERE.mkdir(parents=True, exist_ok=True)
    final_latency()
    width_frontier()
    optimization_path()
    throughput_and_ttft()


if __name__ == "__main__":
    main()
