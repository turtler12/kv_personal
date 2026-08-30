#!/usr/bin/env python3
"""Generate three minimal, paper-style figures from saved experiment artifacts."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent

ARM_LABELS = {
    "native_draft_greedy": "Native 8B",
    "native_target_greedy": "Native 32B",
    "mapped_cache_approximate_speculative": "Mapped 8B→32B",
}
COLORS = {
    "native_draft_greedy": "#0072B2",
    "native_target_greedy": "#333333",
    "mapped_cache_approximate_speculative": "#D55E00",
}


def load(name: str) -> dict:
    payload = json.loads((SOURCE / name).read_text())
    if payload["status"] != "complete":
        raise ValueError(f"incomplete source artifact: {name}")
    return payload


def median(rows: list[dict], key: str) -> float:
    return float(statistics.median(float(row[key]) for row in rows))


def geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def common_prefix(left: list[int], right: list[int]) -> int:
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return min(len(left), len(right))


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "DejaVu Serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "savefig.facecolor": "white",
            "svg.hashsalt": "kv-transfer-results-b0-v1",
        }
    )


def finish(fig: plt.Figure, stem: str, caption: str) -> None:
    fig.text(0.5, 0.015, caption, ha="center", va="bottom", fontsize=8.5)
    fig.savefig(HERE / f"{stem}.png", dpi=220, bbox_inches="tight", metadata={"Date": None})
    fig.savefig(HERE / f"{stem}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def figure_1_latency_throughput() -> None:
    rows = load("direct-8k-k1.json")["results"]
    arms = list(ARM_LABELS)
    points = {}
    for arm in arms:
        arm_rows = [row for row in rows if row["arm"] == arm]
        points[arm] = (
            median(arm_rows, "ttft_ms"),
            median(arm_rows, "committed_tokens_per_second"),
        )

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    offsets = {
        "native_draft_greedy": (8, -14),
        "native_target_greedy": (-58, 10),
        "mapped_cache_approximate_speculative": (8, 10),
    }
    for arm in arms:
        x, y = points[arm]
        ax.scatter(x, y, s=48, color=COLORS[arm], edgecolor="black", linewidth=0.5, zorder=3)
        ax.annotate(ARM_LABELS[arm], (x, y), xytext=offsets[arm], textcoords="offset points")
    ax.set_title("Latency–throughput trade-off")
    ax.set_xlabel("Time to first token (ms; lower is better)")
    ax.set_ylabel("Committed tokens per second (higher is better)")
    ax.set_xlim(250, 1300)
    ax.set_ylim(0, 30)
    ax.grid(True, color="#D9D9D9", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(bottom=0.20)
    finish(
        fig,
        "figure_1_latency_throughput",
        "Median of three runs on one 8K-token prompt; 16 generated tokens per run.",
    )


def figure_2_width_speedup() -> None:
    widths = [1, 2, 4, 8]
    ttft_speedups = []
    total_speedups = []
    for width in widths:
        rows = load(f"direct-wikitext-8k-4prompt-repair256-k{width}.json")["results"]
        prompt_ttft = []
        prompt_total = []
        for prompt in range(4):
            native = [
                row
                for row in rows
                if row["prompt_index"] == prompt and row["arm"] == "native_target_greedy"
            ]
            mapped = [
                row
                for row in rows
                if row["prompt_index"] == prompt
                and row["arm"] == "mapped_cache_approximate_speculative"
            ]
            prompt_ttft.append(median(native, "ttft_ms") / median(mapped, "ttft_ms"))
            prompt_total.append(
                median(native, "total_latency_ms") / median(mapped, "total_latency_ms")
            )
        ttft_speedups.append(float(statistics.median(prompt_ttft)))
        total_speedups.append(geometric_mean(prompt_total))

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(widths, ttft_speedups, marker="o", color="#0072B2", label="TTFT speedup")
    ax.plot(widths, total_speedups, marker="s", color="#D55E00", label="Total-latency speedup")
    ax.axhline(1.0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_title("Proposal width does not recover total latency")
    ax.set_xlabel("Draft proposal width (tokens)")
    ax.set_ylabel("Speedup relative to native 32B")
    ax.set_xticks(widths)
    ax.set_ylim(0.65, 2.2)
    ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.subplots_adjust(bottom=0.20)
    finish(
        fig,
        "figure_2_width_speedup",
        "Four held-out 8K-token prompts, two runs each; values above 1 indicate a speedup.",
    )


def figure_3_fidelity() -> None:
    rows = load("direct-wikitext-8k-4prompt-repair256-k1.json")["results"]
    prompts = [1, 2, 3, 4]
    series: dict[str, list[float]] = {
        "native_draft_greedy": [],
        "mapped_cache_approximate_speculative": [],
    }
    for prompt_index in range(4):
        target = next(
            row["token_ids"]
            for row in rows
            if row["prompt_index"] == prompt_index and row["arm"] == "native_target_greedy"
        )
        for arm in series:
            arm_rows = [
                row for row in rows if row["prompt_index"] == prompt_index and row["arm"] == arm
            ]
            series[arm].append(
                float(statistics.median(common_prefix(row["token_ids"], target) for row in arm_rows))
            )

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for arm, values in series.items():
        ax.plot(prompts, values, marker="o", color=COLORS[arm], label=ARM_LABELS[arm])
    ax.set_title("Continuation fidelity to native 32B")
    ax.set_xlabel("Held-out 8K-token prompt")
    ax.set_ylabel("Matching prefix length (of 32 tokens)")
    ax.set_xticks(prompts)
    ax.set_ylim(0, 12)
    ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.subplots_adjust(bottom=0.20)
    finish(
        fig,
        "figure_3_continuation_fidelity",
        "Strict greedy-token fidelity, not a downstream semantic-quality score; two identical runs per prompt.",
    )


def main() -> None:
    style()
    figure_1_latency_throughput()
    figure_2_width_speedup()
    figure_3_fidelity()


if __name__ == "__main__":
    main()
