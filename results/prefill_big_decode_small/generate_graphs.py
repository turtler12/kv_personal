# pyright: reportMissingImports=false
"""Generate presentation-ready graphs for the Qwen3 three-arm experiment."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "kv-transfer" / "qwen3-32b-to-8b-three-arm-20260825T212500Z"
SUMMARY = json.loads((SOURCE / "three-arm-summary.json").read_text())
NATIVE32 = json.loads((HERE / "native32-quality.json").read_text())

LABELS = {
    "8b_native": "Qwen3-8B native",
    "32b_to_8b_mapped": "Qwen3-32B prefill → Qwen3-8B decode",
    "32b_native": "Qwen3-32B native",
}
COLORS = {
    "8b_native": "#4C78A8",
    "32b_to_8b_mapped": "#F58518",
    "32b_native": "#54A24B",
}
ARMS = tuple(LABELS)
LENGTHS = tuple(sorted(int(value) for value in SUMMARY["systems"]))
X_LABELS = ["1K", "4K", "8K", "16K"]


def style_axis(ax: plt.Axes, *, ylabel: str) -> None:
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def annotate_bars(ax: plt.Axes, bars: object, *, suffix: str = "") -> None:
    for bar in bars:  # type: ignore[union-attr]
        value = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.0,
            f"{value:.1f}{suffix}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def quality_graph() -> None:
    tasks = ("hellaswag", "piqa")
    native8 = [100 * SUMMARY["quality"]["paired_tasks"][task]["8b_native_accuracy"] for task in tasks]
    mapped = [100 * SUMMARY["quality"]["paired_tasks"][task]["32b_to_8b_accuracy"] for task in tasks]
    native32 = [100 * NATIVE32["tasks"][task]["accuracy"] for task in tasks]
    x = np.arange(len(tasks))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for offset, arm, values in zip((-width, 0.0, width), ARMS, (native8, mapped, native32), strict=True):
        bars = ax.bar(x + offset, values, width, label=LABELS[arm], color=COLORS[arm])
        annotate_bars(ax, bars, suffix="%")
    ax.set_title("Held-out accuracy: native 8B vs large-prefill/small-decode vs native 32B")
    ax.set_xticks(x, ["HellaSwag", "PIQA"])
    ax.set_ylim(0, 100)
    style_axis(ax, ylabel="Accuracy (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=1, frameon=False)
    save(fig, "quality_accuracy.png")


def line_graph(metric: str, title: str, ylabel: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4))
    x = np.arange(len(LENGTHS))
    for arm in ARMS:
        values = [SUMMARY["systems"][str(length)][arm][metric] for length in LENGTHS]
        ax.plot(x, values, marker="o", linewidth=2.5, label=LABELS[arm], color=COLORS[arm])
        for index, value in enumerate(values):
            ax.annotate(f"{value:.0f}" if value >= 100 else f"{value:.1f}", (x[index], value), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.set_title(title)
    ax.set_xticks(x, X_LABELS)
    ax.set_xlabel("Prefix length (tokens)")
    style_axis(ax, ylabel=ylabel)
    ax.legend(loc="best", frameon=False)
    save(fig, filename)


def active_compute_graph() -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4))
    x = np.arange(len(LENGTHS))
    for arm in ARMS:
        values = [SUMMARY["systems"][str(length)][arm]["active_gpu_seconds_estimate_p50"] for length in LENGTHS]
        ax.plot(x, values, marker="o", linewidth=2.5, label=LABELS[arm], color=COLORS[arm])
        for index, value in enumerate(values):
            ax.annotate(f"{value:.2f}", (x[index], value), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.set_title("Active GPU compute: lower is cheaper")
    ax.set_xticks(x, X_LABELS)
    ax.set_xlabel("Prefix length (tokens)")
    style_axis(ax, ylabel="Active GPU-seconds per request (p50)")
    ax.legend(loc="best", frameon=False)
    save(fig, "cost_active_gpu_seconds.png")


def main() -> None:
    if NATIVE32.get("status") != "complete":
        raise ValueError("native32-quality.json is not complete")
    quality_graph()
    line_graph("ttft_p50_ms", "Cold time to first token: lower is better", "TTFT p50 (ms)", "performance_ttft.png")
    line_graph("decode_tps_p50", "Decode throughput: higher is better", "Decode tokens per second", "performance_decode_tps.png")
    active_compute_graph()


if __name__ == "__main__":
    main()
