# pyright: reportMissingImports=false
"""Generate the residual-v2 presentation graphs from committed evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SYSTEMS_SOURCE = (
    HERE.parent
    / "kv-transfer"
    / "qwen3-32b-to-8b-three-arm-20260825T212500Z"
    / "three-arm-summary.json"
)
QUALITY = json.loads((HERE / "v2_quality_report.json").read_text(encoding="utf-8"))
SYSTEMS = json.loads(SYSTEMS_SOURCE.read_text(encoding="utf-8"))

ARMS = ("native_8b", "ridge_k2", "residual", "native_32b")
LABELS = {
    "native_8b": "Qwen3-8B native",
    "ridge_k2": "32B prefill → ridge → 8B decode",
    "residual": "32B prefill → ridge + residual NN → 8B decode",
    "native_32b": "Qwen3-32B native",
}
SYSTEM_KEYS = {
    "native_8b": "8b_native",
    "ridge_k2": "32b_to_8b_mapped",
    "native_32b": "32b_native",
}
COLORS = {
    "native_8b": "#4C78A8",
    "ridge_k2": "#F58518",
    "residual": "#B279A2",
    "native_32b": "#54A24B",
}
LENGTHS = tuple(sorted(int(value) for value in SYSTEMS["systems"]))
X_LABELS = [f"{round((length + 1) / 1024):d}K" for length in LENGTHS]


def style_axis(ax: plt.Axes, *, ylabel: str) -> None:
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def annotate_bars(ax: plt.Axes, bars: Any) -> None:
    for bar in bars:
        value = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.7,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def quality_graph() -> None:
    tasks = ("hellaswag", "piqa")
    x = np.arange(len(tasks))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for index, arm in enumerate(ARMS):
        values = [100 * QUALITY["tasks"][task]["variants"][arm]["accuracy"] for task in tasks]
        bars = ax.bar(
            x + (index - 1.5) * width,
            values,
            width,
            label=LABELS[arm],
            color=COLORS[arm],
        )
        annotate_bars(ax, bars)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Residual v2 held-out quality, 1,000 paired examples per task")
    ax.set_xticks(x, ["HellaSwag", "PIQA"])
    ax.set_ylim(0, 100)
    style_axis(ax, ylabel="Accuracy (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.35), ncol=2, frameon=False)
    save(fig, "v2_quality_accuracy.png")


def systems_legend() -> list[Line2D]:
    handles = [
        Line2D([0], [0], color=COLORS[arm], marker="o", linewidth=2.5, label=LABELS[arm])
        for arm in ("native_8b", "ridge_k2", "native_32b")
    ]
    handles.insert(
        2,
        Line2D(
            [0],
            [0],
            color=COLORS["residual"],
            marker="x",
            linestyle="none",
            markersize=8,
            label="Residual v2: not run because quality gate failed",
        ),
    )
    return handles


def gated_systems_graph(metric: str, title: str, ylabel: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(LENGTHS))
    for arm in ("native_8b", "ridge_k2", "native_32b"):
        key = SYSTEM_KEYS[arm]
        values = [SYSTEMS["systems"][str(length)][key][metric] for length in LENGTHS]
        ax.plot(x, values, marker="o", linewidth=2.5, color=COLORS[arm])
        for index, value in enumerate(values):
            label = f"{value:.0f}" if value >= 100 else f"{value:.1f}"
            ax.annotate(
                label,
                (x[index], value),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax.text(
        0.5,
        0.93,
        "Residual-v2 systems sweep intentionally stopped: HellaSwag recovered 0% of the 8B→32B gap",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color="#9C2F2F",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FBE9E7", "edgecolor": "#D66"},
    )
    ax.set_title(title)
    ax.set_xticks(x, X_LABELS)
    ax.set_xlabel("Prefix length (tokens)")
    style_axis(ax, ylabel=ylabel)
    ax.legend(handles=systems_legend(), loc="best", frameon=False, fontsize=8)
    save(fig, filename)


def main() -> None:
    if QUALITY.get("case_count") != 2000:
        raise ValueError("v2 quality report is incomplete")
    if SYSTEMS.get("status") != "complete":
        raise ValueError("baseline systems evidence is incomplete")
    quality_graph()
    gated_systems_graph(
        "ttft_p50_ms",
        "Cold time to first token: residual-v2 stopped at quality gate",
        "TTFT p50 (ms)",
        "v2_performance_ttft.png",
    )
    gated_systems_graph(
        "decode_tps_p50",
        "Decode throughput: residual-v2 stopped at quality gate",
        "Decode tokens per second",
        "v2_performance_decode_tps.png",
    )
    gated_systems_graph(
        "active_gpu_seconds_estimate_p50",
        "Active GPU compute: residual-v2 stopped at quality gate",
        "Active GPU-seconds per request (p50)",
        "v2_cost_active_gpu_seconds.png",
    )


if __name__ == "__main__":
    main()
