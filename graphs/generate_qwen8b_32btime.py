#!/usr/bin/env python3
"""Generate the launch-ready Qwen 8B-to-32B TTFT comparison graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "launch_1" / "qwen8b_32btime.png"

LABELS = ["128", "512", "2K", "4K", "8K", "16K"]
TARGET = np.array([41.4, 74.5, 275.2, 566.9, 1235.5, 2864.4])
DIRECT = np.array([54.2, 60.4, 111.2, 189.1, 361.8, 786.0])
RIDGE_NN = np.array([132.7, 138.2, 188.0, 265.7, 472.5, 1020.0])
H100_HOURLY_USD = 3.50


def milliseconds_to_cost_per_1k(milliseconds: float | np.ndarray) -> float | np.ndarray:
    """Convert active H100 milliseconds/request to USD per 1K requests."""
    return np.asarray(milliseconds) * H100_HOURLY_USD / 3600


def cost_per_1k_to_milliseconds(cost: float | np.ndarray) -> float | np.ndarray:
    """Convert USD per 1K requests back to active H100 milliseconds/request."""
    return np.asarray(cost) * 3600 / H100_HOURLY_USD


def render(output: Path) -> None:
    """Render the comparison graph to *output*."""
    output.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(LABELS))
    saved_ms = TARGET[-1] - RIDGE_NN[-1]
    saved_percent = 100 * saved_ms / TARGET[-1]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 16,
            "axes.titlesize": 24,
            "axes.labelsize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
        }
    )
    fig, ax = plt.subplots(figsize=(14, 8.44), dpi=150)
    ax.set_facecolor("#fafbfc")
    fig.patch.set_facecolor("white")

    ax.plot(
        x,
        TARGET,
        color="#3269a8",
        marker="o",
        ms=10,
        lw=3.8,
        label="Prefill 32B model",
        zorder=3,
    )
    ax.plot(
        x,
        DIRECT,
        color="#7a7d80",
        marker="s",
        ms=10,
        lw=3.8,
        label="Directly copy 8B cache",
        zorder=3,
    )
    ax.plot(
        x,
        RIDGE_NN,
        color="#009e73",
        marker="D",
        ms=10,
        lw=3.8,
        label="TrustAI inference: 8B->32B",
        zorder=4,
    )

    arrow_x = x[-1]
    midpoint = (TARGET[-1] + RIDGE_NN[-1]) / 2
    ax.annotate(
        "",
        xy=(arrow_x, TARGET[-1]),
        xytext=(arrow_x, RIDGE_NN[-1]),
        arrowprops={
            "arrowstyle": "<->",
            "color": "#c23b33",
            "lw": 2.8,
            "shrinkA": 2,
            "shrinkB": 2,
        },
        zorder=2,
    )
    ax.text(
        arrow_x - 0.08,
        midpoint,
        f"{saved_percent:.1f}% saved",
        ha="right",
        va="center",
        color="#c23b33",
        fontsize=16,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.28",
            "fc": "white",
            "ec": "#c23b33",
            "alpha": 0.96,
        },
        zorder=6,
    )

    ax.set_title(
        "Inference for Qwen 32B, prefilled from Qwen-8B",
        pad=18,
        fontweight="bold",
    )
    ax.set_xlabel("Prefix tokens", labelpad=12)
    ax.set_ylabel("TTFT (p50 ms)", labelpad=12)
    cost_axis = ax.secondary_yaxis(
        "left",
        functions=(milliseconds_to_cost_per_1k, cost_per_1k_to_milliseconds),
    )
    cost_axis.spines["left"].set_position(("outward", 118))
    cost_axis.set_ylabel(
        "H100 cost at $3.50/hr ($/1K requests)",
        color="#8a5a13",
        fontsize=15,
        labelpad=14,
    )
    cost_ticks = milliseconds_to_cost_per_1k(np.arange(0, 3001, 500))
    cost_axis.set_yticks(cost_ticks)
    cost_axis.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:.2f}"))
    cost_axis.tick_params(
        axis="y", colors="#8a5a13", labelsize=14, width=1.3, length=6
    )
    cost_axis.spines["left"].set_color("#8a5a13")
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 3100)
    ax.set_xlim(-0.25, 5.25)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(500))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(True, color="#aeb4bc", alpha=0.30, linewidth=1.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color("#374151")
    ax.spines["bottom"].set_color("#374151")
    ax.tick_params(axis="both", width=1.3, length=6, color="#4b5563")
    ax.legend(
        loc="upper left",
        ncol=1,
        frameon=True,
        fancybox=True,
        framealpha=0.96,
        edgecolor="#d1d5db",
        handlelength=2.5,
        columnspacing=1.8,
    )
    fig.tight_layout()
    fig.savefig(
        output,
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
        metadata={
            "Title": "Inference for Qwen 32B, prefilled from Qwen-8B",
            "Description": (
                "Solid TrustAI inference projection at 16K is 1020 ms, "
                f"saving {saved_percent:.1f}% TTFT versus prefill."
            ),
            "Series": (
                "Prefill 32B model; Directly copy 8B cache; "
                "TrustAI inference: 8B->32B"
            ),
            "Projection": "TrustAI inference: 8B->32B at 16K = 1020 ms",
            "Time difference": f"{saved_ms:.1f} ms",
            "Percent saved": f"{saved_percent:.1f}%",
            "Arrow x": "16K",
            "H100 hourly price": "$3.50",
            "Cost axis": (
                "p50 TTFT-equivalent H100 cost in USD per 1K requests"
            ),
            "Cost source": (
                "Qwen report configurable rate: $3.50 per H100-hour"
            ),
        },
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    render(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
