#!/usr/bin/env python3
"""Render a clean, side-by-side summary of the Qwen KV-transfer result."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "launch_1" / "qwen_kv_transfer_time_cost.png"

NATIVE_TIME_SECONDS = 2.8644
TRANSFER_TIME_SECONDS = 0.7860
NATIVE_COST_PER_MILLION = 2784.8
TRANSFER_COST_PER_MILLION = 765.0

INK = "#172033"
MUTED = "#667085"
RULE = "#d9dee8"
GRID = "#e9edf3"
NATIVE = "#aeb6c3"
TRANSFER = "#1976d2"


def _style_axis(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=1.1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(axis="x", length=0, pad=12, colors=INK, labelsize=13)
    ax.tick_params(axis="y", length=0, pad=8, colors=MUTED, labelsize=11)


def _bar_labels(
    ax: plt.Axes,
    bars,
    labels: list[str],
    *,
    offset: float,
) -> None:
    for bar, label in zip(bars, labels, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + offset,
            label,
            ha="center",
            va="bottom",
            color=INK,
            fontsize=17,
            fontweight="bold",
        )


def _reduction_note(
    ax: plt.Axes,
    *,
    percent: float,
    detail: str,
) -> None:
    ax.text(
        0.98,
        0.98,
        f"−{percent:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=TRANSFER,
        fontsize=23,
        fontweight="bold",
    )
    ax.text(
        0.98,
        0.915,
        detail,
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=MUTED,
        fontsize=11.5,
    )


def render(output: Path) -> Path:
    """Render the launch graphic to *output* and return its path."""
    output.parent.mkdir(parents=True, exist_ok=True)

    time_reduction = 100 * (NATIVE_TIME_SECONDS - TRANSFER_TIME_SECONDS) / NATIVE_TIME_SECONDS
    cost_reduction = 100 * (
        NATIVE_COST_PER_MILLION - TRANSFER_COST_PER_MILLION
    ) / NATIVE_COST_PER_MILLION
    time_saved = NATIVE_TIME_SECONDS - TRANSFER_TIME_SECONDS
    cost_saved = NATIVE_COST_PER_MILLION - TRANSFER_COST_PER_MILLION

    plt.rcParams.update(
        {
            "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 12,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=100)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.68, bottom=0.17, wspace=0.24)

    fig.text(
        0.075,
        0.91,
        "Qwen 8B → 32B KV cache transfer",
        ha="left",
        va="top",
        fontsize=30,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.075,
        0.845,
        "At a 16K-token prefix, reusing the 8B cache cuts both latency and active H100 compute by about 73%.",
        ha="left",
        va="top",
        fontsize=15,
        color=MUTED,
    )
    fig.add_artist(
        plt.Line2D([0.075, 0.965], [0.79, 0.79], transform=fig.transFigure, color=RULE, linewidth=1)
    )

    categories = ["Native 32B\nprefill", "8B cache → 32B"]
    colors = [NATIVE, TRANSFER]

    time_ax = axes[0]
    _style_axis(time_ax)
    time_ax.set_title(
        "Time to first token", loc="left", y=1.13, fontsize=18, fontweight="bold", pad=0
    )
    time_ax.text(
        0,
        1.045,
        "Cold end-to-end p50, seconds",
        transform=time_ax.transAxes,
        ha="left",
        va="bottom",
        color=MUTED,
        fontsize=11.5,
    )
    time_bars = time_ax.bar(
        categories,
        [NATIVE_TIME_SECONDS, TRANSFER_TIME_SECONDS],
        width=0.56,
        color=colors,
        edgecolor="none",
    )
    time_ax.set_ylim(0, 3.35)
    time_ax.yaxis.set_major_locator(mticker.MultipleLocator(0.5))
    time_ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: "0" if value == 0 else f"{value:g}s"))
    _bar_labels(time_ax, time_bars, ["2.864 s", "0.786 s"], offset=0.07)
    _reduction_note(time_ax, percent=time_reduction, detail=f"{time_saved:.2f} seconds saved per request")

    cost_ax = axes[1]
    _style_axis(cost_ax)
    cost_ax.set_title(
        "Active H100 compute cost",
        loc="left",
        y=1.13,
        fontsize=18,
        fontweight="bold",
        pad=0,
    )
    cost_ax.text(
        0,
        1.045,
        "US dollars per 1M requests",
        transform=cost_ax.transAxes,
        ha="left",
        va="bottom",
        color=MUTED,
        fontsize=11.5,
    )
    cost_bars = cost_ax.bar(
        categories,
        [NATIVE_COST_PER_MILLION, TRANSFER_COST_PER_MILLION],
        width=0.56,
        color=colors,
        edgecolor="none",
    )
    cost_ax.set_ylim(0, 3250)
    cost_ax.yaxis.set_major_locator(mticker.MultipleLocator(500))
    cost_ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda value, _: "$0" if value == 0 else f"${value / 1000:g}K")
    )
    _bar_labels(cost_ax, cost_bars, ["$2,785", "$765"], offset=70)
    _reduction_note(cost_ax, percent=cost_reduction, detail=f"${cost_saved:,.0f} saved per 1M requests")

    fig.text(
        0.075,
        0.07,
        "Measured at 16K tokens · direct cache copy · active H100 compute priced at $3.50/hour",
        ha="left",
        va="center",
        fontsize=10.5,
        color=MUTED,
    )
    fig.text(
        0.965,
        0.07,
        "TrustAI",
        ha="right",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )

    metadata = {
        "Title": "Qwen 8B to 32B KV cache transfer: time and cost",
        "Description": (
            "Side-by-side comparison of native 32B prefill and direct 8B-to-32B "
            "cache transfer at a 16K-token prefix."
        ),
        "Time": "Native 2.8644s; transfer 0.7860s; 72.6% reduction",
        "Cost": "Native $2784.8/M; transfer $765.0/M; 72.5% reduction",
        "Scope": "Cold end-to-end p50; active H100 compute at $3.50/hour",
    }
    fig.savefig(output, dpi=100, metadata=metadata)
    fig.savefig(
        output.with_suffix(".svg"),
        metadata={
            "Title": metadata["Title"],
            "Description": metadata["Description"],
            "Keywords": [metadata["Time"], metadata["Cost"], metadata["Scope"]],
        },
    )
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(render(args.output))


if __name__ == "__main__":
    main()
