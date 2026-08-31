#!/usr/bin/env python3
"""Generate publication-style V2 figures for the Ultravox audio result."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

BLOG_DIR = Path(__file__).resolve().parent
RESULT_DIR = BLOG_DIR.parent
SUMMARY_PATH = RESULT_DIR / "co_resident_summary.json"

INK = "#171717"
MUTED = "#666666"
GRID = "#A7A7A7"
NATIVE = "#747474"
NATIVE_LIGHT = "#B5B5B5"
ACCENT = "#006D6F"
LABEL = "OneTriangle KV Cache-Aware Inference"


def load_summary() -> dict:
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def research_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 18,
            "axes.titleweight": 600,
            "axes.labelsize": 12,
            "axes.edgecolor": INK,
            "axes.linewidth": 1.0,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
        }
    )


def clean_axes(ax, *, grid_axis: str) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=4, width=0.8)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, alpha=0.25)
    ax.set_axisbelow(True)


def source_note(fig, text: str) -> None:
    fig.text(0.08, 0.025, text, fontsize=8.5, color=MUTED, ha="left", va="bottom")


def save(fig, name: str) -> None:
    fig.savefig(BLOG_DIR / name, dpi=200, facecolor="white")
    plt.close(fig)


def quality_latency(summary: dict) -> None:
    arms = summary["arms"]
    points = [
        (
            "Native Ultravox 8B",
            arms["native_8b"]["median_audio_plus_128_tokens_seconds"],
            arms["native_8b"]["accuracy"] * 100,
            NATIVE_LIGHT,
        ),
        (
            LABEL,
            arms["co_resident_nf4_transfer"]["median_audio_plus_128_tokens_seconds"],
            arms["co_resident_nf4_transfer"]["accuracy"] * 100,
            ACCENT,
        ),
        (
            "Native Ultravox 70B",
            arms["native_70b"]["median_audio_plus_128_tokens_seconds"],
            arms["native_70b"]["accuracy"] * 100,
            NATIVE,
        ),
    ]

    fig, ax = plt.subplots(figsize=(12, 7.5))
    fig.subplots_adjust(left=0.11, right=0.96, top=0.84, bottom=0.16)
    clean_axes(ax, grid_axis="both")

    for label, latency, accuracy, color in points:
        ax.scatter(latency, accuracy, s=82, color=color, edgecolor="white", linewidth=0.9, zorder=3)
        if label == LABEL:
            offset = (16, 10)
            weight = 650
        elif "8B" in label:
            offset = (15, -25)
            weight = 500
        else:
            offset = (-10, 12)
            weight = 500
        ax.annotate(
            f"{label}\n{accuracy:.1f}%  |  {latency:.2f} s",
            (latency, accuracy),
            xytext=offset,
            textcoords="offset points",
            ha="left" if offset[0] >= 0 else "right",
            va="bottom" if offset[1] >= 0 else "top",
            fontsize=10.5,
            color=INK if label != LABEL else ACCENT,
            fontweight=weight,
        )

    x_bracket = 1.25
    y_low = points[0][2]
    y_high = points[1][2]
    ax.plot([x_bracket, x_bracket], [y_low, y_high], color=ACCENT, linewidth=1.2)
    ax.plot([x_bracket - 0.08, x_bracket + 0.08], [y_low, y_low], color=ACCENT, linewidth=1.2)
    ax.plot([x_bracket - 0.08, x_bracket + 0.08], [y_high, y_high], color=ACCENT, linewidth=1.2)
    ax.text(x_bracket - 0.12, (y_low + y_high) / 2, "+12.7 percentage points", rotation=90,
            ha="right", va="center", fontsize=10, color=ACCENT)

    ax.set_xlim(0, 10)
    ax.set_ylim(65, 94)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlabel("Audio + 128-token response latency (seconds, lower is better)", labelpad=10)
    ax.set_ylabel("VoiceBench OpenBookQA accuracy (%, higher is better)", labelpad=10)
    ax.set_title(
        "OneTriangle KV cache-aware inference approaches 70B accuracy\nat near-8B latency",
        loc="left",
        pad=22,
    )
    ax.text(0, 1.02, "Equal-size markers represent measured operating points; marker area does not encode cost.",
            transform=ax.transAxes, fontsize=10, color=MUTED, ha="left", va="bottom")
    source_note(
        fig,
        "71-example one-time evaluation · latency: one warmup + five measured runs · 128 generated tokens · loading excluded",
    )
    save(fig, "01_quality_latency_frontier_V2.png")


def ttft_components(summary: dict) -> None:
    medians = summary["optimized_phase_medians_ms"]
    components = [
        ("Audio processing", medians["audio_processor"]),
        ("Source host to GPU", medians["source_host_to_device"]),
        ("70B NF4 audio prefill", medians["source_audio_prefix_prefill"]),
        ("Selected KV transfer", medians["selected_cache_transfer"]),
        ("Packed cache mapping", medians["packed_centered_mapping"]),
        ("Target cache construction", medians["target_cache_materialization"]),
        ("First 8B token", medians["target_boundary_decode"]),
    ]
    components = list(reversed(components))

    fig, ax = plt.subplots(figsize=(12, 7.5))
    fig.subplots_adjust(left=0.25, right=0.96, top=0.84, bottom=0.16)
    clean_axes(ax, grid_axis="x")

    for index, (name, value) in enumerate(components):
        color = ACCENT if name == "70B NF4 audio prefill" else NATIVE
        ax.hlines(index, 0, value, color=color, linewidth=1.1, alpha=0.8, zorder=2)
        ax.scatter(value, index, s=64, color=color, edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(value + 3.2, index, f"{value:.1f} ms", va="center", ha="left", fontsize=10,
                color=color, fontweight=650 if color == ACCENT else 500)

    measured_ttft = summary["arms"]["co_resident_nf4_transfer"]["median_ttft_seconds"] * 1000
    prefill_share = medians["source_audio_prefix_prefill"] / measured_ttft * 100
    ax.set_yticks(range(len(components)), [name for name, _ in components])
    ax.set_xlim(0, 210)
    ax.xaxis.set_major_locator(MultipleLocator(25))
    ax.set_ylim(-0.7, len(components) - 0.3)
    ax.set_xlabel("Median component time (milliseconds)", labelpad=10)
    ax.set_ylabel("Measured request-path component", labelpad=10)
    ax.set_title(f"70B audio prefill accounts for {prefill_share:.0f}% of transferred\nfirst-token latency", loc="left", pad=22)
    ax.text(
        0,
        1.02,
        f"End-to-end median TTFT: {measured_ttft:.1f} ms. Component medians are measured separately and need not sum exactly.",
        transform=ax.transAxes,
        fontsize=10,
        color=MUTED,
        ha="left",
        va="bottom",
    )
    source_note(fig, "Co-resident NF4 Ultravox 70B → BF16 Ultravox 8B · direct GPU-to-GPU selected-cache transfer")
    save(fig, "02_ttft_waterfall_V2.png")


def cost_per_million(summary: dict) -> None:
    costs = summary["estimated_usd_per_million_128_token_requests"]
    rows = [
        ("Native Ultravox 8B", costs["Native 8B"], NATIVE_LIGHT),
        (LABEL, costs["NF4-aware transfer"], ACCENT),
        ("Native Ultravox 70B", costs["Native 70B"], NATIVE),
    ]
    rows = list(reversed(rows))

    fig, ax = plt.subplots(figsize=(12, 7.5))
    fig.subplots_adjust(left=0.31, right=0.96, top=0.84, bottom=0.17)
    clean_axes(ax, grid_axis="x")

    for index, (label, value, color) in enumerate(rows):
        ax.hlines(index, 0, value, color=color, linewidth=1.1, alpha=0.8, zorder=2)
        ax.scatter(value, index, s=76, color=color, edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(value + 500, index, f"${value:,.0f}", va="center", ha="left", fontsize=10.5,
                color=color, fontweight=650 if label == LABEL else 500)

    transfer_cost = costs["NF4-aware transfer"]
    native_70b_cost = costs["Native 70B"]
    reduction = 1 - transfer_cost / native_70b_cost
    bracket_y = 1.55
    ax.plot([transfer_cost, native_70b_cost], [bracket_y, bracket_y], color=ACCENT, linewidth=1.2)
    ax.plot([transfer_cost, transfer_cost], [bracket_y - 0.08, bracket_y + 0.08], color=ACCENT, linewidth=1.2)
    ax.plot([native_70b_cost, native_70b_cost], [bracket_y - 0.08, bracket_y + 0.08], color=ACCENT, linewidth=1.2)
    ax.text((transfer_cost + native_70b_cost) / 2, bracket_y + 0.11,
            f"{reduction:.0%} lower than native 70B", ha="center", va="bottom", fontsize=10.5,
            color=ACCENT, fontweight=650)

    ax.set_yticks(range(len(rows)), [label for label, _, _ in rows])
    ax.set_xlim(0, 22_500)
    ax.set_ylim(-0.55, 2.05)
    ax.xaxis.set_major_locator(MultipleLocator(2_500))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value / 1000:.1f}k" if value else "$0"))
    ax.set_xlabel("Estimated cost per 1M audio + 128-token requests", labelpad=10)
    ax.set_ylabel("Inference path", labelpad=10)
    ax.set_title("OneTriangle KV cache-aware inference costs 73% less\nthan native 70B", loc="left", pad=22)
    ax.text(0, 1.02, "Capacity-normalized busy-time estimate at $4.19 per H100-hour.",
            transform=ax.transAxes, fontsize=10, color=MUTED, ha="left", va="bottom")
    source_note(fig, "Excludes model loading, idle capacity, storage, networking, and taxes.")
    save(fig, "03_cost_per_million_requests_V2.png")


def main() -> None:
    research_style()
    summary = load_summary()
    quality_latency(summary)
    ttft_components(summary)
    cost_per_million(summary)


if __name__ == "__main__":
    main()
