#!/usr/bin/env python3
"""Generate the publication graphics for the September 4 Ultravox thread.

The graphics deliberately distinguish the historical one-time OpenBookQA result
from the later prospective VoiceBench evaluation. Values and claim boundaries
come from ../FINAL_RESULTS.md and ../../ultravox-70b-to-8b-audio-20260830/
CO_RESIDENT_NF4_RESULTS.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, PngImagePlugin


HERE = Path(__file__).resolve().parent
HISTORICAL_SUMMARY = (
    HERE.parents[1]
    / "ultravox-70b-to-8b-audio-20260830"
    / "co_resident_summary.json"
)

INK = "#171717"
MUTED = "#656565"
LIGHT = "#D8D5CE"
GRID = "#E8E5DE"
PAPER = "#FBFAF7"
TEAL = "#087E78"
RED = "#B7463B"
NAVY = "#304D6D"


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "font.family": ["Avenir Next", "Avenir", "DejaVu Sans"],
            "font.size": 12,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "text.color": INK,
            "svg.fonttype": "none",
            "svg.hashsalt": "onetriangle-ultravox-20260904",
        }
    )


def canvas(title: str, subtitle: str):
    fig, ax = plt.subplots(figsize=(10, 5.625), dpi=160)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.72, bottom=0.17)
    fig.text(0.06, 0.94, "ONETRIANGLE  /  RESEARCH NOTE", color=TEAL, fontsize=9.5, weight="bold")
    fig.text(0.06, 0.875, title, fontsize=24, weight="semibold", va="top")
    fig.text(0.06, 0.795, subtitle, color=MUTED, fontsize=11.5, va="top")
    return fig, ax


def clean(ax, grid: str = "x") -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(LIGHT)
    ax.tick_params(length=0)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def footer(fig, text: str) -> None:
    fig.text(0.06, 0.045, text, color=MUTED, fontsize=10.5, va="bottom")


def save(fig, stem: str, description: str, scope: str) -> None:
    svg = HERE / f"{stem}.svg"
    png = HERE / f"{stem}.png"
    fig.savefig(svg, metadata={"Date": "2026-09-04"})
    fig.savefig(png, dpi=160)
    plt.close(fig)
    image = Image.open(png)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Description", description)
    metadata.add_text("Scope", scope)
    image.save(png, pnginfo=metadata)


def historical_operating_point(summary: dict) -> None:
    arms = summary["arms"]
    rows = [
        ("Native 8B", arms["native_8b"], "#8E8E8E"),
        ("70B → 8B cache handoff", arms["co_resident_nf4_transfer"], TEAL),
        ("Native 70B", arms["native_70b"], NAVY),
    ]
    fig, ax = canvas(
        "A promising middle point, on one benchmark",
        "The cache handoff improved measured accuracy over 8B while staying far closer to 8B latency than 70B latency.",
    )
    clean(ax, "both")
    for label, arm, color in rows:
        x = arm["median_audio_plus_128_tokens_seconds"]
        y = arm["accuracy"] * 100
        ax.scatter(x, y, s=125 if color == TEAL else 90, color=color, edgecolor=PAPER, linewidth=1.2, zorder=3)
        offset = (12, 9) if label != "Native 8B" else (12, -27)
        ax.annotate(
            f"{label}\n{y:.1f}%  ·  {x:.2f}s",
            (x, y), xytext=offset, textcoords="offset points",
            fontsize=12, color=color, weight="semibold" if color == TEAL else "medium",
        )
    ax.annotate("+12.7 points", xy=(2.38, 75.3), xytext=(3.35, 74.7), color=TEAL, fontsize=11, weight="semibold",
                arrowprops=dict(arrowstyle="-", color=TEAL, lw=1.2))
    ax.set_xlim(1.4, 9.6)
    ax.set_ylim(65, 94)
    ax.set_xlabel("Audio + 128-token response latency  ·  lower is better", labelpad=10)
    ax.set_ylabel("OpenBookQA accuracy (%)  ·  higher is better", labelpad=12)
    footer(fig, "Historical one-time VoiceBench OpenBookQA evaluation · n=71 · latency: 1 audio sample, 5 measured runs · loading excluded")
    save(
        fig,
        "01_historical_operating_point",
        "Scatter plot showing native 8B at 69.0% and 2.04 seconds, the 70B-to-8B cache handoff at 81.7% and 2.38 seconds, and native 70B at 90.1% and 8.85 seconds.",
        "Historical one-time OpenBookQA evaluation, 71 examples. Not evidence of broad generalization.",
    )


def prospective_generalization() -> None:
    # Frozen prospective results reported in FINAL_RESULTS.md, lines 78-84.
    labels = ["MMSU", "BBH", "IFEval\nstrict", "Equal-subset\nmacro"]
    native_8b = [56.25, 46.88, 62.50, 55.21]
    transfer = [62.50, 37.50, 15.63, 38.54]
    native_70b = [60.94, 64.06, 68.75, 64.58]
    fig, ax = canvas(
        "An updated candidate did not generalize",
        "After the promising historical result, a locked candidate improved MMSU but regressed on BBH and IFEval.",
    )
    clean(ax, "x")
    y = list(range(len(labels)))[::-1]
    for i, yi in enumerate(y):
        a, b, c = native_8b[i], transfer[i], native_70b[i]
        color = TEAL if b >= a else RED
        ax.plot([a, b], [yi, yi], color=LIGHT, lw=3, solid_capstyle="round", zorder=1)
        ax.scatter(a, yi, s=55, color="#858585", zorder=3)
        ax.scatter(b, yi, s=85, color=color, zorder=4)
        ax.scatter(c, yi, s=45, marker="D", facecolor=PAPER, edgecolor=NAVY, linewidth=1.3, zorder=3)
        ax.text(a - 1.1, yi + 0.19, f"{a:.1f}", ha="right", color=MUTED, fontsize=10)
        ax.text(b + (1.1 if b >= a else -1.1), yi + 0.19, f"{b:.1f}",
                ha="left" if b >= a else "right", color=color, fontsize=11, weight="bold")
        delta = b - a
        ax.text(77, yi, f"{delta:+.1f} pts", ha="right", va="center", color=color, fontsize=11.5, weight="semibold")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 80)
    ax.set_xticks([0, 20, 40, 60, 80], ["0%", "20%", "40%", "60%", "80%"])
    ax.set_xlabel("Accuracy / strict-prompt score", labelpad=10)
    ax.text(0.00, 1.07, "● Native 8B", transform=ax.transAxes, color="#858585", fontsize=10)
    ax.text(0.18, 1.07, "● Updated candidate", transform=ax.transAxes, color=MUTED, fontsize=10)
    ax.text(0.41, 1.07, "◇ Native 70B", transform=ax.transAxes, color=NAVY, fontsize=10)
    ax.text(0.62, 1.07, "candidate: teal gain · red loss", transform=ax.transAxes, color=MUTED, fontsize=9.0)
    footer(fig, "Locked deterministic 192-row prospective sample · 64/domain · candidate macro vs native 8B: −16.67 pts, 95% CI [−25.52, −7.81]")
    save(
        fig,
        "02_prospective_generalization",
        "Dumbbell chart comparing native 8B and an updated locked 70B-to-8B candidate on a prospective VoiceBench sample. The candidate gains 6.3 points on MMSU but loses 9.4 on BBH, 46.9 on IFEval strict, and 16.7 on the equal-subset macro.",
        "Locked deterministic 192-row prospective sample with 64 examples each from MMSU, BBH, and IFEval.",
    )


def ttft_bottleneck(summary: dict) -> None:
    m = summary["optimized_phase_medians_ms"]
    components = [
        ("70B audio prefill", m["source_audio_prefix_prefill"], TEAL),
        ("Cache mapping", m["packed_centered_mapping"], NAVY),
        ("First 8B token", m["target_boundary_decode"], "#777777"),
        ("Selected-cache transfer", m["selected_cache_transfer"], "#A0A0A0"),
        ("Audio + setup", m["audio_processor"] + m["source_host_to_device"] + m["target_cache_materialization"], "#BDBDBD"),
    ]
    total = summary["arms"]["co_resident_nf4_transfer"]["median_ttft_seconds"] * 1000
    fig, ax = canvas(
        "The mapper is no longer the bottleneck",
        f"The 70B audio prefill consumes 78% of the {total:.0f} ms median time to first token.",
    )
    clean(ax, "x")
    labels = [x[0] for x in components][::-1]
    values = [x[1] for x in components][::-1]
    colors = [x[2] for x in components][::-1]
    bars = ax.barh(labels, values, color=colors, height=0.55)
    for bar, value in zip(bars, values):
        ax.text(value + 3, bar.get_y() + bar.get_height() / 2, f"{value:.1f} ms", va="center", fontsize=10.5,
                color=TEAL if value == m["source_audio_prefix_prefill"] else INK,
                weight="bold" if value == m["source_audio_prefix_prefill"] else "medium")
    ax.set_xlim(0, 205)
    ax.set_xlabel("Median component time", labelpad=10)
    footer(fig, "Co-resident NF4 70B → BF16 8B · component medians measured separately and need not sum to end-to-end median")
    save(
        fig,
        "03_ttft_bottleneck",
        "Horizontal bars showing 179.7 milliseconds for 70B audio prefill, 22.9 for cache mapping, 17.0 for the first 8B token, 5.2 for selected-cache transfer, and 3.7 for audio and setup.",
        "Component medians from the co-resident historical latency experiment.",
    )


def quantization_lesson() -> None:
    labels = ["BF16-trained mapper\non NF4 cache", "NF4-aware\nmapper refit"]
    values = [46.9, 87.5]
    fig, ax = canvas(
        "Cache adapters are distribution-specific",
        "Changing source precision changed the activation distribution. Refitting on NF4 caches restored development accuracy.",
    )
    clean(ax, "y")
    bars = ax.bar(labels, values, color=[RED, TEAL], width=0.48)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2.2, f"{value:.1f}%", ha="center", fontsize=17,
                weight="bold", color=RED if value < 50 else TEAL)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("OpenBookQA development accuracy", labelpad=12)
    ax.text(0.5, 0.45, "+40.6 points", transform=ax.transAxes, ha="center", color=TEAL, fontsize=12, weight="bold")
    footer(fig, "Development split · 64 examples · diagnostic comparison, not prospective quality evidence")
    save(
        fig,
        "04_quantization_lesson",
        "Two bars show development accuracy of 46.9% when a BF16-trained mapper is applied to NF4 caches and 87.5% after NF4-aware refitting.",
        "Development diagnostic on 64 OpenBookQA examples. Not prospective evidence.",
    )


def main() -> None:
    style()
    summary = json.loads(HISTORICAL_SUMMARY.read_text(encoding="utf-8"))
    historical_operating_point(summary)
    prospective_generalization()
    ttft_bottleneck(summary)
    quantization_lesson()
    print(f"Wrote 4 PNGs and 4 SVGs to {HERE}")


if __name__ == "__main__":
    main()
