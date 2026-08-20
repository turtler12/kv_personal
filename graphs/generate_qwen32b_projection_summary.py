#!/usr/bin/env python3
"""Generate the launch graphic for a projected Qwen 8B → Qwen 32B result."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "launch_1" / "qwen32b_projection_summary.png"

# User-selected Qwen 32B projection scenario. The open source baseline keeps
# the repository's 16K p50 and rounded active-compute cost.
TARGET_TTFT_MS = 2864.4
TRUSTAI_TTFT_SHARE = 0.822
TRUSTAI_TTFT_MS = TARGET_TTFT_MS * TRUSTAI_TTFT_SHARE
TARGET_COST_PER_MILLION = 2785.0
COST_SAVED_SHARE = 0.23
TRUSTAI_COST_PER_MILLION = TARGET_COST_PER_MILLION * (1 - COST_SAVED_SHARE)
TARGET_QUALITY_PCT = 100.0
TRUSTAI_QUALITY_PCT = 82.5
QUALITY_METRIC_LABEL = "(top-1 agreement)"

TIME_SAVED_PCT = (TARGET_TTFT_MS - TRUSTAI_TTFT_MS) / TARGET_TTFT_MS * 100
COST_SAVED_PER_MILLION = TARGET_COST_PER_MILLION - TRUSTAI_COST_PER_MILLION

BG = "#000000"
WHITE = "#f7f7f8"
MUTED = "#77787d"
GRID = "#34353a"
CYAN = "#25b7f3"
ORANGE = "#ff8a2a"
GREEN = "#43d97b"
GRAY_TOP = "#3a3b40"
GRAY_BOTTOM = "#25262a"


def gradient_bar(ax, x, height, width, bottom_color, top_color, radius=0.12):
    """Draw a rounded vertical bar with a subtle bottom-to-top gradient."""
    patch = FancyBboxPatch(
        (x - width / 2, 0),
        width,
        height,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=0,
        facecolor="none",
        transform=ax.transData,
        zorder=3,
    )
    ax.add_patch(patch)
    gradient = np.linspace(0, 1, 256).reshape(256, 1)
    cmap = LinearSegmentedColormap.from_list("bar_gradient", [bottom_color, top_color])
    image = ax.imshow(
        gradient,
        extent=(x - width / 2, x + width / 2, 0, height),
        origin="lower",
        aspect="auto",
        cmap=cmap,
        interpolation="bicubic",
        zorder=2,
    )
    image.set_clip_path(patch)


def configure_panel(ax, max_value):
    ax.set_facecolor(BG)
    ax.set_xlim(-0.65, 1.65)
    ax.set_ylim(0, max_value)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_linewidth(1.3)


def add_headline(ax, headline, subtitle, color, detail=None):
    ax.text(
        0.0,
        1.20,
        headline,
        transform=ax.transAxes,
        color=color,
        fontsize=44,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )
    ax.text(
        0.0,
        1.08,
        subtitle,
        transform=ax.transAxes,
        color=WHITE,
        fontsize=30,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )
    if detail:
        ax.text(
            0.0,
            1.01,
            detail,
            transform=ax.transAxes,
            color="#a9aab0",
            fontsize=17,
            fontweight="medium",
            ha="left",
            va="bottom",
            clip_on=False,
        )


def add_value(ax, x, y, label):
    ax.text(
        x,
        y,
        label,
        color=WHITE,
        fontsize=22,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=5,
    )


def add_category(ax, x, label, color, fontsize=21):
    ax.text(
        x,
        -0.055,
        label,
        transform=ax.get_xaxis_transform(),
        color=color,
        fontsize=fontsize,
        fontweight="bold",
        ha="center",
        va="top",
        clip_on=False,
    )


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(16, 9), dpi=150)
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(left=0.045, right=0.97, bottom=0.15, top=0.66, wspace=0.30)

    # Time panel.
    ax = axes[0]
    configure_panel(ax, 3300)
    add_headline(ax, f"{TIME_SAVED_PCT:.1f}% less", "time to first token", CYAN)
    gradient_bar(ax, 0, TRUSTAI_TTFT_MS, 0.46, "#087fb3", CYAN)
    gradient_bar(ax, 1, TARGET_TTFT_MS, 0.46, GRAY_BOTTOM, GRAY_TOP)
    add_value(ax, 0, TRUSTAI_TTFT_MS + 110, f"{TRUSTAI_TTFT_MS:,.0f} ms")
    add_value(ax, 1, TARGET_TTFT_MS + 110, f"{TARGET_TTFT_MS:,.1f} ms")
    add_category(ax, 0, "TrustAI", CYAN)
    add_category(ax, 1, "Open Source\nInference", MUTED, fontsize=14)

    # Cost panel.
    ax = axes[1]
    configure_panel(ax, 3200)
    add_headline(ax, f"${COST_SAVED_PER_MILLION:.0f} less", "per 1M requests", ORANGE)
    gradient_bar(ax, 0, TRUSTAI_COST_PER_MILLION, 0.46, "#e96711", ORANGE)
    gradient_bar(ax, 1, TARGET_COST_PER_MILLION, 0.46, GRAY_BOTTOM, GRAY_TOP)
    add_value(
        ax, 0, TRUSTAI_COST_PER_MILLION + 105, f"${TRUSTAI_COST_PER_MILLION:,.0f}"
    )
    add_value(ax, 1, TARGET_COST_PER_MILLION + 105, f"${TARGET_COST_PER_MILLION:,.0f}")
    add_category(ax, 0, "TrustAI", ORANGE)
    add_category(ax, 1, "Open Source\nInference", MUTED, fontsize=14)

    # Quality panel.
    ax = axes[2]
    configure_panel(ax, 116)
    add_headline(
        ax,
        f"{TRUSTAI_QUALITY_PCT:.1f}%",
        "quality maintained",
        GREEN,
        QUALITY_METRIC_LABEL,
    )
    gradient_bar(ax, 0, TRUSTAI_QUALITY_PCT, 0.46, "#29964f", GREEN)
    gradient_bar(ax, 1, TARGET_QUALITY_PCT, 0.46, GRAY_BOTTOM, GRAY_TOP)
    add_value(ax, 0, TRUSTAI_QUALITY_PCT + 4, f"{TRUSTAI_QUALITY_PCT:.1f}%")
    add_value(ax, 1, TARGET_QUALITY_PCT + 4, "100%")
    add_category(ax, 0, "TrustAI", GREEN)
    add_category(ax, 1, "Open Source\nInference", MUTED, fontsize=14)

    fig.text(
        0.5,
        0.93,
        "Inference on Qwen 32B Model",
        color=WHITE,
        fontsize=28,
        fontfamily="Avenir Next",
        fontweight="medium",
        ha="center",
        va="center",
    )
    fig.text(
        0.5,
        0.055,
        "16K prefix · cold end-to-end p50 · active H100 cost at $3.50/hr · quality = held-out top-1 agreement",
        color="#8b8c91",
        fontsize=12,
        ha="center",
        va="center",
    )

    fig.savefig(OUTPUT, facecolor=BG, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)

    # Add traceable metadata without changing the rendered design.
    image = Image.open(OUTPUT)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Title", "Inference on Qwen 32B Model")
    metadata.add_text(
        "Experiment", "Projected Qwen 8B to Qwen 32B KV transfer scenario"
    )
    metadata.add_text(
        "Time",
        f"16K projected p50: TrustAI {TRUSTAI_TTFT_MS:.1f} ms; open source inference {TARGET_TTFT_MS:.1f} ms; {TIME_SAVED_PCT:.1f}% saved",
    )
    metadata.add_text(
        "Cost",
        f"16K projected active H100 cost: TrustAI ${TRUSTAI_COST_PER_MILLION:.0f}/M; open source inference ${TARGET_COST_PER_MILLION:.0f}/M; ${COST_SAVED_PER_MILLION:.0f}/M saved",
    )
    metadata.add_text(
        "Quality",
        "User-selected projection scenario: TrustAI 82.5%; open source inference 100%; metric: top-1 agreement",
    )
    metadata.add_text(
        "Scope",
        "Planning projection for launch illustration; savings and quality are scenario inputs, not measured results",
    )
    image.save(OUTPUT, pnginfo=metadata)
    print(OUTPUT)


if __name__ == "__main__":
    main()
