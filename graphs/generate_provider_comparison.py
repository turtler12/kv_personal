#!/usr/bin/env python3
"""Generate a sourced comparison of TrustAI KV transfer and provider prompt caching."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "launch_1" / "inference_provider_comparison.png"

# TrustAI: measured 16K cold p50 TTFT and active H100-compute savings.
TRUSTAI_QWEN = {"cost": 72.5, "time": 72.6, "quality": 41.7}
TRUSTAI_MINITRON = {"cost": 17.8, "time": 17.8, "quality": 82.52}

# Provider-published prompt-cache claims, not head-to-head measurements.
ANTHROPIC = {"cost": 90.0, "time": 85.0, "qualifier": "up to"}
FIREWORKS = {"cost": 50.0, "time": 80.0, "qualifier": "up to / default"}
DEEPSEEK = {"cost": 90.0, "time": (13.0 - 0.5) / 13.0 * 100, "qualifier": "128K example / up to"}
OPENAI_COST = 50.0  # Current official source quantifies cost, but not latency percentage.

BG = "#07080b"
PANEL = "#111319"
PANEL_2 = "#171a22"
WHITE = "#f7f8fb"
SOFT = "#c4c7d0"
MUTED = "#777c89"
GRID = "#2a2e38"
QWEN = "#27b7f5"
MINI = "#45dc82"
CACHE = "#ff9b42"
PURPLE = "#9a7cff"
RED = "#ff6b63"

plt.rcParams.update(
    {
        "font.family": ["Avenir Next", "DejaVu Sans"],
        "text.color": WHITE,
        "axes.labelcolor": SOFT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
    }
)


def rounded(ax, x, y, w, h, color=PANEL, edge=GRID, radius=0.025, lw=1.2):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=color,
        edgecolor=edge,
        linewidth=lw,
    )
    ax.add_patch(patch)
    return patch


def label(ax, x, y, value, size, color=WHITE, weight="normal", ha="left", va="center", **kwargs):
    return ax.text(
        x,
        y,
        value,
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
        **kwargs,
    )


def main():
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG)
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)
    canvas.axis("off")

    # Subtle brand glow.
    for radius, alpha in [(0.34, 0.022), (0.23, 0.032), (0.14, 0.045)]:
        canvas.add_patch(Circle((0.02, 0.98), radius, color=QWEN, alpha=alpha, lw=0))
        canvas.add_patch(Circle((0.98, 0.02), radius, color=MINI, alpha=alpha, lw=0))

    label(canvas, 0.05, 0.955, "TRUSTAI · INFERENCE ECONOMICS", 14, PURPLE, "demibold")
    label(canvas, 0.05, 0.885, "Same goal. A fundamentally different shortcut.", 37, WHITE, "demibold")
    label(
        canvas,
        0.05,
        0.825,
        "Time and cost avoided by skipping large-model prefill work",
        18,
        SOFT,
    )

    # Scatter plot.
    ax = fig.add_axes([0.075, 0.17, 0.57, 0.56])
    ax.set_facecolor("none")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.grid(color=GRID, linewidth=1.05, alpha=0.85)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100], ["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_yticks([0, 20, 40, 60, 80, 100], ["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.tick_params(length=0, labelsize=11.5)
    ax.set_xlabel("COST SAVED", fontsize=13, fontweight="demibold", labelpad=13)
    ax.set_ylabel("TIME / TTFT SAVED", fontsize=13, fontweight="demibold", labelpad=13)
    ax.text(98, 3, "MORE COST SAVED", color=MUTED, fontsize=10.5, ha="right", va="bottom")
    ax.text(2, 98, "MORE TIME SAVED", color=MUTED, fontsize=10.5, ha="left", va="top", rotation=90)

    # Provider prompt-caching claims: hollow markers.
    ax.scatter(
        [ANTHROPIC["cost"]],
        [ANTHROPIC["time"]],
        s=560,
        facecolor=BG,
        edgecolor=CACHE,
        linewidth=3,
        zorder=5,
    )
    ax.scatter(
        [FIREWORKS["cost"]],
        [FIREWORKS["time"]],
        s=560,
        facecolor=BG,
        edgecolor=CACHE,
        linewidth=3,
        zorder=5,
    )

    ax.scatter(
        [DEEPSEEK["cost"]],
        [DEEPSEEK["time"]],
        s=560,
        facecolor=BG,
        edgecolor=CACHE,
        linewidth=3,
        zorder=5,
    )

    # TrustAI measured points: filled markers.
    ax.scatter(
        [TRUSTAI_QWEN["cost"]],
        [TRUSTAI_QWEN["time"]],
        s=700,
        facecolor=QWEN,
        edgecolor=WHITE,
        linewidth=2.2,
        zorder=6,
    )
    ax.scatter(
        [TRUSTAI_MINITRON["cost"]],
        [TRUSTAI_MINITRON["time"]],
        s=700,
        facecolor=MINI,
        edgecolor=WHITE,
        linewidth=2.2,
        zorder=6,
    )

    # Point labels and restrained leader lines.
    ax.annotate(
        "DeepSeek disk cache · 128K example\n96.2% TTFT · up to 90% cost",
        (DEEPSEEK["cost"], DEEPSEEK["time"]),
        xytext=(55, 96),
        color=CACHE,
        fontsize=12.5,
        fontweight="demibold",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": CACHE, "lw": 1.5},
    )
    ax.annotate(
        "Anthropic cache\nup to 85% time · 90% cost",
        (90, 85),
        xytext=(67, 83),
        color=CACHE,
        fontsize=13.5,
        fontweight="demibold",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": CACHE, "lw": 1.5},
    )
    ax.annotate(
        "Fireworks cache\nup to 80% TTFT · 50% default discount",
        (50, 80),
        xytext=(24, 72),
        color=CACHE,
        fontsize=13.5,
        fontweight="demibold",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": CACHE, "lw": 1.5},
    )
    ax.annotate(
        "TrustAI Qwen 8B to 32B\n72.6% time · 72.5% cost",
        (72.5, 72.6),
        xytext=(56, 60),
        color=QWEN,
        fontsize=14,
        fontweight="demibold",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": QWEN, "lw": 1.7},
    )
    ax.annotate(
        "TrustAI Minitron 4B to 8B\n17.8% time · 17.8% cost",
        (17.8, 17.8),
        xytext=(27, 9),
        color=MINI,
        fontsize=14,
        fontweight="demibold",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": MINI, "lw": 1.7},
    )

    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=QWEN, markeredgecolor=WHITE, markersize=12, label="TrustAI measured at 16K"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BG, markeredgecolor=CACHE, markeredgewidth=2, markersize=12, label="Provider-published cache claim"),
    ]
    ax.legend(
        handles=legend,
        loc="upper left",
        frameon=False,
        fontsize=11.5,
        labelcolor=SOFT,
        handletextpad=0.7,
    )

    # Mechanism and interpretation panel.
    rounded(canvas, 0.69, 0.18, 0.265, 0.545, PANEL, GRID, 0.026)
    label(canvas, 0.72, 0.68, "WHAT'S ACTUALLY DIFFERENT", 12, PURPLE, "demibold")

    rounded(canvas, 0.72, 0.545, 0.205, 0.10, PANEL_2, QWEN, 0.018)
    label(canvas, 0.74, 0.615, "TrustAI KV transfer", 17, WHITE, "demibold")
    label(canvas, 0.74, 0.578, "Fresh small-model prefill into a larger model", 10.5, QWEN, "medium")
    label(canvas, 0.74, 0.552, "No prior identical request required", 11.5, SOFT)

    rounded(canvas, 0.72, 0.40, 0.205, 0.10, PANEL_2, CACHE, 0.018)
    label(canvas, 0.74, 0.47, "Provider prompt cache", 17, WHITE, "demibold")
    label(canvas, 0.74, 0.433, "Same-model exact/shared prefix reuse", 11.5, CACHE, "medium")
    label(canvas, 0.74, 0.407, "Savings require a cache hit", 11.5, SOFT)

    label(canvas, 0.72, 0.355, "QUALITY CONTEXT", 11, MUTED, "demibold")
    label(canvas, 0.72, 0.322, "Prompt cache: same-model behavior", 11.5, SOFT)
    label(canvas, 0.72, 0.292, "TrustAI Qwen: 41.7% scoped top-1", 11.5, QWEN)
    label(canvas, 0.72, 0.263, "TrustAI Minitron: 82.5% scoped top-1", 11.5, MINI)

    rounded(canvas, 0.72, 0.198, 0.205, 0.046, PANEL_2, GRID, 0.012)
    label(canvas, 0.735, 0.229, "OpenAI launch: 50% cached-input discount", 9, MUTED)
    label(canvas, 0.735, 0.210, "Current docs do not publish a latency %", 8.5, MUTED)

    label(
        canvas,
        0.05,
        0.095,
        "Not a head-to-head benchmark",
        13,
        RED,
        "demibold",
    )
    label(
        canvas,
        0.05,
        0.06,
        "TrustAI = measured 16K H100 results. Provider points = published up-to/default prompt-cache claims.",
        11.3,
        MUTED,
    )
    label(
        canvas,
        0.95,
        0.06,
        "Sources: Anthropic · Fireworks · DeepSeek · OpenAI prompt/context caching",
        10.5,
        MUTED,
        ha="right",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor=BG, dpi=100)
    plt.close(fig)

    image = Image.open(OUTPUT)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Comparison", "TrustAI measured KV-transfer savings versus provider-published prompt-cache claims")
    metadata.add_text("TrustAI Qwen", "72.6% p50 TTFT saved; 72.5% active H100 cost saved; 41.7% held-out top-1")
    metadata.add_text("TrustAI Minitron", "17.8% p50 TTFT saved; 17.8% active H100 cost saved; 82.52% held-out top-1")
    metadata.add_text("Anthropic", "Published up to 85% latency and up to 90% cost reduction for long prompts")
    metadata.add_text("Fireworks", "Published up to 80% TTFT reduction and default 50% cached-token discount, model-dependent")
    metadata.add_text("DeepSeek", "Published 128K example: 13s to 500ms TTFT = 96.2% reduction; up to 90% cost savings")
    metadata.add_text("OpenAI", "Launch announcement published a 50% cached-input discount and faster prompt processing; current guide has model-varying rates and no numeric latency percentage plotted")
    metadata.add_text("Anthropic source", "https://www.anthropic.com/news/prompt-caching")
    metadata.add_text("Fireworks source", "https://docs.fireworks.ai/guides/prompt-caching")
    metadata.add_text("DeepSeek source", "https://api-docs.deepseek.com/news/news0802")
    metadata.add_text("OpenAI source", "https://openai.com/index/api-prompt-caching/")
    metadata.add_text("Caveat", "Not a head-to-head benchmark; mechanisms, workloads, quality, and claim types differ")
    image.save(OUTPUT, pnginfo=metadata)
    print(OUTPUT)


if __name__ == "__main__":
    main()
