#!/usr/bin/env python3
"""Generate a plain research-style provider comparison for KV-transfer results."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "launch_1" / "inference_provider_comparison.png"

# TrustAI: measured 16K cold p50 TTFT and active H100-compute savings.
TRUSTAI_QWEN = {"cost": 72.5, "time": 72.6, "quality": 41.7}
TRUSTAI_MINITRON = {"cost": 17.8, "time": 17.8, "quality": 82.52}

# Provider-published prompt-cache claims, not head-to-head measurements.
ANTHROPIC = {"cost": 90.0, "time": 85.0, "qualifier": "up to"}
FIREWORKS = {"cost": 50.0, "time": 80.0, "qualifier": "up to / default"}
DEEPSEEK = {
    "cost": 90.0,
    "time": (13.0 - 0.5) / 13.0 * 100,
    "qualifier": "128K example / up to",
}
OPENAI_COST = 50.0  # Launch discount; current official docs give no latency percentage.

BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#D55E00"
TEXT = "#202124"
MUTED = "#5F6368"
GRID = "#D9DDE3"

plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 12,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.edgecolor": "#9AA0A6",
    }
)


def main():
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
    ax = fig.add_axes([0.09, 0.23, 0.82, 0.61])
    ax.set_facecolor("white")

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ticks = [0, 20, 40, 60, 80, 100]
    ax.set_xticks(ticks, [f"{value}%" for value in ticks])
    ax.set_yticks(ticks, [f"{value}%" for value in ticks])
    ax.tick_params(length=4, width=1, labelsize=12)
    ax.grid(True, color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9AA0A6")

    ax.set_xlabel("Cost saved", fontsize=15, fontweight="bold", labelpad=11)
    ax.set_ylabel("Time to first token saved", fontsize=15, fontweight="bold", labelpad=11)

    # Provider prompt-cache claims use open square markers.
    provider_x = [FIREWORKS["cost"], ANTHROPIC["cost"], DEEPSEEK["cost"]]
    provider_y = [FIREWORKS["time"], ANTHROPIC["time"], DEEPSEEK["time"]]
    ax.scatter(
        provider_x,
        provider_y,
        s=190,
        marker="s",
        facecolors="white",
        edgecolors=ORANGE,
        linewidths=2.3,
        zorder=4,
    )

    # TrustAI measured operating points use filled circles.
    ax.scatter(
        [TRUSTAI_QWEN["cost"]],
        [TRUSTAI_QWEN["time"]],
        s=230,
        marker="o",
        facecolors=BLUE,
        edgecolors="white",
        linewidths=1.7,
        zorder=5,
    )
    ax.scatter(
        [TRUSTAI_MINITRON["cost"]],
        [TRUSTAI_MINITRON["time"]],
        s=230,
        marker="o",
        facecolors=GREEN,
        edgecolors="white",
        linewidths=1.7,
        zorder=5,
    )

    annotation = {"fontsize": 12.5, "fontweight": "bold", "arrowprops": {"arrowstyle": "-", "lw": 1.2}}
    ax.annotate(
        "DeepSeek disk cache\n96.2% TTFT (128K example)\nup to 90% cost",
        (DEEPSEEK["cost"], DEEPSEEK["time"]),
        xytext=(67, 96),
        ha="left",
        va="top",
        color=ORANGE,
        **{**annotation, "arrowprops": {"arrowstyle": "-", "lw": 1.2, "color": ORANGE}},
    )
    ax.annotate(
        "Anthropic prompt cache\nup to 85% latency, 90% cost",
        (ANTHROPIC["cost"], ANTHROPIC["time"]),
        xytext=(68, 81),
        ha="left",
        va="top",
        color=ORANGE,
        **{**annotation, "arrowprops": {"arrowstyle": "-", "lw": 1.2, "color": ORANGE}},
    )
    ax.annotate(
        "Fireworks prompt cache\nup to 80% TTFT\n50% default cached-token discount",
        (FIREWORKS["cost"], FIREWORKS["time"]),
        xytext=(27, 72),
        ha="left",
        va="top",
        color=ORANGE,
        **{**annotation, "arrowprops": {"arrowstyle": "-", "lw": 1.2, "color": ORANGE}},
    )
    ax.annotate(
        "TrustAI: Qwen 8B to 32B\n72.6% TTFT, 72.5% active cost\n41.7% held-out top-1",
        (TRUSTAI_QWEN["cost"], TRUSTAI_QWEN["time"]),
        xytext=(55, 61),
        ha="left",
        va="top",
        color=BLUE,
        **{**annotation, "arrowprops": {"arrowstyle": "-", "lw": 1.2, "color": BLUE}},
    )
    ax.annotate(
        "TrustAI: Minitron 4B to Llama 8B\n17.8% TTFT and active cost\n82.5% held-out top-1",
        (TRUSTAI_MINITRON["cost"], TRUSTAI_MINITRON["time"]),
        xytext=(27, 13),
        ha="left",
        va="top",
        color=GREEN,
        **{**annotation, "arrowprops": {"arrowstyle": "-", "lw": 1.2, "color": GREEN}},
    )

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=BLUE,
            markeredgecolor="white",
            markersize=11,
            label="TrustAI measured at 16K",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor=ORANGE,
            markeredgewidth=2,
            markersize=10,
            label="Provider-published prompt-cache figure",
        ),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, edgecolor=GRID, fontsize=11.5)
    ax.text(99, 2.5, "Higher is better", ha="right", va="bottom", color=MUTED, fontsize=11)

    fig.text(
        0.09,
        0.945,
        "Latency and cost savings from avoiding large-model prefill",
        fontsize=26,
        fontweight="bold",
        ha="left",
        va="top",
        color=TEXT,
    )
    fig.text(
        0.09,
        0.895,
        "Cross-model KV transfer (TrustAI) compared with repeated-prefix prompt caching",
        fontsize=15,
        ha="left",
        va="top",
        color=MUTED,
    )
    fig.text(
        0.09,
        0.165,
        "Mechanisms differ: TrustAI performs a fresh prefill on a smaller model and transfers KV state to a larger model; "
        "provider caching reuses a prefix previously processed by the same model.",
        fontsize=10.5,
        ha="left",
        va="top",
        color=TEXT,
    )
    fig.text(
        0.09,
        0.125,
        "TrustAI values are measured cold p50 TTFT and active H100 cost at a 16K prefix. Provider values are published "
        "up-to/default claims; DeepSeek latency is a 128K example. This is not a head-to-head benchmark.",
        fontsize=10.5,
        ha="left",
        va="top",
        color=MUTED,
    )
    fig.text(
        0.09,
        0.076,
        "Prompt caching requires a cache hit and preserves same-model behavior. OpenAI is omitted from the plot because "
        "its current public docs quantify cost discounts but not one latency-reduction percentage.",
        fontsize=10.5,
        ha="left",
        va="top",
        color=MUTED,
    )
    fig.text(
        0.91,
        0.035,
        "Sources: Anthropic, Fireworks, DeepSeek, OpenAI official documentation",
        fontsize=9.5,
        ha="right",
        va="bottom",
        color=MUTED,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white", dpi=100)
    plt.close(fig)

    image = Image.open(OUTPUT)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Comparison", "TrustAI measured KV-transfer savings versus provider-published prompt-cache figures")
    metadata.add_text("TrustAI Qwen", "72.6% p50 TTFT saved; 72.5% active H100 cost saved; 41.7% held-out top-1")
    metadata.add_text("TrustAI Minitron", "17.8% p50 TTFT saved; 17.8% active H100 cost saved; 82.52% held-out top-1")
    metadata.add_text("Anthropic", "Published up to 85% latency and up to 90% cost reduction for long prompts")
    metadata.add_text("Fireworks", "Published up to 80% TTFT reduction and default 50% cached-token discount, model-dependent")
    metadata.add_text("DeepSeek", "Published 128K example: 13s to 500ms TTFT = 96.2% reduction; up to 90% cost savings")
    metadata.add_text("OpenAI", "Launch announcement published a 50% cached-input discount; no current numeric latency percentage plotted")
    metadata.add_text("Anthropic source", "https://www.anthropic.com/news/prompt-caching")
    metadata.add_text("Fireworks source", "https://docs.fireworks.ai/guides/prompt-caching")
    metadata.add_text("DeepSeek source", "https://api-docs.deepseek.com/news/news0802")
    metadata.add_text("OpenAI source", "https://openai.com/index/api-prompt-caching/")
    metadata.add_text("Caveat", "Not a head-to-head benchmark; mechanisms, workloads, quality, and claim types differ")
    image.save(OUTPUT, pnginfo=metadata)
    print(OUTPUT)


if __name__ == "__main__":
    main()
