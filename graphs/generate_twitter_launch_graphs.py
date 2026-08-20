#!/usr/bin/env python3
"""Generate ten Twitter-ready launch graphics for the KV-transfer results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "launch_1" / "twitter_graphs"

# Measured 16K results.
QWEN_NATIVE_TIME_MS = 2864.4
QWEN_TRANSFER_TIME_MS = 786.0
QWEN_NATIVE_COST_M = 2784.8
QWEN_TRANSFER_COST_M = 765.0
QWEN_QUALITY = 41.7

MINI_NATIVE_TIME_MS = 700.5
MINI_TRANSFER_TIME_MS = 576.0
MINI_NATIVE_COST_M = 681.0
MINI_TRANSFER_COST_M = 560.0
MINI_QUALITY = 82.52

QWEN_TIME_SAVED_MS = QWEN_NATIVE_TIME_MS - QWEN_TRANSFER_TIME_MS
QWEN_TIME_SAVED_PCT = QWEN_TIME_SAVED_MS / QWEN_NATIVE_TIME_MS * 100
QWEN_COST_SAVED_M = QWEN_NATIVE_COST_M - QWEN_TRANSFER_COST_M
QWEN_COST_SAVED_PCT = QWEN_COST_SAVED_M / QWEN_NATIVE_COST_M * 100

MINI_TIME_SAVED_MS = MINI_NATIVE_TIME_MS - MINI_TRANSFER_TIME_MS
MINI_TIME_SAVED_PCT = MINI_TIME_SAVED_MS / MINI_NATIVE_TIME_MS * 100
MINI_COST_SAVED_M = MINI_NATIVE_COST_M - MINI_TRANSFER_COST_M
MINI_COST_SAVED_PCT = MINI_COST_SAVED_M / MINI_NATIVE_COST_M * 100

# Dark launch palette.
BG = "#07080b"
PANEL = "#111319"
PANEL_2 = "#171a22"
WHITE = "#f7f8fb"
SOFT = "#c4c7d0"
MUTED = "#777c89"
GRID = "#2a2e38"
QWEN = "#27b7f5"
QWEN_DARK = "#087dac"
MINI = "#45dc82"
MINI_DARK = "#249b53"
ORANGE = "#ff8a2a"
PURPLE = "#9a7cff"
RED = "#ff5f57"
GRAY_BAR = "#3b3e47"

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


def new_canvas():
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # Subtle launch glow in opposing corners.
    for radius, alpha in [(0.34, 0.025), (0.24, 0.035), (0.15, 0.045)]:
        ax.add_patch(Circle((0.02, 0.98), radius, color=QWEN, alpha=alpha, lw=0))
        ax.add_patch(Circle((0.98, 0.02), radius, color=MINI, alpha=alpha, lw=0))
    return fig, ax


def text(ax, x, y, value, size, color=WHITE, weight="normal", ha="left", va="center", **kwargs):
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


def header(ax, title, subtitle=None, kicker="TRUSTAI · KV CACHE TRANSFER"):
    text(ax, 0.055, 0.935, kicker, 15, PURPLE, "demibold")
    text(ax, 0.055, 0.855, title, 38, WHITE, "demibold")
    if subtitle:
        text(ax, 0.055, 0.795, subtitle, 19, SOFT)


def footer(ax, value):
    text(ax, 0.055, 0.035, value, 11.5, MUTED)


def rounded(ax, x, y, w, h, color=PANEL, edge=None, radius=0.025, lw=1.2, alpha=1.0):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=color,
        edgecolor=edge if edge else color,
        linewidth=lw,
        alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def metric_pill(ax, x, y, label, value, color, width=0.17):
    rounded(ax, x, y, width, 0.08, color=PANEL_2, edge=GRID, radius=0.018)
    text(ax, x + 0.015, y + 0.055, value, 21, color, "demibold")
    text(ax, x + 0.015, y + 0.022, label, 10.5, MUTED, "medium")


def clean_chart(ax):
    ax.set_facecolor("none")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=1, alpha=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=12)


def label_bar(ax, bar, label, color=WHITE, offset=0.03, size=16):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + offset,
        label,
        ha="center",
        va="bottom",
        fontsize=size,
        color=color,
        fontweight="demibold",
    )


def save(fig, filename, description):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    fig.savefig(path, facecolor=BG, dpi=100)
    plt.close(fig)
    image = Image.open(path)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Description", description)
    metadata.add_text("Scope", "16K prefix; cold end-to-end p50; active H100 cost at $3.50/hr")
    metadata.add_text("Qwen", "Native 2864.4ms and $2784.8/M; direct 786.0ms and $765.0/M; top-1 41.7%")
    metadata.add_text("Minitron", "Native 700.5ms and $681/M; Source+NN 576.0ms and $560/M; top-1 82.52%")
    metadata.add_text("Quality caveat", "Held-out teacher-forced top-1 agreement; Qwen failed quality gates; Minitron broad quality is inconclusive")
    image.save(path, pnginfo=metadata)
    return path


def graph_01_hero():
    fig, ax = new_canvas()
    header(
        ax,
        "The small model already did the reading.",
        "Transfer its KV cache. Start the larger model without paying for the same prefill twice.",
    )

    cards = [
        (0.055, "Qwen", "8B  →  32B", QWEN, "Direct cache copy", "72.6%", "$2,020", "41.7%"),
        (0.515, "Llama", "Minitron 4B  →  Llama 8B", MINI, "Source + NN", "17.8%", "$121", "82.5%"),
    ]
    for x, family, route, color, method, speed, cost, quality in cards:
        rounded(ax, x, 0.18, 0.43, 0.53, PANEL, GRID, 0.028)
        text(ax, x + 0.03, 0.66, family.upper(), 13, color, "demibold")
        text(ax, x + 0.03, 0.605, route, 27, WHITE, "demibold")
        text(ax, x + 0.03, 0.555, method, 14, MUTED)
        # Flow line.
        rounded(ax, x + 0.03, 0.43, 0.11, 0.07, color=color, radius=0.018)
        text(ax, x + 0.085, 0.465, "SMALL", 12, BG, "bold", "center")
        ax.add_patch(
            FancyArrowPatch(
                (x + 0.155, 0.465),
                (x + 0.285, 0.465),
                arrowstyle="-|>",
                mutation_scale=18,
                linewidth=2,
                color=color,
            )
        )
        text(ax, x + 0.22, 0.49, "KV", 10, color, "demibold", "center")
        rounded(ax, x + 0.30, 0.43, 0.10, 0.07, color=PANEL_2, edge=color, radius=0.018)
        text(ax, x + 0.35, 0.465, "LARGE", 12, WHITE, "bold", "center")
        metric_pill(ax, x + 0.03, 0.26, "TIME SAVED", speed, color, 0.115)
        metric_pill(ax, x + 0.158, 0.26, "SAVED / 1M", cost, color, 0.125)
        metric_pill(ax, x + 0.296, 0.26, "TOP-1", quality, color, 0.105)
    footer(ax, "Measured at 16K. Quality is scoped held-out top-1 agreement, not broad task acceptance.")
    return save(fig, "01_small_model_did_the_reading.png", "Hero comparison of both KV-transfer experiments")


def graph_02_qwen_time():
    fig, ax = new_canvas()
    header(ax, "32B inference without 32B prefill.", "Qwen 8B → 32B direct cache transfer at 16K")
    chart = fig.add_axes([0.11, 0.16, 0.49, 0.55])
    clean_chart(chart)
    values = [QWEN_NATIVE_TIME_MS / 1000, QWEN_TRANSFER_TIME_MS / 1000]
    bars = chart.bar([0, 1], values, width=0.56, color=[GRAY_BAR, QWEN], edgecolor="none")
    chart.set_ylim(0, 3.25)
    chart.set_xticks([0, 1], ["Native 32B prefill", "8B cache → 32B"])
    chart.set_yticks([0, 1, 2, 3], ["0", "1s", "2s", "3s"])
    label_bar(chart, bars[0], "2.864 s", offset=0.08)
    label_bar(chart, bars[1], "0.786 s", offset=0.08, color=QWEN)

    rounded(ax, 0.655, 0.27, 0.29, 0.34, PANEL, GRID, 0.028)
    text(ax, 0.685, 0.535, "2.08 seconds", 35, QWEN, "demibold")
    text(ax, 0.685, 0.475, "returned on every request", 18, WHITE, "medium")
    text(ax, 0.685, 0.385, "72.6%", 31, WHITE, "demibold")
    text(ax, 0.685, 0.34, "less time to first token", 15, MUTED)
    footer(ax, "Cold end-to-end p50 · direct cache copy · Qwen 8B → Qwen 32B · 16K prefix")
    return save(fig, "02_qwen_time_saved.png", "Qwen native versus direct-transfer TTFT")


def graph_03_qwen_cost():
    fig, ax = new_canvas()
    header(ax, "The Qwen result removes $2,020 per million requests.", "Active H100 compute at 16K")
    chart = fig.add_axes([0.10, 0.16, 0.53, 0.55])
    clean_chart(chart)
    bars = chart.bar(
        [0, 1],
        [QWEN_NATIVE_COST_M, QWEN_TRANSFER_COST_M],
        width=0.56,
        color=[GRAY_BAR, ORANGE],
        edgecolor="none",
    )
    chart.set_ylim(0, 3200)
    chart.set_xticks([0, 1], ["Native 32B prefill", "8B cache → 32B"])
    chart.set_yticks([0, 1000, 2000, 3000], ["$0", "$1K", "$2K", "$3K"])
    label_bar(chart, bars[0], "$2,785", offset=85)
    label_bar(chart, bars[1], "$765", offset=85, color=ORANGE)

    rounded(ax, 0.675, 0.255, 0.265, 0.37, PANEL, GRID, 0.028)
    text(ax, 0.705, 0.545, "72.5%", 39, ORANGE, "demibold")
    text(ax, 0.705, 0.485, "lower active cost", 18, WHITE, "medium")
    text(ax, 0.705, 0.385, "$202K", 31, WHITE, "demibold")
    text(ax, 0.705, 0.34, "saved per 100M requests", 14.5, MUTED)
    footer(ax, "$ per 1M requests · measured active compute · $3.50 per H100-hour")
    return save(fig, "03_qwen_cost_saved.png", "Qwen active H100 cost before and after cache transfer")


def graph_04_minitron_time():
    fig, ax = new_canvas()
    header(ax, "A smaller model can prefill for Llama 8B.", "Minitron 4B → Llama 8B Source + NN at 16K")
    chart = fig.add_axes([0.10, 0.16, 0.53, 0.55])
    clean_chart(chart)
    bars = chart.bar(
        [0, 1],
        [MINI_NATIVE_TIME_MS, MINI_TRANSFER_TIME_MS],
        width=0.56,
        color=[GRAY_BAR, MINI],
        edgecolor="none",
    )
    chart.set_ylim(0, 800)
    chart.set_xticks([0, 1], ["Native Llama 8B", "Minitron cache → 8B"])
    chart.set_yticks([0, 200, 400, 600, 800], ["0", "200", "400", "600", "800 ms"])
    label_bar(chart, bars[0], "700.5 ms", offset=22)
    label_bar(chart, bars[1], "576.0 ms", offset=22, color=MINI)

    rounded(ax, 0.675, 0.255, 0.265, 0.37, PANEL, GRID, 0.028)
    text(ax, 0.705, 0.545, "124.5 ms", 36, MINI, "demibold")
    text(ax, 0.705, 0.485, "saved per request", 18, WHITE, "medium")
    text(ax, 0.705, 0.385, "17.8%", 31, WHITE, "demibold")
    text(ax, 0.705, 0.34, "less cold end-to-end TTFT", 14.5, MUTED)
    footer(ax, "Cold end-to-end p50 · Source + NN · Minitron 4B → Llama 8B · 16K prefix")
    return save(fig, "04_minitron_time_saved.png", "Minitron-to-Llama native versus Source+NN TTFT")


def graph_05_minitron_cost():
    fig, ax = new_canvas()
    header(ax, "Even 124 milliseconds compounds.", "The Minitron path saves $121 per million requests")
    chart = fig.add_axes([0.10, 0.16, 0.53, 0.55])
    clean_chart(chart)
    bars = chart.bar(
        [0, 1],
        [MINI_NATIVE_COST_M, MINI_TRANSFER_COST_M],
        width=0.56,
        color=[GRAY_BAR, MINI],
        edgecolor="none",
    )
    chart.set_ylim(0, 780)
    chart.set_xticks([0, 1], ["Native Llama 8B", "Minitron cache → 8B"])
    chart.set_yticks([0, 200, 400, 600], ["$0", "$200", "$400", "$600"])
    label_bar(chart, bars[0], "$681", offset=20)
    label_bar(chart, bars[1], "$560", offset=20, color=MINI)

    rounded(ax, 0.675, 0.255, 0.265, 0.37, PANEL, GRID, 0.028)
    text(ax, 0.705, 0.545, "$121", 40, MINI, "demibold")
    text(ax, 0.705, 0.485, "saved per 1M requests", 17, WHITE, "medium")
    text(ax, 0.705, 0.385, "$12.1K", 31, WHITE, "demibold")
    text(ax, 0.705, 0.34, "saved per 100M requests", 14.5, MUTED)
    footer(ax, "Active H100 compute at 16K · $3.50 per H100-hour")
    return save(fig, "05_minitron_cost_saved.png", "Minitron-to-Llama active H100 cost before and after transfer")


def graph_06_quality():
    fig, ax = new_canvas()
    header(ax, "How much target behavior survived?", "Held-out top-1 agreement with native large-model prefilling")
    chart = fig.add_axes([0.22, 0.20, 0.66, 0.49])
    chart.set_facecolor("none")
    chart.spines[:].set_visible(False)
    chart.set_xlim(0, 105)
    chart.set_ylim(-0.7, 1.7)
    chart.set_yticks([1, 0], ["Qwen 8B → 32B\nDirect", "Minitron 4B → 8B\nSource + NN"])
    chart.tick_params(axis="y", labelsize=16, length=0, pad=18, colors=SOFT)
    chart.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "Native 100%"])
    chart.tick_params(axis="x", labelsize=12, length=0)
    chart.grid(axis="x", color=GRID, linewidth=1)
    chart.axvline(100, color=WHITE, linewidth=1.5, alpha=0.6)
    chart.barh([1, 0], [QWEN_QUALITY, MINI_QUALITY], height=0.48, color=[QWEN, MINI])
    chart.text(QWEN_QUALITY + 2, 1, "41.7%", va="center", fontsize=23, color=QWEN, fontweight="demibold")
    chart.text(MINI_QUALITY + 2, 0, "82.5%", va="center", fontsize=23, color=MINI, fontweight="demibold")
    rounded(ax, 0.62, 0.695, 0.30, 0.075, PANEL, GRID, 0.018)
    text(ax, 0.64, 0.732, "Minitron retains ~2× more top-1 behavior", 16, MINI, "demibold")
    footer(ax, "Scoped teacher-forced benchmark. Qwen failed quality gates; broader Minitron quality remains inconclusive.")
    return save(fig, "06_quality_retained.png", "Held-out top-1 agreement for both transfer methods")


def graph_07_frontier():
    fig, ax = new_canvas()
    header(ax, "The transfer frontier is not one-dimensional.", "Speed saved versus target behavior retained")
    chart = fig.add_axes([0.12, 0.17, 0.76, 0.55])
    chart.set_facecolor("none")
    chart.spines[["top", "right"]].set_visible(False)
    chart.spines[["left", "bottom"]].set_color(GRID)
    chart.grid(color=GRID, linewidth=1, alpha=0.8)
    chart.set_xlim(30, 100)
    chart.set_ylim(0, 80)
    chart.set_xlabel("TOP-1 AGREEMENT WITH NATIVE PREFILL", fontsize=13, labelpad=14)
    chart.set_ylabel("TIME SAVED", fontsize=13, labelpad=14)
    chart.set_xticks([40, 60, 80, 100], ["40%", "60%", "80%", "100%"])
    chart.set_yticks([0, 20, 40, 60, 80], ["0%", "20%", "40%", "60%", "80%"])
    chart.tick_params(length=0, labelsize=12)
    chart.scatter([QWEN_QUALITY], [QWEN_TIME_SAVED_PCT], s=750, color=QWEN, edgecolor=WHITE, linewidth=2, zorder=5)
    chart.scatter([MINI_QUALITY], [MINI_TIME_SAVED_PCT], s=750, color=MINI, edgecolor=WHITE, linewidth=2, zorder=5)
    chart.annotate(
        "Qwen 8B → 32B\n72.6% faster · 41.7% top-1",
        (QWEN_QUALITY, QWEN_TIME_SAVED_PCT),
        xytext=(48, 61),
        fontsize=15,
        color=QWEN,
        fontweight="demibold",
        arrowprops={"arrowstyle": "-", "color": QWEN, "lw": 1.8},
    )
    chart.annotate(
        "Minitron 4B → 8B\n17.8% faster · 82.5% top-1",
        (MINI_QUALITY, MINI_TIME_SAVED_PCT),
        xytext=(66, 31),
        fontsize=15,
        color=MINI,
        fontweight="demibold",
        arrowprops={"arrowstyle": "-", "color": MINI, "lw": 1.8},
    )
    text(ax, 0.81, 0.695, "IDEAL ↗", 13, PURPLE, "demibold")
    footer(ax, "Two measured operating points at 16K · quality is held-out top-1 agreement")
    return save(fig, "07_speed_quality_frontier.png", "Scatter plot of time savings versus quality retention")


def graph_08_dollar_scale():
    fig, ax = new_canvas()
    header(ax, "Savings compound with traffic.", "Active H100 dollars avoided as request volume grows")
    chart = fig.add_axes([0.11, 0.17, 0.78, 0.55])
    clean_chart(chart)
    volumes = np.array([1, 10, 100])
    q = QWEN_COST_SAVED_M * volumes
    m = MINI_COST_SAVED_M * volumes
    x = np.arange(3)
    width = 0.32
    qbars = chart.bar(x - width / 2, q, width, color=QWEN, label="Qwen 8B → 32B")
    mbars = chart.bar(x + width / 2, m, width, color=MINI, label="Minitron 4B → 8B")
    chart.set_yscale("log")
    chart.set_ylim(80, 400000)
    chart.set_xticks(x, ["1M requests", "10M requests", "100M requests"])
    chart.set_yticks([100, 1000, 10000, 100000], ["$100", "$1K", "$10K", "$100K"])
    chart.legend(frameon=False, loc="upper left", fontsize=13, labelcolor=SOFT)
    for bars, values, color in [(qbars, q, QWEN), (mbars, m, MINI)]:
        for bar, value in zip(bars, values):
            label = f"${value/1000:.1f}K" if value >= 1000 else f"${value:.0f}"
            chart.text(
                bar.get_x() + bar.get_width() / 2,
                value * 1.13,
                label,
                ha="center",
                fontsize=12,
                color=color,
                fontweight="demibold",
            )
    footer(ax, "Derived linearly from measured per-request active H100 cost at 16K")
    return save(fig, "08_savings_at_scale.png", "Dollar savings at one, ten, and one hundred million requests")


def graph_09_time_scale():
    fig, ax = new_canvas()
    header(ax, "At 1M requests, Qwen returns 24 days.", "Aggregate waiting time removed by cache transfer")
    q_hours = QWEN_TIME_SAVED_MS / 1000 * 1_000_000 / 3600
    m_hours = MINI_TIME_SAVED_MS / 1000 * 1_000_000 / 3600
    chart = fig.add_axes([0.20, 0.22, 0.59, 0.45])
    chart.set_facecolor("none")
    chart.spines[["top", "right", "left"]].set_visible(False)
    chart.spines["bottom"].set_color(GRID)
    chart.set_xlim(0, 650)
    chart.set_ylim(-0.7, 1.7)
    chart.grid(axis="x", color=GRID, linewidth=1)
    chart.set_yticks([1, 0], ["Qwen 8B → 32B", "Minitron 4B → 8B"])
    chart.tick_params(axis="y", labelsize=15, length=0, pad=15, colors=SOFT)
    chart.set_xticks([0, 200, 400, 600], ["0", "200h", "400h", "600h"])
    chart.tick_params(axis="x", length=0, labelsize=12)
    bars = chart.barh([1, 0], [q_hours, m_hours], height=0.48, color=[QWEN, MINI])
    chart.text(q_hours - 10, 1, f"{q_hours:.0f} hours", ha="right", va="center", fontsize=20, color=BG, fontweight="bold")
    chart.text(m_hours + 12, 0, f"{m_hours:.1f} hours", ha="left", va="center", fontsize=18, color=MINI, fontweight="demibold")

    rounded(ax, 0.82, 0.26, 0.13, 0.33, PANEL, GRID, 0.028)
    text(ax, 0.885, 0.505, "24.1", 38, QWEN, "demibold", "center")
    text(ax, 0.885, 0.455, "days", 17, WHITE, "medium", "center")
    text(ax, 0.885, 0.365, "1.44", 28, MINI, "demibold", "center")
    text(ax, 0.885, 0.325, "days", 14, WHITE, "medium", "center")
    footer(ax, "Aggregate p50 TTFT saved across 1M independent 16K-prefix requests")
    return save(fig, "09_time_returned_at_scale.png", "Aggregate hours and days of TTFT saved at one million requests")


def graph_10_pipeline():
    fig, ax = new_canvas()
    header(ax, "Prefill once. Scale up.", "The transfer primitive behind both results")

    # Baseline lane.
    text(ax, 0.07, 0.68, "TODAY", 12, MUTED, "demibold")
    rounded(ax, 0.15, 0.625, 0.17, 0.11, PANEL, GRID, 0.022)
    text(ax, 0.235, 0.68, "Long prompt", 17, WHITE, "medium", "center")
    ax.add_patch(FancyArrowPatch((0.33, 0.68), (0.48, 0.68), arrowstyle="-|>", mutation_scale=20, lw=2, color=MUTED))
    rounded(ax, 0.49, 0.61, 0.22, 0.14, PANEL_2, GRAY_BAR, 0.024)
    text(ax, 0.60, 0.69, "Large model", 20, WHITE, "demibold", "center")
    text(ax, 0.60, 0.645, "prefills every token", 13, MUTED, "normal", "center")
    ax.add_patch(FancyArrowPatch((0.72, 0.68), (0.88, 0.68), arrowstyle="-|>", mutation_scale=20, lw=2, color=MUTED))
    text(ax, 0.91, 0.68, "token 1", 16, SOFT, "demibold", "center")

    # TrustAI lane.
    text(ax, 0.07, 0.43, "TRUSTAI", 12, PURPLE, "demibold")
    rounded(ax, 0.15, 0.375, 0.17, 0.11, PANEL, GRID, 0.022)
    text(ax, 0.235, 0.43, "Long prompt", 17, WHITE, "medium", "center")
    ax.add_patch(FancyArrowPatch((0.33, 0.43), (0.43, 0.43), arrowstyle="-|>", mutation_scale=20, lw=2, color=PURPLE))
    rounded(ax, 0.44, 0.36, 0.14, 0.14, QWEN_DARK, QWEN, 0.024)
    text(ax, 0.51, 0.445, "Small model", 16, WHITE, "demibold", "center")
    text(ax, 0.51, 0.398, "prefill", 13, WHITE, "normal", "center")
    ax.add_patch(FancyArrowPatch((0.59, 0.43), (0.68, 0.43), arrowstyle="-|>", mutation_scale=20, lw=3, color=MINI))
    text(ax, 0.635, 0.465, "KV CACHE", 11, MINI, "demibold", "center")
    rounded(ax, 0.69, 0.36, 0.14, 0.14, PANEL_2, MINI, 0.024)
    text(ax, 0.76, 0.445, "Large model", 16, WHITE, "demibold", "center")
    text(ax, 0.76, 0.398, "continues", 13, MINI, "normal", "center")
    ax.add_patch(FancyArrowPatch((0.84, 0.43), (0.90, 0.43), arrowstyle="-|>", mutation_scale=20, lw=2, color=MINI))
    text(ax, 0.93, 0.43, "token 1", 16, MINI, "demibold", "center")

    metric_pill(ax, 0.18, 0.19, "QWEN TIME", "72.6% less", QWEN, 0.18)
    metric_pill(ax, 0.40, 0.19, "QWEN COST / 1M", "$2,020 less", QWEN, 0.18)
    metric_pill(ax, 0.62, 0.19, "MINITRON TOP-1", "82.5%", MINI, 0.18)
    footer(ax, "Measured operating points at 16K. Qwen direct copy; Minitron Source + NN.")
    return save(fig, "10_prefill_once_scale_up.png", "Diagram of small-model prefill and KV-cache transfer into a larger model")


def main():
    paths = [
        graph_01_hero(),
        graph_02_qwen_time(),
        graph_03_qwen_cost(),
        graph_04_minitron_time(),
        graph_05_minitron_cost(),
        graph_06_quality(),
        graph_07_frontier(),
        graph_08_dollar_scale(),
        graph_09_time_scale(),
        graph_10_pipeline(),
    ]
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
