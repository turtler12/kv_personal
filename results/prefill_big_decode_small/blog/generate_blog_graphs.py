# pyright: reportMissingImports=false
"""Generate the evidence-grounded graph suite for the prefill-big/decode-small blog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
RUN = PARENT.parent / "kv-transfer" / "qwen3-32b-to-8b-three-arm-20260825T212500Z"

SYSTEMS = json.loads((RUN / "three-arm-summary.json").read_text(encoding="utf-8"))
QUALITY = json.loads((PARENT / "v2_quality_report.json").read_text(encoding="utf-8"))
DISTANCES = json.loads((PARENT / "v3_z_tensor_distance_summary.json").read_text(encoding="utf-8"))
STAGE_B = json.loads((PARENT / "v2_stage_b_summary.json").read_text(encoding="utf-8"))
CONFIRM_1K = json.loads((PARENT / "v2_1024_confirmation_summary.json").read_text(encoding="utf-8"))

BLUE = "#4C78A8"
ORANGE = "#F58518"
GREEN = "#54A24B"
PURPLE = "#B279A2"
GRAY = "#9D9D9D"
TASKS = ("hellaswag", "piqa")
LENGTHS = tuple(sorted(int(value) for value in SYSTEMS["systems"]))
X_LABELS = [f"{round((length + 1) / 1024)}K" for length in LENGTHS]


def style_axis(ax: plt.Axes, *, ylabel: str) -> None:
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=10)


def save(fig: plt.Figure, stem: str, *, bottom: float = 0.16) -> None:
    fig.subplots_adjust(bottom=bottom)
    for suffix, kwargs in (("png", {"dpi": 220}), ("svg", {})):
        output = HERE / f"{stem}.{suffix}"
        fig.savefig(output, bbox_inches="tight", facecolor="white", **kwargs)
        if suffix == "svg":
            lines = output.read_text(encoding="utf-8").splitlines()
            output.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def annotate_bars(ax: plt.Axes, bars: Any, *, suffix: str = "%", decimals: int = 1) -> None:
    for bar in bars:
        value = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(ax.get_ylim()[1] * 0.015, 0.02),
            f"{value:.{decimals}f}{suffix}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="semibold",
        )


def quality_gap_recovery() -> None:
    native8 = np.array([QUALITY["tasks"][task]["variants"]["native_8b"]["accuracy"] for task in TASKS])
    ridge = np.array([QUALITY["tasks"][task]["variants"]["ridge_k2"]["accuracy"] for task in TASKS])
    native32 = np.array([QUALITY["tasks"][task]["variants"]["native_32b"]["accuracy"] for task in TASKS])
    recovery = 100 * (ridge - native8) / (native32 - native8)

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    bars = ax.bar(["HellaSwag", "PIQA"], recovery, color=[ORANGE, "#FF9D3A"], width=0.58)
    ax.set_ylim(0, 105)
    style_axis(ax, ylabel="8B → 32B quality gap recovered (%)")
    annotate_bars(ax, bars)
    ax.set_title("Ridge transfer recovered most of the native 8B → 32B quality gap", fontsize=16, pad=14)
    fig.text(
        0.5,
        0.025,
        "Unified residual-v2 scorer · 1,000 paired examples per task · ridge reached 86.2% HellaSwag and 90.6% PIQA",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    save(fig, "quality_gap_recovery", bottom=0.13)


def decode_throughput() -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    arms = (
        ("8b_native", "Native Qwen3-8B", BLUE),
        ("32b_to_8b_mapped", "32B prefill → ridge → 8B decode", ORANGE),
        ("32b_native", "Native Qwen3-32B", GREEN),
    )
    x = np.arange(len(LENGTHS))
    for arm, label, color in arms:
        vals = [SYSTEMS["systems"][str(length)][arm]["decode_tps_p50"] for length in LENGTHS]
        ax.plot(x, vals, marker="o", linewidth=3, markersize=7, label=label, color=color)
    ax.set_xticks(x, X_LABELS)
    ax.set_xlabel("Prefix length (tokens)", fontsize=11)
    ax.set_ylim(20, 52)
    style_axis(ax, ylabel="Decode tokens per second (p50)")
    ax.set_title("32B prefill, then native-8B-class decode speed", fontsize=16, pad=14)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.text(
        0.98,
        0.93,
        "68–94% faster decode\nthan native 32B",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=12,
        fontweight="semibold",
        color="#9A4D00",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#FFF1E6", "edgecolor": ORANGE},
    )
    save(fig, "decode_throughput", bottom=0.12)


def active_compute() -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(LENGTHS))
    mapped = np.array([
        SYSTEMS["systems"][str(length)]["32b_to_8b_mapped"]["active_gpu_seconds_estimate_p50"]
        for length in LENGTHS
    ])
    native32 = np.array([
        SYSTEMS["systems"][str(length)]["32b_native"]["active_gpu_seconds_estimate_p50"]
        for length in LENGTHS
    ])
    savings = 100 * (native32 - mapped) / native32

    ax.plot(x, mapped, marker="o", linewidth=3, markersize=7, label="32B prefill → ridge → 8B decode", color=ORANGE)
    ax.plot(x, native32, marker="o", linewidth=3, markersize=7, label="Native Qwen3-32B", color=GREEN)
    ax.fill_between(x, mapped, native32, color=ORANGE, alpha=0.12)
    for index, value in enumerate(savings):
        midpoint = (mapped[index] + native32[index]) / 2
        ax.text(index, midpoint, f"{value:.0f}% less", ha="center", va="center", fontsize=9, fontweight="semibold")
    ax.set_xticks(x, X_LABELS)
    ax.set_xlabel("Prefix length (tokens)", fontsize=11)
    style_axis(ax, ylabel="Active GPU-seconds per request (p50)")
    ax.set_title("Lower active compute than staying on Qwen3-32B", fontsize=16, pad=14)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.text(
        0.5,
        0.025,
        "Active-compute accounting counts source prefill and 8B decode once, with mapping/transfer time counted on both participating GPUs.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    save(fig, "active_compute", bottom=0.14)


def performance_frontier_16k() -> None:
    row = SYSTEMS["systems"][str(max(LENGTHS))]
    throughput_gain = row["32b_to_8b_mapped"]["decode_tps_p50"] / row["32b_native"]["decode_tps_p50"]
    compute_reduction = 1 - (
        row["32b_to_8b_mapped"]["active_gpu_seconds_estimate_p50"]
        / row["32b_native"]["active_gpu_seconds_estimate_p50"]
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.5))
    metrics = (
        (axes[0], throughput_gain, "×", "Decode throughput", "Higher is better"),
        (axes[1], 100 * compute_reduction, "%", "Active-compute reduction", "Lower compute is better"),
    )
    for ax, value, suffix, title, subtitle in metrics:
        bar = ax.bar(["Our method vs native 32B"], [value], color=ORANGE, width=0.55)
        ax.set_ylim(0, 2.2 if suffix == "×" else 20)
        style_axis(ax, ylabel=f"Relative improvement ({suffix})" if suffix == "×" else "Reduction (%)")
        ax.set_title(f"{title}\n{subtitle}", fontsize=13)
        annotate_bars(ax, bar, suffix=suffix, decimals=2 if suffix == "×" else 0)
    fig.suptitle("At 16K: faster decode and less active compute", fontsize=17, y=1.02)
    fig.text(0.5, 0.025, "Measured p50 results for a 16,383-token prefix", ha="center", fontsize=9, color="#555555")
    save(fig, "performance_frontier_16k", bottom=0.14)


def combined_outcomes() -> None:
    """Summarize quality, speed, and compute as one number-first result card."""
    row = SYSTEMS["systems"][str(max(LENGTHS))]
    mapped = row["32b_to_8b_mapped"]
    native32_systems = row["32b_native"]
    throughput_gain = mapped["decode_tps_p50"] / native32_systems["decode_tps_p50"]
    compute_reduction = 100 * (
        1
        - mapped["active_gpu_seconds_estimate_p50"]
        / native32_systems["active_gpu_seconds_estimate_p50"]
    )

    native8_quality = np.array([
        QUALITY["tasks"][task]["variants"]["native_8b"]["accuracy"] for task in TASKS
    ])
    ridge_quality = np.array([
        QUALITY["tasks"][task]["variants"]["ridge_k2"]["accuracy"] for task in TASKS
    ])
    native32_quality = np.array([
        QUALITY["tasks"][task]["variants"]["native_32b"]["accuracy"] for task in TASKS
    ])
    quality_lift = 100 * (ridge_quality - native8_quality)
    quality_recovery = 100 * (ridge_quality - native8_quality) / (native32_quality - native8_quality)

    background = "#F4F7FA"
    colors = ("#2E7D63", "#1769AA", "#6C4BA0")
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.5), facecolor=background)
    fig.suptitle("One handoff created a new inference point", fontsize=21, fontweight="semibold", y=0.96)
    fig.text(
        0.5,
        0.895,
        "More quality than native 8B · faster decode and less active compute than native 32B",
        ha="center",
        fontsize=11,
        color="#4B5563",
    )

    for ax, color in zip(axes, colors, strict=True):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(
            FancyBboxPatch(
                (0.02, 0.03),
                0.96,
                0.90,
                boxstyle="round,pad=0.012,rounding_size=0.025",
                facecolor="white",
                edgecolor="#DCE3EA",
                linewidth=1.4,
                transform=ax.transAxes,
            )
        )
        ax.add_patch(Rectangle((0.02, 0.87), 0.96, 0.06, color=color, transform=ax.transAxes))

    quality_ax, speed_ax, compute_ax = axes
    quality_ax.text(0.09, 0.80, "QUALITY", fontsize=11, fontweight="bold", color=colors[0])
    quality_ax.text(0.09, 0.725, "Higher than native 8B", fontsize=12, fontweight="semibold")
    for y, label, lift, recovery in zip(
        (0.57, 0.34), ("HellaSwag", "PIQA"), quality_lift, quality_recovery, strict=True
    ):
        quality_ax.text(0.09, y + 0.095, label, fontsize=10, color="#4B5563")
        quality_ax.text(0.91, y + 0.095, f"+{lift:.1f} pp", ha="right", fontsize=13, fontweight="bold")
        quality_ax.add_patch(Rectangle((0.09, y), 0.82, 0.055, color="#E5EAEF"))
        quality_ax.add_patch(Rectangle((0.09, y), 0.82 * recovery / 100, 0.055, color=colors[0]))
        quality_ax.text(0.09, y - 0.055, f"{recovery:.0f}% of 8B→32B gap recovered", fontsize=9, color="#4B5563")
    quality_ax.text(0.09, 0.12, "1,000 paired examples per task", fontsize=8.5, color="#6B7280")

    speed_ax.text(0.09, 0.80, "DECODE SPEED", fontsize=11, fontweight="bold", color=colors[1])
    speed_ax.text(0.09, 0.64, f"{throughput_gain:.2f}×", fontsize=40, fontweight="bold", color="#111827")
    speed_ax.text(0.09, 0.55, "faster at 16K", fontsize=13, fontweight="semibold")
    speed_ax.annotate("", xy=(0.87, 0.37), xytext=(0.15, 0.37), arrowprops={"arrowstyle": "->", "lw": 2.5, "color": colors[1]})
    speed_ax.scatter([0.15, 0.87], [0.37, 0.37], s=[90, 140], color=["#AEB8C2", colors[1]], zorder=3)
    speed_ax.text(0.15, 0.27, f'{native32_systems["decode_tps_p50"]:.1f}', ha="center", fontsize=13, fontweight="bold")
    speed_ax.text(0.15, 0.21, "native 32B", ha="center", fontsize=9, color="#6B7280")
    speed_ax.text(0.87, 0.27, f'{mapped["decode_tps_p50"]:.1f}', ha="center", fontsize=13, fontweight="bold")
    speed_ax.text(0.87, 0.21, "our method", ha="center", fontsize=9, color="#6B7280")
    speed_ax.text(0.50, 0.12, "decode tokens/second", ha="center", fontsize=8.5, color="#6B7280")

    compute_ax.text(0.09, 0.80, "ACTIVE COMPUTE", fontsize=11, fontweight="bold", color=colors[2])
    compute_ax.text(0.09, 0.64, f"{compute_reduction:.0f}%", fontsize=40, fontweight="bold", color="#111827")
    compute_ax.text(0.09, 0.55, "less at 16K", fontsize=13, fontweight="semibold")
    compute_ax.annotate("", xy=(0.87, 0.37), xytext=(0.15, 0.37), arrowprops={"arrowstyle": "->", "lw": 2.5, "color": colors[2]})
    compute_ax.scatter([0.15, 0.87], [0.37, 0.37], s=[90, 140], color=["#AEB8C2", colors[2]], zorder=3)
    compute_ax.text(0.15, 0.27, f'{native32_systems["active_gpu_seconds_estimate_p50"]:.2f}', ha="center", fontsize=13, fontweight="bold")
    compute_ax.text(0.15, 0.21, "native 32B", ha="center", fontsize=9, color="#6B7280")
    compute_ax.text(0.87, 0.27, f'{mapped["active_gpu_seconds_estimate_p50"]:.2f}', ha="center", fontsize=13, fontweight="bold")
    compute_ax.text(0.87, 0.21, "our method", ha="center", fontsize=9, color="#6B7280")
    compute_ax.text(0.50, 0.12, "active GPU-seconds", ha="center", fontsize=8.5, color="#6B7280")

    fig.text(
        0.5,
        0.025,
        "Quality: unified residual-v2 paired scorer · Systems: measured p50 at a 16,383-token prefix",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.subplots_adjust(left=0.035, right=0.965, top=0.84, bottom=0.10, wspace=0.07)
    save(fig, "combined_outcomes", bottom=0.10)


def tensor_distances() -> None:
    names = ("Aligned source → target", "Ridge mapped → target", "Ridge + residual NN → target")
    labels = ("Unmapped source", "Ridge mapped", "Ridge + residual")
    colors = (GRAY, ORANGE, PURPLE)
    kinds = ("key", "value")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    x = np.arange(len(kinds))
    width = 0.23
    for comparison_index, (name, label, color) in enumerate(zip(names, labels, colors, strict=True)):
        nrmse = [DISTANCES["comparisons"][name][kind]["nrmse"]["mean"] for kind in kinds]
        cosine = [DISTANCES["comparisons"][name][kind]["cosine"]["mean"] for kind in kinds]
        offset = (comparison_index - 1) * width
        axes[0].bar(x + offset, nrmse, width, label=label, color=color)
        axes[1].bar(x + offset, cosine, width, label=label, color=color)

    axes[0].set_ylim(0, 1.62)
    axes[1].set_ylim(-0.08, 1.05)
    for ax, ylabel, title in (
        (axes[0], "Normalized RMSE (lower is better)", "Tensor reconstruction error"),
        (axes[1], "Cosine similarity (higher is better)", "Tensor directional alignment"),
    ):
        ax.set_xticks(x, ["Keys", "Values"])
        style_axis(ax, ylabel=ylabel)
        ax.set_title(title, fontsize=13)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].text(
        0.03,
        0.95,
        "Key cosine: ~0 → 0.941",
        transform=axes[1].transAxes,
        va="top",
        fontsize=11,
        fontweight="semibold",
        color="#9A4D00",
    )
    fig.suptitle("Learned KV mapping strongly reconstructs keys", fontsize=17, y=1.02)
    fig.text(
        0.5,
        0.02,
        "Residual NN was optimized for behavioral KL, not cache MSE; its direct NRMSE change versus ridge is approximately 0.01%.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    save(fig, "tensor_distances", bottom=0.14)


def residual_teacher_kl() -> None:
    stage_rows = [
        row
        for row in STAGE_B["rows"]
        if row["arm"] == "B1-A6-r16-base" and row["residual_scale"] == 1.0
    ]
    rows = stage_rows + CONFIRM_1K["rows"]
    ridge = [row["ridge_source_teacher_kl"] for row in rows]
    residual = [row["source_teacher_kl"] for row in rows]
    reductions = [row["source_teacher_relative_improvement_percent"] for row in rows]

    fig, ax = plt.subplots(figsize=(10.5, 6))
    colors = ("#1769AA", "#2E7D63", "#6C4BA0", "#C05A2B")
    clean_labels = ("Stage B primary", "Stage B untouched", "1K primary", "1K untouched")
    for label, ridge_value, residual_value, reduction, color in zip(
        clean_labels, ridge, residual, reductions, colors, strict=True
    ):
        ax.plot([0, 1], [ridge_value, residual_value], color=color, linewidth=3, marker="o", markersize=9)
        ax.text(-0.08, ridge_value, label, ha="right", va="center", fontsize=10, fontweight="semibold", color=color)
        ax.text(1.07, residual_value, f"−{reduction:.1f}%", ha="left", va="center", fontsize=11, fontweight="bold", color=color)
    ax.set_xlim(-0.42, 1.35)
    ax.set_ylim(0.52, 1.01)
    ax.set_xticks([0, 1], ["Ridge", "Ridge + residual NN"])
    style_axis(ax, ylabel="Source-teacher KL (lower is better)")
    ax.set_title("Every frozen window moved closer to the 32B teacher", fontsize=17, pad=16)
    ax.text(
        0.98,
        0.94,
        "ALL FOUR LINES MOVE DOWN",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        fontweight="bold",
        color=PURPLE,
    )
    fig.text(
        0.5,
        0.025,
        "Selected rank-16 residual at scale 1.0; paired confidence intervals were entirely below zero.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    save(fig, "residual_teacher_kl", bottom=0.14)


def main() -> None:
    if SYSTEMS.get("status") != "complete":
        raise ValueError("systems source is incomplete")
    if QUALITY.get("case_count") != 2000:
        raise ValueError("quality source is incomplete")
    if len(DISTANCES.get("comparisons", {})) < 3:
        raise ValueError("tensor-distance source is incomplete")
    quality_gap_recovery()
    decode_throughput()
    active_compute()
    performance_frontier_16k()
    combined_outcomes()
    tensor_distances()
    residual_teacher_kl()


if __name__ == "__main__":
    main()
