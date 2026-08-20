#!/usr/bin/env python3
"""Plot native prefill and KV-transfer compute across target-model sizes.

The 8B points are measured Minitron 4B -> Llama 3.1 8B cold end-to-end
TTFT p50 values. The 70B and 405B points are assumption-explicit planning
projections, expressed as H100-equivalent active compute rather than predicted
multi-GPU wall-clock latency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

# This is a CLI artifact and must render without a display server.
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image, PngImagePlugin


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "launch_1" / "model_scale_prefix_projections.png"

ANCHOR_TARGET_B = 8
TARGET_SIZES_B = (8, 70, 405)
PREFIX_TOKENS = (2_048, 8_192, 16_384)

# Measured cold end-to-end p50 values from the Minitron 4B -> Llama 3.1 8B
# final TTFT artifact. TrustAI is the selected Source + NN arm.
NATIVE_ANCHOR_MS = (68.21815099101514, 302.35547448683064, 700.5181850108784)
SOURCE_PREFILL_ANCHOR_MS = (44.67730349279009, 205.7283765025204, 506.2233799981186)
TRUSTAI_ANCHOR_MS = (79.64026498666499, 252.50979299016763, 576.0403004824184)

H100_HOURLY_USD = 3.50
PREFIX_COLORS = ("#3269a8", "#d97706", "#009e73")
GRID = "#aeb4bc"
MUTED = "#6b7280"
COST = "#8a5a13"
SAVINGS = "#c23b33"


def milliseconds_to_cost_per_1k(milliseconds: float | np.ndarray) -> float | np.ndarray:
    """Convert active H100 milliseconds/request to USD per 1K requests."""

    return np.asarray(milliseconds) * H100_HOURLY_USD / 3_600


def cost_per_1k_to_milliseconds(cost: float | np.ndarray) -> float | np.ndarray:
    """Convert active-compute USD per 1K requests back to milliseconds."""

    return np.asarray(cost) * 3_600 / H100_HOURLY_USD


def build_projection_matrix() -> list[dict[str, Any]]:
    """Return measured 8B rows and parameter-linear 70B/405B projections."""

    rows: list[dict[str, Any]] = []
    for prefix, native_anchor, source_anchor, trustai_anchor in zip(
        PREFIX_TOKENS,
        NATIVE_ANCHOR_MS,
        SOURCE_PREFILL_ANCHOR_MS,
        TRUSTAI_ANCHOR_MS,
        strict=True,
    ):
        handoff_anchor = trustai_anchor - source_anchor
        for target_b in TARGET_SIZES_B:
            scale = target_b / ANCHOR_TARGET_B
            native_ms = native_anchor * scale
            trustai_ms = source_anchor + handoff_anchor * scale
            saved_ms = native_ms - trustai_ms
            rows.append(
                {
                    "prefix_tokens": prefix,
                    "target_parameters_b": target_b,
                    "target_model": f"Llama {target_b}B",
                    "status": "measured"
                    if target_b == ANCHOR_TARGET_B
                    else "projection",
                    "scale_vs_8b": scale,
                    "native_h100_equivalent_ms": native_ms,
                    "trustai_h100_equivalent_ms": trustai_ms,
                    "compute_saved_ms": saved_ms,
                    "compute_saved_percent": 100 * saved_ms / native_ms,
                    "native_cost_per_1k_usd": float(
                        milliseconds_to_cost_per_1k(native_ms)
                    ),
                    "trustai_cost_per_1k_usd": float(
                        milliseconds_to_cost_per_1k(trustai_ms)
                    ),
                }
            )
    return rows


def _prefix_label(tokens: int) -> str:
    return f"{tokens // 1_024}K"


def _time_formatter(value: float, _position: int | None = None) -> str:
    if value >= 1_000:
        return f"{value / 1_000:g}s"
    return f"{value:g}ms"


def _payload(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": "trustai.model-scale-prefix-projection.v1",
        "status": "planning_projection",
        "measured_anchor": {
            "pair": "Minitron 4B -> Llama 3.1 8B",
            "target_parameters_b": ANCHOR_TARGET_B,
            "prefix_tokens": list(PREFIX_TOKENS),
            "native_target_e2e_p50_ms": list(NATIVE_ANCHOR_MS),
            "source_prefill_p50_ms": list(SOURCE_PREFILL_ANCHOR_MS),
            "source_plus_nn_e2e_p50_ms": list(TRUSTAI_ANCHOR_MS),
            "source": "results/minitron-llama-blog-20260819T000500Z/ttft/final/ttft-cost.json",
        },
        "assumptions": {
            "prefix_selection": "2K, 8K, and 16K show short, medium, and long launch-relevant prefixes",
            "target_selection": "8B, 70B, and 405B are Llama 3.1 target sizes; only 8B was measured",
            "source_prefill": "held fixed at each measured Minitron 4B prefix-length value",
            "native_target_compute": "scales linearly with target parameter count from each measured 8B value",
            "handoff_compute": "TrustAI minus source-prefill compute scales linearly with target parameter count from each measured 8B value",
            "metric": "H100-equivalent active compute, not tensor-parallel wall-clock latency",
            "h100_hourly_usd": H100_HOURLY_USD,
            "compatibility": "hypothetical for 70B and 405B; these transfer pairs have not been validated",
            "quality": "not projected; larger-target compatibility and quality retention are unvalidated",
        },
        "projections": rows,
    }


def render(output: Path = DEFAULT_OUTPUT) -> tuple[Path, Path]:
    """Render the PNG and its machine-readable JSON sidecar."""

    output = Path(output)
    if output.suffix.lower() != ".png":
        raise ValueError("output must use a .png extension")
    output.parent.mkdir(parents=True, exist_ok=True)
    data_output = output.with_suffix(".json")
    rows = build_projection_matrix()

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 16,
            "axes.titlesize": 24,
            "axes.labelsize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 14,
        }
    )
    fig, ax = plt.subplots(figsize=(14, 8.44), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fafbfc")

    for prefix, color in zip(PREFIX_TOKENS, PREFIX_COLORS, strict=True):
        selected = [row for row in rows if row["prefix_tokens"] == prefix]
        x = [row["target_parameters_b"] for row in selected]
        ax.plot(
            x,
            [row["native_h100_equivalent_ms"] for row in selected],
            color=color,
            marker="o",
            markersize=9,
            linewidth=3.5,
            label=f"{_prefix_label(prefix)} prefix · native prefill",
            zorder=3,
        )
        ax.plot(
            x,
            [row["trustai_h100_equivalent_ms"] for row in selected],
            color=color,
            marker="D",
            markersize=8,
            linewidth=3.2,
            linestyle="--",
            label=f"{_prefix_label(prefix)} prefix · TrustAI",
            zorder=4,
        )

    longest = [row for row in rows if row["prefix_tokens"] == 16_384][-1]
    arrow_x = longest["target_parameters_b"]
    native_16k = longest["native_h100_equivalent_ms"]
    trustai_16k = longest["trustai_h100_equivalent_ms"]
    midpoint = np.sqrt(native_16k * trustai_16k)
    ax.annotate(
        "",
        xy=(arrow_x, native_16k),
        xytext=(arrow_x, trustai_16k),
        arrowprops={
            "arrowstyle": "<->",
            "color": SAVINGS,
            "lw": 2.8,
            "shrinkA": 7,
            "shrinkB": 7,
        },
        zorder=2,
    )
    ax.text(
        arrow_x - 12,
        midpoint,
        f"{longest['compute_saved_percent']:.1f}% saved at 16K",
        ha="right",
        va="center",
        color=SAVINGS,
        fontsize=15,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.28",
            "fc": "white",
            "ec": SAVINGS,
            "alpha": 0.96,
        },
        zorder=6,
    )

    ax.set_title(
        "Inference across target model sizes, prefilled from Minitron-4B",
        pad=20,
        fontweight="bold",
    )
    ax.text(
        0.995,
        0.02,
        "8B measured · 70B and 405B parameter-linear planning projections",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color=MUTED,
        fontsize=11,
    )
    ax.set_xlabel("Target model parameters", labelpad=12)
    ax.set_ylabel("Cold TTFT p50 · H100-equivalent compute", labelpad=12)
    ax.set_yscale("log")
    ax.set_xlim(-12, 430)
    ax.set_ylim(40, 60_000)
    ax.set_xticks(TARGET_SIZES_B, [f"{size}B" for size in TARGET_SIZES_B])
    time_ticks = (50, 100, 500, 1_000, 5_000, 10_000, 50_000)
    ax.set_yticks(time_ticks)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_time_formatter))
    ax.grid(True, which="major", color=GRID, alpha=0.34, linewidth=1.2)
    ax.grid(True, which="minor", axis="y", color=GRID, alpha=0.12, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color("#374151")
    ax.spines["bottom"].set_color("#374151")
    ax.tick_params(axis="both", width=1.3, length=6, color="#4b5563")

    cost_axis = ax.secondary_yaxis(
        "right", functions=(milliseconds_to_cost_per_1k, cost_per_1k_to_milliseconds)
    )
    cost_axis.set_yscale("log")
    cost_axis.set_yticks(milliseconds_to_cost_per_1k(np.asarray(time_ticks)))
    cost_axis.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:.2f}"))
    cost_axis.set_ylabel(
        "H100 cost at $3.50/hr ($/1K requests)",
        color=COST,
        fontsize=15,
        labelpad=14,
    )
    cost_axis.tick_params(axis="y", colors=COST, labelsize=13, width=1.3, length=6)
    cost_axis.spines["right"].set_color(COST)

    prefix_handles = [
        Line2D(
            [0],
            [0],
            color=color,
            marker="o",
            linewidth=3.2,
            label=f"{_prefix_label(prefix)} prefix",
        )
        for prefix, color in zip(PREFIX_TOKENS, PREFIX_COLORS, strict=True)
    ]
    method_handles = [
        Line2D(
            [0],
            [0],
            color="#4b5563",
            marker="o",
            linewidth=3.2,
            label="Native target prefill",
        ),
        Line2D(
            [0],
            [0],
            color="#4b5563",
            marker="D",
            linewidth=3.2,
            linestyle="--",
            label="TrustAI: source + NN",
        ),
    ]
    prefix_legend = ax.legend(
        handles=prefix_handles,
        loc="upper left",
        title="Prefix tokens",
        frameon=True,
        fancybox=True,
        framealpha=0.96,
        edgecolor="#d1d5db",
    )
    ax.add_artist(prefix_legend)
    ax.legend(
        handles=method_handles,
        loc="upper left",
        bbox_to_anchor=(0, 0.77),
        frameon=True,
        fancybox=True,
        framealpha=0.96,
        edgecolor="#d1d5db",
    )

    fig.tight_layout()
    fig.savefig(output, facecolor="white", dpi=150, bbox_inches="tight")
    plt.close(fig)

    payload = _payload(rows)
    data_output.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with Image.open(output) as image:
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("Title", "Inference across target model sizes")
        metadata.add_text("Status", "8B measured; 70B and 405B planning projections")
        metadata.add_text("Data sidecar", data_output.name)
        metadata.add_text(
            "Assumptions", json.dumps(payload["assumptions"], separators=(",", ":"))
        )
        image.save(output, pnginfo=metadata)
    return output, data_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        image_path, data_path = render(args.output)
    except ValueError as exc:
        parser.error(str(exc))
    print(image_path)
    print(data_path)


if __name__ == "__main__":
    main()
