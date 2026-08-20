#!/usr/bin/env python3
"""Render an assumption-explicit larger-Llama prefill projection graphic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from PIL import Image, PngImagePlugin


# The generator is a CLI artifact and must render on headless CI and servers.
matplotlib.use("Agg", force=True)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "launch_1" / "larger_model_projections.png"

# Measured 16K cold end-to-end p50 values from the Minitron 4B -> Llama 8B
# campaign. Source + NN includes source prefill and all handoff work.
ANCHOR_TARGET_B = 8
SOURCE_PREFILL_MS = 506.2233799981186
TRANSFER_E2E_MS = 576.04
NATIVE_E2E_MS = 700.5181850108784
HANDOFF_MS = TRANSFER_E2E_MS - SOURCE_PREFILL_MS
H100_HOURLY_USD = 3.50
TARGET_SIZES_B = (8, 70, 405)

BG = "#000000"
WHITE = "#f7f7f8"
MUTED = "#77787d"
GRID = "#34353a"
COLORS = ("#25b7f3", "#ff8a2a", "#43d97b")
COLOR_BOTTOMS = ("#087fb3", "#e96711", "#29964f")
GRAY_TOP = "#3a3b40"
GRAY_BOTTOM = "#25262a"


def build_projections() -> list[dict[str, Any]]:
    """Return the measured anchor and two parameter-linear planning cases.

    The model keeps the measured 4B source prefill fixed, scales native target
    prefill with target parameter count, and scales measured handoff work with
    target parameter count. Values are H100-equivalent active compute, not a
    prediction of tensor-parallel wall-clock latency.
    """

    projections: list[dict[str, Any]] = []
    for target_b in TARGET_SIZES_B:
        scale = target_b / ANCHOR_TARGET_B
        native_ms = NATIVE_E2E_MS * scale
        transfer_ms = SOURCE_PREFILL_MS + HANDOFF_MS * scale
        saved_ms = native_ms - transfer_ms
        native_cost = native_ms * H100_HOURLY_USD / 3_600
        transfer_cost = transfer_ms * H100_HOURLY_USD / 3_600
        projections.append(
            {
                "target_model": f"Llama {target_b}B",
                "target_parameters_b": target_b,
                "status": "measured" if target_b == ANCHOR_TARGET_B else "projection",
                "scale_vs_8b": scale,
                "native_h100_equivalent_ms": native_ms,
                "trustai_h100_equivalent_ms": transfer_ms,
                "compute_saved_ms": saved_ms,
                "compute_saved_percent": saved_ms / native_ms * 100,
                "native_cost_per_million_usd": native_cost * 1_000,
                "trustai_cost_per_million_usd": transfer_cost * 1_000,
                "cost_saved_per_million_usd": (native_cost - transfer_cost) * 1_000,
            }
        )
    return projections


def gradient_bar(
    ax: plt.Axes,
    x: float,
    height: float,
    width: float,
    bottom_color: str,
    top_color: str,
) -> None:
    """Draw a rounded, subtly graded bar."""

    patch = FancyBboxPatch(
        (x - width / 2, 0),
        width,
        height,
        boxstyle="round,pad=0,rounding_size=0.12",
        linewidth=0,
        facecolor="none",
        transform=ax.transData,
        zorder=3,
    )
    ax.add_patch(patch)
    gradient = np.linspace(0, 1, 256).reshape(256, 1)
    cmap = LinearSegmentedColormap.from_list(
        f"bar-{bottom_color}-{top_color}", [bottom_color, top_color]
    )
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


def format_compute(milliseconds: float) -> str:
    """Format active compute compactly for a bar label."""

    if milliseconds < 1_000:
        return f"{milliseconds:.0f} ms"
    return f"{milliseconds / 1_000:.2f} H100-s"


def format_savings(dollars: float) -> str:
    """Format per-million-request dollar savings."""

    return f"${dollars:,.0f} saved / 1M"


def configure_panel(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    ax.set_xlim(-0.65, 1.65)
    ax.set_ylim(0, 116)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_linewidth(1.3)


def add_category(ax: plt.Axes, x: float, label: str, color: str) -> None:
    ax.text(
        x,
        -0.055,
        label,
        transform=ax.get_xaxis_transform(),
        color=color,
        fontsize=20,
        fontweight="bold",
        ha="center",
        va="top",
        clip_on=False,
    )


def validate_output_path(output: Path) -> Path:
    """Require the PNG format expected by metadata and sidecar handling."""

    output = Path(output)
    if output.suffix.lower() != ".png":
        raise ValueError("output must use a .png extension")
    return output


def render(output: Path = DEFAULT_OUTPUT) -> tuple[Path, Path]:
    """Render the PNG and write its machine-readable projection sidecar."""

    output = validate_output_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    projections = build_projections()
    data_output = output.with_suffix(".json")

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(16, 9), dpi=150)
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(left=0.045, right=0.97, bottom=0.18, top=0.64, wspace=0.30)

    for ax, row, color, bottom_color in zip(
        axes, projections, COLORS, COLOR_BOTTOMS, strict=True
    ):
        configure_panel(ax)
        trustai_pct = row["trustai_h100_equivalent_ms"] / row["native_h100_equivalent_ms"] * 100
        status = row["status"].upper()
        ax.text(
            0,
            1.38,
            f"{row['target_model'].upper()}  ·  {status}",
            transform=ax.transAxes,
            color=MUTED,
            fontsize=13,
            fontweight="bold",
            ha="left",
            va="bottom",
            clip_on=False,
        )
        ax.text(
            0,
            1.20,
            f"{row['compute_saved_percent']:.1f}% less",
            transform=ax.transAxes,
            color=color,
            fontsize=42,
            fontweight="bold",
            ha="left",
            va="bottom",
            clip_on=False,
        )
        ax.text(
            0,
            1.08,
            format_savings(row["cost_saved_per_million_usd"]),
            transform=ax.transAxes,
            color=WHITE,
            fontsize=25,
            fontweight="bold",
            ha="left",
            va="bottom",
            clip_on=False,
        )

        gradient_bar(ax, 0, trustai_pct, 0.46, bottom_color, color)
        gradient_bar(ax, 1, 100, 0.46, GRAY_BOTTOM, GRAY_TOP)
        ax.text(
            0,
            trustai_pct + 4,
            format_compute(row["trustai_h100_equivalent_ms"]),
            color=WHITE,
            fontsize=20,
            fontweight="bold",
            ha="center",
            va="bottom",
        )
        ax.text(
            1,
            104,
            format_compute(row["native_h100_equivalent_ms"]),
            color=WHITE,
            fontsize=20,
            fontweight="bold",
            ha="center",
            va="bottom",
        )
        add_category(ax, 0, "TrustAI", color)
        add_category(ax, 1, "Native", MUTED)

    fig.text(
        0.5,
        0.935,
        "Projected prefill savings grow with larger Llama targets",
        color=WHITE,
        fontsize=28,
        fontweight="bold",
        ha="center",
        va="center",
    )
    fig.text(
        0.5,
        0.875,
        "Scaling the measured Minitron 4B → Llama 8B result to hypothetical 70B and 405B targets",
        color="#a7a8ad",
        fontsize=14,
        ha="center",
        va="center",
    )
    fig.text(
        0.5,
        0.075,
        "16K prefix · bars show H100-equivalent active prefill compute · H100 priced at $3.50/hr",
        color="#929399",
        fontsize=12,
        ha="center",
        va="center",
    )
    fig.text(
        0.5,
        0.043,
        "Planning only: fixed 4B prefill; native and handoff compute scale linearly with target size. Compatibility, quality, and wall-clock are unvalidated.",
        color="#77787d",
        fontsize=9.7,
        ha="center",
        va="center",
    )

    fig.savefig(output, facecolor=BG, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)

    payload = {
        "schema_version": "trustai.larger-model-prefill-projection.v1",
        "status": "planning_projection",
        "measured_anchor": {
            "pair": "Minitron 4B -> Llama 3.1 8B",
            "prefix_tokens": 16_384,
            "source_prefill_p50_ms": SOURCE_PREFILL_MS,
            "source_plus_nn_e2e_p50_ms": TRANSFER_E2E_MS,
            "native_target_e2e_p50_ms": NATIVE_E2E_MS,
            "source": "results/minitron-llama-blog-20260819T000500Z/report/BLOG_RESULTS.md",
        },
        "assumptions": {
            "target_selection": "70B and 405B are standard larger Llama 3.1 sizes selected for illustration; the user did not specify target sizes",
            "source_prefill": "held fixed at the measured Minitron 4B value",
            "native_target_compute": "scales linearly with target parameter count from the 8B anchor",
            "handoff_compute": "scales linearly with target parameter count from the measured 8B handoff",
            "metric": "H100-equivalent active compute, not tensor-parallel wall-clock latency",
            "h100_hourly_usd": H100_HOURLY_USD,
            "compatibility": "hypothetical; Minitron 4B transfer to Llama 70B or 405B has not been validated",
            "quality": "not projected; larger target compatibility and retention are unvalidated",
        },
        "projections": projections,
    }
    data_output.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    with Image.open(output) as image:
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("Title", "Projected prefill savings grow with larger Llama targets")
        metadata.add_text("Status", "8B measured; 70B and 405B planning projections")
        metadata.add_text(
            "Data", json.dumps(projections, separators=(",", ":"), allow_nan=False)
        )
        metadata.add_text(
            "Assumptions",
            json.dumps(payload["assumptions"], separators=(",", ":"), allow_nan=False),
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
