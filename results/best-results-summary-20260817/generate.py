#!/usr/bin/env python3
"""Render the strongest KV-cache quality result with matched efficiency context."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROWS_PATH = (
    REPO
    / "results/kv-transfer/qwen3-4b-residual-feature-ablation-20260816T232710Z"
    / "arms/ridge-r8/final_samples.json"
)
LATENCY_PATH = (
    REPO
    / "results/kv-transfer/qwen3-4b-ridge-rollout-residual-posthoc-latency-20260816T015833Z"
    / "latency-8k.json"
)
LOGO_PATH = HERE / "trustai-logo.png"
SVG_PATH = REPO / "svg/results/best-results-summary-20260817/best-kv-cache-results.svg"

INK = "#151515"
TEAL = "#2F817D"
PALE_TEAL = "#B9CCCA"
LIGHT_GRAY = "#DDE5E4"
MUTED = "#7F8B8A"
GPU_HOURLY_USD = 4.0
BAR_WIDTH = 0.36

BAR_LABELS = [
    "RIDGE REGRESSION\n(NVIDIA'S PAPER)",
    "TRUSTAI PREFILLING\n(RIDGE + ADAPTOR)",
    "NATIVE LARGE-MODEL\nPREFILL",
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans Mono",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.labelweight": "bold",
        "axes.edgecolor": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "svg.hashsalt": "kv-cache-quality-efficiency-20260817",
    }
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cost_per_1m(latency_ms: float) -> float:
    """Marginal cost of 1,000,000 calls on one H100 at the stated hourly rate."""
    return latency_ms * GPU_HOURLY_USD * 1000.0 / 3600.0


def load_summary() -> dict[str, object]:
    rows = json.loads(ROWS_PATH.read_text())
    if len(rows) != 40 or len({row["sample_id"] for row in rows}) != 40:
        raise ValueError("expected 40 unique paired Qwen3-4B rows")

    confirmation = rows[20:]
    kl32 = [
        statistics.fmean(float(row[field]) for row in confirmation)
        for field in ("direct_kl32", "ridge_kl32", "residual_kl32")
    ] + [0.0]

    latency = json.loads(LATENCY_PATH.read_text())
    ridge_pipeline = latency["ridge_pipeline"]
    trustai_pipeline = latency["ridge_plus_residual_pipeline"]
    latency_ms = [
        float(ridge_pipeline["boundary"]["p50_ms"]),
        float(ridge_pipeline["transfer"]["p50_ms"]),
        float(trustai_pipeline["transfer"]["p50_ms"]),
        float(trustai_pipeline["baseline_prefill"]["p50_ms"]),
    ]

    methods = []
    names = [
        "Direct reuse",
        "Ridge Regression (NVIDIA's paper)",
        "TrustAI prefilling (Ridge + Adaptor)",
        "Prefill large model",
    ]
    for name, kl, time_ms in zip(names, kl32, latency_ms, strict=True):
        methods.append(
            {
                "name": name,
                "kl32": kl,
                "negative_log10_kl32": -math.log10(kl) if kl > 0 else None,
                "latency_p50_ms": time_ms,
                "marginal_cost_usd_per_1m": cost_per_1m(time_ms),
            }
        )

    summary: dict[str, object] = {
        "schema_version": "kv-cache-quality-efficiency/v1",
        "model_pair": "Qwen3-4B Instruct to Thinking",
        "quality_metric": "mean oracle-forced KL over 32 target rollout steps",
        "quality_evaluation": "untouched confirmation windows 77-96",
        "quality_n": len(confirmation),
        "efficiency_context": {
            "prefix_tokens": int(latency["inputs"]["prefix_tokens"]),
            "hardware": latency["hardware"]["device"],
            "statistic": "p50",
            "gpu_hourly_usd_assumption": GPU_HOURLY_USD,
            "source_prefill": "excluded as sunk work",
            "direct_reuse_timing": "measured target boundary phase; cache movement is excluded",
            "cost_scope": "marginal one-H100 GPU time, not a cloud invoice",
            "representativeness": "post-hoc timing of the same ridge plus rank-8 residual architecture, not the feature-ablation checkpoint itself",
        },
        "methods": methods,
        "trustai_gap_closed_vs_direct_percent": 100 * (kl32[0] - kl32[2]) / kl32[0],
        "trustai_improvement_vs_ridge_percent": 100 * (kl32[1] - kl32[2]) / kl32[1],
        "sources": {
            "quality_rows": str(ROWS_PATH.relative_to(REPO)),
            "quality_rows_sha256": sha256(ROWS_PATH),
            "latency": str(LATENCY_PATH.relative_to(REPO)),
            "latency_sha256": sha256(LATENCY_PATH),
        },
    }

    assert math.isclose(kl32[0], 0.061669921875, abs_tol=1e-15)
    assert math.isclose(kl32[1], 0.0407958984375, abs_tol=1e-15)
    assert math.isclose(kl32[2], 0.036114501953125, abs_tol=1e-15)
    assert math.isclose(latency_ms[2], 256.6918100055773, abs_tol=1e-12)
    return summary


def add_rounded_bar(
    ax: plt.Axes,
    position: float,
    height: float,
    color: str,
) -> None:
    """Draw a bar with subtly rounded top corners and a square baseline."""
    left = position - BAR_WIDTH / 2
    right = position + BAR_WIDTH / 2
    radius_x = 0.045
    radius_y = min(0.0012, height / 3)
    vertices = [
        (left, 0),
        (right, 0),
        (right, height - radius_y),
        (right, height),
        (right - radius_x, height),
        (left + radius_x, height),
        (left, height),
        (left, height - radius_y),
        (left, 0),
        (left, 0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(
        PathPatch(
            MplPath(vertices, codes),
            facecolor=color,
            edgecolor="none",
            zorder=3,
        )
    )


def add_bar_panel(ax: plt.Axes, methods: list[dict[str, object]]) -> None:
    x = list(range(3))
    values = [float(method["kl32"]) for method in methods]
    fills = [PALE_TEAL, TEAL, LIGHT_GRAY]
    text_colors = [MUTED, TEAL, MUTED]

    for position, value, fill, text_color in zip(
        x, values, fills, text_colors, strict=True
    ):
        if value > 0:
            add_rounded_bar(ax, position, value, fill)
        else:
            ax.plot(
                [position - BAR_WIDTH / 2, position + BAR_WIDTH / 2],
                [0, 0],
                color=fill,
                linewidth=5,
                solid_capstyle="round",
                zorder=4,
            )
        ax.text(
            position,
            value + 0.0014,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=text_color,
        )

    ax.set_ylabel("KL DIVERGENCE\n(LOWER IS BETTER)", labelpad=26)
    ax.set_xticks(x, BAR_LABELS)
    for tick, color in zip(ax.get_xticklabels(), text_colors, strict=True):
        tick.set_color(color)
        tick.set_fontweight("bold")
    ax.set_ylim(0, 0.05)
    ax.set_xlim(-0.55, 2.55)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.spines["bottom"].set_linewidth(1.1)
    ax.tick_params(axis="x", length=0, pad=10, labelsize=8)

def render(summary: dict[str, object]) -> None:
    methods = summary["methods"]
    assert isinstance(methods, list)
    plotted_methods = methods[1:]

    fig = plt.figure(figsize=(8, 4.5), facecolor="white")
    ax = fig.add_axes([0.11, 0.18, 0.85, 0.43])
    fig.text(
        0.5,
        0.935,
        "TRUSTAI'S CACHE TRANSFER VS KL",
        fontsize=17,
        fontweight="bold",
        color=INK,
        ha="center",
        va="center",
    )

    logo_ax = fig.add_axes([0.025, 0.885, 0.15, 0.065])
    logo_ax.imshow(plt.imread(LOGO_PATH))
    logo_ax.axis("off")

    improvement = float(summary["trustai_improvement_vs_ridge_percent"])
    fig.text(
        0.075,
        0.79,
        f"{improvement:.1f}% LOWER",
        color=TEAL,
        fontsize=22,
        fontweight="bold",
        ha="left",
        va="center",
    )
    fig.text(
        0.075,
        0.735,
        "KL DIVERGENCE VS RIDGE",
        color=MUTED,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="center",
    )

    add_bar_panel(ax, plotted_methods)

    fig.text(
        0.5,
        0.045,
        "MEAN 32-STEP TRAJECTORY KL  ·  20-WINDOW CONFIRMATION SET  ·  LOWER IS BETTER",
        color=MUTED,
        fontsize=7.5,
        fontweight="bold",
        ha="center",
        va="center",
    )

    fig.savefig(
        HERE / "best-kv-cache-results.png",
        dpi=200,
        facecolor="white",
        metadata={"Software": "matplotlib"},
    )
    SVG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        SVG_PATH,
        facecolor="white",
        metadata={"Date": None},
    )
    plt.close(fig)


def main() -> None:
    summary = load_summary()
    (HERE / "data.json").write_text(json.dumps(summary, indent=2) + "\n")
    render(summary)
    print(f"Wrote {HERE / 'best-kv-cache-results.png'}")
    print(f"Wrote {SVG_PATH}")


if __name__ == "__main__":
    main()
