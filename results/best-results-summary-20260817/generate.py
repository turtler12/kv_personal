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
from matplotlib.patches import Patch  # noqa: E402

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

FILLS = ["#F4B183", "#FFE699", "#A9D18E", "#8C8C8C"]
EDGES = ["#B85F24", "#B88700", "#4F833F", "#3E3E3E"]
INK = "#172033"
MUTED = "#5E6878"
GRID = "#E1E6ED"
GPU_HOURLY_USD = 4.0
BAR_WIDTH = 0.43
DASH = (0, (4, 3))

BAR_LABELS = [
    "Ridge Regression\n(NVIDIA's paper)",
    "TrustAI prefilling\n(Ridge + Adaptor)",
    "Prefill large\nmodel",
]
LEGEND_LABELS = [
    "Ridge Regression",
    "TrustAI prefilling",
    "Native large-model prefill",
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titleweight": "bold",
        "axes.titlesize": 17,
        "axes.labelsize": 14,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#C7CFDA",
        "axes.labelcolor": INK,
        "xtick.color": INK,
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
        "quality_metric": "negative log10 of mean oracle-forced KL over 32 target rollout steps",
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


def add_bar_panel(ax: plt.Axes, methods: list[dict[str, object]]) -> None:
    x = list(range(3))
    finite_values = [
        float(method["negative_log10_kl32"])
        for method in methods[:2]
    ]
    native_display_height = 1.58
    values = finite_values + [native_display_height]

    for index, (position, value, fill, edge) in enumerate(
        zip(x, values, FILLS[1:], EDGES[1:], strict=True)
    ):
        ax.bar(
            position,
            value,
            width=BAR_WIDTH,
            color=fill,
            edgecolor=edge,
            linewidth=2.0,
            linestyle=DASH if index == 2 else "solid",
            zorder=3,
        )
        if index < 2:
            label = f"{value:.3f}"
            ax.text(
                position,
                value + 0.035,
                label,
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
                color=INK,
            )
        else:
            ax.annotate(
                "∞  (KL = 0)",
                xy=(position, value),
                xytext=(position, value + 0.055),
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
                color=INK,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": edge,
                    "linewidth": 1.8,
                },
            )

    ax.set_title("Quality", pad=12)
    ax.set_xlabel("Prefilling methods", labelpad=17)
    ax.set_ylabel("−log₁₀ trajectory KL (higher is better)", labelpad=14)
    ax.set_xticks(x, BAR_LABELS)
    ax.set_ylim(0, 1.72)
    ax.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=11, labelsize=10.5)
    ax.tick_params(axis="y", length=0)

def render(summary: dict[str, object]) -> None:
    methods = summary["methods"]
    assert isinstance(methods, list)
    plotted_methods = methods[1:]

    fig, ax = plt.subplots(figsize=(16, 8.5), facecolor="white")
    fig.subplots_adjust(left=0.11, right=0.96, top=0.77, bottom=0.18)
    fig.suptitle(
        "TrustAI Prefilling Closes 41% of the Quality Gap to Native Prefilling",
        fontsize=25,
        fontweight="bold",
        color=INK,
        y=0.965,
    )

    legend = [
        Patch(
            facecolor=fill,
            edgecolor=edge,
            linewidth=1.8,
            linestyle=DASH if index == 3 else "solid",
            label=label,
        )
        for index, (fill, edge, label) in enumerate(
            zip(FILLS[1:], EDGES[1:], LEGEND_LABELS, strict=True)
        )
    ]
    fig.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        frameon=False,
        ncol=3,
        fontsize=11,
        handlelength=1.8,
        columnspacing=1.6,
    )

    add_bar_panel(ax, plotted_methods)

    fig.savefig(
        HERE / "best-kv-cache-results.png",
        dpi=200,
        facecolor="white",
        metadata={"Software": "matplotlib"},
    )
    fig.savefig(
        HERE / "best-kv-cache-results.svg",
        facecolor="white",
        metadata={"Date": None},
    )
    plt.close(fig)


def main() -> None:
    summary = load_summary()
    (HERE / "data.json").write_text(json.dumps(summary, indent=2) + "\n")
    render(summary)
    print(f"Wrote {HERE / 'best-kv-cache-results.png'}")
    print(f"Wrote {HERE / 'best-kv-cache-results.svg'}")


if __name__ == "__main__":
    main()
