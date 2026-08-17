#!/usr/bin/env python3
"""Render the strongest KV-cache result as a simple four-method bar graph."""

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

COLORS = ["#F4B183", "#FFE699", "#A9D18E", "#8C8C8C"]
OUTLINE = "#343434"
INK = "#172033"
MUTED = "#5E6878"
GRID = "#E1E6ED"
DASH = (0, (4, 3))

LABELS = [
    "Direct reuse",
    "Ridge Regression\n(NVIDIA's paper)",
    "TrustAI prefilling\n(Ridge Regression\n+ Adaptor)",
    "Prefill large\nmodel",
]
LEGEND_LABELS = [
    "Direct reuse",
    "Ridge Regression",
    "TrustAI prefilling",
    "Native large-model prefill",
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.titleweight": "bold",
        "axes.titlesize": 22,
        "axes.labelsize": 15,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#C7CFDA",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": MUTED,
        "svg.hashsalt": "kv-cache-four-method-bars-20260817",
    }
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_summary() -> dict[str, object]:
    rows = json.loads(ROWS_PATH.read_text())
    if len(rows) != 40 or len({row["sample_id"] for row in rows}) != 40:
        raise ValueError("expected 40 unique paired Qwen3-4B rows")

    # The first 20 windows selected the feature. The last 20 are untouched confirmation.
    confirmation = rows[20:]
    direct = statistics.fmean(float(row["direct_kl32"]) for row in confirmation)
    ridge = statistics.fmean(float(row["ridge_kl32"]) for row in confirmation)
    trustai = statistics.fmean(float(row["residual_kl32"]) for row in confirmation)
    native = 0.0  # Exact target-model prefill is the KL reference by definition.

    summary: dict[str, object] = {
        "schema_version": "kv-cache-four-method-negative-kl/v1",
        "model_pair": "Qwen3-4B Instruct to Thinking",
        "metric": "negative mean oracle-forced KL over 32 target rollout steps",
        "direction": "higher_is_better",
        "evaluation": "untouched confirmation windows 77-96",
        "n": len(confirmation),
        "methods": [
            {"name": "Direct reuse", "kl32": direct, "negative_kl32": -direct},
            {
                "name": "Ridge Regression (NVIDIA's paper)",
                "kl32": ridge,
                "negative_kl32": -ridge,
            },
            {
                "name": "TrustAI prefilling (Ridge Regression + Adaptor)",
                "kl32": trustai,
                "negative_kl32": -trustai,
            },
            {"name": "Prefill large model", "kl32": native, "negative_kl32": -native},
        ],
        "trustai_improvement_vs_direct_percent": 100 * (direct - trustai) / direct,
        "trustai_improvement_vs_ridge_percent": 100 * (ridge - trustai) / ridge,
        "native_prefill_note": "Exact target-model prefill defines KL32 = 0.",
        "source": str(ROWS_PATH.relative_to(REPO)),
        "source_sha256": sha256(ROWS_PATH),
    }

    assert math.isclose(direct, 0.061669921875, abs_tol=1e-15)
    assert math.isclose(ridge, 0.0407958984375, abs_tol=1e-15)
    assert math.isclose(trustai, 0.036114501953125, abs_tol=1e-15)
    return summary


def render(summary: dict[str, object]) -> None:
    methods = summary["methods"]
    assert isinstance(methods, list)
    values = [float(method["negative_kl32"]) for method in methods]
    x = list(range(len(values)))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 7.5), facecolor="white")
    bars = ax.bar(
        x,
        values,
        width=width,
        color=COLORS,
        edgecolor=OUTLINE,
        linewidth=1.6,
        linestyle=DASH,
        zorder=3,
    )

    # A mathematically exact zero-height bar is shown by its dashed top edge.
    ax.plot(
        [x[-1] - width / 2, x[-1] + width / 2],
        [0, 0],
        color=OUTLINE,
        linewidth=2.0,
        linestyle=DASH,
        zorder=5,
    )

    for index, (bar, value) in enumerate(zip(bars, values, strict=True)):
        label = f"{value:.4f}" if value else "0.0000"
        y = value + 0.0022 if value < 0 else 0.0013
        va = "bottom"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            label,
            ha="center",
            va=va,
            fontsize=13,
            fontweight="bold",
            color=INK,
            zorder=6,
        )

    ax.set_title("TrustAI Prefilling Closes 41% of the Gap to Native Prefilling", pad=28)
    ax.set_xlabel("Prefilling methods", labelpad=18)
    ax.set_ylabel("Negative trajectory KL (higher is better)", labelpad=18)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(-0.068, 0.0075)
    ax.set_yticks([-0.06, -0.05, -0.04, -0.03, -0.02, -0.01, 0.0])
    ax.axhline(0, color="#AAB3BF", linewidth=1.2, zorder=1)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=13)
    ax.tick_params(axis="y", length=0)

    legend = [
        Patch(
            facecolor=color,
            edgecolor=OUTLINE,
            linewidth=1.3,
            linestyle=DASH,
            label=label,
        )
        for color, label in zip(COLORS, LEGEND_LABELS, strict=True)
    ]
    ax.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        ncol=4,
        fontsize=10.5,
        handlelength=1.8,
        columnspacing=1.5,
    )

    fig.tight_layout(pad=2.2)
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
