#!/usr/bin/env python3
"""Generate presentation-ready figures from the frozen sibling-control results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

INPUTS = {
    "ruler": ROOT / "ruler-report-final.json",
    "longbench": ROOT / "longbench-v2-final-report.json",
    "ttft": ROOT / "ttft-cost-final.json",
    "summary": ROOT / "summary.json",
}

COLORS = {
    "target_native": "#4C78A8",
    "direct": "#F58518",
    "mapped": "#54A24B",
    "ridge_mapped": "#54A24B",
    "optimized_mapped": "#B279A2",
    "no_context": "#9D9D9D",
    "shuffled_cache": "#E45756",
}

LABELS = {
    "target_native": "Target native",
    "direct": "Direct reuse",
    "mapped": "Static mapped",
    "ridge_mapped": "Static mapped",
    "optimized_mapped": "Residual mapped",
    "no_context": "No context",
    "shuffled_cache": "Shuffled cache",
}

CORE_VARIANTS = ["target_native", "direct", "mapped", "optimized_mapped"]
TTFT_METHODS = ["target_native", "direct", "ridge_mapped", "optimized_mapped"]


def load(name: str) -> dict:
    return json.loads(INPUTS[name].read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FBFAF7",
            "axes.facecolor": "#FBFAF7",
            "axes.edgecolor": "#444444",
            "axes.labelcolor": "#222222",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "grid.color": "#D8D5CF",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "savefig.facecolor": "#FBFAF7",
            "savefig.bbox": "tight",
        }
    )


def save(fig: plt.Figure, stem: str) -> list[Path]:
    paths = []
    for suffix in ("png", "svg"):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=220 if suffix == "png" else None)
        paths.append(path)
    plt.close(fig)
    return paths


def recall_series(ruler: dict, dimension: str, key: str) -> dict[str, dict]:
    rows = ruler["aggregates"][dimension]
    return {
        variant: {row[key]: row for row in rows if row["variant"] == variant}
        for variant in [*CORE_VARIANTS, "no_context", "shuffled_cache"]
    }


def draw_recall_context(ax: plt.Axes, ruler: dict, include_controls: bool = True) -> None:
    contexts = [4096, 8192, 16384]
    series = recall_series(ruler, "variant_context", "context_length")
    variants = CORE_VARIANTS + (["no_context", "shuffled_cache"] if include_controls else [])
    for variant in variants:
        values = [series[variant][length]["f1"] for length in contexts]
        is_control = variant in {"no_context", "shuffled_cache"}
        ax.plot(
            range(len(contexts)),
            values,
            marker="o",
            linewidth=2.2 if not is_control else 1.5,
            linestyle="--" if is_control else "-",
            color=COLORS[variant],
            label=LABELS[variant],
        )
    ax.set_xticks(range(len(contexts)), ["4K", "8K", "16K"])
    ax.set_ylim(-0.04, 1.05)
    ax.set_xlabel("Context length")
    ax.set_ylabel("Exact-set F1")
    ax.grid(axis="y")
    ax.set_title("RULER recall by context length")


def draw_longbench_bars(ax: plt.Axes, longbench: dict) -> None:
    values = [longbench["variants"][variant]["accuracy"] for variant in CORE_VARIANTS]
    bars = ax.bar(
        range(len(CORE_VARIANTS)),
        np.array(values) * 100,
        color=[COLORS[v] for v in CORE_VARIANTS],
        width=0.68,
    )
    ax.set_xticks(range(len(CORE_VARIANTS)), ["Native", "Direct", "Static\nmapped", "Residual\nmapped"])
    ax.set_ylim(0, max(values) * 125)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("LongBench v2 output quality (n=60)")
    ax.grid(axis="y")
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{value:.1%}", ha="center", fontsize=9)
    low, high = longbench["optimized_minus_native_bootstrap_ci"]
    delta = longbench["optimized_minus_native"]
    ax.text(
        0.02,
        0.96,
        f"Residual − native: {delta:+.1%}  (paired 95% CI {low:+.1%} to {high:+.1%})",
        transform=ax.transAxes,
        va="top",
        fontsize=8.8,
        color="#5C3D72",
    )


def ttft_arrays(ttft: dict, metric: str) -> tuple[list[str], dict[str, list[float]]]:
    cells = sorted(ttft["cells"], key=lambda cell: cell["prefix_length"])
    xlabels = ["128", "512", "2K", "4K", "8K", "16K"]
    values: dict[str, list[float]] = {}
    for method in TTFT_METHODS:
        if metric == "p50_ms":
            values[method] = [cell["methods"][method]["e2e"]["p50_ms"] for cell in cells]
        elif metric == "p95_ms":
            values[method] = [cell["methods"][method]["e2e"]["p95_ms"] for cell in cells]
        elif metric == "cost":
            values[method] = [
                cell["methods"][method]["active_compute_cost"]["dollars_per_1000_requests_p50"]
                for cell in cells
            ]
        else:
            raise ValueError(metric)
    return xlabels, values


def draw_ttft(ax: plt.Axes, ttft: dict) -> None:
    xlabels, p50 = ttft_arrays(ttft, "p50_ms")
    _, p95 = ttft_arrays(ttft, "p95_ms")
    x = np.arange(len(xlabels))
    for method in TTFT_METHODS:
        y = np.array(p50[method])
        upper = np.array(p95[method]) - y
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([np.zeros_like(upper), upper]),
            marker="o",
            linewidth=2.1,
            capsize=2.5,
            color=COLORS[method],
            label=LABELS[method],
        )
    ax.set_xticks(x, xlabels)
    ax.set_xlabel("Prefix tokens")
    ax.set_ylabel("End-to-end TTFT (ms)")
    ax.set_title("Time to first token (p50, p95 whisker)")
    ax.grid(axis="y")


def draw_cost(ax: plt.Axes, ttft: dict) -> None:
    xlabels, costs = ttft_arrays(ttft, "cost")
    x = np.arange(len(xlabels))
    for method in TTFT_METHODS:
        ax.plot(x, costs[method], marker="o", linewidth=2.1, color=COLORS[method], label=LABELS[method])
    ax.set_xticks(x, xlabels)
    ax.set_xlabel("Prefix tokens")
    ax.set_ylabel("USD per 1,000 requests")
    ax.set_title("Active-compute cost at $3.50 / H100-hour")
    ax.grid(axis="y")


def make_dashboard(ruler: dict, longbench: dict, ttft: dict, summary: dict) -> list[Path]:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.07, right=0.98, hspace=0.34, wspace=0.10)
    draw_recall_context(axes[0, 0], ruler)
    draw_longbench_bars(axes[0, 1], longbench)
    draw_ttft(axes[1, 0], ttft)
    draw_cost(axes[1, 1], ttft)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4)
    fig.suptitle(
        "Qwen3-4B Instruct → Thinking sibling-cache experiment",
        y=0.975,
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.925,
        "Conclusion: INCONCLUSIVE · RULER recall is not acceptance-valid (93.2% generation truncation) · no latency/cost break-even through 16K",
        ha="center",
        color="#B23A3A",
        fontsize=10.5,
        fontweight="bold",
    )
    return save(fig, "experiment-dashboard")


def make_recall(ruler: dict) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    fig.subplots_adjust(top=0.78, bottom=0.19, left=0.07, right=0.98, wspace=0.13)
    draw_recall_context(axes[0], ruler)
    positions = ["early", "middle", "late"]
    series = recall_series(ruler, "variant_position", "position_bin")
    x = np.arange(len(positions))
    for variant in CORE_VARIANTS:
        axes[1].plot(
            x,
            [series[variant][position]["f1"] for position in positions],
            marker="o",
            linewidth=2.2,
            color=COLORS[variant],
            label=LABELS[variant],
        )
    axes[1].set_xticks(x, [p.title() for p in positions])
    axes[1].set_ylim(0.75, 1.0)
    axes[1].set_xlabel("Needle position")
    axes[1].set_ylabel("Exact-set F1")
    axes[1].set_title("RULER recall by needle position")
    axes[1].grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=6)
    fig.suptitle("Recall results · descriptive only", y=0.97, fontsize=17, fontweight="bold")
    fig.text(
        0.5,
        0.88,
        "Validity warning: 93.2% of generations reached the 128-token budget, so apparent mapped gains cannot support acceptance.",
        ha="center",
        color="#B23A3A",
        fontweight="bold",
    )
    return save(fig, "recall")


def make_quality(longbench: dict) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.06, right=0.94, wspace=0.20)
    draw_longbench_bars(axes[0], longbench)
    categories = list(longbench["category_slices"])
    matrix = np.array(
        [[longbench["category_slices"][category][variant] for variant in CORE_VARIANTS] for category in categories]
    )
    image = axes[1].imshow(matrix, cmap="YlGnBu", vmin=0, vmax=0.7, aspect="auto")
    short_categories = [
        "Code repository",
        "Long in-context",
        "Structured data",
        "Long dialogue",
        "Multi-document QA",
        "Single-document QA",
    ]
    axes[1].set_yticks(range(len(categories)), short_categories)
    axes[1].set_xticks(range(4), ["Native", "Direct", "Static", "Residual"])
    axes[1].set_title("Accuracy by category")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            axes[1].text(col, row, f"{matrix[row, col]:.0%}", ha="center", va="center", color="white" if matrix[row, col] > 0.4 else "#222")
    fig.colorbar(image, ax=axes[1], label="Accuracy", fraction=0.045)
    fig.suptitle("LongBench v2 output quality", y=0.97, fontsize=17, fontweight="bold")
    fig.text(
        0.5,
        0.88,
        "All 60 frozen questions completed without truncation or malformed answers; the paired CI is too wide for acceptance.",
        ha="center",
        color="#6B4E16",
        fontweight="bold",
    )
    return save(fig, "output-quality")


def make_ttft(ttft: dict) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    fig.subplots_adjust(top=0.78, bottom=0.19, left=0.07, right=0.98, wspace=0.13)
    draw_ttft(axes[0], ttft)
    xlabels, p50 = ttft_arrays(ttft, "p50_ms")
    x = np.arange(len(xlabels))
    native = np.array(p50["target_native"])
    axes[1].axhline(0, color="#222222", linewidth=1)
    for method in TTFT_METHODS[1:]:
        delta = native - np.array(p50[method])
        axes[1].plot(x, delta, marker="o", linewidth=2.2, color=COLORS[method], label=LABELS[method])
    axes[1].fill_between([-0.25, len(xlabels) - 0.75], 0, max(1, axes[1].get_ylim()[1]), color="#DDF0DD", alpha=0.35)
    axes[1].set_xticks(x, xlabels)
    axes[1].set_xlabel("Prefix tokens")
    axes[1].set_ylabel("Milliseconds saved vs native (p50)")
    axes[1].set_title("Savings relative to native")
    axes[1].grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4)
    fig.suptitle("End-to-end time to first token", y=0.97, fontsize=17, fontweight="bold")
    fig.text(0.5, 0.88, "No transfer method crossed below native target prefill through 16K tokens.", ha="center", color="#B23A3A", fontweight="bold")
    return save(fig, "ttft")


def make_cost(ttft: dict) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    fig.subplots_adjust(top=0.78, bottom=0.19, left=0.07, right=0.98, wspace=0.13)
    draw_cost(axes[0], ttft)
    xlabels, costs = ttft_arrays(ttft, "cost")
    x = np.arange(len(xlabels))
    native = np.array(costs["target_native"])
    axes[1].axhline(1, color="#222222", linewidth=1, label="Native parity")
    for method in TTFT_METHODS[1:]:
        ratio = np.array(costs[method]) / native
        axes[1].plot(x, ratio, marker="o", linewidth=2.2, color=COLORS[method], label=LABELS[method])
    axes[1].set_xticks(x, xlabels)
    axes[1].set_xlabel("Prefix tokens")
    axes[1].set_ylabel("Cost relative to native")
    axes[1].set_title("Active-compute cost ratio")
    axes[1].grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4)
    fig.suptitle("Estimated serving cost", y=0.97, fontsize=17, fontweight="bold")
    fig.text(
        0.5,
        0.88,
        "Measured GPU-seconds priced at $3.50 per H100-hour; no mapped-cost break-even through 16K.",
        ha="center",
        color="#B23A3A",
        fontweight="bold",
    )
    return save(fig, "cost")


def main() -> None:
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    ruler = load("ruler")
    longbench = load("longbench")
    ttft = load("ttft")
    summary = load("summary")

    outputs: list[Path] = []
    outputs += make_dashboard(ruler, longbench, ttft, summary)
    outputs += make_recall(ruler)
    outputs += make_quality(longbench)
    outputs += make_ttft(ttft)
    outputs += make_cost(ttft)

    manifest = {
        "schema_version": "qwen-sibling-control-figures/v1",
        "note": "Derived visualizations only; frozen source evidence is unchanged.",
        "inputs": {name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for name, path in INPUTS.items()},
        "outputs": {path.name: sha256(path) for path in outputs},
    }
    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"figures": len(outputs), "manifest": str(manifest_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
