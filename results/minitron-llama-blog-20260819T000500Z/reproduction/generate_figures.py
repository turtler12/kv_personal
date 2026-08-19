#!/usr/bin/env python3
"""Generate publication-ready figures for the four-domain Llama KV-transfer campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

COLORS = {
    "target_native": "#3569A8",
    "direct": "#7A7A7A",
    "mapped": "#E69F00",
    "ridge_mapped": "#E69F00",
    "optimized_mapped": "#009E73",
    "source_prefill": "#7B61A8",
    "no_context": "#C8C8C8",
    "shuffled_cache": "#9E9E9E",
    "danger": "#C43C39",
}
LABELS = {
    "target_native": "Target (8B prefill)",
    "direct": "Direct (copy 4B cache)",
    "mapped": "Ridge (map 4B cache)",
    "ridge_mapped": "Ridge (map 4B cache)",
    "no_context": "No context control",
    "shuffled_cache": "Shuffled cache control",
}
MAIN_VARIANTS = ["target_native", "direct", "mapped", "optimized_mapped"]
TIMING_METHODS = ["target_native", "direct", "ridge_mapped", "optimized_mapped"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.65,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.hashsalt": "minitron-llama-blog-20260819",
        }
    )


def _save(fig: Figure, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    common = {"bbox_inches": "tight", "facecolor": "white"}
    fig.savefig(
        output_stem.with_suffix(".png"),
        dpi=220,
        metadata={"Software": "matplotlib; generate_figures.py"},
        **common,
    )
    fig.savefig(
        output_stem.with_suffix(".svg"),
        metadata={"Date": None, "Creator": "generate_figures.py"},
        **common,
    )
    plt.close(fig)


def _bar_labels(ax: Axes, bars: Any, *, percent: bool = False) -> None:
    for bar in bars:
        value = float(bar.get_height())
        label = f"{value * 100:.1f}%" if percent else f"{value:.3f}"
        ax.annotate(
            label,
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )


def _variant_map(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["variant"]: row for row in summary["ruler"]["variant"]}


def _arm_label(summary: dict[str, Any], arm: str) -> str:
    if arm != "optimized_mapped":
        return LABELS[arm]
    selected = summary.get("audit", {}).get("selected", {})
    return "Ridge + NN" if selected.get("base_mode") == "ridge" else "Source + NN"


def _method_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    for method in grouped:
        grouped[method].sort(key=lambda item: item["prefix_length"])
    return grouped


def draw_recall(ax: Axes, summary: dict[str, Any], *, compact: bool) -> None:
    rows = _variant_map(summary)
    variants = MAIN_VARIANTS + ([] if compact else ["no_context", "shuffled_cache"])
    values = [rows[name]["f1"] for name in variants]
    bars = ax.bar(
        range(len(variants)),
        values,
        color=[COLORS[name] for name in variants],
        edgecolor="white",
        linewidth=0.8,
    )
    _bar_labels(ax, bars)
    ax.set_xticks(
        range(len(variants)),
        [_arm_label(summary, name) for name in variants],
        rotation=15,
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Exact-set F1")
    ax.set_title("1. Recall: NVIDIA RULER NIAH")
    delta = next(
        row
        for row in summary["ruler"]["native_relative"]
        if row["variant"] == "optimized_mapped"
    )
    ci = delta["paired_f1_delta_bootstrap_95ci"]
    ax.text(
        0.02,
        0.96,
        f"{_arm_label(summary, 'optimized_mapped')} − Target: {delta['native_delta']:+.3f}  "
        f"(95% CI {ci[0]:+.3f}, {ci[1]:+.3f})",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
    ax.text(
        0.02,
        0.87,
        "DESCRIPTIVE ONLY: validity failed due to generation truncation",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        color=COLORS["danger"],
        fontweight="bold",
    )


def draw_quality(ax: Axes, summary: dict[str, Any]) -> None:
    rows = {row["variant"]: row for row in summary["longbench"]["variants"]}
    values = [rows[name]["accuracy"] for name in MAIN_VARIANTS]
    bars = ax.bar(
        range(len(MAIN_VARIANTS)),
        values,
        color=[COLORS[name] for name in MAIN_VARIANTS],
        edgecolor="white",
    )
    _bar_labels(ax, bars, percent=True)
    ax.set_xticks(
        range(len(MAIN_VARIANTS)),
        [_arm_label(summary, name) for name in MAIN_VARIANTS],
        rotation=15,
    )
    ax.set_ylim(0, 0.36)
    ax.set_ylabel("Multiple-choice accuracy")
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.set_title("2. Output quality: LongBench v2 pilot")
    paired = summary["longbench"]["paired_ci_and_improvements"]
    ci = paired["optimized_minus_native_bootstrap_ci"]
    ax.text(
        0.02,
        0.96,
        f"{_arm_label(summary, 'optimized_mapped')} − Target: "
        f"{paired['optimized_minus_native'] * 100:+.1f} pp  "
        f"(95% CI {ci[0] * 100:+.1f}, {ci[1] * 100:+.1f})",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
    ax.text(
        0.02,
        0.87,
        "60 items; pilot only, not the full 503-question benchmark",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        color="#555555",
    )


def _line_plot(
    ax: Axes,
    summary: dict[str, Any],
    grouped: dict[str, list[dict[str, Any]]],
    value_key: str,
    ylabel: str,
    title: str,
) -> None:
    markers = {
        "target_native": "o",
        "direct": "s",
        "ridge_mapped": "^",
        "optimized_mapped": "D",
    }
    for method in TIMING_METHODS:
        rows = grouped[method]
        x = np.arange(len(rows))
        width = 2.8 if method in {"target_native", "optimized_mapped"} else 1.6
        ax.plot(
            x,
            [row[value_key] for row in rows],
            marker=markers[method],
            markersize=5.5,
            linewidth=width,
            color=COLORS[method],
            label=_arm_label(summary, method),
        )
    prefixes = [row["prefix_length"] for row in grouped["target_native"]]
    tick_labels = [
        str(value) if value < 1024 else f"{value // 1024}K" for value in prefixes
    ]
    ax.set_xticks(np.arange(len(prefixes)), tick_labels)
    ax.set_xlabel("Prefix tokens")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(ncol=2, loc="upper left")


def _categorical_position(prefixes: list[int], value: float) -> float:
    """Interpolate a token count onto the categorical prefix-length x-axis."""
    return float(np.interp(value, prefixes, np.arange(len(prefixes), dtype=float)))


def draw_ttft(ax: Axes, summary: dict[str, Any]) -> None:
    grouped = _method_rows(summary["ttft_cost"]["ttft_rows"])
    _line_plot(
        ax,
        summary,
        grouped,
        "p50_ms",
        "Cold end-to-end TTFT (ms, p50)",
        "3. Cold end-to-end prefill time",
    )
    cells = sorted(
        summary["ttft_cost"]["cells"], key=lambda row: row["prefix_length"]
    )
    source_prefill = [
        row["component_timings"]["source_prefill"]["p50_ms"] for row in cells
    ]
    ax.plot(
        np.arange(len(cells)),
        source_prefill,
        color=COLORS["source_prefill"],
        marker="x",
        markersize=6,
        linewidth=1.8,
        linestyle="--",
        label="4B source prefill only",
    )
    ax.legend(ncol=2, loc="upper left")
    crossover = summary["ttft_cost"]["break_even"]["optimized_mapped"][
        "interpolated_prefix_length"
    ]
    prefixes = [row["prefix_length"] for row in grouped["target_native"]]
    crossover_x = _categorical_position(prefixes, crossover)
    ax.axvline(
        crossover_x, color=COLORS["optimized_mapped"], linestyle=":", linewidth=1.5
    )
    ax.text(
        crossover_x + 0.04,
        0.46,
        f"{_arm_label(summary, 'optimized_mapped')} latency\nbreak-even ≈ {crossover:,.0f} tokens",
        transform=ax.get_xaxis_transform(),
        color=COLORS["optimized_mapped"],
        fontsize=8.5,
        va="center",
    )


def draw_cost(ax: Axes, summary: dict[str, Any], *, value_key: str, title: str) -> None:
    grouped = _method_rows(summary["ttft_cost"]["cost_rows"])
    _line_plot(ax, summary, grouped, value_key, "USD per 1,000 requests", title)
    crossover = summary["ttft_cost"]["break_even_cost"]["optimized_mapped"][
        "interpolated_prefix_length"
    ]
    prefixes = [row["prefix_length"] for row in grouped["target_native"]]
    crossover_x = _categorical_position(prefixes, crossover)
    ax.axvline(
        crossover_x, color=COLORS["optimized_mapped"], linestyle=":", linewidth=1.5
    )
    ax.text(
        crossover_x + 0.04,
        0.47,
        f"{_arm_label(summary, 'optimized_mapped')} cost\nbreak-even ≈ {crossover:,.0f} tokens",
        transform=ax.get_xaxis_transform(),
        color=COLORS["optimized_mapped"],
        fontsize=8.5,
        va="center",
    )


def make_dashboard(summary: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.2))
    fig.subplots_adjust(top=0.89, bottom=0.09, hspace=0.38, wspace=0.22)
    fig.suptitle(
        "Llama 4B → 8B KV transfer: four-domain result summary",
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.92,
        "Target = 8B native prefill  |  Direct = copy 4B cache  |  Ridge = map 4B cache  |  Source + NN = direct cache + learned residual",
        ha="center",
        fontsize=10.5,
        color="#444444",
    )
    draw_recall(axes[0, 0], summary, compact=True)
    draw_quality(axes[0, 1], summary)
    draw_ttft(axes[1, 0], summary)
    draw_cost(
        axes[1, 1],
        summary,
        value_key="active_dollars_per_1000_requests",
        title="4. Prefill cost: active compute",
    )
    fig.text(
        0.5,
        0.025,
        "Conclusion: INCONCLUSIVE. Timing and cost improve for longer prefixes, but RULER validity failed and LongBench non-inferiority was not established.",
        ha="center",
        fontsize=10.5,
        color=COLORS["danger"],
        fontweight="bold",
    )
    _save(fig, output / "four-domain-dashboard")


def make_recall_figure(summary: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.3))
    fig.subplots_adjust(top=0.84, bottom=0.2, wspace=0.24)
    draw_recall(axes[0], summary, compact=False)

    rows = summary["ruler"]["by_length"]
    lengths = [4096, 8192, 16384]
    x = np.arange(len(lengths))
    for variant in MAIN_VARIANTS:
        values = [
            next(
                row["f1"]
                for row in rows
                if row["variant"] == variant and row["context_length"] == length
            )
            for length in lengths
        ]
        axes[1].plot(
            x,
            values,
            marker="o",
            linewidth=2.5 if variant in {"target_native", "optimized_mapped"} else 1.5,
            color=COLORS[variant],
            label=_arm_label(summary, variant),
        )
    axes[1].set_xticks(x, ["4K", "8K", "16K"])
    axes[1].set_ylim(0.78, 0.98)
    axes[1].set_xlabel("Context length")
    axes[1].set_ylabel("Exact-set F1")
    axes[1].set_title("Recall by context length")
    axes[1].legend(ncol=2, loc="lower left")
    fig.suptitle(
        "Recall results: RULER NIAH, 240 held-out cases", fontsize=17, fontweight="bold"
    )
    fig.text(
        0.5,
        0.04,
        "Descriptive only. Acceptance is invalid because native and optimized generation truncation exceeded the frozen 1% gate.",
        ha="center",
        color=COLORS["danger"],
        fontweight="bold",
    )
    _save(fig, output / "01-recall-ruler")


def make_quality_figure(summary: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    fig.subplots_adjust(top=0.82, bottom=0.24, wspace=0.28)
    draw_quality(axes[0], summary)

    category_rows = summary["longbench"]["by_category"]
    short_names = [
        "Code repo",
        "Long ICL",
        "Structured",
        "Dialogue",
        "Multi-doc QA",
        "Single-doc QA",
    ]
    y = np.arange(len(category_rows))
    height = 0.18
    offsets = np.linspace(-1.5 * height, 1.5 * height, len(MAIN_VARIANTS))
    for offset, variant in zip(offsets, MAIN_VARIANTS, strict=True):
        axes[1].barh(
            y + offset,
            [row[variant] for row in category_rows],
            height=height,
            color=COLORS[variant],
            label=_arm_label(summary, variant),
        )
    axes[1].set_yticks(y, short_names)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 0.56)
    axes[1].xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    axes[1].set_xlabel("Accuracy")
    axes[1].set_title("Accuracy by category")
    axes[1].legend(ncol=2, loc="lower right")
    fig.suptitle(
        "Output quality: LongBench v2 60-item pilot", fontsize=17, fontweight="bold"
    )
    fig.text(
        0.5,
        0.04,
        "Pilot only. Exact-fit scarcity yielded uneven category counts (13/13/13/13/6/2); no LLM judge was used.",
        ha="center",
        color="#555555",
    )
    _save(fig, output / "02-output-quality-longbench")


def make_ttft_figure(summary: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    fig.subplots_adjust(top=0.82, bottom=0.18, wspace=0.25)
    draw_ttft(axes[0], summary)

    rows = _method_rows(summary["ttft_cost"]["ttft_rows"])
    optimized = rows["optimized_mapped"]
    x = np.arange(len(optimized))
    saved = [row["saved_ms_vs_target_native_p50"] for row in optimized]
    colors = [
        COLORS["optimized_mapped"] if value >= 0 else COLORS["danger"]
        for value in saved
    ]
    bars = axes[1].bar(x, saved, color=colors)
    axes[1].axhline(0, color="#333333", linewidth=1)
    prefixes = [row["prefix_length"] for row in optimized]
    axes[1].set_xticks(
        x, [str(value) if value < 1024 else f"{value // 1024}K" for value in prefixes]
    )
    axes[1].set_xlabel("Prefix tokens")
    axes[1].set_ylabel("Milliseconds saved vs Target (p50)")
    axes[1].set_title(
        f"{_arm_label(summary, 'optimized_mapped')} end-to-end time saved"
    )
    for bar, value in zip(bars, saved, strict=True):
        axes[1].annotate(
            f"{value:+.1f}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4 if value >= 0 else -12),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    fig.suptitle(
        "Prefill time: split-H100 cold end-to-end TTFT",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.04,
        "Cold E2E includes 4B source prefill, transfer, mapping, injection, and first 8B token. The dashed line isolates source prefill.",
        ha="center",
        color="#555555",
    )
    _save(fig, output / "03-prefill-time-ttft")


def make_cost_figure(summary: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    fig.subplots_adjust(top=0.82, bottom=0.18, wspace=0.25)
    draw_cost(
        axes[0],
        summary,
        value_key="active_dollars_per_1000_requests",
        title="Active-compute cost",
    )
    draw_cost(
        axes[1],
        summary,
        value_key="reserved_dollars_per_1000_requests",
        title="Two-GPU reserved-capacity cost",
    )
    fig.suptitle("Prefill cost per 1,000 requests", fontsize=17, fontweight="bold")
    price = summary["protocol"]["cost"]["h100_usd_per_gpu_hour"]
    fig.text(
        0.5,
        0.04,
        f"Price assumption: ${price:.2f} per H100-hour. Active compute uses synchronized stage timing; reserved capacity charges both GPUs end to end.",
        ha="center",
        color="#555555",
    )
    _save(fig, output / "04-prefill-cost")


def write_figure_data(
    summary: dict[str, Any], summary_path: Path, output: Path
) -> None:
    data = {
        "schema_version": "minitron-llama-four-domain-figures/v1",
        "source": {
            "path": str(summary_path),
            "sha256": _sha256(summary_path),
            "campaign_conclusion": summary["conclusion"],
        },
        "display_labels": {
            arm: _arm_label(summary, arm)
            for arm in (*MAIN_VARIANTS, "ridge_mapped", "no_context", "shuffled_cache")
        },
        "recall": {
            "verdict": summary["ruler"]["verdict"],
            "variants": summary["ruler"]["variant"],
            "by_length": summary["ruler"]["by_length"],
            "optimized_native_delta": next(
                row
                for row in summary["ruler"]["native_relative"]
                if row["variant"] == "optimized_mapped"
            ),
        },
        "output_quality": {
            "sample_composition": summary["longbench"]["sample_composition"],
            "variants": summary["longbench"]["variants"],
            "by_category": summary["longbench"]["by_category"],
            "paired": summary["longbench"]["paired_ci_and_improvements"],
        },
        "prefill_time": {
            "rows": summary["ttft_cost"]["ttft_rows"],
            "source_prefill_p50_ms": [
                {
                    "prefix_length": row["prefix_length"],
                    "p50_ms": row["component_timings"]["source_prefill"]["p50_ms"],
                }
                for row in sorted(
                    summary["ttft_cost"]["cells"],
                    key=lambda item: item["prefix_length"],
                )
            ],
            "timing_boundary": (
                "cold end-to-end transfer includes source prefill, explicit cache "
                "transfer, mapping where applicable, target cache injection, and "
                "the first target token"
            ),
            "break_even": summary["ttft_cost"]["break_even"],
        },
        "prefill_cost": {
            "price_assumption": summary["protocol"]["cost"],
            "rows": summary["ttft_cost"]["cost_rows"],
            "break_even": summary["ttft_cost"]["break_even_cost"],
        },
        "caveats": summary["decision"]["reasons"],
    }
    (output / "figure-data.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path, required=True, help="Final campaign-summary.json"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Figure output directory"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = json.loads(args.summary.read_text())
    if summary.get("schema_version") != "kv-transfer-campaign-summary/v1":
        raise ValueError(
            f"unexpected summary schema: {summary.get('schema_version')!r}"
        )
    if not all(
        summary[name]["available"] for name in ("ruler", "longbench", "ttft_cost")
    ):
        raise ValueError("summary is missing one or more required result domains")

    _configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    make_dashboard(summary, args.output_dir)
    make_recall_figure(summary, args.output_dir)
    make_quality_figure(summary, args.output_dir)
    make_ttft_figure(summary, args.output_dir)
    make_cost_figure(summary, args.output_dir)
    write_figure_data(summary, args.summary, args.output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "figures": 5,
                "formats": ["png", "svg"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
