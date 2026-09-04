#!/usr/bin/env python3
"""Create reproducible summary tables and figures for the DeepSeek prefill campaign."""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
FIGURES = ROOT / "figures"


def load(name: str) -> dict:
    return json.loads((RAW / name).read_text())


def paired_metrics(name: str, selector_override_ms: float | None = None) -> dict:
    payload = load(name)
    rows = [row for row in payload["pairs"] if row["full"]["ok"] and row["compressed"]["ok"]]
    selector = selector_override_ms
    ratios = []
    wall_ratios = []
    for row in rows:
        overhead = row.get("selector_latency_ms", 0.0) if selector is None else selector
        ratios.append(row["full"]["ttft_ms"] / (row["compressed"]["ttft_ms"] + overhead))
        wall_ratios.append(row["full"]["wall_ms"] / (row["compressed"]["wall_ms"] + overhead))
    return {
        "pairs": len(rows),
        "ttft_speedup_paired_median": statistics.median(ratios),
        "wall_speedup_paired_median": statistics.median(wall_ratios),
        "full_f1": statistics.fmean(row["full"]["token_f1"] for row in rows),
        "compressed_f1": statistics.fmean(row["compressed"]["token_f1"] for row in rows),
        "token_ratio_p50": statistics.median(
            row["compressed"]["prompt_tokens"] / row["full"]["prompt_tokens"] for row in rows
        ),
    }


def save(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_pareto(summary: dict) -> None:
    points = summary["pareto"]
    fig, ax = plt.subplots(figsize=(9.5, 6))
    colors = {"lexical": "#147d73", "learned": "#d97706", "hybrid": "#6d5bd0", "promoted": "#b91c1c"}
    for point in points:
        ax.scatter(
            point["ttft_speedup"], point["f1_delta"], s=110,
            color=colors[point["family"]], edgecolor="white", linewidth=1.2, zorder=3,
        )
        ax.annotate(point["label"], (point["ttft_speedup"], point["f1_delta"]), xytext=(7, 6), textcoords="offset points", fontsize=9)
    ax.axhline(0, color="#555", linewidth=1, linestyle="--")
    ax.axvline(1, color="#555", linewidth=1, linestyle="--")
    ax.set_xlabel("Effective TTFT speedup, higher is better")
    ax.set_ylabel("Compressed F1 minus full-context F1")
    ax.set_title("DeepSeek V4 sparse-prefill latency-quality frontier")
    ax.grid(alpha=0.2)
    save(fig, "latency_quality_pareto")


def plot_prefix_interaction(summary: dict) -> None:
    values = summary["prefix_interaction"]
    labels = ["Full\ncold", "Sparse\ncold", "Full\nwarm", "Sparse\nwarm"]
    keys = ["full_cold", "compressed_cold", "full_warm", "compressed_warm"]
    ttft = [values[key]["ttft_p50_ms"] for key in keys]
    wall = [values[key]["wall_p50_ms"] for key in keys]
    x = range(len(keys))
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.bar([i - 0.19 for i in x], ttft, width=0.38, label="TTFT p50", color="#ff7a1a")
    ax.bar([i + 0.19 for i in x], wall, width=0.38, label="Wall p50", color="#147d73")
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Milliseconds, lower is better")
    ax.set_title("Sparse prefill composes with exact target-native prefix reuse")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.text(1.5, max(wall) * 0.92, f"Full cold → sparse warm: {summary['combined_ttft_speedup']:.2f}×", ha="center", weight="bold")
    save(fig, "prefix_cache_interaction")


def plot_quality_by_dataset(summary: dict) -> None:
    values = summary["task_correct_by_dataset"]
    datasets = list(values)
    x = range(len(datasets))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar([i - 0.19 for i in x], [values[d]["full_f1"] for d in datasets], width=0.38, label="Full context", color="#8a8f98")
    ax.bar([i + 0.19 for i in x], [values[d]["compressed_f1"] for d in datasets], width=0.38, label="25% sparse", color="#147d73")
    ax.set_xticks(list(x), datasets, rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Normalized token F1, higher is better")
    ax.set_title("Repeated task-correct held-out quality, 3 runs per case")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    save(fig, "task_correct_quality")


def plot_concurrency(summary: dict) -> None:
    values = summary["concurrency_8"]
    labels = ["TTFT p50", "TTFT p95", "Wall p50"]
    full = [values["full_ttft_p50_ms"], values["full_ttft_p95_ms"], values["full_wall_p50_ms"]]
    compressed = [values["compressed_ttft_p50_ms"], values["compressed_ttft_p95_ms"], values["compressed_wall_p50_ms"]]
    x = range(3)
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.bar([i - 0.19 for i in x], full, width=0.38, label="Full context", color="#8a8f98")
    ax.bar([i + 0.19 for i in x], compressed, width=0.38, label="25% sparse", color="#147d73")
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Milliseconds, lower is better")
    ax.set_title("Live 8-H100 endpoint under concurrency 8")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    save(fig, "concurrency_8_latency")


def main() -> None:
    selector = load("bm25-selector-latency.json")
    task = load("bm25-task-correct-0p25-r3.json")
    concurrent = load("bm25-task-correct-0p25-c8.json")
    prefix = load("prefix-interaction.json")

    sources = [
        ("BM25 25%", "bm25-0p25-r3.json", "lexical", selector["p50_ms"]),
        ("DeltaNet 25%", "deltanet-d64-c64-e2-0p25.json", "learned", None),
        ("Hybrid 25%", "hybrid-d64-c64-e2-0p25-r3.json", "hybrid", None),
        ("Promoted task-correct 25%", "bm25-task-correct-0p25-r3.json", "promoted", selector["p50_ms"]),
    ]
    pareto = []
    for label, filename, family, overhead in sources:
        metrics = paired_metrics(filename, overhead)
        pareto.append({
            "label": label,
            "family": family,
            "ttft_speedup": metrics["ttft_speedup_paired_median"],
            "f1_delta": metrics["compressed_f1"] - metrics["full_f1"],
            **metrics,
        })

    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in task["pairs"]:
        by_dataset[row["dataset"]].append(row)
    task_correct_by_dataset = {
        dataset: {
            "pairs": len(rows),
            "full_f1": statistics.fmean(row["full"]["token_f1"] for row in rows),
            "compressed_f1": statistics.fmean(row["compressed"]["token_f1"] for row in rows),
        }
        for dataset, rows in sorted(by_dataset.items())
    }

    prefix_summary = {}
    for key in ("full_cold", "compressed_cold", "full_warm", "compressed_warm"):
        rows = prefix[key]
        prefix_summary[key] = {
            "count": len(rows),
            "ttft_p50_ms": statistics.median(row["ttft_ms"] for row in rows),
            "wall_p50_ms": statistics.median(row["wall_ms"] for row in rows),
            "exact_count": sum(row["response_text"] == prefix["expected"] for row in rows),
        }

    crows = concurrent["pairs"]
    def p95(values: list[float]) -> float:
        ordered = sorted(values)
        return ordered[math.ceil(0.95 * len(ordered)) - 1]
    concurrency_summary = {
        "pair_count": len(crows),
        "success_count": sum(row["full"]["ok"] and row["compressed"]["ok"] for row in crows),
        "full_ttft_p50_ms": statistics.median(row["full"]["ttft_ms"] for row in crows),
        "full_ttft_p95_ms": p95([row["full"]["ttft_ms"] for row in crows]),
        "full_wall_p50_ms": statistics.median(row["full"]["wall_ms"] for row in crows),
        "compressed_ttft_p50_ms": statistics.median(row["compressed"]["ttft_ms"] for row in crows),
        "compressed_ttft_p95_ms": p95([row["compressed"]["ttft_ms"] for row in crows]),
        "compressed_wall_p50_ms": statistics.median(row["compressed"]["wall_ms"] for row in crows),
        "paired_ttft_speedup": 1.0 / concurrent["paired_summary"]["compressed_over_full"]["effective_ttft_ms"]["p50"],
        "paired_wall_speedup": 1.0 / concurrent["paired_summary"]["compressed_over_full"]["effective_wall_ms"]["p50"],
        "full_f1": concurrent["paired_summary"]["full_token_f1"]["mean"],
        "compressed_f1": concurrent["paired_summary"]["compressed_token_f1"]["mean"],
    }

    result = {
        "schema_version": 1,
        "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "hardware": "8x NVIDIA H100 80GB",
        "selector_latency": selector,
        "pareto": pareto,
        "task_correct_by_dataset": task_correct_by_dataset,
        "prefix_interaction": prefix_summary,
        "combined_ttft_speedup": prefix_summary["full_cold"]["ttft_p50_ms"] / prefix_summary["compressed_warm"]["ttft_p50_ms"],
        "combined_wall_speedup": prefix_summary["full_cold"]["wall_p50_ms"] / prefix_summary["compressed_warm"]["wall_p50_ms"],
        "concurrency_8": concurrency_summary,
    }
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    plot_pareto(result)
    plot_prefix_interaction(result)
    plot_quality_by_dataset(result)
    plot_concurrency(result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
