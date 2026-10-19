#!/usr/bin/env python3
"""Summarize and plot one saved Qwen3 1.7B->8B serving benchmark campaign."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def _median(values: list[int | float]) -> float | None:
    return statistics.median(values) if values else None


def _performance_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / "raw" / "performance").glob("*.json")):
        payload = json.loads(path.read_text())
        good = [row for row in payload["rows"] if row["ok"]]
        prompt_tokens = [row["usage"]["prompt_tokens"] for row in good if row.get("usage")]
        completion_tokens = [row["usage"]["completion_tokens"] for row in good if row.get("usage")]
        tps = payload["summaries"]["decode_tokens_per_second_after_first"]
        rows.append(
            {
                "profile": path.stem,
                "requests": payload["request_count"],
                "successes": payload["success_count"],
                "errors": payload["error_count"],
                "prompt_tokens_p50": _median(prompt_tokens),
                "completion_tokens_p50": _median(completion_tokens),
                "ttft_ms_p50": payload["summaries"]["ttft_ms"]["p50"],
                "ttft_ms_p95": payload["summaries"]["ttft_ms"]["p95"],
                "decode_tps_p50": None if tps is None else tps["p50"],
                "decode_tps_p95": None if tps is None else tps["p95"],
                "sample_response": good[0]["response_text"] if good else None,
            }
        )
    return rows


def _quality_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group in ("short", "long"):
        payload = json.loads((root / "raw" / "quality" / f"{group}.json").read_text())
        for raw in payload["rows"]:
            source = raw["A->A"]
            mapped = raw["A->B@file:G2n8sup1k"]
            target = raw["B->B"]
            gap = target - source
            rows.append(
                {
                    "group": group,
                    "context": group,
                    "reasoning": "off",
                    "benchmark": raw["benchmark"],
                    "n": raw["n"],
                    "chance": raw["chance"],
                    "source_1p7b": source,
                    "source_1p7b_ci": raw["A->A_ci"],
                    "mapped_1p7b_to_8b": mapped,
                    "mapped_1p7b_to_8b_ci": raw["A->B@file:G2n8sup1k_ci"],
                    "native_8b": target,
                    "native_8b_ci": raw["B->B_ci"],
                    "mapped_minus_source": mapped - source,
                    "mapped_minus_target": mapped - target,
                    "gap_recovered": None if gap <= 0 else (mapped - source) / gap,
                }
            )
    return rows


def _draw(root: Path, performance: list[dict[str, Any]], quality: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colors = {"source": "#777777", "mapped": "#56B4E9", "target": "#009E73"}
    context_colors = {"short": "#E8F5E9", "long": "#FDECEC"}
    perf = [row for row in performance if row["profile"] != "classification"]
    fig, axes = plt.subplots(1, 3, figsize=(21, 7.2), gridspec_kw={"width_ratios": [1.0, 1.0, 2.15]})

    ax = axes[0]
    for row in perf:
        x = row["prompt_tokens_p50"]
        y = row["ttft_ms_p50"]
        ax.scatter(x, y, s=70)
        ax.plot([x, x], [y, row["ttft_ms_p95"]], color="#555555", linewidth=1.2)
        ax.annotate(row["profile"], (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_title("Mapped service TTFT")
    ax.set_xlabel("prompt tokens (median, log scale)")
    ax.set_ylabel("milliseconds")
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    for row in perf:
        if row["decode_tps_p50"] is None:
            continue
        x = row["prompt_tokens_p50"]
        y = row["decode_tps_p50"]
        ax.scatter(x, y, s=70)
        ax.annotate(row["profile"], (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_title("Decode throughput after first token")
    ax.set_xlabel("prompt tokens (median, log scale)")
    ax.set_ylabel("tokens / second")
    ax.grid(True, alpha=0.25)

    ax = axes[2]
    labels = [
        f'{row["benchmark"].replace("_chat", "")}\n{row["context"]} context · reasoning {row["reasoning"]}'
        for row in quality
    ]
    x = np.arange(len(labels))
    width = 0.25
    short_count = sum(row["context"] == "short" for row in quality)
    boundary = short_count - 0.5
    ax.axvspan(-0.5, boundary, color=context_colors["short"], zorder=0)
    ax.axvspan(boundary, len(labels) - 0.5, color=context_colors["long"], zorder=0)
    for offset, key, label, color in (
        (-width, "source_1p7b", "1.7B native", colors["source"]),
        (0.0, "mapped_1p7b_to_8b", "1.7B->8B mapped", colors["mapped"]),
        (width, "native_8b", "8B native", colors["target"]),
    ):
        values = [row[key] for row in quality]
        ax.bar(x + offset, values, width, label=label, color=color, zorder=2)
    for index, row in enumerate(quality):
        ax.hlines(row["chance"], index - 0.42, index + 0.42, color="#999999", linewidth=1.4, zorder=3)
    ax.axvline(boundary, color="#333333", linestyle="--", linewidth=1)
    for center, label in (
        ((short_count - 1) / 2, "SHORT CONTEXT\nREASONING OFF"),
        ((short_count + len(labels) - 1) / 2, "LONG CONTEXT\nREASONING OFF"),
    ):
        ax.text(
            center,
            0.985,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
            fontweight="bold",
            color="#333333",
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 3},
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy")
    ax.set_title("Service-format quality pilot")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(True, axis="y", alpha=0.25, zorder=1)

    fig.suptitle("Qwen3 1.7B -> 8B KV-transfer serving benchmark on one H200", fontsize=15)
    fig.text(
        0.5,
        0.01,
        "TTFT/TPS: localhost SSE client boundary. Quality: green = short context, red = long context; "
        "all quality rows reasoning off; short n=100, long n=20.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(root / "benchmark.png", dpi=160)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    root = args.result_dir.resolve()
    performance = _performance_rows(root)
    quality = _quality_rows(root)
    summary = {"schema_version": 1, "performance": performance, "quality": quality}
    (root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _draw(root, performance, quality)
    print(root / "summary.json")
    print(root / "benchmark.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
