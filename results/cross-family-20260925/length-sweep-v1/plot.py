#!/usr/bin/env python3
"""Plot completed TinyLlama→Qwen benign-length diagnostic evidence."""

from __future__ import annotations

import argparse
import io
import json
import statistics
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_RUN = HERE.parent / "mps-length-sweep-v1"
BUCKETS = (90, 256, 512, 1024)
ARMS = ("native", "mapped")
COLORS = {"native": "#2B6CB0", "mapped": "#D97706"}
LABELS = {"native": "Native Qwen", "mapped": "Mapped TinyLlama KV"}


def finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    number = float(value)
    if not (-float("inf") < number < float("inf")):
        raise ValueError(f"{name} must be finite")
    return number


def load_completed(run: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    done_path = run / "DONE.json"
    rows_path = run / "length-sweep-rows.jsonl"
    summary_path = run / "summary.json"
    protocol_path = run / "frozen-protocol.json"
    if not done_path.is_file():
        raise RuntimeError("length sweep is incomplete; DONE.json is required")
    done = json.loads(done_path.read_text())
    if (
        done.get("quality_certified") is not False
        or done.get("training_performed") is not False
        or done.get("rows") != 64 * 6
    ):
        raise ValueError("DONE.json does not describe the frozen 384-row diagnostic")
    if not rows_path.is_file() or not summary_path.is_file() or not protocol_path.is_file():
        raise FileNotFoundError("completed run lacks rows, summary, or frozen protocol")
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    if len(rows) != 384:
        raise ValueError("length sweep must contain exactly 384 rows")
    summary = json.loads(summary_path.read_text())
    protocol = json.loads(protocol_path.read_text())
    if summary.get("quality_certified") is not False:
        raise ValueError("diagnostic summary must remain uncertified")
    return rows, summary, protocol


def aggregate(rows: list[dict[str, Any]], summary: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    identities = {(row.get("case_id"), row.get("arm")) for row in rows}
    if len(identities) != len(rows):
        raise ValueError("duplicate case/arm rows")
    for bucket in BUCKETS:
        result[str(bucket)] = {}
        bucket_rows = [row for row in rows if row.get("bucket_target_tokens") == bucket]
        if len(bucket_rows) != 16 * 6:
            raise ValueError(f"bucket {bucket} does not contain 16 six-arm probes")
        for arm in ARMS:
            subset = [row for row in bucket_rows if row.get("arm") == arm]
            if len(subset) != 16:
                raise ValueError(f"bucket {bucket}/{arm} does not contain 16 rows")
            if any(type(row.get("correct")) is not bool for row in subset):
                raise ValueError("correct must be boolean")
            if any(row.get("terminated_with_eos") is not True for row in subset if row["correct"]):
                raise ValueError("a correct row lacks EOS termination")
            prefixes = [int(row["target_prefix_tokens"]) for row in subset]
            latency = [finite_number(row["pipeline_to_first_token_ms"], "pipeline latency")
                       for row in subset]
            if any(value <= 0 for value in latency):
                raise ValueError("pipeline latency must be positive")
            observed = {
                "count": len(subset),
                "correct": sum(row["correct"] for row in subset),
                "accuracy": statistics.mean(row["correct"] for row in subset),
                "median_prefix_tokens": statistics.median(prefixes),
                "median_latency_ms": statistics.median(latency),
                "latency_ms": latency,
            }
            frozen = summary["buckets"][str(bucket)][arm]
            if (
                frozen.get("count") != observed["count"]
                or frozen.get("correct") != observed["correct"]
                or abs(finite_number(frozen.get("accuracy"), "summary accuracy")
                       - observed["accuracy"]) > 1e-12
                or abs(finite_number(
                    frozen.get("median_pipeline_to_first_token_ms"),
                    "summary median latency",
                ) - observed["median_latency_ms"]) > 1e-9
            ):
                raise ValueError("rows disagree with completed summary")
            result[str(bucket)][arm] = observed
    return result


def render(run: Path) -> tuple[Path, Path]:
    rows, summary, protocol = load_completed(run)
    data = aggregate(rows, summary)
    png = run / "length-sweep-v1.png"
    svg = run / "length-sweep-v1.svg"
    if png.exists() or svg.exists():
        raise FileExistsError("plot artifacts already exist; refusing to overwrite")

    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
        "savefig.dpi": 240,
    })
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), constrained_layout=False)
    actual_ticks = [statistics.median(
        data[str(bucket)][arm]["median_prefix_tokens"] for arm in ARMS
    ) for bucket in BUCKETS]

    for arm in ARMS:
        accuracy = [100 * data[str(bucket)][arm]["accuracy"] for bucket in BUCKETS]
        latency = [data[str(bucket)][arm]["median_latency_ms"] for bucket in BUCKETS]
        axes[0].plot(actual_ticks, accuracy, marker="o", linewidth=2.2,
                     markersize=6, color=COLORS[arm], label=LABELS[arm])
        axes[1].plot(actual_ticks, latency, marker="o", linewidth=2.2,
                     markersize=6, color=COLORS[arm], label=LABELS[arm])
        for x, bucket in zip(actual_ticks, BUCKETS, strict=True):
            values = data[str(bucket)][arm]["latency_ms"]
            axes[1].scatter(
                [x] * len(values), values, s=11, alpha=0.18,
                color=COLORS[arm], edgecolors="none",
            )

    axes[0].set_title("Exact color + EOS")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(-3, 103)
    axes[0].set_yticks((0, 25, 50, 75, 100))
    axes[1].set_title("Resident synchronized first-logit pipeline")
    axes[1].set_ylabel("Latency (ms, median; points are cases)")
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_xticks(actual_ticks, [f"{value:g}" for value in actual_ticks])
        axis.set_xlabel("Actual Qwen prefix tokens")
        axis.grid(axis="y", color="#CBD5E0", linewidth=0.7, alpha=0.7)
    axes[0].legend(frameon=False, loc="lower left")
    axes[1].legend(frameon=False, loc="upper left")

    checkpoint = protocol["checkpoint"]["sha256"][:12]
    figure.suptitle(
        "Frozen TinyLlama→Qwen KV translator under neutral filler",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    figure.text(
        0.5,
        0.015,
        "16 paired repeated probes/bucket · 8 fixed facts · no retraining · "
        f"v8 checkpoint {checkpoint}… · descriptive, not certification\n"
        "Models resident; model/network/disk load excluded. Instrumented synchronized "
        "latency is not comparable to historical TTFT.",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#4A5568",
    )
    figure.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.25, wspace=0.25)

    buffers: list[tuple[Path, io.BytesIO]] = []
    for path, format_name in ((png, "png"), (svg, "svg")):
        buffer = io.BytesIO()
        figure.savefig(buffer, format=format_name, facecolor="white")
        buffers.append((path, buffer))
    plt.close(figure)
    for path, buffer in buffers:
        with path.open("xb") as stream:
            stream.write(buffer.getvalue())
    return png, svg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    png, svg = render(args.run)
    print(json.dumps({"png": str(png), "svg": str(svg)}, indent=2))


if __name__ == "__main__":
    main()
