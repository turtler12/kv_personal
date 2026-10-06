"""Plot independently validated dense-versus-sparse alignment results."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


HERE = Path(__file__).resolve().parent
LENGTHS = (1024, 2048, 4096, 8192)
ARMS = ("native", "dense", "sparse")
COLORS = {
    "native": "#333333",
    "dense": "#4477AA",
    "sparse": "#CC6677",
}
MARKERS = {"native": "s", "dense": "o", "sparse": "^"}
LABELS = {"native": "Native Qwen", "dense": "Dense alignment", "sparse": "Sparse alignment"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite_number(value: Any, *, positive: bool = False) -> float:
    _require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value),
        "report contains a nonfinite or nonnumeric metric",
    )
    number = float(value)
    _require(not positive or number > 0, "latency must be positive")
    return number


def load_plot_data(path: Path) -> dict[str, Any]:
    """Load and strictly validate the independent audit fields used by the plot."""

    report = json.loads(path.read_text())
    _require(isinstance(report, dict), "validation report must be a JSON object")
    _require(
        report.get("validation_passed") is True,
        "refusing to plot a report that did not pass independent validation",
    )
    metrics_value = report.get("metrics")
    metrics = cast(dict[str, Any], metrics_value)
    _require(isinstance(metrics, dict), "validation report lacks metrics")
    per_bucket_value = metrics.get("per_bucket")
    per_bucket = cast(dict[str, Any], per_bucket_value)
    _require(isinstance(per_bucket, dict), "validation report lacks per-bucket metrics")
    _require(
        set(per_bucket) == {str(length) for length in LENGTHS},
        "validation report has incomplete or unexpected length buckets",
    )

    latency: dict[str, list[float]] = {arm: [] for arm in ARMS}
    quality: dict[str, list[int]] = {arm: [] for arm in ARMS}
    savings: list[float] = []
    savings_low: list[float] = []
    savings_high: list[float] = []
    for length in LENGTHS:
        bucket = cast(dict[str, Any], per_bucket[str(length)])
        _require(isinstance(bucket, dict), f"bucket {length} is not an object")
        arm_metrics = cast(dict[str, Any], bucket.get("arms"))
        paired = cast(dict[str, Any], bucket.get("paired"))
        _require(
            isinstance(arm_metrics, dict) and isinstance(paired, dict),
            f"bucket {length} lacks arm or paired metrics",
        )
        for arm in ARMS:
            values = cast(dict[str, Any], arm_metrics.get(arm))
            _require(isinstance(values, dict), f"bucket {length} lacks {arm} metrics")
            _require(
                values.get("unique_case_count") == 64,
                f"bucket {length} {arm} quality denominator is not 64",
            )
            correct = values.get("correct")
            _require(
                type(correct) is int and 0 <= correct <= 64,
                f"bucket {length} {arm} has invalid correct count",
            )
            quality[arm].append(cast(int, correct))
            latency[arm].append(
                _finite_number(values.get("median_total_first_logit_ms"), positive=True)
            )

        comparison = cast(dict[str, Any], paired.get("sparse_vs_native"))
        _require(
            isinstance(comparison, dict),
            f"bucket {length} lacks sparse/native paired metrics",
        )
        _require(
            comparison.get("pair_count") == 192,
            f"bucket {length} sparse/native comparison does not contain 64x3 pairs",
        )
        median = _finite_number(comparison.get("median_percent_saved"))
        interval = cast(
            list[Any], comparison.get("case_cluster_95pct_ci_percent_saved")
        )
        _require(
            isinstance(interval, list) and len(interval) == 2,
            f"bucket {length} lacks its case-cluster 95% interval",
        )
        low, high = (_finite_number(value) for value in interval)
        _require(low <= median <= high, f"bucket {length} median lies outside its interval")
        savings.append(median)
        savings_low.append(low)
        savings_high.append(high)

    return {
        "latency": latency,
        "quality": quality,
        "savings": savings,
        "savings_low": savings_low,
        "savings_high": savings_high,
    }


def make_figure(data: dict[str, Any]) -> Figure:
    """Create the publication-style two-panel result figure."""

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, (latency_ax, savings_ax) = plt.subplots(
        1, 2, figsize=(10.2, 4.6), constrained_layout=False
    )

    for arm in ARMS:
        values = data["latency"][arm]
        latency_ax.plot(
            LENGTHS,
            values,
            color=COLORS[arm],
            marker=MARKERS[arm],
            markerfacecolor=COLORS[arm] if arm == "native" else "white",
            markeredgewidth=1.2,
            markersize=5.5,
            linewidth=1.7,
            label=LABELS[arm],
            zorder=3,
        )
        # Label the long-context comparison without crowding near-coincident
        # curves at 1K/2K. Complete values are available in the result record.
        for length, value in zip(LENGTHS, values, strict=True):
            if length == 8192:
                offset, horizontal, vertical = (8, 0), "left", "center"
            elif length == 4096 and arm in {"native", "sparse"}:
                offset = (-12, 11) if arm == "native" else (0, -15)
                horizontal, vertical = "center", "center"
            else:
                continue
            latency_ax.annotate(
                f"{value:.1f} ms", (length, value), xytext=offset,
                textcoords="offset points", ha=horizontal, va=vertical,
                color=COLORS[arm], fontsize=7.6,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.8},
            )

    latency_ax.set_title("A  End-to-end first-logit latency", loc="left", fontweight="bold")
    latency_ax.set_ylabel("Median total first-logit latency (ms)")
    latency_ax.legend(frameon=False, loc="upper left")

    savings = data["savings"]
    lower_errors = [
        median - low
        for median, low in zip(savings, data["savings_low"], strict=True)
    ]
    upper_errors = [
        high - median
        for median, high in zip(savings, data["savings_high"], strict=True)
    ]
    savings_ax.axhline(0, color="#777777", linewidth=0.9, linestyle="--", zorder=1)
    savings_ax.errorbar(
        LENGTHS,
        savings,
        yerr=[lower_errors, upper_errors],
        color=COLORS["sparse"],
        marker=MARKERS["sparse"],
        markersize=6,
        linewidth=1.7,
        elinewidth=1.2,
        capsize=3,
        label="Sparse vs native (95% case-cluster CI)",
        zorder=3,
    )
    for length, value in zip(LENGTHS, savings, strict=True):
        savings_ax.annotate(
            f"{value:+.1f}%",
            (length, value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=COLORS["sparse"],
        )
    savings_ax.set_title("B  Paired latency savings", loc="left", fontweight="bold")
    savings_ax.set_ylabel("Median time saved vs native (%)")
    savings_ax.legend(frameon=False, loc="best")

    for axis in (latency_ax, savings_ax):
        axis.set_xscale("log", base=2)
        axis.set_xticks(LENGTHS, ["1K", "2K", "4K", "8K"])
        axis.set_xlabel("Nominal Qwen prefix length (tokens)")
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.margins(x=0.08, y=0.16)

    latency_ax.set_xlim(820, 11200)
    figure.suptitle("Llama 3.1 8B → Qwen2.5 72B: sparse token alignment",
                    y=0.99, fontsize=12, fontweight="bold")
    quality_strings = [
        f"{LABELS[arm]} " + "/".join(str(v) for v in data["quality"][arm])
        for arm in ARMS
    ]
    caption = (
        "Exact answers + EOS (correct out of 64 at 1K / 2K / 4K / 8K):  "
        + ";  ".join(quality_strings)
        + "\nSynthetic recall; 64 fact sets reused across lengths; 3 paired repetitions. "
        "BF16 on four H100s; native receiver spans three. Includes fresh source prefill and cold metadata."
    )
    figure.text(0.5, 0.025, caption, ha="center", va="bottom", fontsize=7.3, color="#333333")
    figure.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.22, wspace=0.28)
    return figure


def _save_atomic(figure: Figure, path: Path, *, format_name: str, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    figure.savefig(temporary, format=format_name, dpi=dpi, bbox_inches="tight")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=HERE / "independent-final-validation.json",
        help="independent validator output",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=HERE / "llama8b-qwen72b-latency",
        help="output path without extension",
    )
    args = parser.parse_args()
    data = load_plot_data(args.input)
    figure = make_figure(data)
    try:
        _save_atomic(figure, args.output_stem.with_suffix(".png"), format_name="png", dpi=300)
        _save_atomic(figure, args.output_stem.with_suffix(".pdf"), format_name="pdf", dpi=300)
    finally:
        plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
