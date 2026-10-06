"""Plot independently validated exact-recall quality across prefix lengths."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from plot_results import LENGTHS, _save_atomic, load_plot_data


HERE = Path(__file__).resolve().parent
DENOMINATOR = 64
Z_95 = 1.959963984540054


def wilson_interval(correct: int, total: int = DENOMINATOR) -> tuple[float, float]:
    """Return the two-sided 95% Wilson score interval as percentages."""

    if total <= 0 or not 0 <= correct <= total:
        raise ValueError("Wilson interval requires 0 <= correct <= total and total > 0")
    proportion = correct / total
    z_squared = Z_95**2
    denominator = 1 + z_squared / total
    center = (proportion + z_squared / (2 * total)) / denominator
    half_width = (
        Z_95
        * math.sqrt(
            proportion * (1 - proportion) / total
            + z_squared / (4 * total**2)
        )
        / denominator
    )
    return 100 * (center - half_width), 100 * (center + half_width)


def _series(quality: dict[str, list[int]]) -> list[dict[str, Any]]:
    """Build plotted series, merging dense/sparse only under exact count parity."""

    series: list[dict[str, Any]] = [
        {
            "key": "native",
            "label": "Native Qwen",
            "counts": quality["native"],
            "color": "#333333",
            "marker": "s",
            "markerfacecolor": "#333333",
            "annotation_offset": (0, 11),
        }
    ]
    if quality["dense"] == quality["sparse"]:
        series.append(
            {
                "key": "dense_sparse",
                "label": "Dense and sparse alignment (identical measured accuracy)",
                "counts": quality["dense"],
                "color": "#7A5195",
                "marker": "D",
                "markerfacecolor": "white",
                "annotation_offset": (0, -18),
            }
        )
    else:
        # Separate labels horizontally as well as vertically when all three
        # traces are drawn, so equal or near-equal counts remain legible.
        series[0]["annotation_offset"] = (-18, 12)
        series.extend(
            [
                {
                    "key": "dense",
                    "label": "Dense alignment",
                    "counts": quality["dense"],
                    "color": "#4477AA",
                    "marker": "o",
                    "markerfacecolor": "white",
                    "annotation_offset": (0, -18),
                },
                {
                    "key": "sparse",
                    "label": "Sparse alignment",
                    "counts": quality["sparse"],
                    "color": "#CC6677",
                    "marker": "^",
                    "markerfacecolor": "white",
                    "annotation_offset": (18, 12),
                },
            ]
        )
    return series


def make_quality_figure(data: dict[str, Any]) -> Figure:
    """Create a publication-style quality figure with descriptive intervals."""

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axis = plt.subplots(figsize=(7.3, 4.9), constrained_layout=False)
    plotted = _series(data["quality"])
    interval_lows: list[float] = []

    for item in plotted:
        counts = item["counts"]
        accuracy = [100 * count / DENOMINATOR for count in counts]
        intervals = [wilson_interval(count) for count in counts]
        interval_lows.extend(low for low, _ in intervals)
        lower_errors = [value - low for value, (low, _) in zip(accuracy, intervals, strict=True)]
        upper_errors = [high - value for value, (_, high) in zip(accuracy, intervals, strict=True)]
        axis.errorbar(
            LENGTHS,
            accuracy,
            yerr=[lower_errors, upper_errors],
            color=item["color"],
            marker=item["marker"],
            markerfacecolor=item["markerfacecolor"],
            markeredgewidth=1.25,
            markersize=6.2,
            linewidth=1.8,
            elinewidth=1.15,
            capsize=3,
            label=item["label"],
            zorder=3,
        )
        for length, value, count in zip(LENGTHS, accuracy, counts, strict=True):
            axis.annotate(
                f"{count}/{DENOMINATOR}",
                (length, value),
                xytext=item["annotation_offset"],
                textcoords="offset points",
                ha="center",
                va="center",
                color=item["color"],
                fontsize=8,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.88,
                    "pad": 0.7,
                },
                annotation_clip=False,
                zorder=4,
            )

    axis.set_xscale("log", base=2)
    axis.set_xticks(LENGTHS, ["1K", "2K", "4K", "8K"])
    axis.set_xlim(820, 10200)
    axis.set_ylim(max(0, math.floor(min(interval_lows) - 3)), 103)
    axis.set_xlabel("Nominal Qwen prefix length (tokens)")
    axis.set_ylabel("Exact-answer accuracy (%)")
    axis.set_title(
        "Synthetic recall quality across prefix length", loc="left", fontweight="bold"
    )
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False, loc="lower left")

    figure.suptitle(
        "Llama 3.1 8B → Qwen2.5 72B: sparse token alignment",
        y=0.985,
        fontsize=12,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.025,
        "Exact answer + EOS; labels show correct/64. Error bars are descriptive "
        "95% Wilson intervals.\nThe same 64 fact sets are reused at every length, "
        "so intervals do not represent independent samples across lengths.",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#333333",
    )
    figure.subplots_adjust(left=0.12, right=0.975, top=0.84, bottom=0.23)
    return figure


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
        default=HERE / "llama8b-qwen72b-quality",
        help="output path without extension",
    )
    args = parser.parse_args()
    data = load_plot_data(args.input)
    figure = make_quality_figure(data)
    try:
        _save_atomic(figure, args.output_stem.with_suffix(".png"), format_name="png", dpi=300)
        _save_atomic(figure, args.output_stem.with_suffix(".pdf"), format_name="pdf", dpi=300)
    finally:
        plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
