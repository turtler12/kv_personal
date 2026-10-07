#!/usr/bin/env python3
"""Plot development-only diagnostics for the small KV mapper domain pilot."""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ARMS = ("G", "D", "C", "M")
DOMAINS = ("G", "D", "C")
COLORS = {"G": "#4477AA", "D": "#EE6677", "C": "#228833", "M": "#AA3377"}


def load_summarizer(script_dir: Path) -> Any:
    path = script_dir / "summarize_pilot.py"
    spec = importlib.util.spec_from_file_location("kv_pilot_summarizer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load summarizer from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def evaluation_at(run: Mapping[str, Any], step: int) -> Mapping[str, Any] | None:
    return next(
        (
            evaluation
            for evaluation in run.get("evaluations", [])
            if evaluation.get("step") == step
        ),
        None,
    )


def heatmap_values(
    runs: Mapping[str, Mapping[str, Any]], step: int, metric: str
) -> np.ma.MaskedArray:
    values = np.full((len(ARMS), len(DOMAINS)), np.nan, dtype=float)
    key = "teacher_kl" if metric == "teacher_kl" else "mapped_minus_native_nll"
    for arm_index, arm in enumerate(ARMS):
        evaluation = evaluation_at(runs[arm], step)
        if evaluation is None:
            continue
        for domain_index, domain in enumerate(DOMAINS):
            domain_value = finite(evaluation.get("by_domain", {}).get(domain, {}).get(key))
            if domain_value is not None:
                values[arm_index, domain_index] = domain_value
    return np.ma.masked_invalid(values)


def plot_loss(ax: Any, runs: Mapping[str, Mapping[str, Any]]) -> None:
    untrained = []
    for arm in ARMS:
        run = runs[arm]
        points = [
            (evaluation["step"], value)
            for evaluation in run.get("evaluations", [])
            if (value := finite(evaluation.get("objective_loss"))) is not None
        ]
        if not points:
            continue
        points.sort()
        steps, values = zip(*points, strict=True)
        suffix = "" if run.get("state") == "complete" else " (partial)"
        ax.plot(
            steps,
            values,
            marker="o",
            markersize=3.5,
            linewidth=1.7,
            color=COLORS[arm],
            label=f"{arm}{suffix}",
        )
        if steps[0] == 0:
            untrained.append(values[0])
    if untrained:
        reference = sum(untrained) / len(untrained)
        ax.axhline(
            reference,
            color="#666666",
            linestyle="--",
            linewidth=1.2,
            label=f"mean untrained reference ({reference:.3f})",
        )
    ax.set_title("Common-development objective by update")
    ax.set_xlabel("Training update")
    ax.set_ylabel("Token-weighted objective loss (lower is better)")
    ax.set_xlim(left=0)
    ax.grid(axis="both", color="#DDDDDD", linewidth=0.6)
    ax.legend(frameon=False, fontsize=8, ncol=2)


def plot_heatmap(
    ax: Any,
    figure: Any,
    runs: Mapping[str, Mapping[str, Any]],
    step: int,
    metric: str,
) -> None:
    values = heatmap_values(runs, step, metric)
    valid = values.compressed()
    if valid.size:
        low = float(valid.min())
        high = float(valid.max())
        if math.isclose(low, high):
            low -= 0.5
            high += 0.5
    else:
        low, high = 0.0, 1.0
    color_map = plt.get_cmap("viridis_r").with_extremes(bad="#D9D9D9")
    image = ax.imshow(values, cmap=color_map, vmin=low, vmax=high, aspect="auto")
    ax.set_xticks(range(len(DOMAINS)), labels=DOMAINS)
    arm_labels = [
        arm
        if runs[arm].get("state") == "complete"
        else f"{arm} ({runs[arm].get('state', 'partial')})"
        for arm in ARMS
    ]
    ax.set_yticks(range(len(ARMS)), labels=arm_labels)
    ax.set_xlabel("Evaluation domain")
    ax.set_ylabel("Mapper training arm")
    metric_label = "Teacher KL" if metric == "teacher_kl" else "Mapped − native NLL"
    ax.set_title(f"{metric_label} at fixed update {step}")
    for row in range(len(ARMS)):
        for column in range(len(DOMAINS)):
            value = values[row, column]
            label = "—" if np.ma.is_masked(value) else f"{float(value):.3f}"
            ax.text(column, row, label, ha="center", va="center", fontsize=8)
    colorbar = figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label(f"{metric_label} (lower is better)")


def make_figure(summary: Mapping[str, Any], final_step: int, metric: str) -> Any:
    runs = {run["arm"]: run for run in summary["runs"]}
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(12.2, 4.8),
        gridspec_kw={"width_ratios": (1.35, 1)},
        constrained_layout=True,
    )
    plot_loss(axes[0], runs)
    plot_heatmap(axes[1], figure, runs, final_step, metric)
    figure.suptitle(
        "KV mapper domain ablation — development only, small pilot\n"
        "Descriptive diagnostics: one seed; fixed-step comparison; missing cells are gray.",
        fontsize=12.5,
        fontweight="bold",
    )
    return figure


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collected", type=Path, default=script_dir / "collected")
    parser.add_argument("--output-base", type=Path, default=script_dir / "pilot-dev-diagnostics")
    parser.add_argument("--final-step", type=int, default=192)
    parser.add_argument(
        "--metric",
        choices=("teacher_kl", "nll_gap"),
        default="teacher_kl",
        help="Metric for the fixed-step arm-by-domain heatmap.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    summarizer = load_summarizer(script_dir)
    summary = summarizer.build_summary(args.collected)
    figure = make_figure(summary, args.final_step, args.metric)
    args.output_base.parent.mkdir(parents=True, exist_ok=True)
    png = args.output_base.with_suffix(".png")
    pdf = args.output_base.with_suffix(".pdf")
    figure.savefig(png, dpi=180, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {png}")
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
