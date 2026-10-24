#!/usr/bin/env python3
"""Render the measured Qwen2.5 drift-mitigation smoke result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

LABELS = {
    "baseline-eval.json": "Frozen map\nrefresh 128",
    "anchor-eval.json": "Anchor-aware\nsmoke map",
    "rollout-eval.json": "Rollout/value-only\nsmoke map",
    "baseline-win512-eval.json": "Frozen map\nrefresh 512",
    "baseline-win2048-eval.json": "Frozen map\nrefresh 2,048",
}
COLORS = ["#8d949b", "#d95f59", "#e58b45", "#7f8c8d", "#4f8a63"]


def transfer_mean(path: Path) -> float:
    rows = json.loads(path.read_text())["rows"]
    scores: list[float] = []
    for row in rows:
        keys = [key for key in row if key.startswith("A->B") and not key.endswith("_ci")]
        if len(keys) != 1:
            raise ValueError(f"expected one transfer score in {path}: {keys}")
        scores.append(float(row[keys[0]]))
    if not scores:
        raise ValueError(f"no scored rows in {path}")
    return sum(scores) / len(scores)


def measured_means(results_dir: Path) -> dict[str, float]:
    return {name: transfer_mean(results_dir / name) for name in LABELS}


def render(results_dir: Path, output: Path) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    means = measured_means(results_dir)
    names = list(LABELS)
    values = [means[name] for name in names]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    bars = ax.bar(range(len(names)), values, color=COLORS, edgecolor="#303030", linewidth=.6)
    ax.axhline(.6875, color="#4C78A8", linestyle="--", linewidth=1.2, label="3B native mean (0.6875)")
    ax.axhline(.9125, color="#202124", linestyle=":", linewidth=1.2, label="72B native mean (0.9125)")
    ax.annotate("+0.150 absolute\n+38.7% relative", xy=(4, values[4]), xytext=(3.35, .76),
                arrowprops={"arrowstyle": "->", "color": "#356b48"}, color="#356b48",
                ha="center", va="bottom", fontweight="bold")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + .018, f"{value:.4f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(names)), [LABELS[name] for name in names])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean benchmark score")
    ax.set_title("Qwen2.5 3B→72B drift mitigation: paired smoke screen", pad=52)
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2)
    fig.text(.98, .015, "ARC-Challenge, QuALITY, ContractNLI, LongHealth · n=20 each",
             ha="right", va="bottom", fontsize=8, color="#666")
    fig.tight_layout(rect=(0, .035, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    if output.suffix.lower() == ".png":
        fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"means": means, "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results") / "drift_mitigation.png")
    args = parser.parse_args()
    print(json.dumps(render(args.results_dir, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
