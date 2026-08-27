# pyright: reportMissingImports=false
"""Generate the requested mixed-source blog quality chart."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
BASELINE_SOURCE = (
    PARENT.parent
    / "kv-transfer"
    / "qwen3-32b-to-8b-three-arm-20260825T212500Z"
    / "three-arm-summary.json"
)
V2_SOURCE = PARENT / "v2_quality_report.json"

BASELINE = json.loads(BASELINE_SOURCE.read_text(encoding="utf-8"))
V2 = json.loads(V2_SOURCE.read_text(encoding="utf-8"))

TASKS = ("hellaswag", "piqa")
ARMS = ("native_8b", "ridge_k2", "native_32b")
LABELS = {
    "native_8b": "Qwen3-8B native",
    "ridge_k2": "32B prefill → ridge → 8B decode",
    "native_32b": "Qwen3-32B native",
}
COLORS = {
    "native_8b": "#4C78A8",
    "ridge_k2": "#F58518",
    "native_32b": "#54A24B",
}


def values() -> dict[str, list[float]]:
    """Load native 8B from the original scorer and the other arms from v2."""
    return {
        "native_8b": [
            100 * BASELINE["quality"]["paired_tasks"][task]["8b_native_accuracy"]
            for task in TASKS
        ],
        "ridge_k2": [
            100 * V2["tasks"][task]["variants"]["ridge_k2"]["accuracy"]
            for task in TASKS
        ],
        "native_32b": [
            100 * V2["tasks"][task]["variants"]["native_32b"]["accuracy"]
            for task in TASKS
        ],
    }


def annotate_bars(ax: plt.Axes, bars: Any) -> None:
    for bar in bars:
        value = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.9,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="semibold",
        )


def main() -> None:
    if BASELINE.get("status") != "complete":
        raise ValueError("baseline quality evidence is incomplete")
    if V2.get("case_count") != 2000:
        raise ValueError("v2 quality evidence is incomplete")

    chart_values = values()
    x = np.arange(len(TASKS))
    width = 0.22
    fig, ax = plt.subplots(figsize=(12, 7.2))

    for index, arm in enumerate(ARMS):
        bars = ax.bar(
            x + (index - 1) * width,
            chart_values[arm],
            width,
            label=LABELS[arm],
            color=COLORS[arm],
        )
        annotate_bars(ax, bars)

    ax.set_title(
        "Held-out accuracy: native 8B vs large-prefill/small-decode vs native 32B",
        fontsize=18,
        pad=14,
    )
    ax.set_xticks(x, ["HellaSwag", "PIQA"])
    ax.tick_params(axis="both", labelsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=13)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.5,
        0.012,
        "Note: native 8B uses the original three-arm scorer; ridge and native 32B use the residual-v2 scorer, so cross-arm differences are illustrative, not paired.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(HERE / "quality_accuracy.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / "quality_accuracy.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
