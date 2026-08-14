from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes


OUT = Path(__file__).resolve().parent
DATA = OUT / "data.json"
REAL = "#277da1"
TOY = "#43aa8b"
GATE = "#f94144"
MUTED = "#90a4ae"


def load_data() -> dict[str, Any]:
    return json.loads(DATA.read_text(encoding="utf-8"))


def quality(ax: Axes, data: dict[str, Any]) -> None:
    values = [data["top1_agreement_percent"], data["task_retention_percent"]]
    gates = [data["top1_gate_percent"], data["task_retention_gate_percent"]]
    labels = ["Next-token agreement", "Floor-normalized task retention"]
    y = np.arange(len(labels))
    ax.barh(y, values, color=[GATE, REAL], height=0.55)
    for index, (value, gate) in enumerate(zip(values, gates)):
        ax.vlines(gate, index - 0.36, index + 0.36, color="#263238", linewidth=2)
        ax.text(value + 1.5, index, f"{value:.1f}%", va="center", fontweight="bold")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 105)
    ax.invert_yaxis()
    ax.set_xlabel("Percent (black mark = frozen gate)")
    ax.set_title("A. Real H100 outcome: useful, but not faithful")
    ax.text(
        0.99,
        0.04,
        f"Free rollout matched only {data['rollout_token_agreement_percent']:.1f}% of tokens\n"
        f"and diverged after {data['mean_exact_prefix_tokens']:.2f}/{data['rollout_length_tokens']} tokens on average.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 3},
    )


def localization(ax: Axes, data: dict[str, Any]) -> None:
    records = data["single_layer_recovery_percent"]
    labels = list(records)
    x = np.arange(len(labels))
    medians = [records[label]["median"] for label in labels]
    best = [records[label]["best"] for label in labels]
    width = 0.36
    ax.bar(x - width / 2, medians, width, label="Median layer", color=MUTED)
    ax.bar(x + width / 2, best, width, label="Best layer", color=REAL)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Boundary-KL recovery (%)")
    ax.set_ylim(0, 31)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("B. Real H100 diagnosis: error is distributed")
    ax.text(
        0.98,
        0.95,
        f">80% recovery required replacing {data['layers_needed_for_80_percent_recovery']}/{data['target_layers']} layers\n"
        f"Frozen localization budget: {data['frozen_layer_budget']} layers",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )


def followups(ax: Axes, data: dict[str, Any]) -> None:
    labels = list(data)
    observed = [data[label]["kl_improvement"] for label in labels]
    required = [data[label]["promotion_threshold"] for label in labels]
    x = np.arange(len(labels))
    width = 0.36
    ax.bar(x - width / 2, observed, width, label="Observed KL gain", color=REAL)
    ax.bar(x + width / 2, required, width, label="Required gain", color=GATE, alpha=0.75)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Reduction in multistep KL")
    ax.set_ylim(0, 0.061)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("C. Real H100 follow-ups: neither promoted")
    ax.text(
        0.99,
        0.96,
        "Different validation slices.\nCompare each gain only with its own threshold.",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )
    for index, value in enumerate(observed):
        ax.text(index - width / 2, value + 0.0015, f"{value:.3f}", ha="center", fontsize=9)


def toy_anchor(ax: Axes, data: dict[str, float]) -> None:
    labels = list(data)
    values = list(data.values())
    x = np.arange(len(labels))
    colors = [MUTED, REAL, "#577590", TOY]
    ax.bar(x, values, color=colors, width=0.62)
    ax.set_xticks(x, labels, rotation=12, ha="right")
    ax.set_ylim(75, 102)
    ax.set_ylabel("Top-1 agreement (%)")
    ax.set_title("D. Toy evidence: target recompute can restore quality")
    for index, value in enumerate(values):
        ax.text(index, value + 0.6, f"{value:.1f}%", ha="center", fontweight="bold", fontsize=9)
    ax.text(
        0.01,
        0.96,
        "Toy evidence only.\nNot proof for real models.",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 3},
    )


def render_panel(name: str, draw: Any, data: dict[str, Any]) -> None:
    figure, axis = plt.subplots(figsize=(8.2, 4.7), constrained_layout=True)
    draw(axis, data)
    for suffix in ("png", "svg"):
        figure.savefig(OUT / f"{name}.{suffix}", dpi=180, metadata={"Date": None})
    plt.close(figure)


def main() -> None:
    data = load_data()
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["svg.hashsalt"] = "recent-kv-experiment-summary-v1"
    plt.rcParams["font.family"] = "DejaVu Sans"

    panels = [
        ("real_quality", quality, data["real_h100_quality"]),
        ("real_localization", localization, data["real_h100_localization"]),
        ("real_followups", followups, data["real_h100_followups"]),
        ("toy_anchor", toy_anchor, data["toy_anchor_validation"]),
    ]
    for name, draw, panel_data in panels:
        render_panel(name, draw, panel_data)

    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for axis, (_, draw, panel_data) in zip(axes.flat, panels):
        draw(axis, panel_data)
    figure.suptitle(
        "KV-cache transfer experiments, 13–14 Aug 2026",
        fontsize=17,
        fontweight="bold",
    )
    for suffix in ("png", "svg"):
        figure.savefig(OUT / f"experiment_summary.{suffix}", dpi=180, metadata={"Date": None})
    plt.close(figure)


if __name__ == "__main__":
    main()
