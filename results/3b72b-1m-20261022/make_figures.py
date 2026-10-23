#!/usr/bin/env python3
"""Reproduce the 3B→72B long-context campaign figures from committed raw JSON."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
FIGURES = ROOT / "figures"

COLORS = {
    "native": "#7A7F87",
    "transfer": "#2F6BFF",
    "prefill": "#2F6BFF",
    "map": "#F59E0B",
    "boundary": "#10B981",
    "fresh": "#7C3AED",
    "prior": "#CBD5E1",
    "oom": "#DC2626",
}


def load(name: str) -> dict:
    return json.loads((RAW / name).read_text())


def campaign_rows() -> dict[int, dict]:
    smoke = load("smoke-32k.json")["lengths"]
    ladder = load("ttft-64k-524k.json")["lengths"]
    million = load("chunk2048-transfer-1m.json")["lengths"]
    return {int(k): v for source in (smoke, ladder, million) for k, v in source.items()}


def successful_seconds(ttft: dict, arm: str) -> float | None:
    summary = ttft.get(f"{arm}_summary", {})
    value = summary.get("p50_ms")
    return None if value is None else value / 1000.0


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 15,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFB",
            "grid.color": "#D8DCE3",
            "grid.alpha": 0.7,
        }
    )


def plot_ttft(rows: dict[int, dict]) -> None:
    lengths = sorted(rows)
    labels = ["32K", "64K", "127K", "262K", "524K", "1M"]
    x = np.arange(len(lengths))
    native = [successful_seconds(rows[n]["ttft"], "native") for n in lengths]
    transfer = [successful_seconds(rows[n]["ttft"], "transfer") for n in lengths]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.12, 1]})
    ax = axes[0]
    nx = [i for i, value in enumerate(native) if value is not None]
    tx = [i for i, value in enumerate(transfer) if value is not None]
    ax.plot(nx, [native[i] for i in nx], "o-", lw=2.4, ms=7, color=COLORS["native"], label="Native 72B")
    ax.plot(tx, [transfer[i] for i in tx], "o-", lw=2.8, ms=7, color=COLORS["transfer"], label="3B→72B transfer")
    for i, value in enumerate(native):
        if value is None:
            ax.scatter(i, 260, marker="x", s=70, linewidth=2.3, color=COLORS["oom"])
            ax.annotate("OOM", (i, 260), xytext=(0, 9), textcoords="offset points", ha="center", color=COLORS["oom"], fontsize=9, weight="bold")
    if transfer[-1] is None:
        ax.scatter(len(lengths) - 1, 180, marker="x", s=70, linewidth=2.3, color=COLORS["oom"])
        ax.annotate("OOM at first 72B token", (len(lengths) - 1, 180), xytext=(-4, -20), textcoords="offset points", ha="right", color=COLORS["oom"], fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("TTFT, seconds (log scale)")
    ax.set_xlabel("Context tokens")
    ax.set_title("TTFT scaling on 8×H100 80GB")
    ax.grid(axis="y", which="both")
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.02, 0.03, "Measured research-path HF forwards\nOne repetition per long-context point", transform=ax.transAxes, fontsize=9, color="#59616D")

    ax = axes[1]
    phase_lengths = [n for n in lengths if successful_seconds(rows[n]["ttft"], "transfer") is not None]
    px = np.arange(len(phase_lengths))
    phases = {"prefill": [], "map": [], "boundary": []}
    for n in phase_lengths:
        sample = next(item for item in rows[n]["ttft"]["transfer"] if item.get("ok"))
        measured = sample["phases"]
        phases["prefill"].append(measured["prefill_ms"] / 1000)
        phases["map"].append(measured["map_ms"] / 1000)
        phases["boundary"].append(measured["target_decode_ms"] / 1000)
    bottom = np.zeros(len(phase_lengths))
    names = [("prefill", "3B prefill"), ("map", "KV map"), ("boundary", "72B boundary")]
    for key, label in names:
        values = np.array(phases[key])
        ax.bar(px, values, bottom=bottom, color=COLORS[key], label=label, width=0.68)
        bottom += values
    ax.set_xticks(px, [labels[lengths.index(n)] for n in phase_lengths])
    ax.set_yscale("log")
    ax.set_ylabel("Transfer TTFT components, seconds")
    ax.set_xlabel("Context tokens")
    ax.set_title("Where transfer time goes")
    ax.grid(axis="y", which="both")
    ax.legend(frameon=False, loc="upper left")
    fig.suptitle("Qwen2.5 3B → 72B long-context transfer", fontsize=19, weight="bold", x=0.055, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES / "ttft-context-scaling.png", dpi=190, bbox_inches="tight")
    fig.savefig(FIGURES / "ttft-context-scaling.svg", bbox_inches="tight")
    plt.close(fig)


def plot_quality() -> None:
    fresh = load("fresh-m128-sink1-n30.json")
    fresh_by_bench = {row["benchmark"]: row for row in fresh["rows"]}
    arm = "A->B(ctx+sink1+win128)@rc-99db43373379"
    fresh_values = [
        fresh_by_bench["quality_d50q10_abcd"][arm],
        fresh_by_bench["contractnli_d50q10_abcd"][arm],
    ]
    fresh_values.append(sum(fresh_values) / 2)
    prior_values = [0.7033333333, 0.6866666667, 0.695]
    native72 = [0.88, 0.77, 0.825]

    labels = ["QuALITY", "ContractNLI", "Pooled"]
    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9.4, 5.3))
    ax.bar(x - width, fresh_values, width, color=COLORS["fresh"], label="Fresh m128+sink1, n=30")
    ax.bar(x, prior_values, width, color=COLORS["transfer"], label="Committed m128+sink1, n=300")
    ax.bar(x + width, native72, width, color=COLORS["prior"], label="Native 72B reference")
    for offset, values in ((-width, fresh_values), (0, prior_values), (width, native72)):
        for i, value in enumerate(values):
            ax.text(i + offset, value + 0.018, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 1.03)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Accuracy")
    ax.set_title("Production quality arm: m128 + sink1")
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="lower right")
    ax.text(0.01, -0.18, "Fresh n=30 intervals are wide. The n=300 result is the decision-grade quality evidence.", transform=ax.transAxes, fontsize=9, color="#59616D")
    fig.tight_layout()
    fig.savefig(FIGURES / "quality-benchmarks.png", dpi=190, bbox_inches="tight")
    fig.savefig(FIGURES / "quality-benchmarks.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    style()
    rows = campaign_rows()
    plot_ttft(rows)
    plot_quality()
    print(FIGURES)


if __name__ == "__main__":
    main()
