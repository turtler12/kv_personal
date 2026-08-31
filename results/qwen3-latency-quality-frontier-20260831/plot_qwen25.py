#!/usr/bin/env python3
"""Plot official Qwen2.5 dense-family quality and speed observations."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent


def fit_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    residual_ss = float(np.sum((actual - predicted) ** 2))
    total_ss = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "r_squared_raw_latency": 1 - residual_ss / total_ss,
        "rmse_seconds": float(np.sqrt(np.mean((actual - predicted) ** 2))),
    }


def loo_rmse(quality: np.ndarray, latency: np.ndarray, exponential: bool) -> float:
    predictions = []
    for held_out in range(len(quality)):
        train = np.arange(len(quality)) != held_out
        design = np.column_stack((np.ones(train.sum()), quality[train]))
        target = np.log(latency[train]) if exponential else latency[train]
        coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
        estimate = np.array([1.0, quality[held_out]]) @ coefficients
        predictions.append(np.exp(estimate) if exponential else estimate)
    return float(np.sqrt(np.mean((latency - np.array(predictions)) ** 2)))


def main() -> None:
    with (HERE / "qwen25_data.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    quality = np.array([float(row["mmlu_pro_base"]) for row in rows])
    latency = np.array([float(row["derived_latency_s"]) for row in rows])
    design = np.column_stack((np.ones(len(rows)), quality))
    linear = np.linalg.lstsq(design, latency, rcond=None)[0]
    exponential = np.linalg.lstsq(design, np.log(latency), rcond=None)[0]
    linear_pred = design @ linear
    exponential_pred = np.exp(design @ exponential)
    linear_metrics = fit_metrics(latency, linear_pred)
    exponential_metrics = fit_metrics(latency, exponential_pred)
    linear_metrics["loo_rmse_seconds"] = loo_rmse(quality, latency, False)
    exponential_metrics["loo_rmse_seconds"] = loo_rmse(quality, latency, True)
    exponential_metrics["r_squared_log_latency"] = float(
        1
        - np.sum((np.log(latency) - design @ exponential) ** 2)
        / np.sum((np.log(latency) - np.log(latency).mean()) ** 2)
    )

    results = {
        "linear": {
            "equation": f"latency = {linear[0]:.6f} + {linear[1]:.6f} * quality",
            **linear_metrics,
        },
        "exponential": {
            "equation": (
                f"latency = {np.exp(exponential[0]):.6f} * "
                f"exp({exponential[1]:.6f} * quality)"
            ),
            **exponential_metrics,
        },
    }
    (HERE / "qwen25_fit_results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    x_grid = np.linspace(13, 61, 400)
    ax.plot(
        x_grid,
        np.exp(exponential[0] + exponential[1] * x_grid),
        color="#075985",
        linewidth=2.8,
        label=f"Exponential fit · raw-latency R² = {exponential_metrics['r_squared_raw_latency']:.2f}",
    )
    linear_grid = linear[0] + linear[1] * x_grid
    keep = linear_grid >= 0
    ax.plot(
        x_grid[keep],
        linear_grid[keep],
        color="#9ca3af",
        linewidth=2.2,
        linestyle="--",
        label=f"Linear fit · raw-latency R² = {linear_metrics['r_squared_raw_latency']:.2f}",
    )

    one_gpu = np.array([row["gpu_count"] == "1" for row in rows])
    ax.scatter(
        quality[one_gpu],
        latency[one_gpu],
        s=76,
        color="#0f766e",
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
        label="Dense · 1× A100",
    )
    ax.scatter(
        quality[~one_gpu],
        latency[~one_gpu],
        s=115,
        marker="D",
        color="#b45309",
        edgecolor="white",
        linewidth=1.2,
        zorder=4,
        label="Dense 72B · 2× A100 minimum",
    )

    offsets = [(6, 10), (6, 9), (6, 9), (6, 9), (-65, 10), (-75, 10), (-95, -24)]
    for row, x_value, y_value, offset in zip(rows, quality, latency, offsets):
        ax.annotate(
            row["model"],
            (x_value, y_value),
            xytext=offset,
            textcoords="offset points",
            fontsize=9.2,
            color="#1f2937" if row["gpu_count"] == "1" else "#92400e",
        )

    ax.axvline(55.1, color="#cbd5e1", linewidth=1.1, linestyle=":")
    ax.text(54.7, 4, "32B boundary", rotation=90, va="bottom", ha="right", color="#64748b", fontsize=8.5)
    ax.set_xlim(13, 61)
    ax.set_ylim(0, 125)
    ax.set_xlabel("Quality: base-model MMLU-Pro score (higher is better)", fontsize=11)
    ax.set_ylabel("Latency for 1 input token + 2,048 generated tokens (seconds)", fontsize=11)
    ax.grid(True, color="#d1d5db", linewidth=0.8, alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9.3)

    fig.suptitle(
        "Qwen2.5 stays dense through 72B, and the latency curve remains convex",
        x=0.08,
        y=0.97,
        ha="left",
        fontsize=17.5,
        fontweight="bold",
        color="#111827",
    )
    ax.set_title(
        "The exponential fit remains stronger after 32B; 72B still needs two A100 GPUs, so this is not a one-GPU scaling law.",
        loc="left",
        fontsize=10.3,
        color="#4b5563",
        pad=15,
    )
    fig.text(
        0.08,
        0.02,
        "Sources: Qwen2.5 Technical Report (base MMLU-Pro) and official Qwen2.5 speed benchmark "
        "(Instruct, vLLM, BF16, batch 1, 1-token input, 2,048-token generation, A100 80GB).",
        fontsize=8.2,
        color="#6b7280",
    )
    fig.tight_layout(rect=(0.06, 0.07, 0.98, 0.92))
    fig.savefig(HERE / "qwen25_dense_latency_vs_quality.png", facecolor="white")
    fig.savefig(HERE / "qwen25_dense_latency_vs_quality.svg", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
