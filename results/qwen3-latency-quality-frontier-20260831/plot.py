#!/usr/bin/env python3
"""Fit and plot latency against quality for the dense Qwen3 base family."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent


def load_data() -> list[dict[str, str]]:
    with (HERE / "data.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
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
        prediction = np.array([1.0, quality[held_out]]) @ coefficients
        predictions.append(np.exp(prediction) if exponential else prediction)
    return float(np.sqrt(np.mean((latency - np.array(predictions)) ** 2)))


def main() -> None:
    rows = load_data()
    dense_rows = [row for row in rows if row["dense_fit"] == "true"]
    models = [row["model"] for row in dense_rows]
    quality = np.array([float(row["mmlu_pro"]) for row in dense_rows])
    latency = np.array([float(row["derived_latency_s"]) for row in dense_rows])
    design = np.column_stack((np.ones(len(quality)), quality))

    linear = np.linalg.lstsq(design, latency, rcond=None)[0]
    exponential = np.linalg.lstsq(design, np.log(latency), rcond=None)[0]
    linear_pred = design @ linear
    exponential_pred = np.exp(design @ exponential)

    linear_metrics = metrics(latency, linear_pred)
    exponential_metrics = metrics(latency, exponential_pred)
    linear_metrics["loo_rmse_seconds"] = loo_rmse(quality, latency, False)
    exponential_metrics["loo_rmse_seconds"] = loo_rmse(quality, latency, True)
    exponential_metrics["r_squared_log_latency"] = float(
        1
        - np.sum((np.log(latency) - design @ exponential) ** 2)
        / np.sum((np.log(latency) - np.log(latency).mean()) ** 2)
    )

    all_quality = np.array([float(row["mmlu_pro"]) for row in rows])
    all_latency = np.array([float(row["derived_latency_s"]) for row in rows])
    all_design = np.column_stack((np.ones(len(all_quality)), all_quality))
    all_linear = np.linalg.lstsq(all_design, all_latency, rcond=None)[0]
    all_exponential = np.linalg.lstsq(
        all_design, np.log(all_latency), rcond=None
    )[0]

    result = {
        "dense_only": {
            "linear": {
            "equation": f"latency = {linear[0]:.6f} + {linear[1]:.6f} * quality",
            **linear_metrics,
            },
            "exponential": {
                "equation": (
                    f"latency = {np.exp(exponential[0]):.6f} * "
                    f"exp({exponential[1]:.6f} * quality)"
                ),
                "latency_doubles_every_mmlu_pro_points": float(
                    np.log(2) / exponential[1]
                ),
                **exponential_metrics,
            },
        },
        "naive_all_models_sensitivity": {
            "warning": "Pools 1-GPU dense and 8-GPU MoE observations; descriptive only.",
            "linear": metrics(all_latency, all_design @ all_linear),
            "exponential": metrics(
                all_latency, np.exp(all_design @ all_exponential)
            ),
        },
    }
    (HERE / "fit_results.json").write_text(json.dumps(result, indent=2) + "\n")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#364152",
            "axes.labelcolor": "#1f2937",
            "xtick.color": "#4b5563",
            "ytick.color": "#4b5563",
        }
    )
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    x_grid = np.linspace(22, 68, 400)
    exp_grid = np.exp(exponential[0] + exponential[1] * x_grid)
    lin_grid = linear[0] + linear[1] * x_grid
    ax.plot(
        x_grid,
        exp_grid,
        color="#075985",
        linewidth=2.8,
        label=f"Exponential fit  ·  raw-latency R² = {exponential_metrics['r_squared_raw_latency']:.2f}",
    )
    nonnegative = lin_grid >= 0
    ax.plot(
        x_grid[nonnegative],
        lin_grid[nonnegative],
        color="#9ca3af",
        linewidth=2.2,
        linestyle="--",
        label=f"Linear fit  ·  raw-latency R² = {linear_metrics['r_squared_raw_latency']:.2f}",
    )
    ax.scatter(
        quality,
        latency,
        s=76,
        color="#0f766e",
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
        label="Official Qwen3 observations",
    )

    moe_rows = [row for row in rows if row["architecture"] == "MoE"]
    moe_quality = np.array([float(row["mmlu_pro"]) for row in moe_rows])
    moe_latency = np.array([float(row["derived_latency_s"]) for row in moe_rows])
    ax.scatter(
        moe_quality,
        moe_latency,
        s=115,
        marker="D",
        color="#b45309",
        edgecolor="white",
        linewidth=1.2,
        zorder=4,
        label="Larger MoE observation · excluded from dense fit",
    )

    offsets = [(7, 9), (7, 9), (-75, 10), (-72, 12), (-90, -22)]
    for model, x_value, y_value, offset in zip(models, quality, latency, offsets):
        ax.annotate(
            model,
            (x_value, y_value),
            xytext=offset,
            textcoords="offset points",
            fontsize=9.5,
            color="#1f2937",
        )

    for row, x_value, y_value in zip(moe_rows, moe_quality, moe_latency):
        ax.annotate(
            f"{row['model']}\n8× H20 · 22B active",
            (x_value, y_value),
            xytext=(-140, -5),
            textcoords="offset points",
            fontsize=9.5,
            color="#92400e",
        )

    ax.set_xlim(22, 71)
    ax.set_ylim(0, 110)
    ax.set_xlabel("Quality: MMLU-Pro score (higher is better)", fontsize=11)
    ax.set_ylabel("Latency for 1 input token + 2,048 generated tokens (seconds)", fontsize=11)
    ax.grid(True, color="#d1d5db", linewidth=0.8, alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)

    fig.suptitle(
        "The larger Qwen3 MoE point breaks the dense-only latency curve",
        x=0.08,
        y=0.97,
        ha="left",
        fontsize=18,
        fontweight="bold",
        color="#111827",
    )
    ax.set_title(
        "Dense models look exponential; 235B-A22B is faster than 32B because it activates 22B parameters across 8 GPUs.",
        loc="left",
        fontsize=10.5,
        color="#4b5563",
        pad=15,
    )
    fig.text(
        0.08,
        0.02,
        "Sources: Qwen3 Technical Report (MMLU-Pro, base models) and Qwen official speed benchmark "
        "(SGLang, BF16, batch 1, 1-token input, 2,048-token generation, NVIDIA H20).",
        fontsize=8.4,
        color="#6b7280",
    )
    fig.tight_layout(rect=(0.06, 0.07, 0.98, 0.92))
    fig.savefig(HERE / "latency_vs_quality.png", facecolor="white")
    fig.savefig(HERE / "latency_vs_quality.svg", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
