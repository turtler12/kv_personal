#!/usr/bin/env python3
"""Render the Minitron-to-Llama screening sweep with controlled ablations."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent
CAMPAIGN = Path(__file__).resolve().parents[2]
SOURCE = (
    CAMPAIGN
    / "remote-snapshots"
    / "192.222.53.114"
    / "screen-selection.json"
)
COLORS = {"direct": "#3274A1", "ridge": "#E1812C"}
SELECTED = "#2CA02C"


def matches(row: dict, **conditions: object) -> bool:
    return all(row[key] == value for key, value in conditions.items())


def arm_label(row: dict) -> str:
    lr = f"{row['learning_rate']:.0e}"
    feature = row["feature_mode"]
    kind = "lin" if row["residual_kind"] == "linear" else "quad"
    return (
        f"{row['arm_id']}  {row['base_mode']} | lr={lr} | r={row['rank']} | "
        f"mse={row['kv_mse_warmup_steps']} | k={row['ridge_k']} | "
        f"{kind}/{feature} | step={row['selected_step']}"
    )


def load_rows() -> list[dict]:
    payload = json.loads(SOURCE.read_text())
    rows = payload["candidates"]
    assert len(rows) == 20, f"expected 20 arms, found {len(rows)}"
    assert len({row["arm_id"] for row in rows}) == 20
    assert rows[0]["arm_id"] == "s03"
    assert rows[0]["validation_kl32"] == min(row["validation_kl32"] for row in rows)
    return rows


def write_csv(rows: list[dict]) -> None:
    fields = [
        "arm_id",
        "base_mode",
        "ridge_k",
        "feature_mode",
        "residual_kind",
        "rank",
        "learning_rate",
        "kv_mse_warmup_steps",
        "selected_step",
        "validation_kl32",
        "validation_top1",
        "host",
        "gpu",
    ]
    with (OUT / "sweep_arms.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_ranked(rows: list[dict]) -> None:
    ordered = sorted(rows, key=lambda row: row["validation_kl32"])
    cap = 0.25
    fig, ax = plt.subplots(figsize=(15, 11))
    y = list(range(len(ordered)))
    widths = [min(row["validation_kl32"], cap) for row in ordered]
    colors = [SELECTED if row["arm_id"] == "s03" else COLORS[row["base_mode"]] for row in ordered]
    bars = ax.barh(y, widths, color=colors, edgecolor="white", linewidth=0.8)
    for bar, row in zip(bars, ordered):
        if row["kv_mse_warmup_steps"] == 0:
            bar.set_hatch("///")
        value = row["validation_kl32"]
        x = min(value, cap) + 0.003
        suffix = " →" if value > cap else ""
        ax.text(x, bar.get_y() + bar.get_height() / 2, f"{value:.4f}{suffix}", va="center", fontsize=9)
    ax.set_yticks(y, [arm_label(row) for row in ordered], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.285)
    ax.set_xlabel("Best screening validation KL32 ↓")
    ax.set_title("All 20 hyperparameter-screen arms ranked by validation KL32", weight="bold", fontsize=15)
    ax.text(
        0,
        -1.15,
        "Each arm is shown at its best screened checkpoint. Axis is clipped at 0.25; s20 is labeled with its true value.",
        fontsize=9,
        color="#555555",
    )
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=[
            Patch(facecolor=SELECTED, label="selected arm s03"),
            Patch(facecolor=COLORS["direct"], label="direct base"),
            Patch(facecolor=COLORS["ridge"], label="ridge base"),
            Patch(facecolor="white", edgecolor="#555555", hatch="///", label="no MSE warm-up"),
        ],
        loc="lower right",
        frameon=False,
    )
    save(fig, "sweep_all_arms")


def matched(rows: list[dict], **conditions: object) -> list[dict]:
    return sorted((row for row in rows if matches(row, **conditions)), key=lambda row: row["arm_id"])


def annotate(ax: plt.Axes, xs: list[float], subset: list[dict]) -> None:
    for x, row in zip(xs, subset):
        value = row["validation_kl32"]
        ax.annotate(
            f"{row['arm_id']}\n{value:.4f}",
            (x, value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )


def plot_ablations(rows: list[dict]) -> None:
    common = dict(
        feature_mode="base",
        residual_kind="linear",
        ridge_k=1,
        kv_mse_warmup_steps=20,
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Learning rate, holding rank and all other displayed factors fixed.
    ax = axes[0, 0]
    for base in ("direct", "ridge"):
        subset = sorted(
            matched(rows, base_mode=base, rank=8, **common),
            key=lambda row: row["learning_rate"],
        )
        assert len(subset) == 3
        xs = [row["learning_rate"] for row in subset]
        ys = [row["validation_kl32"] for row in subset]
        ax.plot(xs, ys, "o-", color=COLORS[base], linewidth=2, label=base)
        annotate(ax, xs, subset)
    ax.set_xscale("log")
    ax.set_xticks([1e-4, 3e-4, 1e-3], ["1e-4", "3e-4", "1e-3"])
    ax.set_title("Learning rate (rank 8)")
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Best validation KL32 ↓")
    ax.legend(frameon=False)

    # Rank, holding LR and all other displayed factors fixed.
    ax = axes[0, 1]
    for base in ("direct", "ridge"):
        subset = sorted(
            matched(rows, base_mode=base, learning_rate=3e-4, **common),
            key=lambda row: row["rank"],
        )
        expected = 2 if base == "direct" else 4
        assert len(subset) == expected
        xs = [row["rank"] for row in subset]
        ys = [row["validation_kl32"] for row in subset]
        ax.plot(xs, ys, "o-", color=COLORS[base], linewidth=2, label=base)
        annotate(ax, xs, subset)
    ax.set_xticks([4, 8, 16, 32])
    ax.set_title("Residual rank (LR 3e-4)")
    ax.set_xlabel("Rank")
    ax.set_ylabel("Best validation KL32 ↓")
    ax.legend(frameon=False)

    # Base, exactly matched at rank 8 and LR 3e-4.
    ax = axes[1, 0]
    subset = sorted(matched(rows, rank=8, learning_rate=3e-4, **common), key=lambda row: row["base_mode"])
    assert {row["arm_id"] for row in subset} == {"s02", "s08"}
    xs = list(range(len(subset)))
    bars = ax.bar(xs, [row["validation_kl32"] for row in subset], color=[COLORS[row["base_mode"]] for row in subset])
    ax.set_xticks(xs, [row["base_mode"] for row in subset])
    for bar, row in zip(bars, subset):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002, f"{row['arm_id']}\n{row['validation_kl32']:.4f}", ha="center", fontsize=9)
    ax.set_ylim(0, 0.205)
    ax.set_title("Base mapping (rank 8, LR 3e-4)")
    ax.set_ylabel("Best validation KL32 ↓")

    # MSE warm-up, exactly matched ridge arm.
    ax = axes[1, 1]
    mse_common = dict(base_mode="ridge", feature_mode="base", residual_kind="linear", ridge_k=1, rank=8, learning_rate=3e-4)
    subset = sorted(matched(rows, **mse_common), key=lambda row: row["kv_mse_warmup_steps"])
    assert {row["arm_id"] for row in subset} == {"s08", "s16"}
    xs = list(range(len(subset)))
    bars = ax.bar(xs, [row["validation_kl32"] for row in subset], color=["#C7C7C7", COLORS["ridge"]])
    ax.set_xticks(xs, [str(row["kv_mse_warmup_steps"]) for row in subset])
    for bar, row in zip(bars, subset):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002, f"{row['arm_id']}\n{row['validation_kl32']:.4f}", ha="center", fontsize=9)
    ax.set_ylim(0, 0.205)
    ax.set_title("KV-MSE warm-up (matched ridge arm)")
    ax.set_xlabel("Warm-up steps")
    ax.set_ylabel("Best validation KL32 ↓")

    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Controlled slices of the LR / rank / base / MSE sweep", fontsize=16, weight="bold")
    fig.text(
        0.5,
        0.015,
        "Lower is better. Each comparison changes only the panel variable; each point uses that arm's best screened checkpoint.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "sweep_controlled_ablations")


def plot_frontier(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    for row in rows:
        marker = "X" if row["kv_mse_warmup_steps"] == 0 else "o"
        color = SELECTED if row["arm_id"] == "s03" else COLORS[row["base_mode"]]
        ax.scatter(row["validation_kl32"], row["validation_top1"], color=color, marker=marker, s=75, edgecolor="white", linewidth=0.6)
        ax.annotate(row["arm_id"], (row["validation_kl32"], row["validation_top1"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Best validation KL32 ↓")
    ax.set_ylabel("Validation top-1 agreement ↑")
    ax.set_title("Screening quality frontier across all 20 arms", weight="bold", fontsize=14)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color=SELECTED, label="selected s03"),
            Line2D([], [], marker="o", linestyle="", color=COLORS["direct"], label="direct base"),
            Line2D([], [], marker="o", linestyle="", color=COLORS["ridge"], label="ridge base"),
            Line2D([], [], marker="X", linestyle="", color="#777777", label="no MSE warm-up"),
        ],
        frameon=False,
    )
    save(fig, "sweep_quality_frontier")


def main() -> None:
    rows = load_rows()
    write_csv(rows)
    plot_ranked(rows)
    plot_ablations(rows)
    plot_frontier(rows)
    print(f"rendered 3 sweep figures and {len(rows)}-row CSV in {OUT}")


if __name__ == "__main__":
    main()
