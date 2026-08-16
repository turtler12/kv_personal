#!/usr/bin/env python3
"""Render the verified Qwen3-30B rank/LR and final-transfer results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
SUMMARY = json.loads((HERE / "summary.json").read_text())
ORIGINAL_FINAL = json.loads(
    (HERE.parent / "sequential-final" / "final_summary.json").read_text()
)
SELECTED_FINAL = json.loads(
    (HERE / "best-nn-ridge" / "final-ridge-combo" / "final_summary.json").read_text()
)

COLORS = {
    "blue": "#2563eb",
    "orange": "#ea580c",
    "green": "#16a34a",
    "purple": "#9333ea",
    "gray": "#64748b",
    "red": "#dc2626",
}

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), constrained_layout=True)
fig.suptitle(
    "Qwen3-30B-A3B Instruct → Thinking: rollout-NN results",
    fontsize=16,
    fontweight="bold",
)

# A. Direct-base rank/LR validation sweep.
ax = axes[0]
candidates = SUMMARY["direct_rank_lr_candidates"]
for lr, color in [(3e-4, COLORS["blue"]), (1e-3, COLORS["orange"])]:
    rows = sorted(
        (row for row in candidates if row["learning_rate"] == lr),
        key=lambda row: row["rank"],
    )
    ax.plot(
        [row["rank"] for row in rows],
        [row["validation_kl32"] for row in rows],
        marker="o",
        linewidth=2.2,
        markersize=7,
        label=f"LR {lr:g}",
        color=color,
    )
best = SUMMARY["selected_direct_nn"]
ax.scatter(
    best["rank"],
    best["validation_kl32"],
    marker="*",
    s=230,
    color=COLORS["green"],
    edgecolor="black",
    linewidth=0.8,
    zorder=5,
    label="Selected",
)
ax.annotate(
    f"best {best['validation_kl32']:.6f}\nr{best['rank']}, LR {best['learning_rate']:g}",
    (best["rank"], best["validation_kl32"]),
    xytext=(10, 12),
    textcoords="offset points",
    fontsize=9,
)
ax.set_title("A. Direct NN selection: best within 40 steps")
ax.set_xlabel("Residual NN rank")
ax.set_ylabel("Best validation KL32 ↓")
ax.set_xticks(SUMMARY["ranks"])
ax.legend(frameon=True)

# B. Ridge-base validation trajectories under one shared staged schedule.
# Every rank is evaluated on the same frozen validation set at the same steps,
# so vertical slices of this panel are apples-to-apples comparisons.
ax = axes[1]
ridge = sorted(
    SUMMARY["ridge_original_schedule_by_rank"], key=lambda row: row["rank"]
)
rank_colors = {
    2: "#64748b",
    4: "#2563eb",
    8: "#16a34a",
    16: "#9333ea",
    32: "#ea580c",
}
common_steps = None
for row in ridge:
    metrics_path = HERE.parent / row["path"] / "metrics.jsonl"
    metric_rows = [
        json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()
    ]
    validation = [point for point in metric_rows if point.get("split") == "val"]
    steps = [point["step"] for point in validation]
    if common_steps is None:
        common_steps = steps
    else:
        assert steps == common_steps, f"mismatched validation steps for rank {row['rank']}"
    ax.plot(
        [point["step"] for point in validation],
        [point["kl32"] for point in validation],
        marker="o",
        markersize=3.5,
        linewidth=1.7,
        color=rank_colors[row["rank"]],
        label=f"rank {row['rank']}",
    )
ax.axvline(40, color="black", linestyle="--", linewidth=1, alpha=0.55)
ax.text(
    40.8,
    0.0281,
    "shared LR change\n3e-4 → 1e-4",
    fontsize=8,
    va="top",
)
ax.set_ylim(0.0205, 0.0286)
ax.set_title("B. Ridge NN: matched-step validation curves")
ax.set_xlabel("Training step (same checkpoints for every rank)")
ax.set_ylabel("Validation KL32 ↓")
ax.set_xticks(range(5, 81, 5))
ax.legend(ncol=2, frameon=True, fontsize=8, loc="upper left")

# C. Frozen 28-sample final evaluation. Include the four original variants plus
# the newly selected rank-4 ridge combo.
ax = axes[2]
labels = [
    "Direct",
    "Static\nridge",
    "Direct +\nNN r8",
    "Ridge +\nNN r8",
    "Ridge +\nNN r4*",
]
means = [
    ORIGINAL_FINAL["direct_kl32"],
    ORIGINAL_FINAL["static_ridge_kl32"],
    ORIGINAL_FINAL["direct_nn_kl32"],
    ORIGINAL_FINAL["ridge_nn_kl32"],
    SELECTED_FINAL["residual_kl32"],
]
errors = [
    ORIGINAL_FINAL["direct_kl32_se"],
    ORIGINAL_FINAL["static_ridge_kl32_se"],
    ORIGINAL_FINAL["direct_nn_kl32_se"],
    ORIGINAL_FINAL["ridge_nn_kl32_se"],
    SELECTED_FINAL["residual_kl32_se"],
]
colors = [
    COLORS["gray"],
    COLORS["green"],
    COLORS["blue"],
    COLORS["purple"],
    COLORS["orange"],
]
bars = ax.bar(range(len(labels)), means, yerr=errors, capsize=4, color=colors)
for bar, value in zip(bars, means):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.00028,
        f"{value:.5f}",
        ha="center",
        va="bottom",
        fontsize=8,
        rotation=0,
    )
ax.set_ylim(0, 0.0245)
ax.set_xticks(range(len(labels)), labels)
ax.set_title("C. Frozen final set (n=28)")
ax.set_ylabel("Mean KL32 ± SE ↓")
ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}"))
paired = SUMMARY["ridge_combo_vs_static_ridge"]
ax.text(
    0.02,
    0.98,
    "Static ridge is best\n"
    f"r4 combo − ridge: {paired['mean_candidate_minus_reference']:+.5f}\n"
    f"paired 95% CI [{paired['ci95'][0]:+.5f}, {paired['ci95'][1]:+.5f}]",
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=9,
    fontweight="bold",
    color=COLORS["green"],
)
ax.text(
    0.02,
    0.03,
    "*r4 selected by direct-base validation, then retrained on ridge",
    transform=ax.transAxes,
    fontsize=8,
)

for axis in axes:
    axis.spines[["top", "right"]].set_visible(False)

for suffix in ("png", "svg"):
    fig.savefig(HERE / f"results-graphs.{suffix}", dpi=220 if suffix == "png" else None)
print(HERE / "results-graphs.png")
