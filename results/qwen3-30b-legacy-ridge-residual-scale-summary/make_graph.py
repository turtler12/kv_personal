#!/usr/bin/env python3
"""Plot verified legacy 30B ridge + rollout-residual results.

Panel A is the historical frozen n=28 final set and supplies the direct no-map
baseline. Panels B-D are the later frozen n=32 scale-selection set. Results are
never compared across those two sets.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
N_SELECTION = 32
RIDGE_SELECTION = 0.011771678924560547

HISTORICAL_N28 = [
    {
        "variant": "Direct\n(no map)",
        "key": "direct",
        "kl32": 0.020144871303013394,
        "se": 0.0031610472743347565,
    },
    {
        "variant": "Static\nridge",
        "key": "ridge",
        "kl32": 0.017956324986049106,
        "se": 0.0021701103196945116,
    },
    {
        "variant": "Ridge + r8\nraw scale α=1",
        "key": "ridge_plus_r8_raw",
        "kl32": 0.01833343505859375,
        "se": 0.0021504675970862833,
    },
]

ROWS = [
    {
        "label": "rank 4\nα=0.25, step 40",
        "rank": 4,
        "step": 40,
        "scale": 0.25,
        "kl32": 0.011522769927978516,
        "delta": -0.00024890899658203125,
        "delta_se": 0.00018373049111843222,
        "wins": 20,
        "losses": 12,
        "ties": 0,
    },
    {
        "label": "rank 8\nα=0.25, step 70",
        "rank": 8,
        "step": 70,
        "scale": 0.25,
        "kl32": 0.01120758056640625,
        "delta": -0.0005640983581542969,
        "delta_se": 0.00017424048694155767,
        "wins": 23,
        "losses": 9,
        "ties": 0,
    },
    {
        "label": "rank 16\nα=0.125, step 40",
        "rank": 16,
        "step": 40,
        "scale": 0.125,
        "kl32": 0.011456012725830078,
        "delta": -0.00031566619873046875,
        "delta_se": 0.0001451954055268021,
        "wins": 22,
        "losses": 9,
        "ties": 1,
    },
]

for row in ROWS:
    row["ci95_low"] = row["delta"] - 1.96 * row["delta_se"]
    row["ci95_high"] = row["delta"] + 1.96 * row["delta_se"]
    row["reduction_percent"] = -100.0 * row["delta"] / RIDGE_SELECTION
    row["significant_95"] = row["ci95_high"] < 0

with (HERE / "data.csv").open("w", newline="") as f:
    fields = [
        "rank", "step", "scale", "kl32", "delta", "delta_se",
        "ci95_low", "ci95_high", "reduction_percent", "wins", "losses",
        "ties", "significant_95",
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for row in ROWS:
        writer.writerow({field: row[field] for field in fields})

with (HERE / "historical_final_n28.csv").open("w", newline="") as f:
    fields = ["key", "kl32", "se"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for row in HISTORICAL_N28:
        writer.writerow({field: row[field] for field in fields})

payload = {
    "experiment": "Qwen3-30B-A3B-Instruct-2507 to Qwen3-30B-A3B-Thinking-2507",
    "historical_final_n28": {
        "samples": 28,
        "note": "Matched frozen final set used only in panel A.",
        "rows": [{k: v for k, v in row.items() if k != "variant"} for row in HISTORICAL_N28],
    },
    "scale_selection_n32": {
        "base_mode": "ridge",
        "validation_samples": N_SELECTION,
        "ridge_kl32": RIDGE_SELECTION,
        "selection_note": "Residual scale selected and reported on the same frozen validation split; independent final test still required.",
        "confidence_interval": "delta +/- 1.96 * paired standard error; not multiple-comparison adjusted",
        "rows": [{k: v for k, v in row.items() if k != "label"} for row in ROWS],
    },
    "cross_panel_warning": "Panel A (n=28 final) and panels B-D (n=32 validation) use different frozen samples; do not compare their absolute heights.",
    "selected_rank8_training": {
        "architecture": {"kind": "linear low-rank residual", "layers": 48, "kv_heads": 4, "head_dim": 128, "rank": 8, "trainable_parameters": 786432},
        "base_mode": "frozen ridge k=1",
        "train_samples": 32,
        "validation_samples": 4,
        "sequence_length": 256,
        "rollout_steps": 32,
        "optimizer": "AdamW",
        "batch_size": 1,
        "weight_decay": 0.0,
        "steps": 80,
        "learning_rate": "3e-4 for steps 1-40, then 1e-4 for steps 41-80",
        "lr_schedule": "manual staged constant",
        "warmup_steps": 0,
        "kv_warmup_steps": 0,
        "eval_every": 5,
        "save_every": 5,
        "dtype": "bfloat16 models; float32 residual parameters",
        "source_device": "cuda:0",
        "target_device": "cuda:1",
        "selected_checkpoint_step": 70,
        "training_residual_scale": 1.0,
        "posthoc_selected_scale": 0.25,
    },
}
(HERE / "data.json").write_text(json.dumps(payload, indent=2) + "\n")

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["svg.hashsalt"] = "qwen3-30b-legacy-ridge-residual-scale-summary-v3"
METHOD_COLORS = {
    "direct": "#64748b",
    "ridge": "#475569",
    "rank4": "#60a5fa",
    "rank8": "#16a34a",
    "rank16": "#a855f7",
}
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.suptitle(
    "Qwen3-30B-A3B Instruct → Thinking: direct, ridge, and residual NN",
    fontsize=22,
    fontweight="bold",
    y=0.99,
)
fig.text(
    0.5,
    0.955,
    "Panel A is a matched n=28 final set · Panels B-D are a separate matched n=32 scale-selection set",
    ha="center",
    fontsize=12.5,
    color="#4b5563",
)

# A. Direct context on a matched historical final set.
ax = axes[0, 0]
values = np.array([r["kl32"] for r in HISTORICAL_N28])
ses = np.array([r["se"] for r in HISTORICAL_N28])
colors = [METHOD_COLORS["direct"], METHOD_COLORS["ridge"], METHOD_COLORS["rank8"]]
bars = ax.bar(
    np.arange(3), values, yerr=ses, capsize=5, color=colors,
    edgecolor="white", linewidth=1.2,
)
ax.set_title("A. Direct baseline on matched final set (n=28)", fontsize=15, fontweight="bold")
ax.set_ylabel("Mean KL32 ± SE ↓", fontsize=12)
ax.set_xticks(np.arange(3), [r["variant"] for r in HISTORICAL_N28], fontsize=10)
ax.set_ylim(0, 0.025)
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, value + 0.00035, f"{value:.6f}", ha="center", fontsize=10)
ax.text(
    0.02, 0.97,
    "Static ridge: 10.86% below direct\nRaw r8: 2.10% above ridge",
    transform=ax.transAxes, va="top", fontsize=11, fontweight="bold", color="#166534",
)

# B. Scale-selected validation KL32.
ax = axes[0, 1]
labels = ["Ridge\nonly"] + [r["label"] for r in ROWS]
values = [RIDGE_SELECTION] + [r["kl32"] for r in ROWS]
colors = [
    METHOD_COLORS["ridge"],
    METHOD_COLORS["rank4"],
    METHOD_COLORS["rank8"],
    METHOD_COLORS["rank16"],
]
bars = ax.bar(range(len(values)), values, color=colors, edgecolor="white", linewidth=1.2)
ax.set_title("B. Scale-selected validation KL32 (n=32)", fontsize=15, fontweight="bold")
ax.set_ylabel("Validation KL32 ↓\n(axis truncated to show differences)", fontsize=12)
ax.set_xticks(range(len(labels)), labels, fontsize=9)
ax.set_ylim(0.0108, 0.01205)
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, value + 0.000025, f"{value:.6f}", ha="center", fontsize=9)
ax.annotate(
    "BEST\n4.79% below ridge",
    xy=(2, ROWS[1]["kl32"]), xytext=(2.42, 0.01092),
    arrowprops={"arrowstyle": "->", "color": "#15803d", "lw": 1.8},
    color="#15803d", fontsize=11, fontweight="bold", ha="center",
)

# C. Paired deltas and uncertainty, same n=32 set as B.
ax = axes[1, 0]
y = np.arange(len(ROWS))
deltas = np.array([r["delta"] for r in ROWS])
errors = 1.96 * np.array([r["delta_se"] for r in ROWS])
ax.axvline(0, color="#111827", linewidth=1.5)
ax.axvspan(-0.0010, 0, color="#dcfce7", alpha=0.55)
ax.errorbar(deltas, y, xerr=errors, fmt="o", markersize=10, color="#334155", ecolor="#334155", elinewidth=2.2, capsize=5)
ax.scatter([ROWS[1]["delta"]], [1], s=150, color="#16a34a", zorder=4)
ax.set_yticks(y, [f"rank {r['rank']} (α={r['scale']:g})" for r in ROWS], fontsize=10)
ax.set_ylim(2.6, -0.6)
ax.set_xlim(-0.0010, 0.00025)
ax.set_xlabel("Paired ΔKL32: residual − ridge  ← improvement", fontsize=11)
ax.set_title("C. Improvement with paired 95% CI (n=32)", fontsize=15, fontweight="bold")
for yi, row in enumerate(ROWS):
    status = "CI < 0" if row["significant_95"] else "CI crosses 0"
    color = "#15803d" if row["significant_95"] else "#b45309"
    ax.text(-0.00097, yi + 0.24, f"{row['reduction_percent']:.2f}% reduction · {status}", color=color, fontsize=9.5, fontweight="bold")

# D. Per-sample wins, same n=32 set as B-C.
ax = axes[1, 1]
rank_labels = [f"rank {r['rank']}\nα={r['scale']:g}" for r in ROWS]
wins = np.array([r["wins"] for r in ROWS])
losses = np.array([r["losses"] for r in ROWS])
ties = np.array([r["ties"] for r in ROWS])
x = np.arange(len(ROWS))
ax.bar(x, wins, color="#16a34a", label="Residual better")
ax.bar(x, losses, bottom=wins, color="#ef4444", label="Ridge better")
ax.bar(x, ties, bottom=wins + losses, color="#f59e0b", label="Tie")
ax.set_xticks(x, rank_labels, fontsize=10)
ax.set_ylim(0, N_SELECTION + 3)
ax.set_ylabel("Validation samples", fontsize=12)
ax.set_title("D. Who wins sample by sample? (n=32)", fontsize=15, fontweight="bold")
for i, row in enumerate(ROWS):
    ax.text(i, row["wins"] / 2, str(row["wins"]), ha="center", va="center", color="white", fontsize=13, fontweight="bold")
    ax.text(i, row["wins"] + row["losses"] / 2, str(row["losses"]), ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    if row["ties"]:
        ax.text(i, N_SELECTION - row["ties"] / 2, str(row["ties"]), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
ax.legend(loc="upper left", frameon=True, fontsize=9)

fig.text(
    0.5,
    0.012,
    "Important: do not compare absolute bar heights across A and B. They use different frozen sample sets. "
    "The key finding is within-set: ridge beats direct on A; scaled rank 8 beats ridge on B-D.",
    ha="center", fontsize=11, color="#374151",
)
fig.tight_layout(rect=[0, 0.045, 1, 0.94], h_pad=3.2, w_pad=2.5)
fig.savefig(HERE / "legacy-ridge-residual-scale-results.png", dpi=220, bbox_inches="tight")
fig.savefig(HERE / "legacy-ridge-residual-scale-results.svg", bbox_inches="tight", metadata={"Date": None})
print(HERE / "legacy-ridge-residual-scale-results.png")
