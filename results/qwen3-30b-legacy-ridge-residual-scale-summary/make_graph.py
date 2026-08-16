#!/usr/bin/env python3
"""Plot verified legacy 30B ridge + rollout residual scale-selection results.

The three candidates share the same frozen 32-sample validation split and ridge
baseline. Each residual result is reported at the scale selected on that split,
so this figure is a validation/selection result, not an independent final test.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RIDGE = 0.011771678924560547
N = 32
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
    row["reduction_percent"] = -100.0 * row["delta"] / RIDGE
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

payload = {
    "experiment": "Qwen3-30B-A3B-Instruct-2507 to Qwen3-30B-A3B-Thinking-2507",
    "base_mode": "ridge",
    "validation_samples": N,
    "ridge_kl32": RIDGE,
    "selection_note": "Residual scale selected and reported on the same frozen validation split; independent final test still required.",
    "confidence_interval": "delta +/- 1.96 * paired standard error; not multiple-comparison adjusted",
    "rows": [{k: v for k, v in row.items() if k != "label"} for row in ROWS],
}
(HERE / "data.json").write_text(json.dumps(payload, indent=2) + "\n")

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["svg.hashsalt"] = "qwen3-30b-legacy-ridge-residual-scale-summary"
fig, axes = plt.subplots(1, 3, figsize=(20, 6.5), gridspec_kw={"width_ratios": [1.05, 1.2, 1.2]})
fig.suptitle(
    "Qwen3-30B-A3B Instruct → Thinking: when does the residual NN help ridge?",
    fontsize=22,
    fontweight="bold",
    y=1.02,
)
fig.text(
    0.5,
    0.965,
    "Frozen n=32 scale-selection set · lower KL32 is better · paired uncertainty",
    ha="center",
    fontsize=12.5,
    color="#4b5563",
)

# A. Absolute KL32.
ax = axes[0]
labels = ["Ridge\nonly"] + [r["label"] for r in ROWS]
values = [RIDGE] + [r["kl32"] for r in ROWS]
colors = ["#64748b", "#60a5fa", "#16a34a", "#a855f7"]
bars = ax.bar(range(len(values)), values, color=colors, edgecolor="white", linewidth=1.2)
ax.set_title("A. Best selected KL32", fontsize=16, fontweight="bold")
ax.set_ylabel("Validation KL32 ↓\n(axis truncated to show differences)", fontsize=13)
ax.set_xticks(range(len(labels)), labels, fontsize=10)
ax.set_ylim(0.0108, 0.01205)
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, value + 0.000025, f"{value:.6f}", ha="center", va="bottom", fontsize=10)
ax.annotate(
    "BEST\n4.79% below ridge",
    xy=(2, ROWS[1]["kl32"]),
    xytext=(2.35, 0.01092),
    arrowprops={"arrowstyle": "->", "color": "#15803d", "lw": 1.8},
    color="#15803d",
    fontsize=12,
    fontweight="bold",
    ha="center",
)

# B. Paired deltas and uncertainty.
ax = axes[1]
y = np.arange(len(ROWS))
deltas = np.array([r["delta"] for r in ROWS])
errors = 1.96 * np.array([r["delta_se"] for r in ROWS])
ax.axvline(0, color="#111827", linewidth=1.5)
ax.axvspan(-0.0010, 0, color="#dcfce7", alpha=0.55)
ax.errorbar(
    deltas,
    y,
    xerr=errors,
    fmt="o",
    markersize=10,
    color="#334155",
    ecolor="#334155",
    elinewidth=2.2,
    capsize=5,
)
ax.scatter([ROWS[1]["delta"]], [1], s=150, color="#16a34a", zorder=4)
ax.set_yticks(y, [f"rank {r['rank']} (α={r['scale']:g})" for r in ROWS], fontsize=11)
ax.set_ylim(2.6, -0.6)
ax.set_xlim(-0.0010, 0.00025)
ax.set_xlabel("Paired ΔKL32: residual − ridge  ← improvement", fontsize=12)
ax.set_title("B. Improvement with paired 95% CI", fontsize=16, fontweight="bold")
for yi, row in enumerate(ROWS):
    status = "CI < 0" if row["significant_95"] else "CI crosses 0"
    color = "#15803d" if row["significant_95"] else "#b45309"
    ax.text(-0.00097, yi + 0.24, f"{row['reduction_percent']:.2f}% reduction · {status}", color=color, fontsize=10, fontweight="bold")

# C. Per-sample win/loss counts.
ax = axes[2]
rank_labels = [f"rank {r['rank']}\nα={r['scale']:g}" for r in ROWS]
wins = np.array([r["wins"] for r in ROWS])
losses = np.array([r["losses"] for r in ROWS])
ties = np.array([r["ties"] for r in ROWS])
x = np.arange(len(ROWS))
ax.bar(x, wins, color="#16a34a", label="Residual better")
ax.bar(x, losses, bottom=wins, color="#ef4444", label="Ridge better")
ax.bar(x, ties, bottom=wins + losses, color="#f59e0b", label="Tie")
ax.set_xticks(x, rank_labels, fontsize=11)
ax.set_ylim(0, N + 3)
ax.set_ylabel("Validation samples", fontsize=13)
ax.set_title("C. Who wins sample by sample?", fontsize=16, fontweight="bold")
for i, row in enumerate(ROWS):
    ax.text(i, row["wins"] / 2, str(row["wins"]), ha="center", va="center", color="white", fontsize=14, fontweight="bold")
    ax.text(i, row["wins"] + row["losses"] / 2, str(row["losses"]), ha="center", va="center", color="white", fontsize=12, fontweight="bold")
    if row["ties"]:
        ax.text(i, N - row["ties"] / 2, str(row["ties"]), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
ax.legend(loc="upper left", frameon=True, fontsize=10)

fig.text(
    0.5,
    0.005,
    "Key result: rank 8 beats both rank 4 and rank 16. All selected corrections are strongly shrunk (α ≤ 0.25). "
    "Caution: α was selected on these same 32 samples, so confirm on an untouched final set.",
    ha="center",
    fontsize=11.5,
    color="#374151",
)
fig.tight_layout(rect=[0, 0.045, 1, 0.94])
fig.savefig(HERE / "legacy-ridge-residual-scale-results.png", dpi=220, bbox_inches="tight")
fig.savefig(
    HERE / "legacy-ridge-residual-scale-results.svg",
    bbox_inches="tight",
    metadata={"Date": None},
)
print(HERE / "legacy-ridge-residual-scale-results.png")
