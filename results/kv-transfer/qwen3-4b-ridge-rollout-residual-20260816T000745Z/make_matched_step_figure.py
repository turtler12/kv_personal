#!/usr/bin/env python3
"""Plot matched-step Qwen3-4B ridge rollout-residual validation curves."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUNS = {
    "rank8-lr1e-3": ROOT / "rank8-lr1e-3",
    "rank8-lr3e-4": ROOT / "rank8-lr3e-4",
    "rank16-lr3e-4": ROOT / "rank16-lr3e-4",
}


def validation_curve(run: Path) -> dict[int, float]:
    rows = [
        json.loads(line)
        for line in (run / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return {
        int(row["step"]): float(row["kl32"])
        for row in rows
        if row.get("split") == "val"
    }


manifests = {
    name: json.loads((run / "sample_manifest.json").read_text())
    for name, run in RUNS.items()
}
reference = manifests["rank8-lr1e-3"]
for name, manifest in manifests.items():
    assert manifest["train"] == reference["train"], f"train samples differ: {name}"
    assert manifest["validation"] == reference["validation"], (
        f"validation samples differ: {name}"
    )
assert len(reference["train"]) == 32
assert len(reference["validation"]) == 4

curves = {name: validation_curve(run) for name, run in RUNS.items()}
common_steps = [10, 20, 30, 40]
assert all(list(curves[name])[:4] == common_steps for name in curves)
assert list(curves["rank8-lr3e-4"]) == list(range(10, 81, 10))

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["svg.hashsalt"] = "qwen3-4b-ridge-rollout-matched-step-v1"
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
fig.suptitle(
    "Qwen3-4B Instruct → Thinking: ridge + rollout-NN validation",
    fontsize=16,
    fontweight="bold",
)

# A. Isolate rank while holding LR and checkpoints fixed.
ax = axes[0]
for name, label, color in [
    ("rank8-lr3e-4", "rank 8", "#16a34a"),
    ("rank16-lr3e-4", "rank 16", "#9333ea"),
]:
    points = curves[name]
    ax.plot(
        common_steps,
        [points[step] for step in common_steps],
        marker="o",
        linewidth=2.2,
        label=label,
        color=color,
    )
ax.set_title("A. Rank comparison at fixed LR 3e-4")
ax.set_xlabel("Training step (matched checkpoints)")
ax.set_ylabel("Validation KL32 ↓")
ax.set_xticks(common_steps)
ax.legend(frameon=True)
ax.text(
    0.03,
    0.04,
    "Same 32 train + 4 validation sequences",
    transform=ax.transAxes,
    fontsize=9,
)

# B. Isolate LR while holding rank and common checkpoints fixed. The selected
# lower-LR arm continues after step 40 with a shared, documented anneal to 1e-4.
ax = axes[1]
for name, label, color in [
    ("rank8-lr1e-3", "rank 8, LR 1e-3", "#2563eb"),
    ("rank8-lr3e-4", "rank 8, LR 3e-4 → 1e-4", "#ea580c"),
]:
    points = curves[name]
    steps = list(points)
    ax.plot(
        steps,
        [points[step] for step in steps],
        marker="o",
        linewidth=2.2,
        label=label,
        color=color,
    )
ax.axvline(40, color="black", linestyle="--", linewidth=1, alpha=0.55)
ax.text(41.2, 0.0306, "lower-LR arm anneals\nto 1e-4", fontsize=9, va="top")
ax.set_title("B. Learning-rate comparison at fixed rank 8")
ax.set_xlabel("Training step")
ax.set_ylabel("Validation KL32 ↓")
ax.set_xticks(range(10, 81, 10))
ax.legend(frameon=True)
ax.text(
    0.03,
    0.04,
    "Matched through step 40; only the selected arm continues",
    transform=ax.transAxes,
    fontsize=9,
)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)

figure_dir = ROOT / "figures"
figure_dir.mkdir(exist_ok=True)
for suffix in ("png", "svg"):
    output = figure_dir / f"matched-step-validation.{suffix}"
    if suffix == "png":
        fig.savefig(output, dpi=220)
    else:
        fig.savefig(output, metadata={"Date": None})
print(figure_dir / "matched-step-validation.png")
