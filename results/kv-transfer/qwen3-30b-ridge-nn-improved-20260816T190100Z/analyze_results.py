#!/usr/bin/env python3
"""Summarize and plot the completed 30B ridge plus residual-NN campaign."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def load(path: Path):
    return json.loads(path.read_text())


def rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def paired(path: Path) -> dict:
    samples = load(path)
    deltas = np.array([x["residual_kl32"] - x["ridge_kl32"] for x in samples], dtype=float)
    residual = np.array([x["residual_kl32"] for x in samples], dtype=float)
    ridge = np.array([x["ridge_kl32"] for x in samples], dtype=float)
    se = float(deltas.std(ddof=1) / math.sqrt(len(deltas)))
    return {
        "n": len(deltas),
        "ridge_kl32": float(ridge.mean()),
        "residual_kl32": float(residual.mean()),
        "delta_kl32": float(deltas.mean()),
        "delta_se": se,
        "ci95": [float(deltas.mean() - 1.96 * se), float(deltas.mean() + 1.96 * se)],
        "better": int((deltas < 0).sum()),
        "worse": int((deltas > 0).sum()),
        "ties": int((deltas == 0).sum()),
        "deltas": deltas.tolist(),
    }


def pooled(parts: list[dict]) -> dict:
    deltas = np.concatenate([np.asarray(x["deltas"]) for x in parts])
    se = float(deltas.std(ddof=1) / math.sqrt(len(deltas)))
    ridge_total = sum(x["ridge_kl32"] * x["n"] for x in parts)
    residual_total = sum(x["residual_kl32"] * x["n"] for x in parts)
    return {
        "n": len(deltas),
        "ridge_kl32": ridge_total / len(deltas),
        "residual_kl32": residual_total / len(deltas),
        "delta_kl32": float(deltas.mean()),
        "delta_se": se,
        "ci95": [float(deltas.mean() - 1.96 * se), float(deltas.mean() + 1.96 * se)],
        "better": int((deltas < 0).sum()),
        "worse": int((deltas > 0).sum()),
        "ties": int((deltas == 0).sum()),
    }


def without_deltas(value: dict) -> dict:
    return {k: v for k, v in value.items() if k != "deltas"}


def main() -> None:
    grid = load(ROOT / "grid_selection.json")
    candidates = grid["candidates"]
    by_name = {x["name"]: x for x in candidates}
    ranks = [8, 12, 16]
    lrs = [3e-5, 1e-4, 3e-4]
    matrix = np.array(
        [[by_name[f"r{rank}-lr{lr:.0e}".replace("e-0", "e-")]["validation_kl32"] for lr in lrs] for rank in ranks]
    )

    trajectory_names = ["r8-lr3e-4", "r12-lr3e-4", "r12-lr1e-4-no-kv"]
    trajectories = {}
    for name in trajectory_names:
        vals = [x for x in rows(ROOT / "grid" / name / "metrics.jsonl") if x.get("split") == "val"]
        trajectories[name] = vals

    scale_names = ["legacy-r8", "new-r8-lr3e-4-raw", "new-r12-lr3e-4-raw"]
    scale_curves = {}
    for name in scale_names:
        data = load(ROOT / "scale-evals" / name / "validation_scale_sweep.json")
        scale_curves[name] = sorted(data, key=lambda x: float(x["residual_scale"]))

    scale1_0 = paired(ROOT / "final-comparable-offset0" / "final_samples.json")
    scale1_28 = paired(ROOT / "final-replication-offset28" / "final_samples.json")
    dev0 = paired(ROOT / "conservative-scale-followup" / "development-offset0" / "final_samples.json")
    dev28 = paired(ROOT / "conservative-scale-followup" / "development-offset28" / "final_samples.json")
    acc56 = paired(ROOT / "conservative-scale-followup" / "acceptance-offset56" / "final_samples.json")
    acc84 = paired(ROOT / "conservative-scale-followup" / "acceptance-offset84" / "final_samples.json")
    pooled_dev = pooled([dev0, dev28])
    pooled_acc = pooled([acc56, acc84])

    validation_scale1 = load(ROOT / "scale-evals" / "new-r8-lr3e-4-raw" / "selection_summary.json")
    scale05_row = next(x for x in scale_curves["new-r8-lr3e-4-raw"] if x["residual_scale"] == 0.5)
    summary = {
        "model": {
            "source": "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "target": "Qwen/Qwen3-30B-A3B-Thinking-2507",
            "base": "static ridge",
            "residual_kind": "linear low-rank key/value delta",
            "rank": 8,
            "parameters": 786432,
            "learning_rate": 3e-4,
            "schedule": "12-step warmup then cosine to 3e-5",
            "kv_warmup_steps": 12,
            "batch_size": 4,
            "selected_step": 80,
            "conservative_scale": 0.5,
        },
        "validation_mean_optimal_scale1": {
            k: validation_scale1[k]
            for k in [
                "validation_ridge_kl32",
                "validation_kl32",
                "validation_delta_kl32",
                "validation_delta_kl32_se",
                "residual_better_samples",
                "ridge_better_samples",
                "ties",
            ]
        },
        "validation_conservative_scale05": {
            k: scale05_row[k]
            for k in [
                "validation_ridge_kl32",
                "validation_kl32",
                "validation_delta_kl32",
                "validation_delta_kl32_se",
                "residual_better_samples",
                "ridge_better_samples",
                "ties",
            ]
        },
        "scale1_original_finals": {"offset0": without_deltas(scale1_0), "offset28": without_deltas(scale1_28)},
        "scale05_development": {
            "offset0": without_deltas(dev0),
            "offset28": without_deltas(dev28),
            "pooled": pooled_dev,
        },
        "scale05_fresh_acceptance": {
            "offset56": without_deltas(acc56),
            "offset84": without_deltas(acc84),
            "pooled": pooled_acc,
            "predeclared_both_offsets_pass": acc56["delta_kl32"] < 0 and acc84["delta_kl32"] < 0,
        },
        "conclusion": "Static ridge remains the reliable winner; the residual improves pooled fresh KL32 but misses the predeclared both-offset gate and its paired 95% CI crosses zero.",
    }
    (ROOT / "results-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle("Qwen3-30B sibling KV transfer: improved ridge + rollout-NN campaign", fontsize=20, weight="bold")

    ax = axes[0, 0]
    image = ax.imshow(matrix, cmap="viridis_r", aspect="auto")
    for i in range(len(ranks)):
        for j in range(len(lrs)):
            ax.text(j, i, f"{matrix[i,j]:.5f}", ha="center", va="center", color="white" if matrix[i,j] > 0.01125 else "black", weight="bold")
    ax.set_xticks(range(len(lrs)), ["3e-5", "1e-4", "3e-4"])
    ax.set_yticks(range(len(ranks)), ranks)
    ax.set_xlabel("Peak learning rate")
    ax.set_ylabel("Residual rank")
    ax.set_title("A. Best frozen validation KL32 across steps")
    fig.colorbar(image, ax=ax, fraction=0.046, label="KL32 ↓")

    ax = axes[0, 1]
    labels = {"r8-lr3e-4": "rank 8, LR 3e-4", "r12-lr3e-4": "rank 12, LR 3e-4", "r12-lr1e-4-no-kv": "rank 12, LR 1e-4, no KV warmup"}
    for name, vals in trajectories.items():
        ax.plot([x["step"] for x in vals], [x["kl32"] for x in vals], marker="o", linewidth=2.5, label=labels[name])
    ax.axhline(0.011771678924560547, color="black", linestyle="--", label="static ridge validation")
    ax.set_xlabel("Optimizer step, matched checkpoints")
    ax.set_ylabel("Validation KL32 ↓")
    ax.set_title("B. Strongest trajectories")
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    scale_labels = {"legacy-r8": "old rank 8", "new-r8-lr3e-4-raw": "new rank 8", "new-r12-lr3e-4-raw": "new rank 12"}
    for name, vals in scale_curves.items():
        ax.plot([x["residual_scale"] for x in vals], [x["validation_kl32"] for x in vals], marker="o", linewidth=2.5, label=scale_labels[name])
    ax.axhline(0.011771678924560547, color="black", linestyle="--", label="static ridge")
    ax.scatter([0.5], [scale05_row["validation_kl32"]], s=180, marker="*", color="#16a34a", edgecolor="black", zorder=5, label="conservative selection")
    ax.set_xlabel("Residual multiplier α")
    ax.set_ylabel("Validation KL32 ↓")
    ax.set_title("C. Posthoc shrinkage on the same frozen validation set")
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    points = [scale1_0, scale1_28, dev0, dev28, acc56, acc84, pooled_acc]
    names = ["α1\noff0", "α1\noff28", "α.5\noff0", "α.5\noff28", "α.5\noff56*", "α.5\noff84*", "α.5\nfresh pooled"]
    means = [x["delta_kl32"] for x in points]
    errors = [1.96 * x["delta_se"] for x in points]
    colors = ["#7c3aed", "#7c3aed", "#64748b", "#64748b", "#2563eb", "#2563eb", "#16a34a"]
    ax.errorbar(range(len(points)), means, yerr=errors, fmt="none", ecolor="black", capsize=5, linewidth=1.5)
    ax.scatter(range(len(points)), means, c=colors, s=75, zorder=3)
    ax.axhline(0, color="black", linewidth=1.2)
    ax.set_xticks(range(len(points)), names)
    ax.set_ylabel("Residual minus ridge KL32 ↓")
    ax.set_title("D. Paired final deltas, 95% CI (* untouched acceptance)")
    ax.text(0.02, 0.04, "Negative favors NN. Fresh pooled improves, but CI crosses zero and offset84 misses the both-offset gate.", transform=ax.transAxes, fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(ROOT / "results-graphs.png", dpi=180, bbox_inches="tight")
    fig.savefig(ROOT / "results-graphs.pdf", bbox_inches="tight")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
