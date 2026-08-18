#!/usr/bin/env python3
from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
METRICS = HERE / "run" / "metrics.jsonl"
PROTOCOL = HERE / "protocol.json"
RESULT = HERE / "result.json"
RESULTS_MD = HERE / "RESULTS.md"
METADATA = HERE / "metadata.txt"
COMPLETE = HERE / "COMPLETE"
PNG = HERE / "trajectories.png"
SVG = HERE / "trajectories.svg"


def main() -> None:
    protocol = json.loads(PROTOCOL.read_text())
    rows = [json.loads(line) for line in METRICS.read_text().splitlines() if line]
    train = [row for row in rows if row.get("split") == "train"]
    validation = [row for row in rows if row.get("split") == "val"]
    if len(train) != 120 or [row["step"] for row in validation] != [20, 40, 60, 80, 100, 120]:
        raise RuntimeError("incomplete or unexpected metric trajectory")
    if any(row.get("objective") != "kv_mse" or row.get("kl32") is not None for row in train):
        raise RuntimeError("training trajectory is not pure KV-MSE")

    ridge = float(protocol["comparison"]["static_ridge_validation_kl32"])
    hybrid = float(protocol["comparison"]["prior_hybrid_rank8_lr3e4_best_validation_kl32"])
    best = min(validation, key=lambda row: (float(row["kl32"]), int(row["step"])))
    terminal = validation[-1]
    started_at = next(
        line.split("=", 1)[1]
        for line in METADATA.read_text().splitlines()
        if line.startswith("started_at_utc=")
    )
    started = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
    completed = datetime.fromtimestamp(COMPLETE.stat().st_mtime, tz=timezone.utc)
    runtime_seconds = (completed - started).total_seconds()
    epoch_windows = ((1, 32), (33, 64), (65, 96), (97, 120))
    epoch_means = []
    for start, end in epoch_windows:
        values = [float(row["kv_mse"]) for row in train if start <= int(row["step"]) <= end]
        epoch_means.append({"start_step": start, "end_step": end, "count": len(values), "mean_kv_mse": statistics.mean(values)})

    summary = {
        "schema_version": "kv-transfer-30b-pure-kv-mse-result/v1",
        "status": "complete",
        "selection_split": "frozen validation n=32",
        "training_rows": len(train),
        "validation_rows": len(validation),
        "runtime_seconds": runtime_seconds,
        "search_scope": {
            "base_modes": ["ridge"],
            "ranks": [int(protocol["training"]["rank"])],
            "learning_rates": [float(protocol["training"]["learning_rate"])],
            "seeds": [int(protocol["training"]["seed"])],
            "hyperparameter_sweep": False,
        },
        "all_training_objectives": sorted({row["objective"] for row in train}),
        "validation_trajectory": validation,
        "training_epoch_means": epoch_means,
        "best": {
            "step": int(best["step"]),
            "kl32": float(best["kl32"]),
            "top1": float(best["top1"]),
            "improvement_over_ridge_percent": 100.0 * (ridge - float(best["kl32"])) / ridge,
            "absolute_gap_to_prior_hybrid": float(best["kl32"]) - hybrid,
            "relative_gap_to_prior_hybrid_percent": 100.0 * (float(best["kl32"]) - hybrid) / hybrid,
        },
        "baselines": {"static_ridge_kl32": ridge, "prior_hybrid_best_kl32": hybrid},
        "mechanism_observations": {
            "best_to_terminal_kl32_regression": float(terminal["kl32"]) - float(best["kl32"]),
            "best_to_terminal_kl32_regression_percent": 100.0
            * (float(terminal["kl32"]) - float(best["kl32"]))
            / float(best["kl32"]),
            "interpretation": "Teacher-forced cache MSE learned a useful correction, but continued proxy-objective training after step 80 worsened rollout KL32. Frozen rollout KL should drive early stopping, and rollout-KL optimization remains useful after an MSE warm start.",
        },
        "selection_note": "run/selection_summary.json is the terminal step-120 snapshot; protocol selection over validation checkpoints chooses step 80.",
        "limitations": [
            "single rank, learning rate, and seed; learning rate was not swept",
            "validation-only comparison with no held-out final or paired confidence interval",
            "baseline uncertainty is unavailable in this ablation artifact",
        ],
        "verdict": "Pure KV-MSE improves on static ridge at its selected checkpoint but underperforms the prior hybrid KV-MSE-warmup plus rollout-KL objective.",
        "held_out_final_run": False,
        "held_out_final_reason": "This was a validation-only objective ablation; no held-out final was run after pure KV-MSE failed to beat the prior hybrid objective.",
    }
    RESULT.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    steps = [int(row["step"]) for row in validation]
    kl = [float(row["kl32"]) for row in validation]
    train_steps = [int(row["step"]) for row in train]
    train_mse = [float(row["kv_mse"]) for row in train]
    rolling = [statistics.mean(train_mse[max(0, i - 15) : i + 1]) for i in range(len(train_mse))]

    plt.rcParams["svg.hashsalt"] = "qwen3-30b-pure-kv-mse-20260817"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 8.2))
    ax1.plot(steps, kl, marker="o", linewidth=2.2, color="#2563eb", label="Pure KV-MSE")
    ax1.axhline(ridge, color="#475569", linestyle="--", label=f"Static ridge {ridge:.6f}")
    ax1.axhline(hybrid, color="#16a34a", linestyle=":", linewidth=2.2, label=f"Prior hybrid best {hybrid:.6f}")
    ax1.scatter([best["step"]], [best["kl32"]], marker="*", s=190, color="#2563eb", edgecolor="white", zorder=5)
    ax1.annotate(f"selected step {best['step']}\n{best['kl32']:.6f}", (best["step"], best["kl32"]), xytext=(8, 8), textcoords="offset points", fontsize=9)
    ax1.set_title("A. Frozen n=32 validation rollout KL32", loc="left", fontweight="bold")
    ax1.set_ylabel("KL32  ↓")
    ax1.set_xticks(steps)
    ax1.grid(alpha=0.22)
    ax1.legend(frameon=False, fontsize=9)
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.plot(train_steps, train_mse, color="#93c5fd", linewidth=0.8, alpha=0.55, label="Per-step KV-MSE")
    ax2.plot(train_steps, rolling, color="#1d4ed8", linewidth=2.0, label="16-step rolling mean")
    ax2.set_title("B. Teacher-forced residual-cache training objective", loc="left", fontweight="bold")
    ax2.set_xlabel("Training step")
    ax2.set_ylabel("KV-MSE  ↓")
    ax2.grid(alpha=0.22)
    ax2.legend(frameon=False, fontsize=9)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Qwen3-30B pure residual-cache MSE experiment", fontsize=17, fontweight="bold")
    fig.text(0.5, 0.015, "Validation-only objective ablation. No held-out final was run because pure MSE missed the prior-hybrid validation benchmark.", ha="center", fontsize=9, color="#475569")
    fig.subplots_adjust(top=0.91, bottom=0.10, left=0.10, right=0.96, hspace=0.35)
    fig.savefig(PNG, dpi=180)
    fig.savefig(SVG, metadata={"Date": None})
    plt.close(fig)

    b = summary["best"]
    lines = [
        "# Qwen3-30B pure residual-cache MSE result",
        "",
        "**Verdict:** improves static ridge, but does not beat the prior hybrid objective.",
        "",
        "The run trained `NN(z_ridge)` for all 120 steps against the ideal correction label `z_target - z_ridge`. All 120 training rows are `objective=kv_mse`; rollout KL32 was used only for frozen validation every 20 steps.",
        f"The focused run took **{runtime_seconds / 60.0:.1f} minutes** on two H100s because both 30B models were frozen and only the rank-8 residual was optimized.",
        "",
        "| Candidate | Selected validation KL32 | Change vs ridge |",
        "|---|---:|---:|",
        f"| Static ridge | {ridge:.6f} | baseline |",
        f"| Pure KV-MSE, step {b['step']} | {b['kl32']:.6f} | {b['improvement_over_ridge_percent']:.2f}% better |",
        f"| Prior hybrid, step 80 | {hybrid:.6f} | {100.0 * (ridge - hybrid) / ridge:.2f}% better |",
        "",
        f"The selected pure-MSE checkpoint is **{b['relative_gap_to_prior_hybrid_percent']:.2f}% higher KL32** than the prior hybrid best (absolute gap `{b['absolute_gap_to_prior_hybrid']:.6f}`). KV-MSE alone learned useful correction, but behavioral rollout training supplied additional value.",
        "",
        "## Mechanism and limitations",
        "",
        f"Rollout KL32 bottomed at step {b['step']} and then regressed **{summary['mechanism_observations']['best_to_terminal_kl32_regression_percent']:.2f}%** by step {terminal['step']}, even as the teacher-forced cache objective continued training. This objective mismatch supports MSE warm-start followed by rollout-KL optimization and early stopping on frozen KL32.",
        "",
        "This was one ridge-base, rank-8, `lr=3e-4`, seed-20260816 run. **Learning rate was not swept.** The file `run/selection_summary.json` records the terminal step-120 snapshot, while the frozen-validation selection rule correctly chooses step 80.",
        "",
        "No held-out final was run because this validation-only objective ablation did not beat the prior hybrid benchmark.",
        "",
        "![Training and validation trajectories](trajectories.png)",
        "",
    ]
    RESULTS_MD.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
