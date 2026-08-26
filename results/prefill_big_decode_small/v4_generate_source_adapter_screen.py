from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "kv-transfer/qwen3-32b-to-8b-source-adapter-v3-20260826-amended003"
OUT = Path(__file__).resolve().parent

ARMS = [
    ("mapped_only_residual_control", "Mapped-only\nMLP K4/V16"),
    ("mapper_source_conditioned_residual", "Source MLP\nK4/V16"),
    ("mapper_source_gated_residual", "Source gated\nK4/V16"),
    ("mapper_source_gated_value64", "Source gated\nK4/V64"),
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def variant_rows(rows: list[dict], variant: str) -> dict[str, dict]:
    return {row["case_id"]: row for row in rows if row["variant"] == variant}


def bootstrap_mean(values: np.ndarray, *, seed: int = 20260826) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sampled = rng.choice(values, size=(10_000, len(values)), replace=True).mean(axis=1)
    return tuple(float(x) for x in np.quantile(sampled, [0.025, 0.975]))


training: dict[str, dict] = {}
proxy: dict[str, dict] = {}
for arm, _ in ARMS:
    training[arm] = load_json(
        CAMPAIGN / f"rounds/architecture/arms/{arm}/progress.json"
    )["summary"]
    proxy[arm] = load_json(CAMPAIGN / f"selection-proxy/full/{arm}-report.json")

prior = load_json(
    CAMPAIGN / "selection-proxy/full/current_mapped_only_residual-report.json"
)

best_rows = proxy["mapper_source_gated_value64"]["per_example"]
native = variant_rows(best_rows, "target_native")
best = variant_rows(best_rows, "optimized_mapped")
case_ids = sorted(native)
native_f1 = np.array([native[c]["f1"] for c in case_ids], dtype=float)
best_f1 = np.array([best[c]["f1"] for c in case_ids], dtype=float)
delta = best_f1 - native_f1
native_ci = bootstrap_mean(native_f1)
delta_ci = bootstrap_mean(delta)


def aggregate(report: dict, variant: str) -> dict:
    return next(x for x in report["aggregates"]["variant"] if x["variant"] == variant)

labels = [label for _, label in ARMS]
teacher_kl = [training[arm]["validation_source_teacher_kl"] for arm, _ in ARMS]
behavior_kl = [
    aggregate(proxy[arm], "optimized_mapped")["mean_kl32"] for arm, _ in ARMS
]
prior_kl = aggregate(prior, "optimized_mapped")["mean_kl32"]
native_mean = float(native_f1.mean())
best_mean = float(best_f1.mean())
ridge_mean = aggregate(proxy[ARMS[-1][0]], "mapped")["f1"]
prior_mean = aggregate(prior, "optimized_mapped")["f1"]
new_means = [aggregate(proxy[arm], "optimized_mapped")["f1"] for arm, _ in ARMS]

summary = {
    "schema_version": "qwen3-source-adapter-v3-screen-summary/v1",
    "campaign": CAMPAIGN.name,
    "selection_case_count": len(case_ids),
    "selection_case_sha256": load_json(
        CAMPAIGN / "selection-proxy/ruler-4k-index-0-5.manifest.json"
    )["sha256"],
    "native8_ruler_f1": native_mean,
    "native8_ruler_f1_ci95": native_ci,
    "ridge_ruler_f1": ridge_mean,
    "prior_residual_ruler_f1": prior_mean,
    "best_new_candidate": ARMS[-1][0],
    "best_new_candidate_ruler_f1": best_mean,
    "best_minus_native8_f1": float(delta.mean()),
    "best_minus_native8_f1_ci95": delta_ci,
    "teacher_kl": dict(zip([a for a, _ in ARMS], teacher_kl, strict=True)),
    "downstream_kl32": {
        "prior_residual": prior_kl,
        **dict(zip([a for a, _ in ARMS], behavior_kl, strict=True)),
    },
    "architecture_training_wall_seconds": 1394,
    "architecture_training_h100_gpu_hours": 1394 * 2 / 3600,
    "campaign_observed_wall_hours_first_train_to_last_scale_smoke": (1787725210 - 1787719109) / 3600,
    "campaign_observed_h100_gpu_hours_upper_bound": (1787725210 - 1787719109) * 2 / 3600,
    "dollar_cost": None,
    "dollar_cost_note": "No provider H100 hourly price was frozen. Multiply H100 GPU-hours by the applicable provider rate.",
    "promotion_decision": "stop_no_candidate_beat_native8_or_ridge_on_downstream_proxy",
}
(OUT / "v4_source_adapter_architecture_screen.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
)

plt.rcParams.update({"font.size": 11, "axes.titlesize": 14})
fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
fig.suptitle(
    "Qwen3-32B prefill → frozen Qwen3-8B decode: source-adapter screen",
    fontsize=20,
    fontweight="bold",
)

ax = axes[0, 0]
colors = ["#8c8c8c", "#4c78a8", "#b279a2", "#7a5195"]
bars = ax.bar(labels, teacher_kl, color=colors)
ax.set_title("Training diagnostic: 32B-teacher KL (lower is better)")
ax.set_ylabel("KL")
ax.set_ylim(0.54, 0.65)
for bar, value in zip(bars, teacher_kl, strict=True):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.002, f"{value:.3f}", ha="center")
ax.text(
    0.02,
    0.04,
    f"K4/V64 improves this diagnostic by {(teacher_kl[0]-teacher_kl[-1])/teacher_kl[0]*100:.1f}% vs mapped-only control",
    transform=ax.transAxes,
    fontsize=10,
)

ax = axes[0, 1]
quality_labels = ["Native 8B", "Ridge", "Prior residual", *labels]
quality_values = [native_mean, ridge_mean, prior_mean, *new_means]
quality_colors = ["#59a14f", "#f28e2b", "#e15759", *colors]
bars = ax.bar(quality_labels, np.array(quality_values) * 100, color=quality_colors)
ax.set_title("Real 4K RULER retrieval, 24 paired held-out cases")
ax.set_ylabel("Answer-atom F1 (%)")
ax.set_ylim(0, 105)
ax.tick_params(axis="x", rotation=25)
for bar, value in zip(bars, quality_values, strict=True):
    ax.text(bar.get_x() + bar.get_width() / 2, value * 100 + 2, f"{value*100:.1f}%", ha="center", fontsize=9)

ax = axes[1, 0]
kl_labels = ["Prior residual", *labels]
kl_values = [prior_kl, *behavior_kl]
kl_colors = ["#e15759", *colors]
bars = ax.bar(kl_labels, kl_values, color=kl_colors)
ax.set_title("Downstream continuation KL32 vs native 8B (lower is better)")
ax.set_ylabel("KL32")
ax.set_ylim(1.35, 1.50)
ax.tick_params(axis="x", rotation=25)
for bar, value in zip(bars, kl_values, strict=True):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.004, f"{value:.3f}", ha="center", fontsize=9)

ax = axes[1, 1]
ax.axis("off")
lines = [
    "Decision: STOP before rank / anchor / warm-up sweeps",
    "",
    f"Native 8B F1: {native_mean*100:.1f}%  (95% bootstrap CI {native_ci[0]*100:.1f}–{native_ci[1]*100:.1f}%)",
    f"Best new adapter F1: {best_mean*100:.1f}%",
    f"Paired gap: {delta.mean()*100:.1f} points  (95% CI {delta_ci[0]*100:.1f} to {delta_ci[1]*100:.1f})",
    "Ridge, prior residual, and all four new adapters: 0.0% F1",
    "",
    "Interpretation:",
    "• Source conditioning and V rank 64 improved teacher KL.",
    "• That improvement did not transfer to retrieval behavior.",
    "• Scaling the best correction from 0.3 to 1.0 still failed the smoke case.",
    "• The protocol therefore forbids spending final cases on this family.",
    "",
    f"Compute upper bound: {summary['campaign_observed_h100_gpu_hours_upper_bound']:.2f} H100 GPU-hours",
    "Dollar cost = GPU-hours × provider rate (rate was not frozen).",
]
ax.text(
    0.02,
    0.98,
    "\n".join(lines),
    va="top",
    ha="left",
    fontsize=12,
    linespacing=1.35,
    bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
)

fig.savefig(OUT / "v4_source_adapter_architecture_screen.png", dpi=180)
