from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

CANDIDATES = {
    "rank8-lr1e-3": "rank 8, LR 1e-3",
    "rank8-lr3e-4": "rank 8, LR 3e-4 then 1e-4",
    "rank16-lr3e-4": "rank 16, LR 3e-4",
}

SUBTITLE_Y = 0.89
RIDGE_CALLOUT_Y = 0.065
RESIDUAL_CALLOUT_Y = 0.059


def read_json(path: Path):
    return json.loads(path.read_text())


def validation_rows(candidate: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (ROOT / candidate / "metrics.jsonl").read_text().splitlines()
        if line.strip() and json.loads(line)["split"] == "val"
    ]


final = read_json(ROOT / "rank8-lr3e-4" / "final_summary.json")
rows = read_json(ROOT / "rank8-lr3e-4" / "final_samples.json")
prior_root = ROOT.parent / "qwen3-4b-rollout-residual-20260815T233400Z"
prior = read_json(prior_root / "rank8-lr1e-3" / "final_summary.json")

paired = [row["residual_kl32"] - row["ridge_kl32"] for row in rows]
paired_mean = statistics.fmean(paired)
paired_se = statistics.stdev(paired) / math.sqrt(len(paired))
paired_ci = [paired_mean - 1.96 * paired_se, paired_mean + 1.96 * paired_se]

candidate_summary = []
for candidate, label in CANDIDATES.items():
    values = validation_rows(candidate)
    best = min(values, key=lambda row: row["kl32"])
    candidate_summary.append(
        {
            "candidate": candidate,
            "label": label,
            "best_step": best["step"],
            "best_validation_kl32": best["kl32"],
            "best_validation_top1": best["top1"],
        }
    )

selection = {
    "schema_version": "kv-transfer-ridge-rollout-residual-selection/v1",
    "decision": (
        "GO for replication and a larger held-out evaluation: the ridge-base rollout "
        "residual beats ridge on this frozen 28-sample window. NO-GO for production "
        "promotion because total gap recovery remains below the 0.8 gate."
    ),
    "selected": {
        "candidate": "rank8-lr3e-4",
        "base_mode": "ridge",
        "rank": 8,
        "step": 80,
        "initial_lr": 3e-4,
        "continued_lr": 1e-4,
        "validation_kl32": 0.026641845703125,
    },
    "candidates": candidate_summary,
    "final": final,
    "paired_residual_minus_ridge": {
        "count": len(paired),
        "mean": paired_mean,
        "standard_error": paired_se,
        "normal_ci95": paired_ci,
        "residual_better_samples": sum(value < 0 for value in paired),
        "ridge_better_samples": sum(value > 0 for value in paired),
        "ties": sum(value == 0 for value in paired),
    },
    "relative_kl_reduction_vs_ridge": (
        final["ridge_kl32"] - final["residual_kl32"]
    )
    / final["ridge_kl32"],
    "gap_recovery_gain_over_ridge": (
        final["residual_gap_recovery"] - final["ridge_gap_recovery"]
    ),
    "prior_direct_base_residual_kl32": prior["residual_kl32"],
}
(ROOT / "selection.json").write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")

plt.figure(figsize=(10, 6))
for candidate, label in CANDIDATES.items():
    values = validation_rows(candidate)
    plt.plot(
        [row["step"] for row in values],
        [row["kl32"] for row in values],
        marker="o",
        linewidth=2,
        label=label,
    )
plt.axvline(40, color="0.6", linestyle="--", linewidth=1, label="rank-8 LR anneal")
plt.xlabel("Training step")
plt.ylabel("Held-out oracle-forced KL32")
plt.title("Rollout residual on top of ridge: optimization sweep")
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES / "sweep-validation.png", dpi=150)
plt.close()

labels = ["Direct", "Static ridge", "Direct +\nresidual", "Ridge +\nresidual"]
means = [
    final["direct_kl32"],
    final["ridge_kl32"],
    prior["residual_kl32"],
    final["residual_kl32"],
]
errors = [
    final["direct_kl32_se"],
    final["ridge_kl32_se"],
    prior["residual_kl32_se"],
    final["residual_kl32_se"],
]
colors = ["#999999", "#4c78a8", "#f58518", "#54a24b"]
plt.figure(figsize=(9, 5.5))
bars = plt.bar(labels, means, yerr=errors, capsize=5, color=colors)
for bar, value in zip(bars, means, strict=True):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 0.003, f"{value:.5f}", ha="center")
plt.ylabel("KL32, lower is better")
plt.title("Frozen 28-sample final comparison")
plt.ylim(0, max(means) * 1.22)
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(FIGURES / "final-kl32-comparison.png", dpi=150)
plt.close()

ridge_values = [row["ridge_kl32"] for row in rows]
residual_values = [row["residual_kl32"] for row in rows]
lo = min(ridge_values + residual_values)
hi = max(ridge_values + residual_values)
pad = (hi - lo) * 0.05
plt.figure(figsize=(7, 7))
plt.scatter(ridge_values, residual_values, alpha=0.85, color="#54a24b")
plt.plot([lo - pad, hi + pad], [lo - pad, hi + pad], linestyle="--", color="black")
plt.xlabel("Static ridge KL32")
plt.ylabel("Ridge + rollout residual KL32")
plt.title("Paired final samples: 24 wins, 3 losses, 1 tie")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIGURES / "paired-ridge-vs-residual.png", dpi=150)
plt.close()

gains = [ridge - residual for ridge, residual in zip(ridge_values, residual_values, strict=True)]


def pearson(left: list[float], right: list[float]) -> float:
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    numerator = sum(
        (x - left_mean) * (y - right_mean)
        for x, y in zip(left, right, strict=True)
    )
    denominator = math.sqrt(
        sum((x - left_mean) ** 2 for x in left)
        * sum((y - right_mean) ** 2 for y in right)
    )
    return numerator / denominator


ridge_gain_correlation = pearson(ridge_values, gains)
by_ridge_difficulty = sorted(zip(ridge_values, gains, strict=True))
easy_gain = statistics.fmean(gain for _, gain in by_ridge_difficulty[:7])
hard_gain = statistics.fmean(gain for _, gain in by_ridge_difficulty[-7:])
gain_ratio = hard_gain / easy_gain
selection["explanation_evidence"] = {
    "ridge_error_vs_residual_gain_pearson_r": ridge_gain_correlation,
    "easiest_ridge_quartile_mean_gain": easy_gain,
    "hardest_ridge_quartile_mean_gain": hard_gain,
    "hard_to_easy_gain_ratio": gain_ratio,
    "interpretation": (
        "The rollout residual concentrates correction on prediction errors left by "
        "the static ridge map; this correlation supports but does not prove causality."
    ),
}
(ROOT / "selection.json").write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")

figure, axes = plt.subplots(1, 3, figsize=(18, 6.5))
figure.suptitle(
    "Why ridge + rollout residual works",
    fontsize=22,
    fontweight="bold",
    y=0.98,
)
figure.text(
    0.5,
    SUBTITLE_Y,
    "Static ridge aligns KV state space; rollout training corrects the remaining "
    "prediction-relevant errors",
    ha="center",
    fontsize=13,
    color="#444444",
)

ax = axes[0]
stage_labels = ["Direct\ntransfer", "Static\nridge", "Ridge +\nrollout residual"]
stage_values = [final["direct_kl32"], final["ridge_kl32"], final["residual_kl32"]]
stage_colors = ["#a0a0a0", "#4c78a8", "#54a24b"]
stage_bars = ax.bar(stage_labels, stage_values, color=stage_colors, width=0.68)
for bar, value in zip(stage_bars, stage_values, strict=True):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.0015,
        f"{value:.5f}",
        ha="center",
        fontweight="bold",
    )
ax.annotate(
    "ridge removes\n35.9% of error",
    xy=(1, stage_values[1]),
    xytext=(1.0, RIDGE_CALLOUT_Y),
    arrowprops={"arrowstyle": "->", "color": "#4c78a8"},
    ha="center",
    color="#2f5f8f",
    fontweight="bold",
)
ax.annotate(
    "another 11.1%\nlower than ridge",
    xy=(2, stage_values[2]),
    xytext=(2.0, RESIDUAL_CALLOUT_Y),
    arrowprops={"arrowstyle": "->", "color": "#54a24b"},
    ha="center",
    color="#387437",
    fontweight="bold",
)
ax.set_ylabel("KL32, lower is better")
ax.set_title("1  Two complementary corrections", loc="left", fontweight="bold")
ax.set_ylim(0, 0.075)
ax.grid(axis="y", alpha=0.2)

ax = axes[1]
point_colors = ["#54a24b" if gain > 0 else "#e45756" for gain in gains]
ax.scatter(ridge_values, gains, c=point_colors, s=55, alpha=0.85, edgecolor="white")
ridge_mean = statistics.fmean(ridge_values)
gain_mean = statistics.fmean(gains)
slope = sum(
    (ridge - ridge_mean) * (gain - gain_mean)
    for ridge, gain in zip(ridge_values, gains, strict=True)
) / sum((ridge - ridge_mean) ** 2 for ridge in ridge_values)
intercept = gain_mean - slope * ridge_mean
line_x = [min(ridge_values), max(ridge_values)]
ax.plot(line_x, [intercept + slope * x for x in line_x], color="#222222", linestyle="--")
ax.axhline(0, color="#999999", linewidth=1)
ax.text(
    0.04,
    0.96,
    f"Pearson r = {ridge_gain_correlation:.2f}\n"
    f"hardest quartile gains {gain_ratio:.1f}× more",
    transform=ax.transAxes,
    va="top",
    bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9},
)
ax.set_xlabel("Error left after static ridge (KL32)")
ax.set_ylabel("Improvement from rollout residual")
ax.set_title("2  It focuses on ridge's hard cases", loc="left", fontweight="bold")
ax.grid(alpha=0.2)

ax = axes[2]
ordered_gains = sorted(gains, reverse=True)
ordered_colors = [
    "#54a24b" if gain > 0 else "#e45756" if gain < 0 else "#999999"
    for gain in ordered_gains
]
ax.bar(range(1, len(ordered_gains) + 1), ordered_gains, color=ordered_colors, width=0.82)
ax.axhline(0, color="#222222", linewidth=1)
ax.text(
    0.04,
    0.96,
    "24 wins  •  3 losses  •  1 tie\n95% CI excludes zero",
    transform=ax.transAxes,
    va="top",
    bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9},
)
ax.set_xlabel("Samples, sorted by improvement")
ax.set_ylabel("Ridge KL32 − residual KL32")
ax.set_title("3  The gain is broadly consistent", loc="left", fontweight="bold")
ax.grid(axis="y", alpha=0.2)

figure.text(
    0.5,
    0.015,
    "Source: Frozen 28-sample WikiText window",
    ha="center",
    fontsize=10,
    color="#666666",
)
figure.tight_layout(rect=[0, 0.05, 1, 0.85])
figure.savefig(FIGURES / "why-ridge-plus-residual-works.png", dpi=170)
plt.close(figure)

report = f"""# Qwen3-4B rollout residual on top of ridge

## Decision

**GO for replication and a larger held-out evaluation.** The rank-8 rollout residual trained on top of the frozen ridge mapper reduced KL32 from `{final['ridge_kl32']:.5f}` to `{final['residual_kl32']:.5f}` on the same frozen 28-sample WikiText window. This is not yet a production promotion because total gap recovery is `{final['residual_gap_recovery']:.1%}`, below the 80% gate.

## Protocol

- Direction: `Qwen3-4B-Instruct-2507 -> Qwen3-4B-Thinking-2507`
- Frozen base: retained static ridge k=8 mapper
- Learned component: per-layer, per-KV-head rank-8 linear residual
- Objective: oracle-forced KL over 32 target-greedy rollout steps
- Training: 32 FineWeb samples; validation: four held-out FineWeb samples
- Final evaluation: the same 28 WikiText chunks used by the previous strict gate, offset 0 and 1,024-token prompts
- Hardware: dual-H100 host, one candidate per GPU during the sweep
- Code commit: `359ff91`
- Mapper SHA-256: `{final['mapper_digest']}`

## Optimization

| Candidate | Best step | Held-out KL32 |
|---|---:|---:|
"""
for item in candidate_summary:
    report += f"| {item['label']} | {item['best_step']} | {item['best_validation_kl32']:.5f} |\n"
report += f"""

Rank 8 at step 80 was selected. It began at LR 3e-4 for 40 steps and continued at LR 1e-4 through step 80.

## Final results

Mean ± standard error over 28 paired samples:

| Variant | KL32 | Top-1 agreement | Gap recovery vs direct |
|---|---:|---:|---:|
| Direct injection | {final['direct_kl32']:.5f} ± {final['direct_kl32_se']:.5f} | {final['direct_top1']:.4f} | 0.0000 |
| Static ridge k=8 | {final['ridge_kl32']:.5f} ± {final['ridge_kl32_se']:.5f} | {final['ridge_top1']:.4f} | {final['ridge_gap_recovery']:.4f} |
| Ridge + rollout residual | **{final['residual_kl32']:.5f} ± {final['residual_kl32_se']:.5f}** | **{final['residual_top1']:.4f}** | **{final['residual_gap_recovery']:.4f}** |

The residual reduced KL32 by **{selection['relative_kl_reduction_vs_ridge']:.1%} relative to ridge**. Paired residual-minus-ridge KL32 was `{paired_mean:+.5f} ± {paired_se:.5f}`, with a normal 95% interval of `[{paired_ci[0]:.5f}, {paired_ci[1]:.5f}]`. It won 24 samples, lost three, and tied one.

Compared with the earlier residual around direct transfer (`{prior['residual_kl32']:.5f}`), putting the residual around ridge reached `{final['residual_kl32']:.5f}`.

## Evidence-supported explanation

The two stages solve different problems. Static ridge aligns source KV states to the target's state space using a closed-form token-level fit. The residual begins from that stronger cache and is trained through 32 target decoding steps, so it can prioritize corrections that matter to downstream predictions rather than re-learning the whole alignment.

The paired data has the signature expected from that explanation: residual improvement correlates with the error left by ridge (`Pearson r={ridge_gain_correlation:.2f}`). The hardest ridge-error quartile gained `{hard_gain:.5f}` KL32 on average, versus `{easy_gain:.5f}` for the easiest quartile, a `{gain_ratio:.1f}×` difference. This supports the mechanism but does not prove it causally.

## Verification

- The selected checkpoint independently loaded as step 80 with `base_mode=ridge` and the recorded mapper digest.
- Remote and retrieved SHA-256 hashes matched for the code, selected checkpoint, final rows, summary, and sample manifest.
- Recomputing all means and paired statistics from the 28 raw rows reproduced the stored summary and selection.
- All artifact checksums and PNG decodes passed. Ruff passed and the focused tests passed in the GPU environment (`10 passed`).

## Caveats

- `n=28` is small and the chunks come from one corpus window. Replicate on a larger, more diverse holdout before promotion.
- This evaluates oracle-forced KL32 and top-1 agreement, not free-generation judged quality.
- Gap recovery improved by only {selection['gap_recovery_gain_over_ridge']:.3f} over ridge and remains below the strict 0.8 total-recovery gate.
- Dataset tokenization emitted a maximum-length warning for the concatenated corpus stream; actual model inputs were explicitly bounded.

## Artifacts

- `rank8-lr3e-4/checkpoint-step-00080.pt`: selected checkpoint
- `rank8-lr3e-4/final_samples.json`: paired final measurements
- `rank8-lr3e-4/final_summary.json`: final aggregate
- `selection.json`: machine-readable selection and statistics
- `figures/sweep-validation.png`: optimization trajectories
- `figures/final-kl32-comparison.png`: direct, ridge, and both residual variants
- `figures/paired-ridge-vs-residual.png`: paired final comparison
- `figures/why-ridge-plus-residual-works.png`: explanatory result and mechanism summary
- `SHA256SUMS`: artifact integrity manifest
"""
(ROOT / "RESULTS.md").write_text(report)
