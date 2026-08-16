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
- `SHA256SUMS`: artifact integrity manifest
"""
(ROOT / "RESULTS.md").write_text(report)
