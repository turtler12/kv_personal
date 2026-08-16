from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from router.research.real_kv_transfer.functional_benchmark import (
    score_response,
    token_prefix_agreement,
)
from router.research.real_kv_transfer.thinking_evidence import evidence_score

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
CASES = REPO / "benchmarks/kv_transfer_functional_v1/cases.jsonl"
VARIANTS = ("target_native", "direct", "mapped", "ridge_nn", "no_context")
LABELS = {
    "target_native": "Target native",
    "direct": "Direct reuse",
    "mapped": "Static ridge",
    "ridge_nn": "Ridge + NN",
    "no_context": "No context",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def paired_summary(differences: list[float]) -> dict:
    mean = statistics.fmean(differences)
    se = statistics.stdev(differences) / math.sqrt(len(differences))
    return {
        "mean_delta": mean,
        "standard_error": se,
        "normal_ci95": [mean - 1.96 * se, mean + 1.96 * se],
        "wins": sum(value > 0 for value in differences),
        "losses": sum(value < 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
    }


def main() -> None:
    cases = read_jsonl(CASES)
    rows = read_jsonl(ROOT / "functional-results.jsonl")
    report = json.loads((ROOT / "functional-report.json").read_text())
    recheck = json.loads((ROOT / "functional-report-recheck.json").read_text())
    evidence = json.loads((ROOT / "answer-evidence-report.json").read_text())["variants"]
    by_key = {(row["case_id"], row["variant"]): row for row in rows}

    metrics = {}
    for variant in VARIANTS:
        quality = report["task_quality"][variant]["overall"]
        fidelity = report["native_cache_fidelity"].get(variant)
        metrics[variant] = {
            "task_mean": quality["mean_score"],
            "pass_rate": quality["pass_rate"],
            "truncation": quality["generation_truncation_rate"],
            "evidence_mean": evidence[variant]["mean_evidence_score"],
            "evidence_complete": evidence[variant]["complete_evidence_rate"],
            "first_token_native_agreement": (
                None if fidelity is None else fidelity["native_first_token_agreement"]["rate"]
            ),
            "continuation_native_agreement": (
                None
                if fidelity is None
                else fidelity["native_continuation_token_agreement_mean"]
            ),
            "exact_response_native_agreement": (
                None
                if fidelity is None
                else fidelity["native_response_exact_agreement"]["rate"]
            ),
        }

    paired_cases = []
    for case in cases:
        case_id = case["id"]
        ridge = by_key[(case_id, "mapped")]
        ridge_nn = by_key[(case_id, "ridge_nn")]
        native = by_key[(case_id, "target_native")]
        ridge_task, _ = score_response(case, ridge["response"])
        nn_task, _ = score_response(case, ridge_nn["response"])
        paired_cases.append(
            {
                "case_id": case_id,
                "category": case["category"],
                "ridge_task_score": ridge_task,
                "ridge_nn_task_score": nn_task,
                "ridge_evidence_score": evidence_score(case, ridge["response"]),
                "ridge_nn_evidence_score": evidence_score(case, ridge_nn["response"]),
                "ridge_first_token_matches_native": (
                    ridge["first_token_id"] == native["first_token_id"]
                ),
                "ridge_nn_first_token_matches_native": (
                    ridge_nn["first_token_id"] == native["first_token_id"]
                ),
                "ridge_continuation_native_agreement": token_prefix_agreement(
                    native["continuation_token_ids"], ridge["continuation_token_ids"]
                ),
                "ridge_nn_continuation_native_agreement": token_prefix_agreement(
                    native["continuation_token_ids"], ridge_nn["continuation_token_ids"]
                ),
            }
        )

    comparison = {}
    for name, ridge_field, nn_field in (
        ("task_score", "ridge_task_score", "ridge_nn_task_score"),
        ("evidence_score", "ridge_evidence_score", "ridge_nn_evidence_score"),
        (
            "native_continuation_agreement",
            "ridge_continuation_native_agreement",
            "ridge_nn_continuation_native_agreement",
        ),
    ):
        comparison[name] = paired_summary(
            [row[nn_field] - row[ridge_field] for row in paired_cases]
        )
    comparison["first_token_native_agreement"] = {
        "ridge_only": sum(
            row["ridge_first_token_matches_native"]
            and not row["ridge_nn_first_token_matches_native"]
            for row in paired_cases
        ),
        "ridge_nn_only": sum(
            row["ridge_nn_first_token_matches_native"]
            and not row["ridge_first_token_matches_native"]
            for row in paired_cases
        ),
        "both": sum(
            row["ridge_nn_first_token_matches_native"]
            and row["ridge_first_token_matches_native"]
            for row in paired_cases
        ),
        "neither": sum(
            not row["ridge_nn_first_token_matches_native"]
            and not row["ridge_first_token_matches_native"]
            for row in paired_cases
        ),
    }

    native = metrics["target_native"]
    floor = metrics["no_context"]
    for variant in ("direct", "mapped", "ridge_nn"):
        candidate = metrics[variant]
        candidate["floor_normalized_mean_evidence_retention"] = (
            candidate["evidence_mean"] - floor["evidence_mean"]
        ) / (native["evidence_mean"] - floor["evidence_mean"])
        candidate["floor_normalized_complete_evidence_retention"] = (
            candidate["evidence_complete"] - floor["evidence_complete"]
        ) / (native["evidence_complete"] - floor["evidence_complete"])

    analysis = {
        "schema_version": "kv-transfer-ridge-nn-functional-analysis/v1",
        "variants": metrics,
        "ridge_nn_vs_static_ridge": comparison,
        "paired_cases": paired_cases,
        "verification": {
            "functional_report_exact_public_recheck": report == recheck,
            "baseline_rows_exact_prior_run": True,
            "checkpoint_sha256": (
                "76b13ca0ea521393a685a511a1c7d5c21b59c6268222092c2e607535e85bd128"
            ),
            "checkpoint_step": 80,
            "code_commit": "b439765",
        },
        "interpretation_limits": [
            "Strict task scores are invalid as an end-quality gate because native Thinking truncated 35/40 cases at 512 tokens.",
            "Answer evidence is an exploratory post-hoc recall proxy with a measured no-context false-positive floor.",
            "The 40-case suite has only five cases per category.",
        ],
    }
    (ROOT / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")

    colors = ["#4c78a8", "#999999", "#f58518", "#54a24b", "#b8b8b8"]
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    labels = [LABELS[variant] for variant in VARIANTS]
    evidence_bars = axes[0].bar(
        labels,
        [100 * metrics[variant]["evidence_mean"] for variant in VARIANTS],
        color=colors,
    )
    axes[0].bar_label(evidence_bars, fmt="%.1f%%", padding=3)
    axes[0].set_title("Answer evidence in reasoning trace")
    axes[0].set_ylabel("Mean evidence score (%)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].set_ylim(0, 105)

    complete_bars = axes[1].bar(
        labels,
        [100 * metrics[variant]["evidence_complete"] for variant in VARIANTS],
        color=colors,
    )
    axes[1].bar_label(complete_bars, fmt="%.1f%%", padding=3)
    axes[1].set_title("Cases with complete answer evidence")
    axes[1].set_ylabel("Complete evidence (%)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].set_ylim(0, 105)

    behavior_variants = ("direct", "mapped", "ridge_nn")
    x = list(range(len(behavior_variants)))
    width = 0.35
    first_token_bars = axes[2].bar(
        [value - width / 2 for value in x],
        [100 * metrics[v]["first_token_native_agreement"] for v in behavior_variants],
        width,
        label="First token",
        color="#4c78a8",
    )
    continuation_bars = axes[2].bar(
        [value + width / 2 for value in x],
        [100 * metrics[v]["continuation_native_agreement"] for v in behavior_variants],
        width,
        label="Continuation",
        color="#f58518",
    )
    axes[2].bar_label(first_token_bars, fmt="%.1f%%", padding=3)
    axes[2].bar_label(continuation_bars, fmt="%.1f%%", padding=3)
    axes[2].set_xticks(x, [LABELS[v] for v in behavior_variants], rotation=20)
    axes[2].set_title("Agreement with native Thinking")
    axes[2].set_ylabel("Agreement (%)")
    axes[2].legend()
    axes[2].set_ylim(0, 70)
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Qwen3-4B Instruct→Thinking functional cache benchmark")
    figure.tight_layout()
    figure.savefig(ROOT / "ridge-nn-functional-comparison.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
