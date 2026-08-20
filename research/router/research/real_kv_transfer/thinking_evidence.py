#!/usr/bin/env python3
"""Post-hoc answer-evidence analysis for Thinking-model benchmark traces.

This diagnostic asks whether the expected answer is present anywhere in the
reasoning trace. It does not replace the pre-registered strict output scorer.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from collections import defaultdict
from pathlib import Path
from typing import Any

VARIANTS = ("target_native", "mapped", "direct")
PLOT_VARIANTS = ("target_native", "mapped")
LABELS = {
    "target_native": "Thinking native prefill",
    "mapped": "Instruct mapped to Thinking",
    "direct": "Instruct direct reuse",
}
COLORS = {"target_native": "#2563EB", "mapped": "#F59E0B", "direct": "#10B981"}
CATEGORY_LABELS = {
    "exact_recall": "Exact recall",
    "semantic_recall": "Semantic recall",
    "needle_retrieval": "Needle retrieval",
    "instruction_execution": "Instruction",
    "reasoning": "Reasoning",
    "distractor_resistance": "Distractor",
    "native_cache_agreement": "Stored mapping",
    "end_task_quality": "End task",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _normalize(text: str, *, case_sensitive: bool) -> str:
    normalized = re.sub(r"\s+", " ", text.strip())
    return normalized if case_sensitive else normalized.casefold()


def evidence_score(case: dict[str, Any], response: str) -> float:
    """Return expected-answer evidence coverage within the full trace."""

    scorer = case["scorer"]
    case_sensitive = bool(scorer.get("case_sensitive", False))
    actual = _normalize(response, case_sensitive=case_sensitive)
    if scorer["type"] == "exact":
        expected = _normalize(scorer["expected"], case_sensitive=case_sensitive)
        return float(expected in actual)
    hits = 0
    for group in scorer["groups"]:
        terms = [_normalize(term, case_sensitive=case_sensitive) for term in group]
        hits += int(any(term in actual for term in terms))
    return hits / len(scorer["groups"])


def analyze(cases: list[dict[str, Any]], results: list[dict[str, Any]]) -> dict[str, Any]:
    case_by_id = {case["id"]: case for case in cases}
    by_variant: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    for row in results:
        case = case_by_id[row["case_id"]]
        by_variant[row["variant"]].append((case, evidence_score(case, row["response"])))

    summaries: dict[str, Any] = {}
    for variant, scored in by_variant.items():
        categories: dict[str, Any] = {}
        for category in CATEGORY_LABELS:
            values = [score for case, score in scored if case["category"] == category]
            categories[category] = {
                "n": len(values),
                "mean_evidence_score": sum(values) / len(values),
                "complete_evidence_rate": sum(value == 1.0 for value in values) / len(values),
            }
        summaries[variant] = {
            "n": len(scored),
            "mean_evidence_score": sum(score for _, score in scored) / len(scored),
            "complete_evidence_rate": sum(score == 1.0 for _, score in scored) / len(scored),
            "incomplete_cases": [
                {"case_id": case["id"], "score": score}
                for case, score in scored
                if score < 1.0
            ],
            "by_category": categories,
        }
    return {
        "schema_version": "kv-transfer-thinking-answer-evidence/v1",
        "status": "exploratory_post_hoc",
        "definition": (
            "Exact expected text may occur anywhere in the generated reasoning trace; "
            "concept coverage is scored as in the original benchmark."
        ),
        "limitations": [
            "This measures answer evidence in the trace, not instruction-following or final-answer quality.",
            "It was selected after observing that native Thinking usually exhausted the 512-token budget.",
            "Containment is an upper-bound recall proxy: probe-enumerated answers, echoed candidates, "
            "and short strings may match without prompt memory. The no-context arm estimates this floor.",
        ],
        "variants": summaries,
    }


def render_plot(analysis: dict[str, Any], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure, (overall_axis, category_axis) = plt.subplots(
        1, 2, figsize=(16, 6.8), gridspec_kw={"width_ratios": [0.8, 2.2]}
    )
    width = 0.3
    offsets = (-width / 2, width / 2)
    x_overall = np.arange(2, dtype=float)
    for variant, offset in zip(PLOT_VARIANTS, offsets, strict=True):
        summary = analysis["variants"][variant]
        values = [
            100 * summary["mean_evidence_score"],
            100 * summary["complete_evidence_rate"],
        ]
        bars = overall_axis.bar(
            x_overall + offset, values, width, label=LABELS[variant], color=COLORS[variant]
        )
        overall_axis.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    overall_axis.set_title("Answer evidence in reasoning trace", fontweight="bold")
    overall_axis.set_xticks(x_overall, ("Mean evidence score", "Complete evidence"))
    overall_axis.set_ylabel("Percent")
    overall_axis.set_ylim(0, 108)
    overall_axis.grid(axis="y", alpha=0.22)

    categories = list(CATEGORY_LABELS)
    x_category = np.arange(len(categories), dtype=float)
    for variant, offset in zip(PLOT_VARIANTS, offsets, strict=True):
        values = [
            100 * analysis["variants"][variant]["by_category"][category]["complete_evidence_rate"]
            for category in categories
        ]
        category_axis.bar(
            x_category + offset, values, width, label=LABELS[variant], color=COLORS[variant]
        )
    category_axis.set_title("Complete answer evidence by capability (5 cases each)", fontweight="bold")
    category_axis.set_xticks(
        x_category,
        [CATEGORY_LABELS[category] for category in categories],
        rotation=38,
        ha="right",
    )
    category_axis.set_ylim(0, 108)
    category_axis.set_ylabel("Cases with complete evidence (%)")
    category_axis.grid(axis="y", alpha=0.22)
    category_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)

    no_context = analysis["variants"]["no_context"]
    figure.suptitle(
        "Qwen3-4B Instruct → Thinking: exploratory prompt-memory evidence",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.01,
        "Post-hoc diagnostic: expected answer may appear anywhere in the Thinking trace. "
        f"No-context control: {100 * no_context['complete_evidence_rate']:.1f}% complete evidence.",
        ha="center",
        fontsize=9,
        color="#4B5563",
    )
    figure.tight_layout(rect=(0, 0.09, 1, 0.93))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-plot", type=Path, required=True)
    args = parser.parse_args(argv)
    analysis = analyze(_read_jsonl(args.cases), _read_jsonl(args.results))
    args.output_json.write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    render_plot(analysis, args.output_plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
