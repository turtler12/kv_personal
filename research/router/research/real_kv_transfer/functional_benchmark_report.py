"""Render the functional KV-transfer benchmark as Markdown and a comparison graph."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .functional_benchmark import CATEGORIES, read_jsonl

REPORT_SCHEMA = "kv-transfer-functional-report/v1"
VARIANTS = ("target_native", "mapped", "direct")
VARIANT_LABELS = {
    "target_native": "Thinking native prefill",
    "mapped": "Instruct mapped to Thinking",
    "direct": "Instruct direct reuse",
}
VARIANT_COLORS = {
    "target_native": "#2563EB",
    "mapped": "#F59E0B",
    "direct": "#10B981",
}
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


def load_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("schema_version") != REPORT_SCHEMA:
        raise ValueError(f"{path}: expected {REPORT_SCHEMA}")
    task_quality = report.get("task_quality")
    if not isinstance(task_quality, Mapping):
        raise ValueError(f"{path}: missing task_quality")
    missing = [variant for variant in VARIANTS if variant not in task_quality]
    if missing:
        raise ValueError(f"{path}: missing requested variants: {', '.join(missing)}")
    return report


def render_plot(report: Mapping[str, Any], output: Path) -> None:
    """Write a two-panel PNG comparing overall and category performance."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output.parent.mkdir(parents=True, exist_ok=True)
    task_quality = report["task_quality"]

    figure, (overall_axis, category_axis) = plt.subplots(
        1,
        2,
        figsize=(16, 6.8),
        gridspec_kw={"width_ratios": [0.8, 2.2]},
    )

    x_overall = np.arange(3, dtype=float)
    width = 0.24
    offsets = (-width, 0.0, width)
    for variant, offset in zip(VARIANTS, offsets, strict=True):
        summary = task_quality[variant]["overall"]
        values = [
            100.0 * summary["mean_score"],
            100.0 * summary["pass_rate"],
            100.0 * summary["generation_truncation_rate"],
        ]
        bars = overall_axis.bar(
            x_overall + offset,
            values,
            width,
            label=VARIANT_LABELS[variant],
            color=VARIANT_COLORS[variant],
        )
        overall_axis.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    overall_axis.set_title("Overall performance", fontweight="bold")
    overall_axis.set_xticks(
        x_overall,
        ("Mean task score", "Strict pass rate", "Truncated"),
    )
    overall_axis.set_ylabel("Percent")
    overall_axis.set_ylim(0, 108)
    overall_axis.grid(axis="y", alpha=0.22)

    x_category = np.arange(len(CATEGORIES), dtype=float)
    category_values: dict[str, list[float]] = {}
    for variant, offset in zip(VARIANTS, offsets, strict=True):
        values = [
            100.0 * task_quality[variant]["by_category"][category]["pass_rate"]
            for category in CATEGORIES
        ]
        category_values[variant] = values
        category_axis.bar(
            x_category + offset,
            values,
            width,
            label=VARIANT_LABELS[variant],
            color=VARIANT_COLORS[variant],
        )
    for category_index in range(len(CATEGORIES)):
        values = [category_values[variant][category_index] for variant in VARIANTS]
        if max(values) - min(values) < 1e-9:
            value = values[0]
            category_axis.text(
                x_category[category_index],
                max(2.0, value + 1.5),
                f"all: {value:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#374151",
            )
    category_axis.set_title(
        "Strict pass rate by capability (5 cases each)\n"
        "Zero-height groups are labeled explicitly",
        fontweight="bold",
    )
    category_axis.set_xticks(
        x_category,
        [CATEGORY_LABELS[category] for category in CATEGORIES],
        rotation=38,
        ha="right",
    )
    category_axis.set_ylim(0, 108)
    category_axis.set_ylabel("Pass rate (%)")
    category_axis.grid(axis="y", alpha=0.22)
    category_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False)

    figure.suptitle(
        "Qwen3-4B Instruct → Thinking: prompt-memory benchmark",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.01,
        "Greedy decoding. Native means Thinking prefills its own prefix. "
        "Mapped and direct reuse the Instruct prefix cache.",
        ha="center",
        fontsize=9,
        color="#4B5563",
    )
    figure.tight_layout(rect=(0, 0.09, 1, 0.93))
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def render_markdown(
    report: Mapping[str, Any],
    results: Sequence[Mapping[str, Any]],
    *,
    plot_reference: str,
) -> str:
    task_quality = report["task_quality"]
    fidelity = report.get("native_cache_fidelity", {})
    first = results[0] if results else {}

    lines = [
        "# Qwen3-4B Instruct-to-Thinking prompt-memory benchmark",
        "",
        "## Result",
        "",
        f"![Three-arm prompt-memory benchmark]({plot_reference})",
        "",
        "The benchmark contains 40 cases, five for each of eight capabilities. "
        "Only the prefix is cached. Thinking then consumes the probe and generates greedily.",
        "",
        "| Cache path | Mean task score | Strict pass rate (95% Wilson CI) | Truncated |",
        "|---|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        overall = task_quality[variant]["overall"]
        interval = overall["pass_rate_wilson_95"]
        ci = (
            f" [{_percent(interval[0])}, {_percent(interval[1])}]" if interval is not None else ""
        )
        lines.append(
            f"| {VARIANT_LABELS[variant]} | {_percent(overall['mean_score'])} | "
            f"{_percent(overall['pass_rate'])}{ci} | "
            f"{_percent(overall['generation_truncation_rate'])} |"
        )

    lines.extend(
        [
            "",
            "## Capability breakdown",
            "",
            "Strict pass rates are descriptive because each category has only five cases.",
            "",
            "| Capability | Thinking native | Mapped | Direct |",
            "|---|---:|---:|---:|",
        ]
    )
    for category in CATEGORIES:
        values = [
            _percent(task_quality[variant]["by_category"][category]["pass_rate"])
            for variant in VARIANTS
        ]
        lines.append(f"| {CATEGORY_LABELS[category]} | " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            "## Behavioral agreement with native Thinking",
            "",
            "These metrics compare generated behavior, not only whether the final answer passed.",
            "",
            "| Cache path | Exact response agreement | First-token agreement | "
            "Continuation-token agreement |",
            "|---|---:|---:|---:|",
        ]
    )
    for variant in ("mapped", "direct"):
        summary = fidelity[variant]
        lines.append(
            f"| {VARIANT_LABELS[variant]} | "
            f"{_percent(summary['native_response_exact_agreement']['rate'])} | "
            f"{_percent(summary['native_first_token_agreement']['rate'])} | "
            f"{_percent(summary['native_continuation_token_agreement_mean'])} |"
        )

    no_context = task_quality.get("no_context", {}).get("overall")
    if no_context is not None:
        lines.extend(
            [
                "",
                "## Context-necessity control",
                "",
                f"The probe-only `no_context` arm scored {_percent(no_context['mean_score'])} "
                f"with a {_percent(no_context['pass_rate'])} strict pass rate. "
                "A high score here would mean some cases do not actually test cache memory.",
            ]
        )

    lines.extend(_failure_section(report, results))
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Source: `{first.get('source_model_id', 'unknown')}@"
            f"{_short_revision(first.get('source_revision'))}`",
            f"- Target: `{first.get('target_model_id', 'unknown')}@"
            f"{_short_revision(first.get('target_revision'))}`",
            f"- Mapper SHA-256: `{first.get('mapper_sha256', 'unknown')}`",
            f"- Runtime: `{first.get('runtime_dtype', 'unknown')}`, "
            f"`{first.get('attention_implementation', 'unknown')}` attention, "
            f"greedy decoding, maximum {first.get('max_new_tokens', 'unknown')} generated tokens",
            f"- Cases: {report.get('case_count', 'unknown')}; "
            f"result rows: {report.get('result_count', 'unknown')}",
            "",
            "## Interpretation limit",
            "",
            "This is a small functional sanity benchmark. It measures whether cached prompt "
            "information remains usable, but it does not replace the KL32 trajectory gate, "
            "long-context evaluation, latency measurement, or a larger blinded benchmark.",
            "",
        ]
    )
    return "\n".join(lines)


def _failure_section(
    report: Mapping[str, Any], results: Sequence[Mapping[str, Any]]
) -> list[str]:
    failed = {
        variant: [
            str(row["case_id"])
            for row in report.get("case_scores", [])
            if row.get("variant") == variant and not row.get("passed")
        ]
        for variant in VARIANTS
    }
    truncated = {
        variant: [
            str(row["case_id"])
            for row in results
            if row.get("variant") == variant and row.get("generation_truncated") is True
        ]
        for variant in VARIANTS
    }
    lines = [
        "",
        "## Failed and truncated cases",
        "",
        "| Cache path | Failed | Truncated |",
        "|---|---:|---:|",
    ]
    for variant in VARIANTS:
        lines.append(
            f"| {VARIANT_LABELS[variant]} | {len(failed[variant])} | {len(truncated[variant])} |"
        )
    lines.extend(["", "<details>", "<summary>Case IDs</summary>", ""])
    for variant in VARIANTS:
        failures = ", ".join(f"`{case_id}`" for case_id in failed[variant]) or "none"
        truncations = ", ".join(f"`{case_id}`" for case_id in truncated[variant]) or "none"
        lines.append(f"- **{VARIANT_LABELS[variant]} failures:** {failures}")
        lines.append(f"- **{VARIANT_LABELS[variant]} truncations:** {truncations}")
    lines.extend(["", "</details>"])
    return lines


def _percent(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.1f}%"


def _short_revision(value: Any) -> str:
    text = str(value or "unknown")
    return text[:12] if text != "unknown" else text


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="functional report JSON")
    parser.add_argument("--results", type=Path, required=True, help="functional result JSONL")
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--output-plot", type=Path, required=True)
    args = parser.parse_args(argv)

    report = load_report(args.report)
    results = read_jsonl(args.results)
    render_plot(report, args.output_plot)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    relative_plot = Path(os.path.relpath(args.output_plot, start=args.output_md.parent)).as_posix()
    markdown = render_markdown(report, results, plot_reference=relative_plot)
    args.output_md.write_text(markdown, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
