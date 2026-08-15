from __future__ import annotations

import json
from pathlib import Path

import pytest

from router.research.real_kv_transfer.functional_benchmark import CATEGORIES
from router.research.real_kv_transfer.functional_benchmark_report import (
    VARIANTS,
    load_report,
    main,
)


def _summary(value: float) -> dict[str, object]:
    return {
        "n": 5,
        "mean_score": value,
        "pass_rate": value,
        "pass_rate_wilson_95": [max(0.0, value - 0.1), min(1.0, value + 0.1)],
        "generation_truncation_rate": 0.0,
    }


def _report() -> dict[str, object]:
    task_quality = {
        variant: {
            "overall": _summary(value),
            "by_category": {category: _summary(value) for category in CATEGORIES},
        }
        for variant, value in zip(VARIANTS, (1.0, 0.8, 0.6), strict=True)
    }
    task_quality["no_context"] = {
        "overall": _summary(0.1),
        "by_category": {category: _summary(0.1) for category in CATEGORIES},
    }
    fidelity = {
        variant: {
            "native_response_exact_agreement": {"rate": value},
            "native_first_token_agreement": {"rate": value},
            "native_continuation_token_agreement_mean": value,
        }
        for variant, value in (("mapped", 0.75), ("direct", 0.5))
    }
    return {
        "schema_version": "kv-transfer-functional-report/v1",
        "case_count": 40,
        "result_count": 160,
        "task_quality": task_quality,
        "native_cache_fidelity": fidelity,
        "case_scores": [
            {"case_id": "exact_recall_01", "variant": variant, "passed": variant != "direct"}
            for variant in VARIANTS
        ],
    }


def test_renderer_writes_markdown_and_graph(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    report_path = tmp_path / "report.json"
    results_path = tmp_path / "results.jsonl"
    markdown_path = tmp_path / "report" / "RESULTS.md"
    plot_path = tmp_path / "report" / "figures" / "comparison.png"
    report_path.write_text(json.dumps(_report()), encoding="utf-8")
    result = {
        "case_id": "exact_recall_01",
        "variant": "direct",
        "source_model_id": "Qwen/source",
        "source_revision": "a" * 40,
        "target_model_id": "Qwen/target",
        "target_revision": "b" * 40,
        "mapper_sha256": "c" * 64,
        "runtime_dtype": "bfloat16",
        "attention_implementation": "sdpa",
        "max_new_tokens": 512,
        "generation_truncated": True,
    }
    results_path.write_text(json.dumps(result) + "\n", encoding="utf-8")

    assert (
        main(
            [
                "--report",
                str(report_path),
                "--results",
                str(results_path),
                "--output-md",
                str(markdown_path),
                "--output-plot",
                str(plot_path),
            ]
        )
        == 0
    )

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Thinking native prefill" in markdown
    assert "Instruct mapped to Thinking" in markdown
    assert "Instruct direct reuse" in markdown
    assert "figures/comparison.png" in markdown
    assert "| Instruct direct reuse | 1 | 1 |" in markdown
    assert "**Instruct direct reuse failures:** `exact_recall_01`" in markdown
    assert "**Instruct direct reuse truncations:** `exact_recall_01`" in markdown
    assert plot_path.stat().st_size > 10_000


def test_load_report_rejects_missing_requested_variant(tmp_path: Path) -> None:
    report = _report()
    del report["task_quality"]["mapped"]  # type: ignore[index]
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="missing requested variants: mapped"):
        load_report(path)
