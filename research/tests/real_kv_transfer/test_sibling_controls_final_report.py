"""Synthetic-fixture tests for the sibling-controls final report generator."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from router.research.real_kv_transfer.sibling_controls_final_report import (
    FinalReportThresholds,
    build_summary,
    decide_outcome,
    generate,
    load_input,
    main,
    render_markdown,
)

TASKS = ("niah_single_2", "niah_multivalue")
CONTEXTS = (4096, 8192)
VARIANTS = ("target_native", "direct", "mapped", "no_context", "shuffled_cache")


def _variant_row(variant: str, f1: float, **overrides: Any) -> dict[str, Any]:
    row = {
        "variant": variant,
        "count": 200,
        "exact_set_match": f1,
        "precision": f1,
        "recall": f1,
        "f1": f1,
        "official_ruler_containment_score": f1 * 100,
        "hallucinated_count": 2,
        "missing_count": 3,
        "generation_truncation_rate": 0.0,
        "mean_kl32": 0.4,
        "mean_first_token_kl": 0.05,
        "mean_first_token_top1_agreement": 0.95,
        "mean_continuation_token_agreement": 0.9,
    }
    row.update(overrides)
    return row


def make_ruler_report() -> dict[str, Any]:
    scores = {
        "target_native": 0.95,
        "direct": 0.9,
        "mapped": 0.93,
        "no_context": 0.02,
        "shuffled_cache": 0.03,
    }
    return {
        "schema_version": "kv-transfer-ruler-recall-evaluation/v1",
        "per_example": [],
        "aggregates": {
            "variant": [_variant_row(v, s) for v, s in sorted(scores.items())],
            "variant_task": [
                _variant_row(v, s, task=task, count=100)
                for v, s in sorted(scores.items())
                for task in TASKS
            ],
            "variant_context": [
                _variant_row(v, s, context_length=ctx, count=100)
                for v, s in sorted(scores.items())
                for ctx in CONTEXTS
            ],
            "variant_task_context": [],
            "variant_position": [
                _variant_row(v, s, position_bin=bin_name, count=70)
                for v, s in sorted(scores.items())
                for bin_name in ("early", "middle", "late")
            ],
            "variant_task_position": [],
        },
        "validity": {
            "missing_required_rows": [],
            "token_hash_mismatches": 0,
            "generation_truncation_rate": 0.0,
            "generation_truncation_rate_max": 0.01,
            "generation_truncation_gate_passed": True,
            "retention_interpretable": True,
        },
        "native_relative": [
            {
                "variant": "mapped",
                "native_ratio": 0.98,
                "native_delta": -0.02,
                "paired_f1_delta_bootstrap_95ci": [-0.04, 0.01],
                "floor_normalized_retention": 0.978,
            },
            {
                "variant": "direct",
                "native_ratio": 0.947,
                "native_delta": -0.05,
                "paired_f1_delta_bootstrap_95ci": [-0.08, -0.02],
                "floor_normalized_retention": 0.946,
            },
        ],
        "fidelity_link": [],
    }


def make_acceptance(candidate: str, outcome: str = "pass_ruler_pilot") -> dict[str, Any]:
    return {
        "schema_version": "kv-transfer-ruler-recall-acceptance/v1",
        "outcome": outcome,
        "passed": outcome == "pass_ruler_pilot",
        "scope": "ruler_recall_pilot",
        "candidate_variant": candidate,
        "thresholds": {"aggregate_noninferiority_margin": 0.05},
        "checks": [],
        "next_stage": "confirmation",
    }


def make_longbench_report() -> dict[str, Any]:
    def variant(accuracy: float) -> dict[str, Any]:
        return {
            "total": 60,
            "correct": round(accuracy * 60),
            "accuracy": accuracy,
            "malformed": 0,
            "malformed_rate": 0.0,
            "truncation_rate": 0.0,
        }

    return {
        "schema_version": "kv-transfer-longbench-v2-report/v2",
        "case_count": 60,
        "variants": {
            "target_native": variant(0.55),
            "direct": variant(0.50),
            "mapped": variant(0.53),
        },
        "mapped_minus_native_bootstrap_ci": [-0.04, 0.02],
        "optimized_minus_native": None,
        "optimized_minus_native_bootstrap_ci": [None, None],
        "improvement_over_direct": 0.03,
        "disagreements": ["case_7", "case_21"],
        "category_slices": {
            "Single-Document QA": {"target_native": 0.6, "mapped": 0.6, "direct": 0.5},
            "Multi-Document QA": {"target_native": 0.5, "mapped": 0.5, "direct": 0.5},
        },
        "length_slices": {
            "short": {"target_native": 0.6, "mapped": 0.55, "direct": 0.5},
            "medium": {"target_native": 0.5, "mapped": 0.51, "direct": 0.5},
        },
    }


def _timing(mean: float) -> dict[str, Any]:
    return {
        "phase": "x",
        "warmups": 10,
        "repetitions": 30,
        "p50_ms": mean,
        "p95_ms": mean * 1.2,
        "p99_ms": mean * 1.3,
        "mean_ms": mean,
        "std_ms": 0.5,
        "min_ms": mean * 0.9,
        "max_ms": mean * 1.4,
    }


def _ttft_method(mean: float, *, native: bool = False) -> dict[str, Any]:
    total_seconds = mean / 1000.0
    return {
        "e2e": _timing(mean),
        "source_gpu_p50_ms": 0.0 if native else 10.0,
        "target_gpu_p50_ms": mean if native else mean - 10.0,
        "transferred_bytes": 0 if native else 1_048_576,
        "peak_allocated_gpu_memory_bytes": {"cuda:0": 100, "cuda:1": 200},
        "absolute_ms_saved_vs_target_native_p50": 0.0 if native else 40.0 - mean,
        "speedup_vs_target_native_p50": 1.0 if native else 40.0 / mean,
        "gpu_seconds_mean": {
            "source_gpu_seconds": 0.0 if native else 0.01,
            "target_gpu_seconds": total_seconds,
            "total_gpu_seconds": total_seconds + (0.0 if native else 0.01),
        },
        "dollars_per_1000_requests_p50": 0.02,
        "dollars_per_1000_requests_mean": 0.02,
        "reserved_capacity_cost": {
            "reserved_gpu_count": 2,
            "dollars_per_1000_requests_mean": 0.05,
        },
    }


def make_ttft_report() -> dict[str, Any]:
    return {
        "schema_version": "qwen3-4b-split-gpu-ttft-cost/v1",
        "status": "complete",
        "pricing_assumptions": {
            "gpu_hourly_price_usd": 2.0,
            "price_applies_to": "summed GPU-seconds, not multiplied by GPU count",
            "gpu_count": 2,
        },
        "cells": [
            {
                "prefix_length": 2048,
                "transferred_bytes": 1_048_576,
                "component_timings": {"ridge_mapping_only": _timing(3.0)},
                "methods": {
                    "target_native": _ttft_method(40.0, native=True),
                    "direct": _ttft_method(18.0),
                    "ridge_mapped": _ttft_method(22.0),
                },
            }
        ],
        "break_even": {
            "direct": {"status": "crossover", "prefix_length": 2048},
            "ridge_mapped": {"status": "crossover", "prefix_length": 2048},
        },
        "break_even_cost": {
            "direct": {"status": "no_crossover", "best_observed_prefix_length": 2048},
            "ridge_mapped": {"status": "no_crossover", "best_observed_prefix_length": 2048},
        },
    }


def make_metadata() -> dict[str, Any]:
    return {
        "schema_version": "kv-transfer-sibling-controls-metadata/v1",
        "title": "Qwen3-4B Instruct to Thinking sibling controls",
        "models": {
            "source": {
                "model_id": "Qwen/Qwen3-4B-Instruct-2507",
                "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
            },
            "target": {
                "model_id": "Qwen/Qwen3-4B-Thinking-2507",
                "revision": "768f209d9ea81521153ed38c47d515654e938aea",
            },
        },
        "mapper": {
            "rationale": "k=8 chosen by frozen lowest held-out prefix NLL.",
            "selected_k": 8,
            "sha256": "a" * 64,
        },
        "audit": {
            "statement": "All stage artifacts and checksums verified before analysis.",
            "checks": ["SHA256SUMS verified", "frozen protocol untouched"],
        },
        "protocol": {
            "summary": "Frozen sibling protocol with five paired arms.",
            "path": "configs/kv-transfer/qwen3-4b-instruct-thinking-sibling-protocol.json",
        },
        "commands": ["PYTHONPATH=research python -m router.research.real_kv_transfer ..."],
        "hashes": {"protocol.json": "b" * 64, "cases.jsonl": "c" * 64},
        "limitations": ["Single H100 host measurement."],
    }


@pytest.fixture()
def fixture_paths(tmp_path: Path) -> dict[str, Path]:
    payloads = {
        "metadata": make_metadata(),
        "ruler_report": make_ruler_report(),
        "ruler_acceptance_candidate": make_acceptance("mapped"),
        "ruler_acceptance_direct": make_acceptance("direct_baseline"),
        "longbench_report": make_longbench_report(),
        "ttft_cost": make_ttft_report(),
    }
    paths = {}
    for name, payload in payloads.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths[name] = path
    paths["output_dir"] = tmp_path / "out"
    return paths


def _generate(paths: dict[str, Path], **kwargs: Any) -> dict[str, Any]:
    return generate(
        metadata=paths["metadata"],
        ruler_report=paths["ruler_report"],
        ruler_acceptance_candidate=paths["ruler_acceptance_candidate"],
        ruler_acceptance_direct=paths["ruler_acceptance_direct"],
        longbench_report=paths["longbench_report"],
        ttft_cost=paths["ttft_cost"],
        output_dir=paths["output_dir"],
        **kwargs,
    )


def _rewrite(paths: dict[str, Path], role: str, payload: dict[str, Any]) -> None:
    paths[role].write_text(json.dumps(payload), encoding="utf-8")


def test_pass_verdict_and_outputs(fixture_paths: dict[str, Path]) -> None:
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "pass"
    assert summary["passed"] is True
    written = json.loads((fixture_paths["output_dir"] / "summary.json").read_text())
    assert written["schema_version"] == "kv-transfer-sibling-controls-final-summary/v1"
    assert written["outcome"] == "pass"
    markdown = (fixture_paths["output_dir"] / "RESULTS.md").read_text()
    assert "Qwen/Qwen3-4B-Instruct-2507" in markdown
    assert "cdbee75f17c01a7cc42f958dc650907174af0554" in markdown
    assert "k=8" in markdown
    assert "## RULER recall" in markdown
    assert "### By needle position" in markdown
    assert "## LongBench v2" in markdown
    assert "case_7" in markdown
    assert "## TTFT and cost" in markdown
    assert "Mapping-only latency" in markdown
    assert "$/1000" in markdown
    assert "## Limitations" in markdown
    assert "`pass`" in markdown


def test_every_input_hash_recorded(fixture_paths: dict[str, Path]) -> None:
    summary = _generate(fixture_paths)
    roles = {item["role"] for item in summary["inputs"]}
    assert roles == {
        "metadata",
        "ruler_report",
        "ruler_acceptance_candidate",
        "ruler_acceptance_direct",
        "longbench_report",
        "ttft_cost",
    }
    assert all(len(item["sha256"]) == 64 for item in summary["inputs"])


def test_validity_failure_never_passes(fixture_paths: dict[str, Path]) -> None:
    report = make_ruler_report()
    report["validity"]["token_hash_mismatches"] = 3
    _rewrite(fixture_paths, "ruler_report", report)
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "invalid_experiment"
    assert summary["conclusion"] == "inconclusive"
    assert summary["passed"] is False
    assert any("ruler_token_hashes" in reason for reason in summary["reasons"])


def test_invalid_acceptance_is_invalid_experiment(fixture_paths: dict[str, Path]) -> None:
    _rewrite(
        fixture_paths,
        "ruler_acceptance_candidate",
        make_acceptance("mapped", outcome="invalid_experiment"),
    )
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "invalid_experiment"


def test_wide_ci_is_never_accepted(fixture_paths: dict[str, Path]) -> None:
    report = make_ruler_report()
    report["native_relative"][0]["paired_f1_delta_bootstrap_95ci"] = [-0.04, 0.30]
    _rewrite(fixture_paths, "ruler_report", report)
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "inconclusive"
    assert summary["passed"] is False
    assert any("ci_width" in reason for reason in summary["reasons"])


def test_missing_ci_is_never_accepted(fixture_paths: dict[str, Path]) -> None:
    longbench = make_longbench_report()
    longbench["mapped_minus_native_bootstrap_ci"] = [None, None]
    _rewrite(fixture_paths, "longbench_report", longbench)
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "inconclusive"


def test_acceptance_reject_yields_reject(fixture_paths: dict[str, Path]) -> None:
    _rewrite(
        fixture_paths, "ruler_acceptance_candidate", make_acceptance("mapped", outcome="reject")
    )
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "reject"
    assert any("rejected" in reason for reason in summary["reasons"])


def test_clearly_inferior_interval_rejects(fixture_paths: dict[str, Path]) -> None:
    report = make_ruler_report()
    report["native_relative"][0]["paired_f1_delta_bootstrap_95ci"] = [-0.20, -0.12]
    _rewrite(fixture_paths, "ruler_report", report)
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "reject"


def test_longbench_inferior_interval_rejects(fixture_paths: dict[str, Path]) -> None:
    longbench = make_longbench_report()
    longbench["mapped_minus_native_bootstrap_ci"] = [-0.20, -0.10]
    _rewrite(fixture_paths, "longbench_report", longbench)
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "reject"


def test_quality_gate_below_margin_is_inconclusive(fixture_paths: dict[str, Path]) -> None:
    # Lower bound below the margin but interval still straddles it: not enough
    # evidence to accept, not proof of inferiority either.
    report = make_ruler_report()
    report["native_relative"][0]["paired_f1_delta_bootstrap_95ci"] = [-0.09, 0.01]
    _rewrite(fixture_paths, "ruler_report", report)
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "inconclusive"


def test_malformed_rate_gate(fixture_paths: dict[str, Path]) -> None:
    longbench = make_longbench_report()
    longbench["variants"]["mapped"]["malformed_rate"] = 0.20
    _rewrite(fixture_paths, "longbench_report", longbench)
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "invalid_experiment"


def test_incomplete_ttft_run_is_invalid(fixture_paths: dict[str, Path]) -> None:
    ttft = make_ttft_report()
    ttft["status"] = "running"
    _rewrite(fixture_paths, "ttft_cost", ttft)
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "invalid_experiment"


def test_wrong_schema_is_invalid(fixture_paths: dict[str, Path]) -> None:
    longbench = make_longbench_report()
    longbench["schema_version"] = "something-else/v9"
    _rewrite(fixture_paths, "longbench_report", longbench)
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "invalid_experiment"


def test_candidate_variant_mismatch_is_invalid(fixture_paths: dict[str, Path]) -> None:
    _rewrite(fixture_paths, "ruler_acceptance_candidate", make_acceptance("ridge_nn"))
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "invalid_experiment"


def test_missing_metadata_keys_is_invalid(fixture_paths: dict[str, Path]) -> None:
    metadata = make_metadata()
    del metadata["hashes"]
    _rewrite(fixture_paths, "metadata", metadata)
    summary = _generate(fixture_paths)
    assert summary["outcome"] == "invalid_experiment"


def test_control_variant_rejected_as_candidate(fixture_paths: dict[str, Path]) -> None:
    with pytest.raises(ValueError, match="distinct candidate arm"):
        _generate(fixture_paths, candidate="direct")


def test_missing_input_file_raises(fixture_paths: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_input("metadata", tmp_path / "does-not-exist.json")


def test_decide_outcome_priorities() -> None:
    validity_fail = [
        __import__(
            "router.research.real_kv_transfer.sibling_controls_final_report",
            fromlist=["Check"],
        ).Check("validity", "x", 1, "== 0", False)
    ]
    outcome, _ = decide_outcome(validity_fail, ["candidate clearly inferior"])
    assert outcome == "invalid_experiment"
    outcome, _ = decide_outcome([], ["candidate clearly inferior"])
    assert outcome == "reject"
    outcome, _ = decide_outcome([], [])
    assert outcome == "pass"


def test_thresholds_reject_negative_values() -> None:
    with pytest.raises(ValueError):
        FinalReportThresholds(max_ci_width=-0.1)


def test_summary_deterministic_apart_from_timestamp(fixture_paths: dict[str, Path]) -> None:
    first = _generate(fixture_paths)
    second = _generate(fixture_paths)
    for summary in (first, second):
        summary.pop("generated_at_utc")
    assert first == second


def test_markdown_renders_without_optional_sections(fixture_paths: dict[str, Path]) -> None:
    summary = _generate(fixture_paths)
    stripped = copy.deepcopy(summary)
    stripped["longbench"]["disagreements"] = []
    stripped["metadata"].pop("commands")
    markdown = render_markdown(stripped)
    assert "Cross-arm disagreements (0)" in markdown
    assert "- none" in markdown


def test_cli_pass_and_require_pass(fixture_paths: dict[str, Path], capsys: Any) -> None:
    argv = [
        "--metadata", str(fixture_paths["metadata"]),
        "--ruler-report", str(fixture_paths["ruler_report"]),
        "--ruler-acceptance-candidate", str(fixture_paths["ruler_acceptance_candidate"]),
        "--ruler-acceptance-direct", str(fixture_paths["ruler_acceptance_direct"]),
        "--longbench-report", str(fixture_paths["longbench_report"]),
        "--ttft-cost", str(fixture_paths["ttft_cost"]),
        "--output-dir", str(fixture_paths["output_dir"]),
    ]
    assert main(argv) == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["outcome"] == "pass"
    report = make_ruler_report()
    report["native_relative"][0]["paired_f1_delta_bootstrap_95ci"] = [-0.30, -0.20]
    _rewrite(fixture_paths, "ruler_report", report)
    assert main(argv) == 0
    assert main([*argv, "--require-pass"]) == 1


def test_cli_missing_input_exits_2(fixture_paths: dict[str, Path], tmp_path: Path) -> None:
    argv = [
        "--metadata", str(tmp_path / "missing.json"),
        "--ruler-report", str(fixture_paths["ruler_report"]),
        "--ruler-acceptance-candidate", str(fixture_paths["ruler_acceptance_candidate"]),
        "--ruler-acceptance-direct", str(fixture_paths["ruler_acceptance_direct"]),
        "--longbench-report", str(fixture_paths["longbench_report"]),
        "--ttft-cost", str(fixture_paths["ttft_cost"]),
        "--output-dir", str(fixture_paths["output_dir"]),
    ]
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2


def test_ttft_summary_contains_required_cost_fields(fixture_paths: dict[str, Path]) -> None:
    summary = _generate(fixture_paths)
    cell = summary["ttft_cost"]["cells"][0]
    assert cell["mapping_only_ms"]["mean_ms"] == 3.0
    mapped = cell["methods"]["ridge_mapped"]
    for field in (
        "ttft_mean_ms",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "absolute_ms_saved_vs_target_native_p50",
        "speedup_vs_target_native_p50",
        "source_gpu_seconds_mean",
        "target_gpu_seconds_mean",
        "total_gpu_seconds_mean",
        "transferred_bytes",
        "peak_allocated_gpu_memory_bytes",
        "dollars_per_1000_requests_mean",
        "reserved_capacity_cost",
    ):
        assert mapped[field] is not None
    assert summary["ttft_cost"]["break_even_latency"]["status"] == "crossover"
    assert summary["ttft_cost"]["break_even_cost"]["status"] == "no_crossover"
    assert summary["ttft_cost"]["break_even_latency_by_method"]["direct"]["status"] == "crossover"


def test_optimized_mapped_candidate_uses_optimized_ci(fixture_paths: dict[str, Path]) -> None:
    longbench = make_longbench_report()
    longbench["variants"]["optimized_mapped"] = dict(longbench["variants"]["mapped"])
    longbench["optimized_minus_native_bootstrap_ci"] = [-0.03, 0.02]
    _rewrite(fixture_paths, "longbench_report", longbench)
    _rewrite(fixture_paths, "ruler_acceptance_candidate", make_acceptance("optimized_mapped"))
    ruler = make_ruler_report()
    ruler["native_relative"].append(
        {
            "variant": "optimized_mapped",
            "native_ratio": 0.99,
            "native_delta": -0.01,
            "paired_f1_delta_bootstrap_95ci": [-0.03, 0.01],
            "floor_normalized_retention": 0.99,
        }
    )
    ruler["aggregates"]["variant"].append(_variant_row("optimized_mapped", 0.94))
    _rewrite(fixture_paths, "ruler_report", ruler)
    ttft = make_ttft_report()
    ttft["cells"][0]["methods"]["optimized_mapped"] = _ttft_method(25.0)
    ttft["cells"][0]["component_timings"]["optimized_mapped_mapping_only"] = _timing(4.0)
    ttft["break_even"]["optimized_mapped"] = {"status": "crossover", "prefix_length": 2048}
    ttft["break_even_cost"]["optimized_mapped"] = {"status": "no_crossover"}
    _rewrite(fixture_paths, "ttft_cost", ttft)
    summary = _generate(fixture_paths, candidate="optimized_mapped")
    assert summary["outcome"] == "pass"
    assert summary["longbench"]["candidate_minus_native_bootstrap_ci"] == [-0.03, 0.02]
    assert summary["ttft_cost"]["candidate_method"] == "optimized_mapped"
    assert set(summary["ttft_cost"]["cells"][0]["methods"]) == {
        "target_native", "direct", "ridge_mapped", "optimized_mapped"
    }


def test_build_summary_rejects_unknown_candidate(fixture_paths: dict[str, Path]) -> None:
    inputs = {
        "metadata_input": load_input("metadata", fixture_paths["metadata"]),
        "ruler_report_input": load_input("ruler_report", fixture_paths["ruler_report"]),
        "ruler_acceptance_candidate_input": load_input(
            "ruler_acceptance_candidate", fixture_paths["ruler_acceptance_candidate"]
        ),
        "ruler_acceptance_direct_input": load_input(
            "ruler_acceptance_direct", fixture_paths["ruler_acceptance_direct"]
        ),
        "longbench_report_input": load_input(
            "longbench_report", fixture_paths["longbench_report"]
        ),
        "ttft_cost_input": load_input("ttft_cost", fixture_paths["ttft_cost"]),
    }
    with pytest.raises(ValueError, match="no TTFT method mapping"):
        build_summary(candidate="mystery_arm", **inputs)
