from __future__ import annotations

import json
from typing import Any

from router.research.real_kv_transfer.llama_8b_to_70b_acceptance import (
    MANIFEST_SCHEMA,
    MANIFEST_SCHEMA_V2,
    build_acceptance_report,
    main,
)


def _benchmark(sample_count: int, *, ruler: bool) -> dict[str, Any]:
    if ruler:
        counts = {
            "task:niah_multikey_1": 20,
            "task:niah_multiquery": 20,
            "task:niah_multivalue": 20,
            "task:niah_single_2": 20,
            "context_length:8192": 80,
        }
    else:
        counts = {
            "category:Code Repository Understanding": 7,
            "category:Long In-context Learning": 15,
            "category:Long Structured Data Understanding": 1,
            "category:Long-dialogue History Understanding": 7,
            "category:Multi-Document QA": 15,
            "category:Single-Document QA": 15,
            "length_bucket:medium": 43,
            "length_bucket:short": 17,
        }
    return {
        "native_score": 0.80,
        "candidate_score": 0.78,
        "sample_count": sample_count,
        "quality_retention": 0.975,
        "paired_ci_95": [0.955, 0.99],
        "critical_slices": [
            {
                "name": name,
                "quality_retention": 0.96,
                "sample_count": count,
            }
            for name, count in counts.items()
        ],
        "expected_slice_counts": counts,
    }


def _manifest() -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA,
        "mapped_no_native_prefill": True,
        "declared_context_lengths": [8192, 32768],
        "latency": {
            "by_context_length": [
                {"context_length": 8192, "paired_median_ttft_ratio": 0.40},
                {"context_length": 32768, "paired_median_ttft_ratio": 0.49},
            ]
        },
        "end_to_end_latency": {
            "native_median_ms": 9000.0,
            "mapped_median_ms": 5000.0,
        },
        "memory": {
            "native_peak_gpu_memory_gib": 141.0,
            "mapped_peak_gpu_memory_gib": 146.0,
            "longbench_peak_cuda_allocated_bytes_by_variant_device": {
                "target_native": {
                    "0": {
                        "max_allocated_bytes": 1000,
                        "median_allocated_bytes": 900.0,
                        "sample_count": 2,
                    }
                },
                "saliency_repaired_kv": {
                    "0": {
                        "max_allocated_bytes": 800,
                        "median_allocated_bytes": 700.0,
                        "sample_count": 2,
                    }
                },
            },
        },
        "benchmarks": {
            "ruler": _benchmark(80, ruler=True),
            "real_workload": _benchmark(60, ruler=False),
        },
        "validity": {
            "controls_passed": True,
            "controls_artifact_validated": True,
            "frozen_cases_verified": True,
            "artifact_identities_verified": True,
            "hashes_verified": True,
            "truncation_passed": True,
            "completeness_passed": True,
        },
        "regression_tests_passed": True,
        "source_artifacts": {
            **{
                name: {
                    "path": f"/{name}.json",
                    "sha256": "a" * 64,
                    "expected_sha256": "a" * 64,
                }
                for name in (
                    "ruler",
                    "longbench",
                    "controls",
                    "freeze_manifest",
                    "method_lock",
                )
            },
            "method_amendments": [
                {
                    "path": "/amendment.json",
                    "sha256": "e" * 64,
                    "expected_sha256": "e" * 64,
                }
            ],
        },
        "frozen_cases": {
            "ruler": {
                "path": "/ruler.jsonl",
                "sha256": "b" * 64,
                "expected_sha256": "b" * 64,
                "case_count": 80,
            },
            "longbench": {
                "path": "/longbench.jsonl",
                "sha256": "c" * 64,
                "expected_sha256": "c" * 64,
                "case_count": 60,
            },
            "calibration": {
                "path": "/calibration.jsonl",
                "sha256": "d" * 64,
                "expected_sha256": "d" * 64,
                "case_count": 60,
            },
        },
    }


def _helmet_benchmark() -> dict[str, Any]:
    counts = {
        "context_length:65536": 229,
        "split:longbook_choice_eng": 229,
    }
    return {
        "metric_protocol": {
            "primary": "official_10_token_greedy_generation_with_pinned_helmet_parser",
            "metric": "exact_match",
            "maximum_new_tokens": 10,
            "bootstrap": {
                "method": "paired_percentile_relative_retention",
                "seed": 43,
                "resamples": 10_000,
            },
            "auxiliary": "constrained_abcd_first_token_logits",
        },
        "official_audit_evidence": {
            "target_artifact_path": "/helmet-target.json",
            "target_artifact_sha256": "a" * 64,
            "expected_target_artifact_sha256": "a" * 64,
            "report_path": "/helmet-report.json",
            "report_sha256": "9" * 64,
            "expected_report_sha256": "9" * 64,
            "report_schema_version": "kv-transfer-helmet-longqa-report/v1",
            "raw_rows_recomputed": True,
            "bootstrap_seed": 43,
            "bootstrap_resamples": 10_000,
        },
        "native_correct": 183,
        "candidate_correct": 183,
        "native_score": 183 / 229,
        "candidate_score": 183 / 229,
        "sample_count": 229,
        "quality_retention": 1.0,
        "paired_ci_95": [1.0, 1.0],
        "critical_slices": [
            {
                "name": name,
                "quality_retention": 1.0,
                "sample_count": count,
            }
            for name, count in counts.items()
        ],
        "expected_slice_counts": counts,
        "provenance": {
            "benchmark": "HELMET",
            "task": "infbench_choice_eng_65326",
            "source_dataset": "xinrongzhang2022/InfiniteBench",
            "source_split": "longbook_choice_eng",
            "helmet_revision": "aeadacc6593e9a222a84b0660b186a4e23d2efda",
            "source_dataset_revision": "90f0394333616266d9fe85824ceaf505093cbaa5",
            "context_length": 65536,
            "sample_count": 229,
            "metric": "exact_match",
            "shots": 2,
            "max_new_tokens": 10,
        },
    }


def _manifest_v2() -> dict[str, Any]:
    manifest = _manifest()
    manifest["schema_version"] = MANIFEST_SCHEMA_V2
    manifest["declared_context_lengths"] = [8192, 65536]
    manifest["latency"] = {
        "by_context_length": [
            {
                "context_length": 8192,
                "paired_median_ttft_ratio": 0.40,
                "pair_count": 80,
            },
            {
                "context_length": 65536,
                "paired_median_ttft_ratio": 0.49,
                "pair_count": 229,
            },
        ]
    }
    memory = manifest["memory"]
    assert isinstance(memory, dict)
    memory["helmet_longqa_peak_cuda_allocated_bytes_by_variant_device"] = {
        "target_native": {
            "0": {
                "max_allocated_bytes": 1000,
                "median_allocated_bytes": 900.0,
                "sample_count": 229,
            }
        },
        "mapped_cache": {
            "0": {
                "max_allocated_bytes": 800,
                "median_allocated_bytes": 700.0,
                "sample_count": 229,
            }
        },
    }
    del memory["longbench_peak_cuda_allocated_bytes_by_variant_device"]
    manifest["benchmarks"] = {
        "ruler": _benchmark(80, ruler=True),
        "helmet_longqa": _helmet_benchmark(),
    }
    sources = manifest["source_artifacts"]
    assert isinstance(sources, dict)
    sources["helmet_longqa"] = sources.pop("longbench")
    sources["helmet_longqa"].update(
        {
            "report_path": "/helmet-report.json",
            "report_sha256": "9" * 64,
            "expected_report_sha256": "9" * 64,
        }
    )
    frozen = manifest["frozen_cases"]
    assert isinstance(frozen, dict)
    frozen["helmet_longqa"] = {
        "path": "/helmet-longqa.jsonl",
        "sha256": "c" * 64,
        "expected_sha256": "c" * 64,
        "case_count": 229,
    }
    del frozen["longbench"]
    del frozen["calibration"]
    return manifest


def _failed_names(report: dict[str, object]) -> set[str]:
    checks = report["checks"]
    assert isinstance(checks, list)
    return {
        str(check["name"])
        for check in checks
        if isinstance(check, dict) and not check["passed"]
    }


def test_acceptance_passes_complete_manifest_at_all_thresholds() -> None:
    report = build_acceptance_report(_manifest())

    assert report["outcome"] == "pass"
    assert report["passed"] is True
    assert not _failed_names(report)


def test_v2_accepts_full_helmet_longqa_manifest() -> None:
    report = build_acceptance_report(_manifest_v2())

    assert report["schema_version"] == "llama-8b-to-70b-kv-acceptance/v2"
    assert report["outcome"] == "pass"
    assert not _failed_names(report)


def test_v2_requires_full_229_case_helmet_workload() -> None:
    manifest = _manifest_v2()
    helmet = manifest["benchmarks"]["helmet_longqa"]
    helmet["sample_count"] = 228

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "helmet_longqa_score_evidence_present" in _failed_names(report)


def test_v2_rejects_helmet_retention_and_ci_below_95_percent() -> None:
    manifest = _manifest_v2()
    helmet = manifest["benchmarks"]["helmet_longqa"]
    helmet["candidate_correct"] = 173
    helmet["candidate_score"] = 173 / 229
    helmet["quality_retention"] = 173 / 183
    helmet["paired_ci_95"] = [0.94, 0.95]
    helmet["critical_slices"][0]["quality_retention"] = 0.94

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "reject"
    assert {
        "helmet_longqa_quality_retention",
        "helmet_longqa_paired_ci_lower_bound",
        "helmet_longqa_critical_slice_retention",
    } <= _failed_names(report)


def test_v2_rejects_median_ttft_ratio_above_half() -> None:
    manifest = _manifest_v2()
    manifest["latency"]["by_context_length"][1]["paired_median_ttft_ratio"] = 0.501

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "reject"
    assert "paired_median_ttft_ratio_by_length" in _failed_names(report)


def test_v2_requires_exact_official_helmet_split_and_context_slices() -> None:
    manifest = _manifest_v2()
    helmet = manifest["benchmarks"]["helmet_longqa"]
    helmet["expected_slice_counts"]["context_length:65536"] = 228
    helmet["critical_slices"][0]["sample_count"] = 228

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "helmet_longqa_critical_slices_complete" in _failed_names(report)


def test_v2_requires_exact_pinned_helmet_provenance() -> None:
    manifest = _manifest_v2()
    helmet = manifest["benchmarks"]["helmet_longqa"]
    helmet["provenance"]["helmet_revision"] = "main"

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "helmet_longqa_official_provenance" in _failed_names(report)


def test_v2_requires_official_greedy_metric_bound_to_helmet_artifact() -> None:
    manifest = _manifest_v2()
    helmet = manifest["benchmarks"]["helmet_longqa"]
    helmet["metric_protocol"]["primary"] = "constrained_choice_logits"
    helmet["official_audit_evidence"]["target_artifact_sha256"] = "0" * 64

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "helmet_longqa_primary_metric_protocol" in _failed_names(report)


def test_v2_cross_binds_official_audit_report_to_source_artifacts() -> None:
    manifest = _manifest_v2()
    helmet = manifest["benchmarks"]["helmet_longqa"]
    helmet["official_audit_evidence"]["report_sha256"] = "8" * 64
    helmet["official_audit_evidence"]["expected_report_sha256"] = "8" * 64

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "helmet_longqa_primary_metric_protocol" in _failed_names(report)


def test_v2_rejects_impossible_or_inconsistent_helmet_score_arithmetic() -> None:
    manifest = _manifest_v2()
    helmet = manifest["benchmarks"]["helmet_longqa"]
    helmet["candidate_correct"] = 0
    helmet["candidate_score"] = 0.0
    helmet["quality_retention"] = 0.975

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "helmet_longqa_score_arithmetic" in _failed_names(report)


def test_v2_rejects_zero_quality_native_baseline() -> None:
    manifest = _manifest_v2()
    helmet = manifest["benchmarks"]["helmet_longqa"]
    helmet["native_correct"] = 0
    helmet["candidate_correct"] = 0
    helmet["native_score"] = 0.0
    helmet["candidate_score"] = 0.0

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "helmet_longqa_score_arithmetic" in _failed_names(report)


def test_v2_requires_sha_bound_helmet_source_and_frozen_cases() -> None:
    manifest = _manifest_v2()
    manifest["source_artifacts"]["helmet_longqa"]["expected_sha256"] = "0" * 64
    manifest["frozen_cases"]["helmet_longqa"]["case_count"] = 100

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "cryptographically_bound_evidence" in _failed_names(report)


def test_v2_allows_bound_longbench_only_as_optional_development_evidence() -> None:
    manifest = _manifest_v2()
    manifest["benchmarks"]["development"] = {
        "benchmark": "LongBench-v2",
        "role": "development_only",
    }
    manifest["source_artifacts"]["development"] = {
        "path": "/longbench-development.json",
        "sha256": "f" * 64,
        "expected_sha256": "f" * 64,
    }
    manifest["frozen_cases"]["development"] = {
        "path": "/longbench-development.jsonl",
        "sha256": "f" * 64,
        "expected_sha256": "f" * 64,
        "case_count": 60,
    }

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "pass"
    assert not _failed_names(report)


def test_v2_rejects_benchmark_only_development_evidence() -> None:
    manifest = _manifest_v2()
    manifest["benchmarks"]["development"] = {
        "benchmark": "LongBench-v2",
        "role": "development_only",
    }

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "development_evidence_role" in _failed_names(report)


def test_v2_rejects_unpaired_or_primary_longbench_development_evidence() -> None:
    manifest = _manifest_v2()
    manifest["benchmarks"]["development"] = {
        "benchmark": "LongBench-v2",
        "role": "primary",
    }
    manifest["source_artifacts"]["development"] = {
        "path": "/longbench-development.json",
        "sha256": "f" * 64,
        "expected_sha256": "f" * 64,
    }

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert {
        "cryptographically_bound_evidence",
        "development_evidence_role",
    } <= _failed_names(report)


def test_v2_does_not_accept_longbench_as_primary_real_workload() -> None:
    manifest = _manifest_v2()
    manifest["benchmarks"]["real_workload"] = manifest["benchmarks"].pop(
        "helmet_longqa"
    )

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert {
        "benchmark_set",
        "helmet_longqa_score_evidence_present",
    } <= _failed_names(report)


def test_v2_requires_helmet_memory_end_to_end_controls_and_tests() -> None:
    manifest = _manifest_v2()
    manifest["memory"].pop("helmet_longqa_peak_cuda_allocated_bytes_by_variant_device")
    manifest["end_to_end_latency"] = {}
    manifest["validity"]["controls_passed"] = False
    manifest["regression_tests_passed"] = False

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert {
        "helmet_longqa_peak_cuda_memory_evidence",
        "end_to_end_latency_present",
        "controls_passed",
        "regression_tests_passed",
    } <= _failed_names(report)


def test_v2_requires_exact_latency_pair_counts() -> None:
    manifest = _manifest_v2()
    manifest["latency"]["by_context_length"][1]["pair_count"] = 1

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "paired_ttft_length_coverage" in _failed_names(report)


def test_v2_rejects_unknown_declared_latency_lengths() -> None:
    manifest = _manifest_v2()
    manifest["declared_context_lengths"] = [12_345]
    manifest["latency"]["by_context_length"] = [
        {"context_length": 12_345, "paired_median_ttft_ratio": 0.01}
    ]

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert {
        "declared_context_lengths",
        "paired_ttft_length_coverage",
    } <= _failed_names(report)


def test_rejects_ttft_ratio_above_half_at_any_declared_length() -> None:
    manifest = _manifest()
    latency = manifest["latency"]
    assert isinstance(latency, dict)
    rows = latency["by_context_length"]
    assert isinstance(rows, list)
    rows[1]["paired_median_ttft_ratio"] = 0.501

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "reject"
    assert "paired_median_ttft_ratio_by_length" in _failed_names(report)


def test_missing_declared_latency_length_is_invalid() -> None:
    manifest = _manifest()
    latency = manifest["latency"]
    assert isinstance(latency, dict)
    latency["by_context_length"] = latency["by_context_length"][:1]

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "paired_ttft_length_coverage" in _failed_names(report)


def test_rejects_ruler_retention_ci_and_critical_slice_below_95_percent() -> None:
    manifest = _manifest()
    benchmarks = manifest["benchmarks"]
    assert isinstance(benchmarks, dict)
    ruler = benchmarks["ruler"]
    assert isinstance(ruler, dict)
    ruler["quality_retention"] = 0.949
    ruler["paired_ci_95"] = [0.94, 0.98]
    for row in ruler["critical_slices"]:
        row["quality_retention"] = 0.90

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "reject"
    assert {
        "ruler_quality_retention",
        "ruler_paired_ci_lower_bound",
        "ruler_critical_slice_retention",
    } <= _failed_names(report)


def test_rejects_real_workload_quality_even_when_ruler_passes() -> None:
    manifest = _manifest()
    benchmarks = manifest["benchmarks"]
    assert isinstance(benchmarks, dict)
    workload = benchmarks["real_workload"]
    assert isinstance(workload, dict)
    workload["quality_retention"] = 0.90

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "reject"
    assert "real_workload_quality_retention" in _failed_names(report)


def test_missing_benchmark_evidence_and_validity_controls_are_invalid() -> None:
    manifest = _manifest()
    benchmarks = manifest["benchmarks"]
    assert isinstance(benchmarks, dict)
    ruler = benchmarks["ruler"]
    assert isinstance(ruler, dict)
    del ruler["sample_count"]
    validity = manifest["validity"]
    assert isinstance(validity, dict)
    validity["hashes_verified"] = False

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert {
        "ruler_score_evidence_present",
        "hashes_verified",
    } <= _failed_names(report)


def test_native_prefill_memory_latency_and_regressions_are_fail_closed() -> None:
    manifest = _manifest()
    manifest["mapped_no_native_prefill"] = False
    manifest["memory"] = {}
    manifest["end_to_end_latency"] = {}
    manifest["regression_tests_passed"] = False

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert {
        "mapped_without_native_prefill",
        "memory_present",
        "longbench_peak_cuda_memory_evidence",
        "end_to_end_latency_present",
        "regression_tests_passed",
    } <= _failed_names(report)


def test_longbench_memory_summary_must_be_present_and_nonnegative() -> None:
    manifest = _manifest()
    memory = manifest["memory"]
    assert isinstance(memory, dict)
    summary = memory["longbench_peak_cuda_allocated_bytes_by_variant_device"]
    assert isinstance(summary, dict)
    summary["saliency_repaired_kv"]["0"]["median_allocated_bytes"] = -1

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "longbench_peak_cuda_memory_evidence" in _failed_names(report)


def test_exact_frozen_benchmark_counts_are_required() -> None:
    manifest = _manifest()
    benchmarks = manifest["benchmarks"]
    assert isinstance(benchmarks, dict)
    benchmarks["ruler"]["sample_count"] = 79
    benchmarks["real_workload"]["sample_count"] = 59

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert {
        "ruler_score_evidence_present",
        "real_workload_score_evidence_present",
    } <= _failed_names(report)


def test_artifact_and_frozen_case_sha_bindings_are_required() -> None:
    manifest = _manifest()
    sources = manifest["source_artifacts"]
    assert isinstance(sources, dict)
    sources["controls"]["expected_sha256"] = "d" * 64

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "cryptographically_bound_evidence" in _failed_names(report)


def test_accepts_cryptographically_bound_development_freeze() -> None:
    manifest = _manifest()
    frozen = manifest["frozen_cases"]
    frozen["development"] = {
        "path": "/development.jsonl",
        "sha256": "f" * 64,
        "expected_sha256": "f" * 64,
        "case_count": 60,
    }

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "pass"
    assert not _failed_names(report)


def test_rejects_unbound_development_freeze() -> None:
    manifest = _manifest()
    frozen = manifest["frozen_cases"]
    frozen["development"] = {
        "path": "/development.jsonl",
        "sha256": "f" * 64,
        "expected_sha256": "0" * 64,
        "case_count": 60,
    }

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "cryptographically_bound_evidence" in _failed_names(report)


def test_official_slice_set_and_counts_are_fail_closed() -> None:
    manifest = _manifest()
    workload = manifest["benchmarks"]["real_workload"]
    removed = workload["critical_slices"].pop()
    workload["expected_slice_counts"].pop(removed["name"])

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "real_workload_critical_slices_complete" in _failed_names(report)


def test_accepts_frozen_longbench_slice_counts_without_hardcoding_one_seed() -> None:
    manifest = _manifest()
    workload = manifest["benchmarks"]["real_workload"]
    counts = {
        "category:Code Repository Understanding": 2,
        "category:Long In-context Learning": 13,
        "category:Long Structured Data Understanding": 7,
        "category:Long-dialogue History Understanding": 12,
        "category:Multi-Document QA": 13,
        "category:Single-Document QA": 13,
        "length_bucket:medium": 50,
        "length_bucket:short": 10,
    }
    workload["expected_slice_counts"] = counts
    workload["critical_slices"] = [
        {
            "name": name,
            "quality_retention": 0.96,
            "sample_count": count,
        }
        for name, count in counts.items()
    ]

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "pass"
    assert not _failed_names(report)


def test_rejects_longbench_slice_counts_that_do_not_partition_60_cases() -> None:
    manifest = _manifest()
    workload = manifest["benchmarks"]["real_workload"]
    workload["expected_slice_counts"]["category:Single-Document QA"] = 14
    for row in workload["critical_slices"]:
        if row["name"] == "category:Single-Document QA":
            row["sample_count"] = 14

    report = build_acceptance_report(manifest)

    assert report["outcome"] == "invalid_experiment"
    assert "real_workload_critical_slices_complete" in _failed_names(report)


def test_cli_prints_machine_readable_verdict_and_exits_nonzero_on_failure(
    tmp_path, capsys
) -> None:
    manifest = _manifest()
    manifest["regression_tests_passed"] = False
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    exit_code = main([str(path)])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert output["outcome"] == "invalid_experiment"
    assert output["passed"] is False


def test_cli_accepts_named_manifest_option(tmp_path, capsys) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(_manifest()), encoding="utf-8")

    exit_code = main(["--manifest", str(path)])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert output["outcome"] == "pass"
    assert output["passed"] is True
