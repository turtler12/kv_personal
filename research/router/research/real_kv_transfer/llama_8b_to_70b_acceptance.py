"""Fail-closed acceptance gate for the Llama 8B-to-70B KV-transfer goal.

The input is the campaign's final manifest, not raw benchmark output.  The
manifest must contain paired long-context quality and latency summaries plus
the validity evidence needed to make those summaries admissible.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

ACCEPTANCE_SCHEMA = "llama-8b-to-70b-kv-acceptance/v1"
ACCEPTANCE_SCHEMA_V2 = "llama-8b-to-70b-kv-acceptance/v2"
MANIFEST_SCHEMA = "llama-8b-to-70b-kv-final-manifest/v1"
MANIFEST_SCHEMA_V2 = "llama-8b-to-70b-kv-final-manifest/v2"
EXPECTED_BENCHMARK_CASE_COUNTS = {"ruler": 80, "real_workload": 60}
EXPECTED_BENCHMARK_CASE_COUNTS_V2 = {"ruler": 80, "helmet_longqa": 229}
EXPECTED_RULER_TASK_SLICES = {
    "task:niah_multikey_1",
    "task:niah_multiquery",
    "task:niah_multivalue",
    "task:niah_single_2",
}
EXPECTED_LONGBENCH_CATEGORY_SLICES = {
    "category:Code Repository Understanding",
    "category:Long In-context Learning",
    "category:Long Structured Data Understanding",
    "category:Long-dialogue History Understanding",
    "category:Multi-Document QA",
    "category:Single-Document QA",
}
EXPECTED_RULER_SLICE_COUNTS = {
    **{name: 20 for name in EXPECTED_RULER_TASK_SLICES},
    "context_length:8192": 80,
}
EXPECTED_LONGBENCH_LENGTH_SLICES = {
    "length_bucket:medium",
    "length_bucket:short",
}
EXPECTED_HELMET_SLICE_COUNTS = {
    "context_length:65536": 229,
    "split:longbook_choice_eng": 229,
}
EXPECTED_HELMET_PROVENANCE = {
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
}
HELMET_PRIMARY_METRIC_PROTOCOL = {
    "primary": "official_10_token_greedy_generation_with_pinned_helmet_parser",
    "metric": "exact_match",
    "maximum_new_tokens": 10,
    "bootstrap": {
        "method": "paired_percentile_relative_retention",
        "seed": 43,
        "resamples": 10_000,
    },
    "auxiliary": "constrained_abcd_first_token_logits",
}
Category = Literal["validity", "performance", "quality"]


@dataclass(frozen=True, slots=True)
class AcceptanceThresholds:
    max_paired_median_ttft_ratio: float = 0.50
    min_quality_retention: float = 0.95
    min_paired_ci_lower_bound: float = 0.95
    min_critical_slice_retention: float = 0.95

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and between 0 and 1")


@dataclass(frozen=True, slots=True)
class AcceptanceCheck:
    category: Category
    name: str
    passed: bool
    observed: Any
    threshold: str
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check(
    category: Category,
    name: str,
    observed: Any,
    threshold: str,
    passed: bool,
    details: str = "",
) -> AcceptanceCheck:
    return AcceptanceCheck(
        category=category,
        name=name,
        passed=bool(passed),
        observed=observed,
        threshold=threshold,
        details=details,
    )


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _positive_number(value: Any) -> float | None:
    number = _number(value)
    return number if number is not None and number > 0.0 else None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sha256(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) != 64:
        return None
    try:
        int(value, 16)
    except ValueError:
        return None
    return value.lower()


def _bound_artifacts_evidence(
    manifest: Mapping[str, Any], *, schema_version: str
) -> tuple[Any, bool]:
    sources = _mapping(manifest.get("source_artifacts"))
    frozen = _mapping(manifest.get("frozen_cases"))
    observed: dict[str, Any] = {"source_artifacts": {}, "frozen_cases": {}}
    if schema_version == MANIFEST_SCHEMA_V2:
        singleton_sources = {
            "ruler",
            "helmet_longqa",
            "controls",
            "freeze_manifest",
            "method_lock",
        }
        optional_sources = {"development"}
    else:
        singleton_sources = {
            "ruler",
            "longbench",
            "controls",
            "freeze_manifest",
            "method_lock",
        }
        optional_sources = set()
    allowed_source_sets = (
        singleton_sources | {"method_amendments"},
        singleton_sources | optional_sources | {"method_amendments"},
    )
    valid = set(sources) in allowed_source_sets
    for name in sorted(singleton_sources | (set(sources) & optional_sources)):
        item = _mapping(sources.get(name))
        actual = _sha256(item.get("sha256"))
        expected = _sha256(item.get("expected_sha256"))
        path = item.get("path")
        item_valid = (
            isinstance(path, str)
            and bool(path)
            and actual is not None
            and actual == expected
        )
        if schema_version == MANIFEST_SCHEMA_V2 and name == "helmet_longqa":
            report_actual = _sha256(item.get("report_sha256"))
            report_expected = _sha256(item.get("expected_report_sha256"))
            item_valid = (
                item_valid
                and isinstance(item.get("report_path"), str)
                and bool(item.get("report_path"))
                and report_actual is not None
                and report_actual == report_expected
            )
            observed["source_artifacts"]["helmet_longqa_report"] = {
                "sha256": report_actual,
                "expected_sha256": report_expected,
            }
        valid = valid and item_valid
        observed["source_artifacts"][name] = {
            "sha256": actual,
            "expected_sha256": expected,
        }
    amendments = sources.get("method_amendments")
    amendment_rows = amendments if isinstance(amendments, list) else []
    amendments_valid = schema_version == MANIFEST_SCHEMA_V2 or bool(amendment_rows)
    observed_amendments = []
    for raw in amendment_rows:
        item = _mapping(raw)
        actual = _sha256(item.get("sha256"))
        expected = _sha256(item.get("expected_sha256"))
        row_valid = (
            isinstance(item.get("path"), str)
            and bool(item.get("path"))
            and actual is not None
            and actual == expected
        )
        amendments_valid = amendments_valid and row_valid
        observed_amendments.append({"sha256": actual, "expected_sha256": expected})
    valid = valid and amendments_valid
    observed["source_artifacts"]["method_amendments"] = observed_amendments
    if schema_version == MANIFEST_SCHEMA_V2:
        required_frozen = {"ruler", "helmet_longqa"}
        valid_frozen_sets = (required_frozen, required_frozen | {"development"})
        frozen_counts = [("ruler", 80), ("helmet_longqa", 229)]
        if "development" in frozen:
            frozen_counts.append(("development", 60))
        valid = valid and (("development" in sources) == ("development" in frozen))
    else:
        required_frozen = {"ruler", "longbench", "calibration"}
        valid_frozen_sets = (required_frozen, required_frozen | {"development"})
        frozen_counts = [
            ("ruler", 80),
            ("longbench", 60),
            ("calibration", 60),
        ]
        if "development" in frozen:
            frozen_counts.append(("development", 60))
    valid = valid and set(frozen) in valid_frozen_sets
    for name, expected_count in frozen_counts:
        item = _mapping(frozen.get(name))
        actual = _sha256(item.get("sha256"))
        expected = _sha256(item.get("expected_sha256"))
        path = item.get("path")
        item_valid = (
            isinstance(path, str)
            and bool(path)
            and actual is not None
            and actual == expected
            and item.get("case_count") == expected_count
        )
        valid = valid and item_valid
        observed["frozen_cases"][name] = {
            "sha256": actual,
            "expected_sha256": expected,
            "case_count": item.get("case_count"),
        }
    return observed, valid


def _workload_memory_evidence(
    value: Any, *, mapped_variant: str
) -> tuple[dict[str, Any], bool]:
    summary = _mapping(value)
    observed: dict[str, Any] = {}
    valid = set(summary) == {"target_native", mapped_variant}
    for variant in ("target_native", mapped_variant):
        devices = _mapping(summary.get(variant))
        if not devices:
            valid = False
        observed_devices: dict[str, Any] = {}
        for device, raw_stats in devices.items():
            stats = _mapping(raw_stats)
            maximum = _number(stats.get("max_allocated_bytes"))
            median = _number(stats.get("median_allocated_bytes"))
            sample_count = _positive_int(stats.get("sample_count"))
            device_valid = (
                isinstance(device, str)
                and bool(device)
                and maximum is not None
                and maximum >= 0.0
                and median is not None
                and median >= 0.0
                and sample_count is not None
            )
            valid = valid and device_valid
            observed_devices[str(device)] = {
                "max_allocated_bytes": maximum,
                "median_allocated_bytes": median,
                "sample_count": sample_count,
            }
        observed[variant] = observed_devices
    return observed, valid


def _benchmark_checks(
    benchmark_name: str,
    payload: Any,
    limits: AcceptanceThresholds,
    *,
    schema_version: str,
    expected_quality_source_sha256: str | None = None,
    expected_quality_report_sha256: str | None = None,
) -> list[AcceptanceCheck]:
    benchmark = _mapping(payload)
    native_score = _number(benchmark.get("native_score"))
    candidate_score = _number(benchmark.get("candidate_score"))
    sample_count = _positive_int(benchmark.get("sample_count"))
    expected_counts = (
        EXPECTED_BENCHMARK_CASE_COUNTS_V2
        if schema_version == MANIFEST_SCHEMA_V2
        else EXPECTED_BENCHMARK_CASE_COUNTS
    )
    expected_sample_count = expected_counts.get(benchmark_name)
    retention = _number(benchmark.get("quality_retention"))

    ci = benchmark.get("paired_ci_95")
    ci_values = list(ci) if isinstance(ci, (list, tuple)) else []
    ci_lower = _number(ci_values[0]) if len(ci_values) == 2 else None
    ci_upper = _number(ci_values[1]) if len(ci_values) == 2 else None
    valid_ci = ci_lower is not None and ci_upper is not None and ci_lower <= ci_upper

    slices = benchmark.get("critical_slices")
    slice_rows = slices if isinstance(slices, list) else []
    slice_values: dict[str, float | None] = {}
    valid_slice_shape = bool(slice_rows)
    expected_slice_counts = _mapping(benchmark.get("expected_slice_counts"))
    observed_slice_counts: dict[str, int | None] = {}
    for index, row in enumerate(slice_rows):
        item = _mapping(row)
        name = item.get("name")
        value = _number(item.get("quality_retention"))
        if not isinstance(name, str) or not name or name in slice_values:
            valid_slice_shape = False
            name = f"invalid_slice_{index}"
        if value is None:
            valid_slice_shape = False
        sample_count_value = _positive_int(item.get("sample_count"))
        if sample_count_value is None:
            valid_slice_shape = False
        slice_values[name] = value
        observed_slice_counts[name] = sample_count_value
    normalized_expected_counts = {
        str(name): _positive_int(count) for name, count in expected_slice_counts.items()
    }
    valid_slice_shape = (
        valid_slice_shape
        and all(count is not None for count in normalized_expected_counts.values())
        and observed_slice_counts == normalized_expected_counts
    )
    if benchmark_name == "ruler":
        task_slices = {name for name in slice_values if name.startswith("task:")}
        valid_slice_shape = (
            valid_slice_shape and task_slices == EXPECTED_RULER_TASK_SLICES
        )
        valid_slice_shape = valid_slice_shape and all(
            observed_slice_counts[name] == 20 for name in EXPECTED_RULER_TASK_SLICES
        )
        valid_slice_shape = (
            valid_slice_shape
            and normalized_expected_counts == EXPECTED_RULER_SLICE_COUNTS
        )
    elif benchmark_name == "real_workload":
        category_slices = {
            name for name in slice_values if name.startswith("category:")
        }
        length_slices = {
            name for name in slice_values if name.startswith("length_bucket:")
        }
        category_count = sum(
            count or 0
            for name, count in normalized_expected_counts.items()
            if name.startswith("category:")
        )
        length_count = sum(
            count or 0
            for name, count in normalized_expected_counts.items()
            if name.startswith("length_bucket:")
        )
        valid_slice_shape = (
            valid_slice_shape
            and category_slices == EXPECTED_LONGBENCH_CATEGORY_SLICES
            and length_slices == EXPECTED_LONGBENCH_LENGTH_SLICES
            and set(normalized_expected_counts)
            == EXPECTED_LONGBENCH_CATEGORY_SLICES | EXPECTED_LONGBENCH_LENGTH_SLICES
            and sample_count is not None
            and category_count == sample_count
            and length_count == sample_count
        )
    elif benchmark_name == "helmet_longqa":
        valid_slice_shape = (
            valid_slice_shape
            and normalized_expected_counts == EXPECTED_HELMET_SLICE_COUNTS
        )

    provenance = _mapping(benchmark.get("provenance"))
    provenance_valid = provenance == EXPECTED_HELMET_PROVENANCE

    native_correct = benchmark.get("native_correct")
    candidate_correct = benchmark.get("candidate_correct")
    helmet_arithmetic_valid = True
    if benchmark_name == "helmet_longqa":
        helmet_arithmetic_valid = (
            isinstance(native_correct, int)
            and not isinstance(native_correct, bool)
            and isinstance(candidate_correct, int)
            and not isinstance(candidate_correct, bool)
            and sample_count == EXPECTED_BENCHMARK_CASE_COUNTS_V2["helmet_longqa"]
            and 0 < native_correct <= sample_count
            and 0 <= candidate_correct <= sample_count
        )
        if helmet_arithmetic_valid:
            assert sample_count is not None
            assert isinstance(native_correct, int)
            assert isinstance(candidate_correct, int)
            expected_native = native_correct / sample_count
            expected_candidate = candidate_correct / sample_count
            expected_retention = (
                expected_candidate / expected_native
                if expected_native > 0.0
                else (1.0 if expected_candidate == 0.0 else math.inf)
            )
            helmet_arithmetic_valid = (
                native_score is not None
                and candidate_score is not None
                and retention is not None
                and math.isclose(native_score, expected_native, abs_tol=1e-12)
                and math.isclose(candidate_score, expected_candidate, abs_tol=1e-12)
                and math.isfinite(expected_retention)
                and math.isclose(retention, expected_retention, abs_tol=1e-12)
                and valid_ci
                and ci_lower is not None
                and ci_upper is not None
                and ci_lower <= expected_retention <= ci_upper
            )

    audit = _mapping(benchmark.get("official_audit_evidence"))
    source_actual = _sha256(audit.get("target_artifact_sha256"))
    source_expected = _sha256(audit.get("expected_target_artifact_sha256"))
    report_actual = _sha256(audit.get("report_sha256"))
    report_expected = _sha256(audit.get("expected_report_sha256"))
    helmet_protocol_valid = (
        _mapping(benchmark.get("metric_protocol")) == HELMET_PRIMARY_METRIC_PROTOCOL
        and expected_quality_source_sha256 is not None
        and source_actual == expected_quality_source_sha256 == source_expected
        and report_actual is not None
        and expected_quality_report_sha256 is not None
        and report_actual == expected_quality_report_sha256 == report_expected
        and audit.get("report_schema_version") == "kv-transfer-helmet-longqa-report/v1"
        and audit.get("raw_rows_recomputed") is True
        and audit.get("bootstrap_seed") == 43
        and audit.get("bootstrap_resamples") == 10_000
    )

    prefix = benchmark_name.lower().replace("-", "_")
    checks = [
        _check(
            "validity",
            f"{prefix}_score_evidence_present",
            {
                "native_score": native_score,
                "candidate_score": candidate_score,
                "sample_count": sample_count,
            },
            (
                "finite native/candidate scores and sample_count == "
                f"{expected_sample_count}"
            ),
            native_score is not None
            and candidate_score is not None
            and sample_count == expected_sample_count,
            f"Expected exactly {expected_sample_count} frozen cases.",
        ),
        _check(
            "validity",
            f"{prefix}_paired_ci_present",
            ci,
            "finite ordered paired_ci_95 = [lower, upper]",
            valid_ci,
        ),
        _check(
            "validity",
            f"{prefix}_critical_slices_complete",
            slice_values,
            "one or more uniquely named slices with finite retention",
            valid_slice_shape,
        ),
        _check(
            "quality",
            f"{prefix}_quality_retention",
            retention,
            f">= {limits.min_quality_retention}",
            retention is not None and retention >= limits.min_quality_retention,
        ),
        _check(
            "quality",
            f"{prefix}_paired_ci_lower_bound",
            ci_lower,
            f">= {limits.min_paired_ci_lower_bound}",
            valid_ci
            and ci_lower is not None
            and ci_lower >= limits.min_paired_ci_lower_bound,
        ),
        _check(
            "quality",
            f"{prefix}_critical_slice_retention",
            slice_values,
            f"every slice >= {limits.min_critical_slice_retention}",
            valid_slice_shape
            and all(
                value is not None and value >= limits.min_critical_slice_retention
                for value in slice_values.values()
            ),
        ),
    ]
    if benchmark_name == "helmet_longqa":
        checks[3:3] = [
            _check(
                "validity",
                "helmet_longqa_official_provenance",
                dict(provenance),
                "exact pinned HELMET/InfiniteBench LongQA provenance contract",
                provenance_valid,
            ),
            _check(
                "validity",
                "helmet_longqa_primary_metric_protocol",
                {
                    "metric_protocol": benchmark.get("metric_protocol"),
                    "official_audit_evidence": dict(audit),
                },
                "official 10-token greedy metric recomputed from SHA-bound raw rows",
                helmet_protocol_valid,
            ),
            _check(
                "validity",
                "helmet_longqa_score_arithmetic",
                {
                    "native_correct": native_correct,
                    "candidate_correct": candidate_correct,
                    "native_score": native_score,
                    "candidate_score": candidate_score,
                    "quality_retention": retention,
                },
                "integer correct counts exactly reproduce scores and retention over 229 cases",
                helmet_arithmetic_valid,
            ),
        ]
    return checks


def build_acceptance_report(
    manifest: Mapping[str, Any],
    *,
    thresholds: AcceptanceThresholds | None = None,
) -> dict[str, Any]:
    """Evaluate one final campaign manifest without inferring missing evidence."""

    limits = thresholds or AcceptanceThresholds()
    checks: list[AcceptanceCheck] = []
    schema_version = manifest.get("schema_version")
    supported_schema = schema_version in {MANIFEST_SCHEMA, MANIFEST_SCHEMA_V2}
    checks.append(
        _check(
            "validity",
            "manifest_schema",
            manifest.get("schema_version"),
            f"{MANIFEST_SCHEMA} or {MANIFEST_SCHEMA_V2}",
            supported_schema,
        )
    )
    checks.append(
        _check(
            "validity",
            "mapped_without_native_prefill",
            manifest.get("mapped_no_native_prefill"),
            "true",
            manifest.get("mapped_no_native_prefill") is True,
            "The mapped arm must not execute any native 70B prompt prefill.",
        )
    )

    declared = manifest.get("declared_context_lengths")
    declared_lengths = declared if isinstance(declared, list) else []
    declared_valid = bool(declared_lengths) and all(
        _positive_int(length) is not None for length in declared_lengths
    )
    declared_unique = declared_valid and len(set(declared_lengths)) == len(
        declared_lengths
    )
    if schema_version == MANIFEST_SCHEMA_V2:
        declared_unique = declared_unique and set(declared_lengths) == {8192, 65536}
    checks.append(
        _check(
            "validity",
            "declared_context_lengths",
            declared,
            "one or more unique positive integer lengths",
            declared_unique,
        )
    )

    latency = _mapping(manifest.get("latency"))
    latency_rows_raw = latency.get("by_context_length")
    latency_rows = latency_rows_raw if isinstance(latency_rows_raw, list) else []
    ratios: dict[int, float | None] = {}
    rows_valid = bool(latency_rows)
    for row in latency_rows:
        item = _mapping(row)
        length = _positive_int(item.get("context_length"))
        ratio = _positive_number(item.get("paired_median_ttft_ratio"))
        if length is None or length in ratios:
            rows_valid = False
            continue
        if ratio is None:
            rows_valid = False
        if schema_version == MANIFEST_SCHEMA_V2:
            expected_pair_counts = {8192: 80, 65536: 229}
            if (
                length not in expected_pair_counts
                or item.get("pair_count") != expected_pair_counts[length]
            ):
                rows_valid = False
        ratios[length] = ratio
    expected_lengths = set(declared_lengths) if declared_unique else set()
    exact_length_coverage = rows_valid and set(ratios) == expected_lengths
    checks.append(
        _check(
            "validity",
            "paired_ttft_length_coverage",
            {"declared": declared_lengths, "observed": sorted(ratios)},
            "exactly one latency row for every declared length",
            exact_length_coverage,
        )
    )
    checks.append(
        _check(
            "performance",
            "paired_median_ttft_ratio_by_length",
            ratios,
            f"every ratio <= {limits.max_paired_median_ttft_ratio}",
            exact_length_coverage
            and all(
                ratio is not None and ratio <= limits.max_paired_median_ttft_ratio
                for ratio in ratios.values()
            ),
        )
    )

    end_to_end = _mapping(manifest.get("end_to_end_latency"))
    e2e_native = _positive_number(end_to_end.get("native_median_ms"))
    e2e_mapped = _positive_number(end_to_end.get("mapped_median_ms"))
    checks.append(
        _check(
            "validity",
            "end_to_end_latency_present",
            {
                "native_median_ms": e2e_native,
                "mapped_median_ms": e2e_mapped,
            },
            "positive native and mapped median milliseconds",
            e2e_native is not None and e2e_mapped is not None,
            "Recorded for deployment accounting; no numeric acceptance gate is applied.",
        )
    )

    memory = _mapping(manifest.get("memory"))
    native_memory = _positive_number(memory.get("native_peak_gpu_memory_gib"))
    mapped_memory = _positive_number(memory.get("mapped_peak_gpu_memory_gib"))
    checks.append(
        _check(
            "validity",
            "memory_present",
            {
                "native_peak_gpu_memory_gib": native_memory,
                "mapped_peak_gpu_memory_gib": mapped_memory,
            },
            "positive native and mapped peak GPU memory GiB",
            native_memory is not None and mapped_memory is not None,
        )
    )
    is_v2 = schema_version == MANIFEST_SCHEMA_V2
    memory_field = (
        "helmet_longqa_peak_cuda_allocated_bytes_by_variant_device"
        if is_v2
        else "longbench_peak_cuda_allocated_bytes_by_variant_device"
    )
    mapped_memory_variant = "mapped_cache" if is_v2 else "saliency_repaired_kv"
    workload_memory, workload_memory_valid = _workload_memory_evidence(
        memory.get(memory_field), mapped_variant=mapped_memory_variant
    )
    checks.append(
        _check(
            "validity",
            (
                "helmet_longqa_peak_cuda_memory_evidence"
                if is_v2
                else "longbench_peak_cuda_memory_evidence"
            ),
            workload_memory,
            "non-negative per-variant/device max and median allocated bytes",
            workload_memory_valid,
        )
    )

    validity = _mapping(manifest.get("validity"))
    for field in (
        "controls_passed",
        "controls_artifact_validated",
        "frozen_cases_verified",
        "artifact_identities_verified",
        "hashes_verified",
        "truncation_passed",
        "completeness_passed",
    ):
        checks.append(
            _check(
                "validity",
                field,
                validity.get(field),
                "true",
                validity.get(field) is True,
            )
        )
    bound_evidence, bound_evidence_valid = _bound_artifacts_evidence(
        manifest, schema_version=str(schema_version)
    )
    checks.append(
        _check(
            "validity",
            "cryptographically_bound_evidence",
            bound_evidence,
            (
                "pinned SHA-256 identities and exact RULER80/HELMET229 case counts"
                if is_v2
                else "pinned SHA-256 identities and exact RULER80/LongBench60 case counts"
            ),
            bound_evidence_valid,
        )
    )
    checks.append(
        _check(
            "validity",
            "regression_tests_passed",
            manifest.get("regression_tests_passed"),
            "true",
            manifest.get("regression_tests_passed") is True,
        )
    )

    benchmarks = _mapping(manifest.get("benchmarks"))
    if is_v2:
        development = benchmarks.get("development")
        sources = _mapping(manifest.get("source_artifacts"))
        frozen = _mapping(manifest.get("frozen_cases"))
        development_presence = (
            development is not None,
            "development" in sources,
            "development" in frozen,
        )
        development_valid = len(set(development_presence)) == 1 and (
            development is None
            or _mapping(development)
            == {"benchmark": "LongBench-v2", "role": "development_only"}
        )
        checks.append(
            _check(
                "validity",
                "development_evidence_role",
                {"benchmark": development, "presence": development_presence},
                "absent everywhere or present and bound everywhere as development_only",
                development_valid,
            )
        )
    expected_benchmark_sets = (
        ({"ruler", "helmet_longqa"}, {"ruler", "helmet_longqa", "development"})
        if is_v2
        else ({"ruler", "real_workload"},)
    )
    checks.append(
        _check(
            "validity",
            "benchmark_set",
            sorted(str(name) for name in benchmarks),
            (
                "exactly RULER and HELMET LongQA, with optional development evidence"
                if is_v2
                else "exactly RULER and the real workload"
            ),
            set(benchmarks) in expected_benchmark_sets,
        )
    )
    checks.extend(
        _benchmark_checks(
            "ruler", benchmarks.get("ruler"), limits, schema_version=str(schema_version)
        )
    )
    real_workload_name = "helmet_longqa" if is_v2 else "real_workload"
    checks.extend(
        _benchmark_checks(
            real_workload_name,
            benchmarks.get(real_workload_name),
            limits,
            schema_version=str(schema_version),
            expected_quality_source_sha256=(
                _sha256(
                    _mapping(
                        _mapping(manifest.get("source_artifacts")).get("helmet_longqa")
                    ).get("sha256")
                )
                if is_v2
                else None
            ),
            expected_quality_report_sha256=(
                _sha256(
                    _mapping(
                        _mapping(manifest.get("source_artifacts")).get("helmet_longqa")
                    ).get("report_sha256")
                )
                if is_v2
                else None
            ),
        )
    )

    failed_categories = {check.category for check in checks if not check.passed}
    if "validity" in failed_categories:
        outcome = "invalid_experiment"
    elif failed_categories:
        outcome = "reject"
    else:
        outcome = "pass"
    return {
        "schema_version": ACCEPTANCE_SCHEMA_V2 if is_v2 else ACCEPTANCE_SCHEMA,
        "outcome": outcome,
        "passed": outcome == "pass",
        "thresholds": asdict(limits),
        "checks": [check.to_dict() for check in checks],
    }


def _load_manifest(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("final manifest must be a JSON object")
    return payload


def _emit(payload: Mapping[str, Any], output: Path | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    print(text, end="")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest_path", nargs="?", type=Path)
    parser.add_argument("--manifest", dest="manifest_option", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    manifest_path = args.manifest_option or args.manifest_path
    if manifest_path is None or (
        args.manifest_option is not None and args.manifest_path is not None
    ):
        parser.error(
            "provide exactly one manifest path, positionally or with --manifest"
        )

    try:
        manifest = _load_manifest(manifest_path)
        verdict = build_acceptance_report(manifest)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        verdict = {
            "schema_version": ACCEPTANCE_SCHEMA,
            "outcome": "invalid_experiment",
            "passed": False,
            "error": str(exc),
        }
    _emit(verdict, args.output)
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
