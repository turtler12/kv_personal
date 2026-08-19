"""Final report generator for the Qwen sibling-controls campaign.

Consumes already-produced evidence artifacts and emits one machine-readable
``summary.json`` plus one blog-ready ``RESULTS.md``. This module never runs
models. It is fail-closed: a missing input, schema mismatch, failed validity
gate, or too-wide confidence interval can never produce an accepted verdict.

Inputs:

- campaign metadata JSON (models, revisions, mapper rationale, audit,
  protocol, commands, hashes, limitations)
- RULER recall evaluation JSON (``kv-transfer-ruler-recall-evaluation/v1``)
- two RULER acceptance JSONs (``kv-transfer-ruler-recall-acceptance/v1``),
  one for the mapped candidate and one for the direct-injection baseline
- LongBench v2 report JSON (``kv-transfer-longbench-v2-report/v2``)
- split-GPU TTFT/cost JSON (``qwen3-4b-split-gpu-ttft-cost/v1``)

Public CLI, from the repository root::

    PYTHONPATH=research python -m \
      router.research.real_kv_transfer.sibling_controls_final_report \
      --metadata meta.json \
      --ruler-report ruler-evaluation.json \
      --ruler-acceptance-candidate ruler-acceptance-mapped.json \
      --ruler-acceptance-direct ruler-acceptance-direct.json \
      --longbench-report longbench-report.json \
      --ttft-cost ttft-cost.json \
      --output-dir final-report/

Exit code 0 means the report was generated, not that the verdict passed.
Use ``--require-pass`` to also fail the process on any non-pass verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import write_json_atomic

SUMMARY_SCHEMA = "kv-transfer-sibling-controls-final-summary/v1"
METADATA_SCHEMA = "kv-transfer-sibling-controls-metadata/v1"
RULER_EVAL_SCHEMA = "kv-transfer-ruler-recall-evaluation/v1"
RULER_ACCEPTANCE_SCHEMA = "kv-transfer-ruler-recall-acceptance/v1"
LONGBENCH_REPORT_SCHEMA = "kv-transfer-longbench-v2-report/v2"
TTFT_SCHEMA = "qwen3-4b-split-gpu-ttft-cost/v1"

_METADATA_REQUIRED_KEYS = ("models", "mapper", "audit", "protocol", "commands", "hashes")
_TTFT_CANDIDATE_METHODS = {
    "mapped": "ridge_mapped",
    "ridge_mapped": "ridge_mapped",
    "optimized_mapped": "optimized_mapped",
    "ridge_nn": "optimized_mapped",
}
_MAPPING_ONLY_COMPONENTS = {
    "ridge_mapped": "ridge_mapping_only",
    "optimized_mapped": "optimized_mapped_mapping_only",
}


@dataclass(frozen=True)
class FinalReportThresholds:
    """Frozen decision thresholds. Tighten before, never after, inspection."""

    ruler_noninferiority_margin: float = 0.05
    longbench_noninferiority_margin: float = 0.05
    max_ci_width: float = 0.15
    max_malformed_rate: float = 0.05
    max_longbench_truncation_rate: float = 0.05

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, (int, float)) or not value >= 0:
                raise ValueError(f"{name} must be a non-negative number")


@dataclass(frozen=True)
class Check:
    category: str
    name: str
    observed: Any
    requirement: str
    passed: bool
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _ci_bounds(value: Any) -> tuple[float | None, float | None]:
    if isinstance(value, Sequence) and not isinstance(value, str) and len(value) == 2:
        return _num(value[0]), _num(value[1])
    return None, None


def _ci_width(lower: float | None, upper: float | None) -> float | None:
    if lower is None or upper is None:
        return None
    return upper - lower


def load_input(role: str, path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{role} input does not exist: {path}")
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{role} input must be a JSON object: {path}")
    return {
        "role": role,
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
        "payload": dict(payload),
    }


def _schema_check(role: str, payload: Mapping[str, Any], expected: str) -> Check:
    observed = payload.get("schema_version")
    return Check(
        category="validity",
        name=f"{role}_schema",
        observed=observed,
        requirement=expected,
        passed=observed == expected,
    )


def _metadata_checks(metadata: Mapping[str, Any]) -> list[Check]:
    checks = [_schema_check("metadata", metadata, METADATA_SCHEMA)]
    missing = [key for key in _METADATA_REQUIRED_KEYS if key not in metadata]
    checks.append(
        Check(
            category="validity",
            name="metadata_required_keys",
            observed={"missing": missing},
            requirement=f"all of {list(_METADATA_REQUIRED_KEYS)} present",
            passed=not missing,
        )
    )
    models = metadata.get("models")
    models_ok = isinstance(models, Mapping) and all(
        isinstance(models.get(side), Mapping)
        and isinstance(models[side].get("model_id"), str)
        and isinstance(models[side].get("revision"), str)
        and models[side]["model_id"]
        and models[side]["revision"]
        for side in ("source", "target")
    )
    checks.append(
        Check(
            category="validity",
            name="metadata_pinned_models",
            observed=models if models_ok else models,
            requirement="source and target each pin model_id and revision",
            passed=bool(models_ok),
        )
    )
    hashes = metadata.get("hashes")
    hashes_ok = isinstance(hashes, Mapping) and all(
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
        for value in hashes.values()
    )
    checks.append(
        Check(
            category="validity",
            name="metadata_artifact_hashes",
            observed=sorted(hashes.keys()) if isinstance(hashes, Mapping) else hashes,
            requirement="every recorded hash is lowercase 64-hex",
            passed=bool(hashes_ok),
        )
    )
    return checks


def _ruler_validity_checks(report: Mapping[str, Any]) -> list[Check]:
    checks = [_schema_check("ruler_report", report, RULER_EVAL_SCHEMA)]
    validity = report.get("validity")
    if not isinstance(validity, Mapping):
        checks.append(
            Check(
                category="validity",
                name="ruler_validity_block",
                observed=None,
                requirement="validity block present",
                passed=False,
            )
        )
        return checks
    missing_rows = validity.get("missing_required_rows")
    checks.extend(
        (
            Check(
                category="validity",
                name="ruler_complete_rows",
                observed=missing_rows,
                requirement="no missing required rows",
                passed=isinstance(missing_rows, list) and not missing_rows,
            ),
            Check(
                category="validity",
                name="ruler_token_hashes",
                observed=validity.get("token_hash_mismatches"),
                requirement="0 mismatches",
                passed=validity.get("token_hash_mismatches") == 0,
            ),
            Check(
                category="validity",
                name="ruler_truncation_gate",
                observed=validity.get("generation_truncation_rate"),
                requirement=f"<= {validity.get('generation_truncation_rate_max')}",
                passed=validity.get("generation_truncation_gate_passed") is True,
            ),
            Check(
                category="validity",
                name="ruler_retention_interpretable",
                observed=validity.get("retention_interpretable"),
                requirement="native high and no-context floor low",
                passed=validity.get("retention_interpretable") is True,
            ),
        )
    )
    return checks


def _acceptance_checks(role: str, verdict: Mapping[str, Any]) -> list[Check]:
    checks = [_schema_check(role, verdict, RULER_ACCEPTANCE_SCHEMA)]
    outcome = verdict.get("outcome")
    checks.append(
        Check(
            category="validity",
            name=f"{role}_not_invalid",
            observed=outcome,
            requirement="outcome != invalid_experiment",
            passed=outcome in {"pass_ruler_pilot", "reject"},
            note="An invalid acceptance run poisons the whole campaign readout.",
        )
    )
    return checks


def _variant_rows(report: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    aggregates = report.get("aggregates")
    if not isinstance(aggregates, Mapping):
        return []
    rows = aggregates.get(key)
    if not isinstance(rows, list):
        return []
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def _native_relative(report: Mapping[str, Any], variant: str) -> dict[str, Any] | None:
    rows = report.get("native_relative")
    if not isinstance(rows, list):
        return None
    for row in rows:
        if isinstance(row, Mapping) and row.get("variant") == variant:
            return dict(row)
    return None


def _ruler_ci_checks(
    report: Mapping[str, Any], candidate: str, limits: FinalReportThresholds
) -> list[Check]:
    relative = _native_relative(report, candidate)
    interval = relative.get("paired_f1_delta_bootstrap_95ci") if relative else None
    lower, upper = _ci_bounds(interval)
    width = _ci_width(lower, upper)
    margin = limits.ruler_noninferiority_margin
    return [
        Check(
            category="quality",
            name="ruler_paired_f1_noninferiority",
            observed={"ci95": interval, "delta": relative.get("native_delta") if relative else None},
            requirement=f"95% lower bound >= -{margin}",
            passed=lower is not None and lower >= -margin,
        ),
        Check(
            category="quality",
            name="ruler_paired_f1_ci_width",
            observed=width,
            requirement=f"width <= {limits.max_ci_width}",
            passed=width is not None and width <= limits.max_ci_width,
            note="A wide interval is never acceptance evidence, only a call for more samples.",
        ),
    ]


def _longbench_checks(
    report: Mapping[str, Any], candidate: str, limits: FinalReportThresholds
) -> list[Check]:
    checks = [_schema_check("longbench_report", report, LONGBENCH_REPORT_SCHEMA)]
    variants = report.get("variants")
    variants = variants if isinstance(variants, Mapping) else {}
    required = ("target_native", candidate)
    missing = [name for name in required if name not in variants]
    checks.append(
        Check(
            category="validity",
            name="longbench_required_variants",
            observed=sorted(variants.keys()),
            requirement=f"contains {list(required)}",
            passed=not missing,
        )
    )
    for name in required:
        row = variants.get(name)
        row = row if isinstance(row, Mapping) else {}
        malformed = _num(row.get("malformed_rate"))
        truncation = _num(row.get("truncation_rate"))
        checks.extend(
            (
                Check(
                    category="validity",
                    name=f"longbench_{name}_malformed_rate",
                    observed=malformed,
                    requirement=f"<= {limits.max_malformed_rate}",
                    passed=malformed is not None and malformed <= limits.max_malformed_rate,
                ),
                Check(
                    category="validity",
                    name=f"longbench_{name}_truncation_rate",
                    observed=truncation,
                    requirement=f"<= {limits.max_longbench_truncation_rate}",
                    passed=truncation is not None
                    and truncation <= limits.max_longbench_truncation_rate,
                ),
            )
        )
    interval = _longbench_candidate_ci(report, candidate)
    lower, upper = _ci_bounds(interval)
    width = _ci_width(lower, upper)
    margin = limits.longbench_noninferiority_margin
    checks.extend(
        (
            Check(
                category="quality",
                name="longbench_accuracy_noninferiority",
                observed={"ci95": interval},
                requirement=f"95% lower bound >= -{margin}",
                passed=lower is not None and lower >= -margin,
            ),
            Check(
                category="quality",
                name="longbench_accuracy_ci_width",
                observed=width,
                requirement=f"width <= {limits.max_ci_width}",
                passed=width is not None and width <= limits.max_ci_width,
            ),
        )
    )
    return checks


def _longbench_candidate_ci(report: Mapping[str, Any], candidate: str) -> Any:
    if candidate in {"optimized_mapped", "ridge_nn"}:
        return report.get("optimized_minus_native_bootstrap_ci")
    return report.get("mapped_minus_native_bootstrap_ci")


def _ttft_checks(report: Mapping[str, Any], ttft_method: str) -> list[Check]:
    checks = [_schema_check("ttft_cost", report, TTFT_SCHEMA)]
    cells = report.get("cells")
    cells_ok = isinstance(cells, list) and bool(cells)
    checks.append(
        Check(
            category="validity",
            name="ttft_run_complete",
            observed={"status": report.get("status"), "cells": len(cells) if isinstance(cells, list) else None},
            requirement="status == complete with at least one cell",
            passed=report.get("status") == "complete" and cells_ok,
        )
    )
    methods_ok = cells_ok and all(
        isinstance(cell, Mapping)
        and isinstance(cell.get("methods"), Mapping)
        and "target_native" in cell["methods"]
        and ttft_method in cell["methods"]
        for cell in cells
    )
    checks.append(
        Check(
            category="validity",
            name="ttft_methods_present",
            observed=ttft_method,
            requirement=f"every cell reports target_native and {ttft_method}",
            passed=bool(methods_ok),
        )
    )
    return checks


def _ruler_reject_evidence(
    report: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    candidate: str,
    limits: FinalReportThresholds,
) -> list[str]:
    reasons: list[str] = []
    if acceptance.get("outcome") == "reject":
        reasons.append("The frozen RULER acceptance gate rejected the candidate.")
    relative = _native_relative(report, candidate)
    interval = relative.get("paired_f1_delta_bootstrap_95ci") if relative else None
    _, upper = _ci_bounds(interval)
    if upper is not None and upper < -limits.ruler_noninferiority_margin:
        reasons.append(
            "The entire RULER paired-F1 interval sits below the allowed margin: "
            f"{interval}."
        )
    return reasons


def _longbench_reject_evidence(
    report: Mapping[str, Any], candidate: str, limits: FinalReportThresholds
) -> list[str]:
    interval = _longbench_candidate_ci(report, candidate)
    _, upper = _ci_bounds(interval)
    if upper is not None and upper < -limits.longbench_noninferiority_margin:
        return [
            "The entire LongBench paired-accuracy interval sits below the allowed "
            f"margin: {interval}."
        ]
    return []


def _ttft_summary(report: Mapping[str, Any], ttft_method: str) -> dict[str, Any]:
    cells_out: list[dict[str, Any]] = []
    mapping_component = _MAPPING_ONLY_COMPONENTS.get(ttft_method)
    for cell in report.get("cells", []):
        if not isinstance(cell, Mapping):
            continue
        methods = cell.get("methods")
        methods = methods if isinstance(methods, Mapping) else {}
        row: dict[str, Any] = {
            "prefix_length": cell.get("prefix_length"),
            "transferred_bytes": cell.get("transferred_bytes"),
            "methods": {},
        }
        component_timings = cell.get("component_timings")
        component_timings = component_timings if isinstance(component_timings, Mapping) else {}
        mapping_only = component_timings.get(mapping_component) if mapping_component else None
        if isinstance(mapping_only, Mapping):
            row["mapping_only_ms"] = {
                "mean_ms": mapping_only.get("mean_ms"),
                "p50_ms": mapping_only.get("p50_ms"),
                "p95_ms": mapping_only.get("p95_ms"),
            }
        else:
            row["mapping_only_ms"] = None
        method_names = tuple(
            dict.fromkeys(("target_native", "direct", "ridge_mapped", ttft_method))
        )
        for name in method_names:
            data = methods.get(name)
            if not isinstance(data, Mapping):
                continue
            e2e = data.get("e2e")
            e2e = e2e if isinstance(e2e, Mapping) else {}
            gpu_seconds = data.get("gpu_seconds_mean")
            gpu_seconds = gpu_seconds if isinstance(gpu_seconds, Mapping) else {}
            row["methods"][name] = {
                "ttft_mean_ms": e2e.get("mean_ms"),
                "ttft_p50_ms": e2e.get("p50_ms"),
                "ttft_p95_ms": e2e.get("p95_ms"),
                "absolute_ms_saved_vs_target_native_p50": data.get(
                    "absolute_ms_saved_vs_target_native_p50"
                ),
                "speedup_vs_target_native_p50": data.get("speedup_vs_target_native_p50"),
                "source_gpu_seconds_mean": gpu_seconds.get("source_gpu_seconds"),
                "target_gpu_seconds_mean": gpu_seconds.get("target_gpu_seconds"),
                "total_gpu_seconds_mean": gpu_seconds.get("total_gpu_seconds"),
                "transferred_bytes": data.get("transferred_bytes"),
                "peak_allocated_gpu_memory_bytes": data.get(
                    "peak_allocated_gpu_memory_bytes"
                ),
                "dollars_per_1000_requests_p50": data.get("dollars_per_1000_requests_p50"),
                "dollars_per_1000_requests_mean": data.get(
                    "dollars_per_1000_requests_mean"
                ),
                "reserved_capacity_cost": data.get("reserved_capacity_cost"),
            }
        cells_out.append(row)
    break_even = report.get("break_even")
    break_even = break_even if isinstance(break_even, Mapping) else {}
    break_even_cost = report.get("break_even_cost")
    break_even_cost = break_even_cost if isinstance(break_even_cost, Mapping) else {}
    return {
        "candidate_method": ttft_method,
        "pricing_assumptions": report.get("pricing_assumptions"),
        "cells": cells_out,
        "break_even_latency": break_even.get(ttft_method),
        "break_even_cost": break_even_cost.get(ttft_method),
        "break_even_latency_by_method": {
            name: break_even.get(name)
            for name in ("direct", "ridge_mapped", ttft_method)
            if name in break_even
        },
        "break_even_cost_by_method": {
            name: break_even_cost.get(name)
            for name in ("direct", "ridge_mapped", ttft_method)
            if name in break_even_cost
        },
    }


def decide_outcome(
    checks: Sequence[Check], reject_reasons: Sequence[str]
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    failed_validity = [check for check in checks if check.category == "validity" and not check.passed]
    if failed_validity:
        reasons.extend(
            f"validity check failed: {check.name} (observed {check.observed!r}, requires {check.requirement})"
            for check in failed_validity
        )
        return "invalid_experiment", reasons
    if reject_reasons:
        return "reject", list(reject_reasons)
    failed_quality = [check for check in checks if check.category == "quality" and not check.passed]
    if failed_quality:
        reasons.extend(
            f"quality gate not met: {check.name} (observed {check.observed!r}, requires {check.requirement})"
            for check in failed_quality
        )
        return "inconclusive", reasons
    return "pass", ["Every validity gate and every frozen quality gate passed."]


def build_summary(
    *,
    metadata_input: Mapping[str, Any],
    ruler_report_input: Mapping[str, Any],
    ruler_acceptance_candidate_input: Mapping[str, Any],
    ruler_acceptance_direct_input: Mapping[str, Any],
    longbench_report_input: Mapping[str, Any],
    ttft_cost_input: Mapping[str, Any],
    candidate: str = "mapped",
    thresholds: FinalReportThresholds | None = None,
) -> dict[str, Any]:
    """Assemble the fail-closed campaign summary from loaded inputs."""

    if candidate in {"target_native", "direct", "no_context", "shuffled_cache"}:
        raise ValueError("candidate must name a distinct candidate arm")
    ttft_method = _TTFT_CANDIDATE_METHODS.get(candidate)
    if ttft_method is None:
        raise ValueError(f"no TTFT method mapping for candidate {candidate!r}")
    limits = thresholds or FinalReportThresholds()
    metadata = metadata_input["payload"]
    ruler_report = ruler_report_input["payload"]
    acceptance_candidate = ruler_acceptance_candidate_input["payload"]
    acceptance_direct = ruler_acceptance_direct_input["payload"]
    longbench = longbench_report_input["payload"]
    ttft = ttft_cost_input["payload"]

    checks: list[Check] = []
    checks.extend(_metadata_checks(metadata))
    checks.extend(_ruler_validity_checks(ruler_report))
    checks.extend(_acceptance_checks("ruler_acceptance_candidate", acceptance_candidate))
    checks.extend(_acceptance_checks("ruler_acceptance_direct", acceptance_direct))
    accepted_variant = acceptance_candidate.get("candidate_variant")
    checks.append(
        Check(
            category="validity",
            name="ruler_acceptance_candidate_variant",
            observed=accepted_variant,
            requirement=f"== {candidate}",
            passed=accepted_variant == candidate,
        )
    )
    checks.append(
        Check(
            category="quality",
            name="ruler_acceptance_candidate_passed",
            observed=acceptance_candidate.get("outcome"),
            requirement="pass_ruler_pilot",
            passed=acceptance_candidate.get("passed") is True,
        )
    )
    checks.extend(_ruler_ci_checks(ruler_report, candidate, limits))
    checks.extend(_longbench_checks(longbench, candidate, limits))
    checks.extend(_ttft_checks(ttft, ttft_method))

    reject_reasons = _ruler_reject_evidence(
        ruler_report, acceptance_candidate, candidate, limits
    ) + _longbench_reject_evidence(longbench, candidate, limits)
    outcome, reasons = decide_outcome(checks, reject_reasons)
    conclusion = "inconclusive" if outcome == "invalid_experiment" else outcome

    inputs = [
        {key: value for key, value in item.items() if key != "payload"}
        for item in (
            metadata_input,
            ruler_report_input,
            ruler_acceptance_candidate_input,
            ruler_acceptance_direct_input,
            longbench_report_input,
            ttft_cost_input,
        )
    ]
    return {
        "schema_version": SUMMARY_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_variant": candidate,
        "outcome": outcome,
        "conclusion": conclusion,
        "passed": outcome == "pass",
        "reasons": reasons,
        "thresholds": asdict(limits),
        "checks": [check.to_dict() for check in checks],
        "inputs": inputs,
        "metadata": metadata,
        "ruler": {
            "by_variant": _variant_rows(ruler_report, "variant"),
            "by_variant_task": _variant_rows(ruler_report, "variant_task"),
            "by_variant_context": _variant_rows(ruler_report, "variant_context"),
            "by_variant_position": _variant_rows(ruler_report, "variant_position"),
            "native_relative": ruler_report.get("native_relative"),
            "validity": ruler_report.get("validity"),
            "acceptance_candidate": {
                "outcome": acceptance_candidate.get("outcome"),
                "passed": acceptance_candidate.get("passed"),
                "thresholds": acceptance_candidate.get("thresholds"),
            },
            "acceptance_direct": {
                "outcome": acceptance_direct.get("outcome"),
                "passed": acceptance_direct.get("passed"),
                "candidate_variant": acceptance_direct.get("candidate_variant"),
            },
        },
        "longbench": {
            "case_count": longbench.get("case_count"),
            "variants": longbench.get("variants"),
            "candidate_minus_native_bootstrap_ci": _longbench_candidate_ci(
                longbench, candidate
            ),
            "improvement_over_direct": longbench.get("improvement_over_direct"),
            "category_slices": longbench.get("category_slices"),
            "length_slices": longbench.get("length_slices"),
            "disagreements": longbench.get("disagreements"),
        },
        "ttft_cost": _ttft_summary(ttft, ttft_method),
        "limitations": _limitations(metadata, longbench, ruler_report),
    }


def _limitations(
    metadata: Mapping[str, Any],
    longbench: Mapping[str, Any],
    ruler_report: Mapping[str, Any],
) -> list[str]:
    limitations = [
        str(item)
        for item in metadata.get("limitations", [])
        if isinstance(item, str) and item.strip()
    ]
    case_count = longbench.get("case_count")
    if isinstance(case_count, int):
        limitations.append(
            f"LongBench v2 uses a {case_count}-item balanced pilot subset, not the full benchmark."
        )
    validity = ruler_report.get("validity")
    if isinstance(validity, Mapping) and validity.get("retention_interpretable") is not True:
        limitations.append(
            "Floor-normalized RULER retention is not interpretable for this run."
        )
    limitations.append(
        "TTFT and cost numbers are hardware- and pricing-assumption-specific; they do "
        "not transfer to other GPUs or serving stacks without remeasurement."
    )
    limitations.append(
        "A pilot-scale pass still requires the pre-registered confirmation campaign "
        "before any production promotion claim."
    )
    return limitations


def _fmt(value: Any, digits: int = 4) -> str:
    number = _num(value)
    if number is None:
        return "n/a"
    return f"{number:.{digits}f}"


def _fmt_int(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return f"{int(value):,}"


def _fmt_ci(value: Any) -> str:
    lower, upper = _ci_bounds(value)
    if lower is None or upper is None:
        return "n/a"
    return f"[{lower:+.4f}, {upper:+.4f}]"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def render_markdown(summary: Mapping[str, Any]) -> str:
    metadata = summary["metadata"]
    models = metadata.get("models", {})
    source = models.get("source", {}) if isinstance(models, Mapping) else {}
    target = models.get("target", {}) if isinstance(models, Mapping) else {}
    mapper = metadata.get("mapper", {}) if isinstance(metadata.get("mapper"), Mapping) else {}
    audit = metadata.get("audit", {}) if isinstance(metadata.get("audit"), Mapping) else {}
    protocol = metadata.get("protocol", {}) if isinstance(metadata.get("protocol"), Mapping) else {}
    candidate = summary["candidate_variant"]
    lines: list[str] = []
    title = metadata.get("title") or "Qwen sibling-controls KV-transfer campaign"
    lines += [f"# {title}", ""]
    lines += [
        f"**Conclusion: `{summary.get('conclusion', summary['outcome'])}`.** "
        f"Experiment status: `{summary['outcome']}`. "
        + ". ".join(str(reason).rstrip(".") for reason in summary["reasons"])
        + ".",
        "",
        "This document is generated from frozen evidence artifacts only. "
        "No number below was computed outside the pinned inputs listed at the end.",
        "",
        "## Models",
        "",
    ]
    lines += _md_table(
        ("Role", "Model", "Revision"),
        (
            ("Source", str(source.get("model_id", "n/a")), str(source.get("revision", "n/a"))),
            ("Target", str(target.get("model_id", "n/a")), str(target.get("revision", "n/a"))),
        ),
    )
    lines += ["", "## Mapper and rationale", ""]
    lines.append(str(mapper.get("rationale", "No mapper rationale recorded.")))
    if mapper.get("selected_k") is not None:
        lines.append("")
        lines.append(f"Selected rank: k={mapper['selected_k']}.")
    if mapper.get("sha256"):
        lines.append(f"Mapper artifact SHA-256: `{mapper['sha256']}`.")
    static_mapper = mapper.get("static")
    if isinstance(static_mapper, Mapping):
        lines.append(
            "- Static mapper: "
            f"{static_mapper.get('method')}, k={static_mapper.get('selected_k')}, "
            f"lambda={static_mapper.get('ridge_lambda')}, per-layer/per-KV-head="
            f"{static_mapper.get('per_layer_per_kv_head')}, SHA-256 "
            f"`{static_mapper.get('sha256')}`."
        )
    residual_mapper = mapper.get("residual")
    if isinstance(residual_mapper, Mapping):
        lines.append(
            "- Learned residual: "
            f"{residual_mapper.get('method')}, base={residual_mapper.get('base_mode')}, "
            f"feature={residual_mapper.get('feature_mode')}, rank={residual_mapper.get('rank')}, "
            f"step={residual_mapper.get('step')}, scale={residual_mapper.get('residual_scale')}, "
            f"SHA-256 `{residual_mapper.get('sha256')}`."
        )
    compatibility = metadata.get("compatibility")
    if isinstance(compatibility, Mapping):
        lines.append(
            "- Compatibility: tokenizer artifacts byte-identical="
            f"{compatibility.get('tokenizer_artifacts_byte_identical')}; raw token IDs "
            f"compatible={compatibility.get('raw_token_ids_compatible')}; chat templates "
            f"identical={compatibility.get('chat_templates_identical')}."
        )
    lines += ["", "## Audit validity", ""]
    lines.append(str(audit.get("statement", "No audit statement recorded.")))
    for item in audit.get("checks", []) if isinstance(audit.get("checks"), list) else []:
        lines.append(f"- {item}")
    lines += ["", "## Protocol", ""]
    lines.append(str(protocol.get("summary", "No protocol summary recorded.")))
    for name, value in sorted(protocol.items()):
        if name == "summary":
            continue
        lines.append(f"- {name}: `{value}`")
    commands = metadata.get("commands", [])
    if isinstance(commands, list) and commands:
        lines += ["", "### Reproduction commands", "", "```bash"]
        lines += [str(command) for command in commands]
        lines += ["```"]
    hashes = metadata.get("hashes", {})
    if isinstance(hashes, Mapping) and hashes:
        lines += ["", "### Frozen input hashes", ""]
        lines += _md_table(
            ("Artifact", "SHA-256"),
            [(str(name), f"`{value}`") for name, value in sorted(hashes.items())],
        )

    ruler = summary["ruler"]
    lines += ["", "## RULER recall", "", "### By variant", ""]
    lines += _md_table(
        (
            "Variant", "n", "Exact set", "F1", "Precision", "Recall",
            "Hallucination rate", "Missing", "Truncation",
        ),
        [
            (
                str(row.get("variant")),
                _fmt_int(row.get("count")),
                _fmt(row.get("exact_set_match")),
                _fmt(row.get("f1")),
                _fmt(row.get("precision")),
                _fmt(row.get("recall")),
                _fmt(row.get("hallucination_rate")),
                _fmt_int(row.get("missing_count")),
                _fmt(row.get("generation_truncation_rate")),
            )
            for row in ruler["by_variant"]
        ],
    )
    lines += ["", "### By task", ""]
    lines += _md_table(
        ("Variant", "Task", "n", "Exact set", "F1", "Precision", "Recall", "Hallucination rate"),
        [
            (
                str(row.get("variant")),
                str(row.get("task")),
                _fmt_int(row.get("count")),
                _fmt(row.get("exact_set_match")),
                _fmt(row.get("f1")),
                _fmt(row.get("precision")),
                _fmt(row.get("recall")),
                _fmt(row.get("hallucination_rate")),
            )
            for row in ruler["by_variant_task"]
        ],
    )
    lines += ["", "### By context length", ""]
    lines += _md_table(
        ("Variant", "Context", "n", "Exact set", "F1", "Precision", "Recall", "Hallucination rate"),
        [
            (
                str(row.get("variant")),
                _fmt_int(row.get("context_length")),
                _fmt_int(row.get("count")),
                _fmt(row.get("exact_set_match")),
                _fmt(row.get("f1")),
                _fmt(row.get("precision")),
                _fmt(row.get("recall")),
                _fmt(row.get("hallucination_rate")),
            )
            for row in ruler["by_variant_context"]
        ],
    )
    lines += ["", "### By needle position", ""]
    lines += _md_table(
        ("Variant", "Position", "n", "Exact set", "F1", "Precision", "Recall", "Hallucination rate"),
        [
            (
                str(row.get("variant")),
                str(row.get("position_bin")),
                _fmt_int(row.get("count")),
                _fmt(row.get("exact_set_match")),
                _fmt(row.get("f1")),
                _fmt(row.get("precision")),
                _fmt(row.get("recall")),
                _fmt(row.get("hallucination_rate")),
            )
            for row in ruler["by_variant_position"]
        ],
    )
    lines += [
        "",
        "Position slices use each needle's exact tokenized location. A multi-needle "
        "case contributes once to every occupied position bin, so slice counts can "
        "sum above the 240 unique cases. Frozen selection balance used one "
        "outcome-blind representative position per case.",
    ]
    lines += ["", "### Paired native-relative intervals", ""]
    native_relative = ruler.get("native_relative")
    lines += _md_table(
        ("Variant", "F1 delta", "Paired 95% CI", "Floor-normalized retention"),
        [
            (
                str(row.get("variant")),
                _fmt(row.get("native_delta")),
                _fmt_ci(row.get("paired_f1_delta_bootstrap_95ci")),
                _fmt(row.get("floor_normalized_retention")),
            )
            for row in (native_relative if isinstance(native_relative, list) else [])
            if isinstance(row, Mapping)
        ],
    )
    lines += [
        "",
        "### Acceptance verdicts",
        "",
        f"- Candidate (`{candidate}`): `{ruler['acceptance_candidate'].get('outcome')}`",
        f"- Direct baseline: `{ruler['acceptance_direct'].get('outcome')}`",
    ]

    longbench = summary["longbench"]
    lines += ["", "## LongBench v2", ""]
    variants = longbench.get("variants")
    variants = variants if isinstance(variants, Mapping) else {}
    lines += _md_table(
        ("Variant", "n", "Accuracy", "Malformed", "Malformed rate", "Truncation rate"),
        [
            (
                str(name),
                _fmt_int(row.get("total")),
                _fmt(row.get("accuracy")),
                _fmt_int(row.get("malformed")),
                _fmt(row.get("malformed_rate")),
                _fmt(row.get("truncation_rate")),
            )
            for name, row in sorted(variants.items())
            if isinstance(row, Mapping)
        ],
    )
    lines += [
        "",
        f"Candidate-minus-native paired accuracy 95% CI: "
        f"{_fmt_ci(longbench.get('candidate_minus_native_bootstrap_ci'))}.",
        f"Improvement over direct injection: {_fmt(longbench.get('improvement_over_direct'))}.",
    ]
    for slice_name, slice_key in (("category", "category_slices"), ("length", "length_slices")):
        slices = longbench.get(slice_key)
        if not isinstance(slices, Mapping) or not slices:
            continue
        variant_names = sorted(
            {name for row in slices.values() if isinstance(row, Mapping) for name in row}
        )
        lines += ["", f"### Accuracy by {slice_name}", ""]
        lines += _md_table(
            (slice_name.title(), *variant_names),
            [
                (str(value), *(_fmt(row.get(name)) for name in variant_names))
                for value, row in sorted(slices.items())
                if isinstance(row, Mapping)
            ],
        )
    disagreements = longbench.get("disagreements")
    if isinstance(disagreements, list):
        lines += [
            "",
            f"### Cross-arm disagreements ({len(disagreements)})",
            "",
        ]
        lines += [f"- `{case_id}`" for case_id in disagreements] or ["- none"]

    ttft = summary["ttft_cost"]
    method = ttft["candidate_method"]
    lines += ["", "## TTFT and cost", ""]
    pricing = ttft.get("pricing_assumptions")
    if isinstance(pricing, Mapping):
        lines.append(
            f"Pricing assumption: ${_fmt(pricing.get('gpu_hourly_price_usd'), 2)}/GPU-hour, "
            f"{pricing.get('price_applies_to', 'summed GPU-seconds')}."
        )
        lines.append("")
    ttft_rows = []
    mapping_rows = []
    cost_rows = []
    for cell in ttft["cells"]:
        prefix = _fmt_int(cell.get("prefix_length"))
        mapping_only = cell.get("mapping_only_ms")
        if isinstance(mapping_only, Mapping):
            mapping_rows.append(
                (
                    prefix,
                    _fmt(mapping_only.get("mean_ms"), 3),
                    _fmt(mapping_only.get("p50_ms"), 3),
                    _fmt(mapping_only.get("p95_ms"), 3),
                )
            )
        for name, data in cell.get("methods", {}).items():
            ttft_rows.append(
                (
                    prefix,
                    str(name),
                    _fmt(data.get("ttft_mean_ms"), 3),
                    _fmt(data.get("ttft_p50_ms"), 3),
                    _fmt(data.get("ttft_p95_ms"), 3),
                    _fmt(data.get("absolute_ms_saved_vs_target_native_p50"), 3),
                    _fmt(data.get("speedup_vs_target_native_p50"), 3),
                )
            )
            reserved = data.get("reserved_capacity_cost")
            reserved = reserved if isinstance(reserved, Mapping) else {}
            cost_rows.append(
                (
                    prefix,
                    str(name),
                    _fmt(data.get("source_gpu_seconds_mean"), 6),
                    _fmt(data.get("target_gpu_seconds_mean"), 6),
                    _fmt(data.get("total_gpu_seconds_mean"), 6),
                    _fmt_int(data.get("transferred_bytes")),
                    str(data.get("peak_allocated_gpu_memory_bytes")),
                    _fmt(data.get("dollars_per_1000_requests_mean"), 4),
                    _fmt(reserved.get("dollars_per_1000_requests_mean"), 4),
                )
            )
    lines += ["### TTFT by prefix length", ""]
    lines += _md_table(
        ("Prefix", "Method", "Mean ms", "p50 ms", "p95 ms", "Saved vs native p50 ms", "Speedup p50"),
        ttft_rows,
    )
    if mapping_rows:
        lines += ["", f"### Mapping-only latency (`{method}`, excludes prefill/transfer/inject)", ""]
        lines += _md_table(("Prefix", "Mean ms", "p50 ms", "p95 ms"), mapping_rows)
    lines += ["", "### Cost per request", ""]
    lines += _md_table(
        (
            "Prefix",
            "Method",
            "Source GPU s",
            "Target GPU s",
            "Total GPU s",
            "Transferred bytes",
            "Peak GPU memory bytes",
            "$/1000 (active)",
            "$/1000 (reserved 2 GPUs)",
        ),
        cost_rows,
    )
    lines += [
        "",
        f"Break-even by method (latency): `{json.dumps(ttft.get('break_even_latency_by_method'), sort_keys=True)}`",
        f"Break-even by method (GPU-seconds cost): `{json.dumps(ttft.get('break_even_cost_by_method'), sort_keys=True)}`",
    ]

    lines += ["", "## Limitations", ""]
    lines += [f"- {item}" for item in summary["limitations"]]

    lines += ["", "## Decision", ""]
    lines.append(
        f"Conclusion: **`{summary.get('conclusion', summary['outcome'])}`** "
        f"(experiment status: `{summary['outcome']}`). A pass requires every validity gate, the "
        "frozen RULER acceptance verdict, and both paired confidence intervals to clear "
        "their margins with acceptable width. Validity failures or wide intervals can "
        "never be accepted."
    )
    failed = [check for check in summary["checks"] if not check["passed"]]
    if failed:
        lines += ["", "Failed checks:", ""]
        lines += [
            f"- `{check['name']}`: observed `{check['observed']}`, requires {check['requirement']}"
            for check in failed
        ]

    lines += ["", "## Inputs", ""]
    lines += _md_table(
        ("Role", "Path", "SHA-256"),
        [
            (str(item["role"]), f"`{item['path']}`", f"`{item['sha256']}`")
            for item in summary["inputs"]
        ],
    )
    lines.append("")
    return "\n".join(lines)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def generate(
    *,
    metadata: Path,
    ruler_report: Path,
    ruler_acceptance_candidate: Path,
    ruler_acceptance_direct: Path,
    longbench_report: Path,
    ttft_cost: Path,
    output_dir: Path,
    candidate: str = "mapped",
    thresholds: FinalReportThresholds | None = None,
) -> dict[str, Any]:
    """Load inputs, build the summary, and atomically write both outputs."""

    summary = build_summary(
        metadata_input=load_input("metadata", metadata),
        ruler_report_input=load_input("ruler_report", ruler_report),
        ruler_acceptance_candidate_input=load_input(
            "ruler_acceptance_candidate", ruler_acceptance_candidate
        ),
        ruler_acceptance_direct_input=load_input(
            "ruler_acceptance_direct", ruler_acceptance_direct
        ),
        longbench_report_input=load_input("longbench_report", longbench_report),
        ttft_cost_input=load_input("ttft_cost", ttft_cost),
        candidate=candidate,
        thresholds=thresholds,
    )
    write_json_atomic(output_dir / "summary.json", summary)
    _write_text_atomic(output_dir / "RESULTS.md", render_markdown(summary))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--ruler-report", type=Path, required=True)
    parser.add_argument("--ruler-acceptance-candidate", type=Path, required=True)
    parser.add_argument("--ruler-acceptance-direct", type=Path, required=True)
    parser.add_argument("--longbench-report", type=Path, required=True)
    parser.add_argument("--ttft-cost", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate", default="mapped")
    parser.add_argument("--ruler-margin", type=float, default=0.05)
    parser.add_argument("--longbench-margin", type=float, default=0.05)
    parser.add_argument("--max-ci-width", type=float, default=0.15)
    parser.add_argument(
        "--require-pass",
        action="store_true",
        help="also exit nonzero unless the final verdict is pass",
    )
    args = parser.parse_args(argv)
    try:
        thresholds = FinalReportThresholds(
            ruler_noninferiority_margin=args.ruler_margin,
            longbench_noninferiority_margin=args.longbench_margin,
            max_ci_width=args.max_ci_width,
        )
        summary = generate(
            metadata=args.metadata,
            ruler_report=args.ruler_report,
            ruler_acceptance_candidate=args.ruler_acceptance_candidate,
            ruler_acceptance_direct=args.ruler_acceptance_direct,
            longbench_report=args.longbench_report,
            ttft_cost=args.ttft_cost,
            output_dir=args.output_dir,
            candidate=args.candidate,
            thresholds=thresholds,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"sibling-controls final report error: {exc}\n")
    print(
        json.dumps(
            {
                "outcome": summary["outcome"],
                "passed": summary["passed"],
                "summary": str(args.output_dir / "summary.json"),
                "results_markdown": str(args.output_dir / "RESULTS.md"),
            },
            sort_keys=True,
        )
    )
    if args.require_pass and not summary["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
