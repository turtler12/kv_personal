"""Apply the predeclared direct-map gates to the fresh paired DEV64.

This is a pure metadata comparator. The caller must separately accept execution,
physical source-zero controls, per-update objective evidence, and endpoint
inventories. A relative pass never qualifies a route or establishes a speedup.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import types
from typing import Any, Mapping, Sequence


CAMPAIGN = Path(__file__).resolve().parents[2]
REFERENCE_PATH = CAMPAIGN / (
    "qwen-granite-matched-fresh-coverage-v1/evaluation-v1/compare_matched_fresh.py"
)
REFERENCE_SHA256 = "7f865dc6cd0c7e0513f524c2798c5349d768c95a4dc243660dc5dedaead85b15"
CANDIDATES = (
    "fresh_normalized_depth_endpoint_00960",
    "fresh_evaluated_direct_primary_monotone_2ff7d727_endpoint_00960",
)
CLASSIFICATIONS = {
    "FRESH_COVERAGE_RELATIVE_EVIDENCE_SUPPORTED": "FRESH_INITIALIZATION_DIRECT_MAP_RELATIVE_EVIDENCE_SUPPORTED",
    "FRESH_COVERAGE_HARMFUL_TRADEOFF": "FRESH_INITIALIZATION_DIRECT_MAP_HARMFUL_TRADEOFF",
    "FRESH_COVERAGE_NOT_SUPPORTED": "FRESH_INITIALIZATION_DIRECT_MAP_NOT_SUPPORTED",
}


class ComparisonError(ValueError):
    pass


def _reference() -> Any:
    descriptor = os.open(REFERENCE_PATH, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ComparisonError("comparison reference is not regular")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        identities = {
            (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
            for value in (before, os.fstat(descriptor), REFERENCE_PATH.lstat())
        }
        if len(identities) != 1 or hashlib.sha256(raw).hexdigest() != REFERENCE_SHA256:
            raise ComparisonError("frozen comparison reference changed")
    finally:
        os.close(descriptor)
    reference = types.ModuleType("fixed_direct_map_comparison_reference")
    reference.__file__ = str(REFERENCE_PATH)
    exec(compile(raw, str(REFERENCE_PATH), "exec"), reference.__dict__)
    # Only the prospectively fixed candidate labels change. The row validator,
    # cohort checks, paired arithmetic, and per-bucket gate functions stay exact.
    setattr(reference, "CANDIDATES", CANDIDATES)
    return reference


def _native_bank(
    manifest: Mapping[str, Any], cases: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    records = manifest.get("records")
    flags = (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
    if (
        manifest.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-native-reference-manifest/v1"
        or not isinstance(records, list)
        or len(records) != 64
        or manifest.get("cases") != 64
        or manifest.get("resident_cpu_tensor_bytes") != 805421056
        or manifest.get("resident_cpu_tensor_bytes_maximum") != 1 << 30
        or any(
            manifest.get(key) != 0
            for key in ("tensor_files", "persisted_tensor_bytes", "tensor_file_hashes")
        )
        or any(manifest.get(key) is not False for key in flags)
        or len(cases) != 64
    ):
        raise ComparisonError("native CPU bank contract changed")
    bank = {}
    for record, case in zip(records, cases, strict=True):
        memory = record.get("memory_reference")
        digest = record.get("in_memory_content_sha256")
        if (
            record.get("case_id") != case.get("id")
            or record.get("article_sha256") != case.get("article_sha256")
            or record.get("target_ids_sha256")
            != case.get("render_checks", {})
            .get("granite", {})
            .get("target_ids", {})
            .get("sha256")
            or record.get("shape") != [1, 64, 49159]
            or record.get("dtype") != "torch.float32"
            or record.get("resident_bytes") != 12584704
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or memory
            != {
                "storage": "cpu_memory",
                "case_id": case["id"],
                "bytes": 12584704,
                "content_sha256": digest,
            }
            or case["id"] in bank
        ):
            raise ComparisonError("native CPU bank record changed")
        bank[case["id"]] = memory
    return bank


def summarize(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    frozen_dev_cases: Sequence[Mapping[str, Any]],
    training_cases: Sequence[Mapping[str, Any]],
    native_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    reference = _reference()
    memory = _native_bank(native_manifest, frozen_dev_cases)
    original_helper = reference._helper

    def helper(name: str) -> Any:
        module = original_helper(name)
        if name == "validation":
            original_binding = module._binding

            def memory_binding(value: Any, label: str) -> tuple[int, str]:
                if label != "native reference":
                    return original_binding(value, label)
                if (
                    not isinstance(value, Mapping)
                    or set(value) != {"storage", "case_id", "bytes", "content_sha256"}
                    or value.get("storage") != "cpu_memory"
                ):
                    raise ComparisonError(
                        "native reference is not the frozen CPU memory record"
                    )
                case_id = value.get("case_id")
                if (
                    not isinstance(case_id, str)
                    or case_id not in memory
                    or value != memory[case_id]
                ):
                    raise ComparisonError(
                        "native memory reference detached from manifest"
                    )
                return value["bytes"], value["content_sha256"]

            module._binding = memory_binding
        return module

    reference._helper = helper
    # Bind a row to its own case as well as the frozen bank; the inherited
    # validator still checks all suffix proofs, controls, parity, and metrics.
    for values in rows.values():
        for row in values:
            native = (
                row.get("arms", {})
                .get("native_cached", {})
                .get("evidence", {})
                .get("frozen_native_reference")
            )
            if not isinstance(native, Mapping) or native.get("case_id") != row.get(
                "case_id"
            ):
                raise ComparisonError("native memory reference case changed")
    result = reference.summarize(rows, frozen_dev_cases, training_cases)
    result.update(
        {
            "schema": "qwen-granite-fresh-map-initialization-fresh-dev-comparison/v1",
            "classification": CLASSIFICATIONS[result["classification"]],
            "baseline_cumulative_updates": 960,
            "candidate_cumulative_updates": 960,
            "shared_starting_updates": 0,
            "added_optimizer_steps_each": 960,
            "intervention_includes_training_composition_and_order": False,
            "intervention_includes_independent_encoding_and_alignment": False,
            "architecture_changed": False,
            "added_trainable_parameters": 0,
            "mapping_control": "normalized_depth",
            "mapping_candidate": "direct_primary_monotone",
            "mapping_candidate_sha256": "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9",
            "historical_control_endpoint_reused": False,
            "historical_control_retrained": False,
            "new_training_arms": 2,
            "warm_start_used_baseline_mapping": False,
            "globally_optimal_layer_correspondence_demonstrated": False,
            "normalized_prefix_cache_mse_weight_control": 0.0,
            "normalized_prefix_cache_mse_weight_treatment": 0.0,
            "objective_arithmetic_and_parameter_inventory_acceptance_required": True,
            "speedup_demonstrated": False,
            "reference_comparator_sha256": REFERENCE_SHA256,
            "native_reference_storage": "cpu_memory",
            "native_reference_tensor_files": 0,
            "native_reference_file_hashes": 0,
            "native_reference_resident_bytes": 805421056,
        }
    )
    return result
