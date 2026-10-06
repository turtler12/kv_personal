#!/usr/bin/env python3
"""Freeze a deterministic metadata-only TRAIN128 calibration cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
from pathlib import Path
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
CASES = RESULTS / "olmo-granite-route-v1/data-v1/cases-v1.json"
SOURCE = (
    RESULTS
    / "olmo-granite-route-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
)
PHYSICAL = (
    RESULTS
    / "olmo-granite-route-v1/training-admission-retry-v1/training-physical-closure-v1.json"
)
OUTPUT = HERE / "calibration-data-v1.json"
PLAN = HERE / "PLAN.md"
PROSPECTIVE = HERE / "prospective-inputs-v1.json"
APPROVAL = HERE / "prospective-plan-review-v1.json"
APPROVAL_EXPECTED = {
    "bytes": 919,
    "sha256": "bd1be6b5efce46f799766aee081f6b4ea888ddad011a9942dc75de7155a06682",
}
SEED = 2026100304
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "winner_selected",
        "promotion_allowed",
    )
}
SPLITS = (("fit", 16), ("selection", 16), ("outer_diagnostic", 32))
BUCKETS = ("approximately-256", "approximately-512")
POSITION_INDICES = [7, 23, 39, 55, 71, 87, 103, 119]


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_regular_bound(
    path: Path, expected: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw, actual = read_regular_bytes(path, expected)
    return json.loads(raw), actual


def read_regular_bytes(
    path: Path, expected: Mapping[str, Any]
) -> tuple[bytes, dict[str, Any]]:
    observed = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(observed.st_mode):
        raise ValueError("bound metadata must be a regular nonsymlink file")
    raw = path.read_bytes()
    actual = {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    if actual["bytes"] != expected.get("bytes") or actual[
        "sha256"
    ] != expected.get("sha256"):
        raise ValueError("bound metadata bytes or SHA changed")
    return raw, actual


def _false(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise ValueError(f"{label} flags changed")


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} is not a mapping")
    return value


def _rows(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{label} is not a list")
    return value


def _key(case: Mapping[str, Any]) -> tuple[str, str]:
    case_id, article = case.get("id"), case.get("article_sha256")
    if (
        not isinstance(case_id, str)
        or not isinstance(article, str)
        or len(article) != 64
    ):
        raise ValueError("case identity changed")
    return hashlib.sha256(f"{SEED}:{article}:{case_id}".encode()).hexdigest(), case_id


def build(
    cases: Mapping[str, Any],
    source: Mapping[str, Any],
    physical: Mapping[str, Any],
    bindings: Mapping[str, Any],
) -> dict[str, Any]:
    for label, value in (("cases", cases), ("source", source), ("physical", physical)):
        _false(value, label)
    train = _rows(cases.get("training_cases"), "training_cases")
    train_ids = _rows(cases.get("training_ids"), "training_ids")
    dev_ids = _rows(cases.get("validation_ids"), "validation_ids")
    records = _rows(source.get("records"), "source records")
    stats = _rows(physical.get("source_stat_identities"), "source stat identities")
    if (
        cases.get("schema") != "olmo-granite-route-cases/v1"
        or len(train) != 2048
        or len(dev_ids) != 64
        or train_ids != [row.get("id") for row in train]
        or len(set(train_ids)) != 2048
        or len(set(dev_ids)) != 64
        or set(train_ids) & set(dev_ids)
        or source.get("schema") != "olmo-granite-route-source-combined-manifest/v1"
        or len(records) != 2112
        or source.get("total_cases") != 2112
        or source.get("reused_cases") != 20
        or source.get("new_cases") != 2092
        or source.get("new_file_hashes_computed_once") != 2092
        or source.get("historical_files_rehashed") != 0
        or source.get("content_dtype") != "float32"
        or source.get("source_only") is not True
        or physical.get("schema") != "olmo-granite-route-training-physical-closure/v1"
        or physical.get("verdict") != "PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE"
        or physical.get("source_files_statted") != 2048
        or physical.get("historical_source_files_rehashed") != 0
        or physical.get("prehash_metadata_validated") is not True
        or physical.get("strict_zero_cleanup") is not True
        or physical.get("contains_tensors") is not False
        or len(stats) != 2048
    ):
        raise ValueError("accepted input contract changed")
    if not all(isinstance(row, Mapping) for row in (*train, *records, *stats)):
        raise ValueError("accepted input rows changed")
    by_source = {row.get("case_id"): row for row in records}
    by_stat = {row.get("path"): row for row in stats}
    expected_ids = [*train_ids, *dev_ids]
    if (
        len(by_source) != 2112
        or set(by_source) != set(expected_ids)
        or [row.get("case_id") for row in records] != expected_ids
        or [row.get("order_index") for row in records] != list(range(2112))
        or source.get("case_ids_sha256") != canonical(expected_ids)
    ):
        raise ValueError("accepted source inventory changed")
    train_source_paths: set[Any] = set()
    for case_id in train_ids:
        record = _mapping(by_source[case_id], "source record")
        _false(record, "source record")
        source_file = record.get("file")
        if not isinstance(source_file, Mapping):
            raise ValueError("accepted source inventory changed")
        train_source_paths.add(source_file.get("path"))
    if (
        len(by_stat) != 2048
        or set(by_stat) != train_source_paths
        or any(by_source[cid].get("study_split") != "training" for cid in train_ids)
        or any(
            by_source[cid].get("study_split") != "candidate_validation"
            for cid in dev_ids
        )
    ):
        raise ValueError("accepted source/stat inventory changed")
    selected: list[dict[str, Any]] = []
    split_ids: dict[str, list[str]] = {name: [] for name, _ in SPLITS}
    for bucket in BUCKETS:
        eligible = sorted(
            (row for row in train if row.get("prefix_bucket") == bucket), key=_key
        )
        if len(eligible) < 64:
            raise ValueError("insufficient balanced TRAIN cases")
        offset = 0
        for split, count in SPLITS:
            for case in eligible[offset : offset + count]:
                case_id = case["id"]
                if case_id in dev_ids:
                    raise ValueError("historical DEV entered calibration")
                src = by_source.get(case_id)
                if not isinstance(src, Mapping):
                    raise ValueError("selected source record missing")
                file = _mapping(src.get("file"), "selected source file")
                stat = by_stat.get(file.get("path"))
                render_checks = _mapping(
                    case.get("render_checks"), "selected render checks"
                )
                granite = _mapping(render_checks.get("granite"), "Granite render")
                olmo = _mapping(render_checks.get("olmo2"), "OLMo render")
                source_geometry = _mapping(
                    src.get("source_geometry"), "source geometry"
                )
                source_trace = _rows(src.get("source_only_trace"), "source trace")
                prefill = _mapping(src.get("prefill_proof"), "prefill proof")
                case_source_files = _mapping(
                    case.get("source_file_sha256"), "corpus source hashes"
                )
                if (
                    len(source_trace) != 1
                    or not isinstance(source_trace[0], Mapping)
                    or not case_source_files
                    or any(
                        not isinstance(key, str)
                        or not isinstance(value, str)
                        or len(value) != 64
                        for key, value in case_source_files.items()
                    )
                ):
                    raise ValueError("selected render binding changed")
                trace = _mapping(source_trace[0], "source trace row")
                olmo_prefix = _mapping(olmo.get("prefix_ids"), "OLMo prefix IDs")
                granite_prefix = _mapping(
                    granite.get("prefix_ids"), "Granite prefix IDs"
                )
                consumed = _rows(
                    prefill.get("consumed_input_ids"), "consumed source prefix IDs"
                )
                provenance = src.get("provenance")
                provenance_valid = (
                    provenance == "accepted_fit_reuse"
                    and src.get("historical_content_rehashed") is False
                ) or (
                    provenance == "new_source_capture"
                    and src.get("content_hash_computed_once_at_finalization") is True
                    and "historical_content_rehashed" not in src
                )
                if (
                    case.get("study_split") != "training"
                    or src.get("study_split") != "training"
                    or src.get("article_sha256") != case.get("article_sha256")
                    or not provenance_valid
                    or src.get("source_model_identity")
                    != "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84"
                    or src.get("source_artifact_manifest_sha256")
                    != "450cd11eddc2eaf4285a0b89c58f5588bd348bef68ea0c53aef4c8f69e023400"
                    or trace.get("purpose") != "source-prefix-capture"
                    or trace.get("model_id") != "olmo2"
                    or trace.get("model_artifacts_sha256")
                    != src.get("source_artifact_manifest_sha256")
                    or trace.get("cache_present") is not False
                    or trace.get("generated_native_prefix") is not True
                    or trace.get("used_native_prefix") is not True
                    or trace.get("input_tokens") != olmo.get("prefix_tokens")
                    or trace.get("prefix_tokens_forwarded")
                    != olmo.get("prefix_tokens")
                    or src.get("dtype") != "torch.float32"
                    or src.get("shape") != [32, olmo.get("prefix_tokens"), 8192]
                    or src.get("stat_identity") != stat
                    or source_geometry.get("schema_version")
                    != "mesh-render-geometry/v1"
                    or source_geometry.get("token_count") != olmo.get("prefix_tokens")
                    or source_geometry.get("character_count")
                    != olmo.get("split_character")
                    or src.get("prefix_ids_sha256")
                    != olmo_prefix.get("sha256")
                    or canonical(consumed) != olmo_prefix.get("sha256")
                    or canonical([consumed]) != prefill.get("input_ids_sha256")
                    or trace.get("input_ids_sha256") != prefill.get("input_ids_sha256")
                    or prefill.get("input_tokens") != olmo.get("prefix_tokens")
                    or prefill.get("resulting_cache_tokens")
                    != olmo.get("prefix_tokens")
                    or olmo_prefix.get("count") != olmo.get("prefix_tokens")
                    or granite_prefix.get("count") != granite.get("prefix_tokens")
                    or not isinstance(granite_prefix.get("sha256"), str)
                    or len(granite_prefix["sha256"]) != 64
                    or olmo.get("prefix_sha256") != case.get("document_sha256")
                    or granite.get("prefix_sha256") != case.get("document_sha256")
                    or olmo.get("split_character") != len(case.get("document", ""))
                    or granite.get("split_character") != len(case.get("document", ""))
                    or src.get("render_check", {}).get("prefix_sha256")
                    != case.get("document_sha256")
                    or src.get("render_check") != olmo
                    or not isinstance(stat, Mapping)
                    or set(file) != {"path", "bytes", "sha256"}
                    or set(stat) != {"path", "bytes", "device", "inode", "mtime_ns"}
                    or not isinstance(file.get("sha256"), str)
                    or len(file["sha256"]) != 64
                    or stat.get("bytes") != file.get("bytes")
                ):
                    raise ValueError("selected source binding changed")
                row = {
                    "case_id": case_id,
                    "article_sha256": case["article_sha256"],
                    "prefix_bucket": bucket,
                    "calibration_split": split,
                    "accepted_training_order": train_ids.index(case_id),
                    "case_metadata_sha256": canonical(
                        {
                            "id": case_id,
                            "article_sha256": case["article_sha256"],
                            "prefix_bucket": bucket,
                            "study_split": case.get("study_split"),
                            "source_file_sha256": case_source_files,
                            "render_checks": {"olmo2": olmo, "granite": granite},
                        }
                    ),
                    "corpus_source_file_sha256": dict(case_source_files),
                    "source_file": dict(file),
                    "source_stat_identity": dict(stat),
                    "source_shape": src["shape"],
                    "source_dtype": src["dtype"],
                    "source_geometry_sha256": canonical(src.get("source_geometry")),
                    "source_prefix_ids_sha256": src["prefix_ids_sha256"],
                    "target_prefix_ids_sha256": granite.get("prefix_ids", {}).get(
                        "sha256"
                    ),
                    "target_prefix_tokens": granite.get("prefix_tokens"),
                }
                selected.append(row)
                split_ids[split].append(case_id)
            offset += count
    if (
        len(selected) != 128
        or len({row["case_id"] for row in selected}) != 128
        or len({row["article_sha256"] for row in selected}) != 128
    ):
        raise ValueError("calibration split is not case/article disjoint")
    return {
        "schema": "olmo-granite-selected-layer-calibration-data/v1",
        "selection_seed": SEED,
        "selection_algorithm": "per_bucket_sort_sha256(seed:article_sha256:case_id)_then_fit16_selection16_outer32",
        "bindings": dict(bindings),
        "records": selected,
        "case_ids": [row["case_id"] for row in selected],
        "case_ids_sha256": canonical([row["case_id"] for row in selected]),
        "split_ids": split_ids,
        "counts": {
            "total": 128,
            "fit": 32,
            "selection": 32,
            "outer_diagnostic": 64,
            "per_bucket": 64,
        },
        "response_contract": {
            "regular_positions_function": "prepare_audit._positions(target_geometry,128)",
            "zero_based_indices": POSITION_INDICES,
            "source_alignment": "alignment_plan(source_geometry,target_geometry)",
            "target_response_aligned": False,
        },
        "source_tensor_values_read": False,
        "source_tensor_content_hashed": False,
        "dev_tensor_values_read": False,
        "model_forward_performed": False,
        "cuda_used": False,
        "network_used": False,
        **FLAGS,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--physical", type=Path, default=PHYSICAL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    approval, approval_binding = read_regular_bound(APPROVAL, APPROVAL_EXPECTED)
    if (
        approval.get("schema")
        != "olmo-granite-selected-layer-prospective-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_SELECTED_LAYER_STUDY_PLAN"
        or approval.get("approved") is not True
        or approval.get("gpu_execution_approved") is not False
    ):
        raise ValueError("prospective approval changed")
    _false(approval, "approval")
    prospective_expected = _mapping(
        approval.get("prospective_inputs"), "approved prospective inputs"
    )
    plan_expected = _mapping(approval.get("plan"), "approved plan")
    prospective, prospective_binding = read_regular_bound(
        PROSPECTIVE, prospective_expected
    )
    _, plan_binding = read_regular_bytes(PLAN, plan_expected)
    if (
        prospective.get("schema")
        != "olmo-granite-selected-layer-comparison-prospective-inputs/v1"
        or prospective.get("state") != "PROSPECTIVE_UNFROZEN_EXECUTION_BLOCKED"
    ):
        raise ValueError("prospective inputs changed")
    _false(prospective, "prospective inputs")
    evidence = _mapping(
        prospective.get("local_evidence_bindings"), "local evidence bindings"
    )
    protocol_expected = _mapping(
        evidence.get("original_training_protocol"), "original training protocol"
    )
    protocol_path = protocol_expected.get("path")
    if not isinstance(protocol_path, str):
        raise ValueError("prospective input binding changed")
    protocol, _ = read_regular_bound(
        (HERE / protocol_path).resolve(), protocol_expected
    )
    if protocol.get("schema") != "olmo-granite-route-training-config/v1":
        raise ValueError("accepted training protocol changed")
    cases, cases_binding = read_regular_bound(
        args.cases, _mapping(protocol.get("data"), "protocol data binding")
    )
    source, source_binding = read_regular_bound(
        args.source,
        _mapping(protocol.get("source_manifest"), "protocol source manifest binding"),
    )
    physical, physical_binding = read_regular_bound(
        args.physical,
        _mapping(
            evidence.get("original_training_physical_closure"),
            "original training physical closure",
        ),
    )
    payload = build(
        cases,
        source,
        physical,
        {
            "cases": cases_binding,
            "source_manifest": source_binding,
            "training_physical_closure": physical_binding,
            "plan": plan_binding,
            "prospective_inputs": prospective_binding,
            "prospective_approval": approval_binding,
            "preparer": binding(Path(__file__)),
        },
    )
    with args.output.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
