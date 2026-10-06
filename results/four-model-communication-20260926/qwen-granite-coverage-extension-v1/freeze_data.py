"""Freeze reviewed Qwen-to-Granite extension candidates without reselection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

HERE = Path(__file__).resolve().parent
AUDIT_ROOT = HERE / "data-audit-v1"
SELECTION_SEED = 2026100303
RUNTIME_SEED = 2026100222
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class FreezeError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FreezeError(f"required regular file missing: {path}")
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise FreezeError(f"expected JSON object: {path}")
    return value


def training_order(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(
        (str(row["id"]) for row in rows),
        key=lambda case_id: (
            hashlib.sha256(f"{SELECTION_SEED}:training-order:{case_id}".encode()).hexdigest(),
            case_id,
        ),
    )
    return [{"step": index, "epoch": 1, "case_id": case_id} for index, case_id in enumerate(ordered, 1)]


def wrong_source(rows: list[Mapping[str, Any]]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    mapping: dict[str, str] = {}
    evidence: list[dict[str, Any]] = []
    index = {str(row["id"]): row for row in rows}
    for bucket in BUCKETS:
        ids = [str(row["id"]) for row in rows if row.get("prefix_bucket") == bucket]
        if len(ids) != 32:
            raise FreezeError("DEV bucket balance changed")
        for position, case_id in enumerate(ids):
            donor = ids[(position + 1) % len(ids)]
            mapping[case_id] = donor
    for row in rows:
        case_id = str(row["id"])
        donor = mapping[case_id]
        evidence.append({
            "case_id": case_id,
            "case_article_sha256": row["article_sha256"],
            "donor_case_id": donor,
            "donor_article_sha256": index[donor]["article_sha256"],
            "prefix_bucket": row["prefix_bucket"],
            "method": "cyclic_next_within_bucket",
        })
    return mapping, evidence


def validate_rows(training: list[Mapping[str, Any]], validation: list[Mapping[str, Any]], excluded: set[str]) -> None:
    if len(training) != 512 or len(validation) != 64:
        raise FreezeError("case counts changed")
    rows = [*training, *validation]
    if len({str(row.get("id")) for row in rows}) != 576 or len({str(row.get("article_sha256")) for row in rows}) != 576:
        raise FreezeError("case identities are not unique")
    if any(row.get("article_sha256") in excluded for row in rows):
        raise FreezeError("candidate article is historically exposed")
    for split, group, per in (("training", training, 64), ("candidate_validation", validation, 8)):
        if any(row.get("study_split") != split for row in group):
            raise FreezeError("study split changed")
        expected_corpus_split = "train" if split == "training" else "dev"
        if any(row.get("split") != expected_corpus_split for row in group):
            raise FreezeError("corpus split changed")
        for bucket in BUCKETS:
            for label in STRATA:
                count = sum(row.get("prefix_bucket") == bucket and row.get("granite_prefix_quantile_stratum") == label for row in group)
                if count != per:
                    raise FreezeError(f"quartile balance changed: {split}/{bucket}/{label}")


def validate_closure(closure: Mapping[str, Any], audit_binding: Mapping[str, Any], exclusions_binding: Mapping[str, Any]) -> None:
    if (
        closure.get("schema") != "qwen-granite-coverage-extension-exposure-closure/v1"
        or closure.get("verdict") != "PASS_PROSPECTIVE_DATA_AVAILABILITY_AND_RECORDED_EXPOSURE_CLOSURE"
        or closure.get("candidate_historical_overlap_count") != 0
        or closure.get("selection_outcome_blind") is not True
        or closure.get("model_forward_performed") is not False
        or closure.get("gpu_used") is not False
        or any(closure.get(key) is not value for key, value in FLAGS.items())
    ):
        raise FreezeError("independent exposure closure changed")
    for key, expected in (("data_audit", audit_binding), ("exclusion_registry", exclusions_binding)):
        observed = closure.get(key)
        if not isinstance(observed, Mapping) or any(observed.get(field) != expected[field] for field in ("bytes", "sha256")):
            raise FreezeError(f"exposure closure {key} binding changed")


def build(audit_path: Path, registry_path: Path, dependencies_path: Path, closure_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    audit_binding, registry_binding, dependencies_binding, closure_binding = map(binding, (audit_path, registry_path, dependencies_path, closure_path))
    audit, registry, dependencies, closure = map(read, (audit_path, registry_path, dependencies_path, closure_path))
    if (
        audit.get("schema") != "qwen-granite-coverage-extension-data-availability-audit/v1"
        or audit.get("selection_seed") != SELECTION_SEED
        or audit.get("runtime_seed") != RUNTIME_SEED
        or audit.get("availability_only") is not True
        or audit.get("candidate_article_overlap_with_exposures") != 0
        or any(audit.get(key) is not value for key, value in FLAGS.items())
    ):
        raise FreezeError("availability audit changed")
    if registry.get("schema") != "qwen-granite-coverage-extension-exclusion-registry/v1" or dependencies.get("schema") != "qwen-granite-coverage-extension-data-audit-dependencies/v1":
        raise FreezeError("audit provenance changed")
    excluded_rows = registry.get("article_sha256s")
    if not isinstance(excluded_rows, list) or len(excluded_rows) != registry.get("article_count") or registry.get("article_sha256s_digest") != canonical(excluded_rows):
        raise FreezeError("exclusion registry changed")
    if excluded_rows != sorted(set(excluded_rows)):
        raise FreezeError("exclusion registry is not canonical")
    validate_closure(closure, audit_binding, registry_binding)
    training = audit.get("candidate_training_cases")
    validation = audit.get("candidate_validation_cases")
    if not isinstance(training, list) or not isinstance(validation, list):
        raise FreezeError("candidate rows missing")
    validate_rows(training, validation, set(excluded_rows))
    order = training_order(training)
    wrong, wrong_evidence = wrong_source(validation)
    if order != audit.get("training_order") or wrong != audit.get("wrong_source_ids") or wrong_evidence != audit.get("wrong_source_evidence"):
        raise FreezeError("frozen order or donor plan changed")
    tokens = sum(int(row["render_checks"]["qwen3"]["prefix_tokens"]) for row in [*training, *validation])
    raw_bytes = tokens * 36 * 2048 * 4
    storage = audit.get("storage_projection")
    if (tokens != 234058 or raw_bytes != 69026512896 or audit.get("source_prefix_tokens_total") != tokens
            or not isinstance(storage, Mapping) or storage.get("source_capture_raw_bytes") != raw_bytes
            or storage.get("new_tensor_files") != 641 or storage.get("new_tensor_raw_bytes") != 70110216512
            or storage.get("serialized_tensor_bytes_upper_bound") != 78465512596):
        raise FreezeError("source capacity changed")
    data: dict[str, Any] = {
        "schema": "qwen-granite-coverage-extension-cases/v1",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "training_cases": training,
        "validation_cases": validation,
        "training_ids": [row["id"] for row in training],
        "validation_ids": [row["id"] for row in validation],
        "training_order": order,
        "training_order_sha256": canonical(order),
        "wrong_source_ids": wrong,
        "wrong_source_evidence": wrong_evidence,
        "granite_prefix_quartile_matching": audit["granite_prefix_quartile_matching"],
        "source_prefix_tokens_total": tokens,
        "projected_source_capture_raw_bytes": raw_bytes,
        "storage_projection": storage,
        "operative_training_ids": [row["case_id"] for row in order],
        "dev_source_value_access_before_training_acceptance": False,
        "all_cases_new": True,
        "selection_reperformed": False,
        "selection_outcome_blind": True,
        "data_audit": audit_binding,
        "exposure_closure": closure_binding,
        "dependency_bindings": dependencies_binding,
        **FLAGS,
    }
    data["payload_sha256"] = canonical(data)
    exclusions = {
        "schema": "qwen-granite-coverage-extension-exclusions/v1",
        "article_sha256s": excluded_rows,
        "article_count": len(excluded_rows),
        "article_sha256s_digest": canonical(excluded_rows),
        "candidate_overlap_count": 0,
        "audit_exclusion_registry": registry_binding,
        "exposure_closure": closure_binding,
        **FLAGS,
    }
    construction = {
        "schema": "qwen-granite-coverage-extension-data-construction/v1",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "training_cases": 512,
        "validation_cases": 64,
        "training_per_bucket_quartile": 64,
        "validation_per_bucket_quartile": 8,
        "training_order_algorithm": "sha256('2026100303:training-order:'+case_id), then case_id",
        "dev_wrong_source_algorithm": "cyclic_next_within_bucket_in_frozen_candidate_order",
        "source_prefix_tokens_total": tokens,
        "projected_source_capture_raw_bytes": raw_bytes,
        "new_tensor_files_projected": 641,
        "new_tensor_raw_bytes_projected": 70110216512,
        "serialized_tensor_bytes_upper_bound": 78465512596,
        "operative_training_cases": 512,
        "dev_source_value_access_before_training_acceptance": False,
        "data_audit": audit_binding,
        "audit_dependencies": dependencies_binding,
        "audit_exclusion_registry": registry_binding,
        "exposure_closure": closure_binding,
        "selection_reperformed": False,
        "availability_only_input": True,
        **FLAGS,
    }
    readiness = {
        "schema": "qwen-granite-coverage-extension-data-readiness/v1",
        "verdict": "PASS_FROZEN_QWEN_GRANITE_COVERAGE_EXTENSION_DATA",
        "cases_sha256": canonical(data),
        "construction_sha256": canonical(construction),
        "exclusions_sha256": canonical(exclusions),
        "data_audit": audit_binding,
        "exposure_closure": closure_binding,
        "dependency_bindings": dependencies_binding,
        "training_cases": 512,
        "validation_cases": 64,
        "source_prefix_tokens_total": tokens,
        "projected_source_capture_raw_bytes": raw_bytes,
        "new_tensor_files_projected": 641,
        "new_tensor_raw_bytes_projected": 70110216512,
        "serialized_tensor_bytes_upper_bound": 78465512596,
        "remote_free_disk_required_bytes": 110677767316,
        "remote_storage_admission_pending": True,
        "launch_approved": False,
        **FLAGS,
    }
    return data, construction, exclusions, readiness


def write_once(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, default=AUDIT_ROOT / "candidate-selection-audit-v1.json")
    parser.add_argument("--registry", type=Path, default=AUDIT_ROOT / "exclusion-registry-v1.json")
    parser.add_argument("--dependencies", type=Path, default=AUDIT_ROOT / "dependency-bindings-v1.json")
    parser.add_argument("--exposure-closure", type=Path, default=AUDIT_ROOT / "exposure-closure-v1.json")
    parser.add_argument("--output-directory", type=Path, default=HERE / "data-v1")
    args = parser.parse_args(list(argv) if argv is not None else None)
    data, construction, exclusions, readiness = build(args.audit, args.registry, args.dependencies, args.exposure_closure)
    args.output_directory.mkdir(parents=True, exist_ok=False)
    for name, value in (("cases-v1.json", data), ("data-construction-v1.json", construction), ("exclusions-v1.json", exclusions), ("data-readiness-v1.json", readiness)):
        write_once(args.output_directory / name, value)
    print(json.dumps({"training": 512, "validation": 64, "launch_approved": False}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
