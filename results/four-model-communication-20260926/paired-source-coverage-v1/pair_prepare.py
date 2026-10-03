#!/usr/bin/env python3
"""Prepare the frozen TRAIN-only broader-coverage capture inventory."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
PILOT = RESULTS / "cuda-training-pilot-v1"
DIAGNOSTIC = RESULTS / "counterfactual-logit-diagnostic"
ROOT = RESULTS.parents[1]
DEFAULT_AUDIT = PILOT / "training-pair-geometry-v1.json"
DEFAULT_CASES = RESULTS / "data-scale-v1" / "train.json"
DEFAULT_OUTPUT = HERE / "prepared-pairs-v1.json"
DEFAULT_SELECTION_OUTPUT = HERE / "selection-v1.json"
DEFAULT_SCHEDULES_OUTPUT = HERE / "schedules-v1.json"
PREVIOUS_PREPARED = RESULTS / "paired-source-objective-v1" / "prepared-pairs-v3.json"
SCHEMA = "paired-source-coverage-prepared/v1"
SELECTION_SCHEMA = "paired-source-coverage-selection/v1"
SCHEDULES_SCHEMA = "paired-source-coverage-schedules/v1"
AUDIT_SCHEMA = "cuda-training-pilot-train-pair-geometry/v1"
CATEGORIES = ("comparison", "lookup", "prose", "relation")
VARIANTS = ("original", "counterfactual")
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"
EXPECTED_AUDIT_SHA256 = "bac7e09f28982c7462e92111143031fe2e7dc72e9be7ecbb3fa7a07c5c557350"
EXPECTED_PREVIOUS_PREPARED_SHA256 = "227203a8ade2e533e0ae2a1c2043cf94d77b94265824c6ce442966079f3e50eb"
EXPECTED_CATEGORY_COUNTS = {"comparison": 7, "lookup": 4, "prose": 7, "relation": 11}
EXPECTED_SCHEDULE_CATEGORY_COUNTS = {
    "comparison": 28,
    "lookup": 16,
    "prose": 28,
    "relation": 44,
}


class PreparationError(ValueError):
    """Raised when immutable preparation evidence is incomplete or changed."""


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise PreparationError(f"missing bound file: {resolved}")
    return {"path": str(resolved), "sha256": file_sha256(resolved), "bytes": resolved.stat().st_size}


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise PreparationError(f"cannot read {label}: {error}") from error
    if not isinstance(value, dict):
        raise PreparationError(f"{label} must be a JSON object")
    return value


def _check_internal_hash(value: dict[str, Any], field: str, label: str) -> None:
    saved = value.get(field)
    body = {key: item for key, item in value.items() if key != field}
    if saved != canonical_sha256(body):
        raise PreparationError(f"{label} internal hash mismatch")


def _geometry(model: Mapping[str, Any], *, layers: int, width: int) -> dict[str, Any]:
    required = {"prefix_ids", "suffix_ids", "empty_ids", "attention_mask", "token_positions"}
    if set(model) != required:
        raise PreparationError("geometry inventory keys changed")
    result: dict[str, Any] = {}
    for key in sorted(required):
        item = model[key]
        if (
            not isinstance(item, Mapping)
            or not isinstance(item.get("count"), int)
            or isinstance(item.get("count"), bool)
            or item["count"] <= 0
            or not isinstance(item.get("sha256"), str)
            or len(item["sha256"]) != 64
        ):
            raise PreparationError(f"invalid geometry item: {key}")
        result[key] = {"count": item["count"], "sha256": item["sha256"]}
    count = result["prefix_ids"]["count"]
    if result["attention_mask"]["count"] != count or result["token_positions"]["count"] != count:
        raise PreparationError("prefix/mask/position counts differ")
    result["content_shape"] = [layers, count, width]
    result["content_dtype"] = "float32"
    result["native_execution_dtype"] = "float16" if layers == 36 else "float32"
    result["geometry_sha256"] = canonical_sha256(result)
    return result


def _answer_boundary(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PreparationError("answer boundary is missing")
    count, digest = value.get("count"), value.get("sha256")
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise PreparationError("answer boundary count is invalid")
    if not isinstance(digest, str) or len(digest) != 64:
        raise PreparationError("answer boundary hash is invalid")
    if value.get("valid_after_context_variants") != list(VARIANTS) or value.get("valid_after_empty") is not True:
        raise PreparationError("answer boundary coverage changed")
    return {"count": count, "sha256": digest}


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PreparationError(f"cannot import bound module: {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def _load_tokenizers(audit: Mapping[str, Any]) -> dict[str, Any]:
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise PreparationError("transformers is required for offline token preparation") from error
    result: dict[str, Any] = {}
    tokenizers = audit.get("tokenizers")
    if not isinstance(tokenizers, Mapping):
        raise PreparationError("tokenizer audit is missing")
    for alias in ("qwen3", "phi3"):
        record = tokenizers.get(alias)
        if not isinstance(record, Mapping) or not isinstance(record.get("root"), str):
            raise PreparationError(f"tokenizer audit changed: {alias}")
        files = record.get("files")
        if not isinstance(files, list) or not files:
            raise PreparationError(f"tokenizer file inventory changed: {alias}")
        for item in files:
            if not isinstance(item, Mapping):
                raise PreparationError(f"tokenizer file record changed: {alias}")
            path = Path(str(item.get("path")))
            if (
                not path.is_file()
                or path.stat().st_size != item.get("bytes")
                or file_sha256(path) != item.get("sha256")
            ):
                raise PreparationError(f"tokenizer artifact changed: {alias}:{item.get('filename')}")
        result[alias] = AutoTokenizer.from_pretrained(
            record["root"],
            use_fast=True,
            trust_remote_code=False,
            local_files_only=True,
        )
    return result


def _bind_actual_rendering(
    geometry: dict[str, Any], rendered: Mapping[str, Any], label: str
) -> None:
    for rendered_key, geometry_key in (
        ("prefix_ids", "prefix_ids"),
        ("suffix_ids", "suffix_ids"),
        ("empty_ids", "empty_ids"),
    ):
        values = [int(value) for value in rendered[rendered_key]]
        if geometry[geometry_key] != {"count": len(values), "sha256": canonical_sha256(values)}:
            raise PreparationError(f"offline rendering differs from geometry audit: {label}.{geometry_key}")
    prefix_count = geometry["prefix_ids"]["count"]
    expected_derived = {
        "attention_mask": {
            "count": prefix_count,
            "sha256": canonical_sha256([1] * prefix_count),
        },
        "token_positions": {
            "count": prefix_count,
            "sha256": canonical_sha256(list(range(prefix_count))),
        },
    }
    if any(geometry[key] != value for key, value in expected_derived.items()):
        raise PreparationError(f"offline mask/position geometry differs: {label}")
    semantic = rendered.get("geometry")
    if not isinstance(semantic, Mapping):
        raise PreparationError(f"offline semantic geometry missing: {label}")
    geometry["semantic_coordinates_sha256"] = canonical_sha256(semantic)
    geometry["geometry_sha256"] = canonical_sha256(
        {key: value for key, value in geometry.items() if key != "geometry_sha256"}
    )


def _coverage_inventory(audit: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    candidates = audit.get("candidates")
    if not isinstance(candidates, list) or any(not isinstance(item, dict) for item in candidates):
        raise PreparationError("geometry candidate inventory changed")
    broad = [item for item in candidates if item.get("eligible") is True]
    broad.sort(key=lambda item: (CATEGORIES.index(item["category"]), item["case_id"]))
    broad_ids = [item["case_id"] for item in broad]
    if len(broad_ids) != 29 or len(set(broad_ids)) != 29:
        raise PreparationError("eligible coverage inventory must contain 29 distinct cases")
    if Counter(item["category"] for item in broad) != Counter(EXPECTED_CATEGORY_COUNTS):
        raise PreparationError("eligible category counts changed")

    previous = _read_object(PREVIOUS_PREPARED, "previous prepared pairs")
    if file_sha256(PREVIOUS_PREPARED) != EXPECTED_PREVIOUS_PREPARED_SHA256:
        raise PreparationError("previous prepared-pairs file changed")
    previous_body = {key: value for key, value in previous.items() if key != "prepared_sha256"}
    if previous.get("prepared_sha256") != canonical_sha256(previous_body):
        raise PreparationError("previous prepared-pairs internal hash mismatch")
    repetition_ids = previous.get("selection", {}).get("case_ids")
    if (
        not isinstance(repetition_ids, list)
        or len(repetition_ids) != 16
        or len(set(repetition_ids)) != 16
        or not set(repetition_ids).issubset(broad_ids)
    ):
        raise PreparationError("previous repetition subset changed")
    by_id = {item["case_id"]: item for item in broad}
    if Counter(by_id[case_id]["category"] for case_id in repetition_ids) != Counter(
        {name: 4 for name in CATEGORIES}
    ):
        raise PreparationError("repetition subset category counts changed")
    frozen_selected = {item["case_id"] for item in candidates if item.get("selected") is True}
    if frozen_selected != set(repetition_ids):
        raise PreparationError("geometry-audit selected subset differs from previous prepared pairs")
    return broad, repetition_ids


def _schedules(
    broad_ids: Sequence[str], repetition_ids: Sequence[str], category_by_id: Mapping[str, str]
) -> dict[str, Any]:
    broad = list(broad_ids) * 4
    repetition_by_category = {
        category: [case_id for case_id in repetition_ids if category_by_id[case_id] == category]
        for category in CATEGORIES
    }
    if any(len(values) != 4 for values in repetition_by_category.values()):
        raise PreparationError("repetition category inventory changed")
    counters = {category: 0 for category in CATEGORIES}
    repetition: list[str] = []
    category_sequence: list[str] = []
    for broad_id in broad:
        category = category_by_id[broad_id]
        values = repetition_by_category[category]
        repetition.append(values[counters[category] % len(values)])
        counters[category] += 1
        category_sequence.append(category)
    if len(broad) != 116 or len(repetition) != 116:
        raise PreparationError("coverage schedules must contain 116 updates")
    if Counter(category_sequence) != Counter(EXPECTED_SCHEDULE_CATEGORY_COUNTS):
        raise PreparationError("coverage schedule category counts changed")
    return {
        "broad": broad,
        "repetition": repetition,
        "broad_sha256": canonical_sha256(broad),
        "repetition_sha256": canonical_sha256(repetition),
        "category_sequence_sha256": canonical_sha256(category_sequence),
        "category_counts": dict(EXPECTED_SCHEDULE_CATEGORY_COUNTS),
    }


def _write_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def prepare_pairs(
    *,
    geometry_audit_path: Path,
    train_cases_path: Path,
    output_path: Path,
    selection_output_path: Path = DEFAULT_SELECTION_OUTPUT,
    schedules_output_path: Path = DEFAULT_SCHEDULES_OUTPUT,
) -> dict[str, Any]:
    destinations = (output_path, selection_output_path, schedules_output_path)
    if len({path.resolve() for path in destinations}) != len(destinations):
        raise PreparationError("preparation destinations must be distinct")
    if any(path.exists() for path in destinations):
        raise PreparationError("refusing to overwrite coverage preparation artifacts")
    audit = _read_object(geometry_audit_path, "geometry audit")
    if file_sha256(geometry_audit_path) != EXPECTED_AUDIT_SHA256:
        raise PreparationError("geometry-audit file changed")
    if audit.get("schema") != AUDIT_SCHEMA:
        raise PreparationError("geometry audit schema changed")
    _check_internal_hash(audit, "artifact_sha256", "geometry audit")
    if audit.get("training_outcomes_used") is not False or audit.get("development_cases_used") is not False:
        raise PreparationError("geometry audit is not outcome-free TRAIN evidence")
    if audit.get("future_capture_requirement", {}).get("same_fresh_cuda_qwen_runtime_required") is not True:
        raise PreparationError("geometry audit does not require matched CUDA recapture")

    try:
        cases_value = json.loads(train_cases_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise PreparationError(f"cannot read TRAIN cases: {error}") from error
    if not isinstance(cases_value, list):
        raise PreparationError("TRAIN cases must be a JSON array")
    cases = {case.get("id"): case for case in cases_value if isinstance(case, dict)}
    if len(cases) != len(cases_value):
        raise PreparationError("TRAIN case IDs are missing or duplicated")

    selected, repetition_ids = _coverage_inventory(audit)
    ids = [item["case_id"] for item in selected]
    category_by_id = {item["case_id"]: item["category"] for item in selected}
    schedules = _schedules(ids, repetition_ids, category_by_id)

    renderer_path = ROOT / "research/router/research/real_kv_transfer/mesh_rendering.py"
    renderer = _load_module("paired_source_bound_renderer", renderer_path)
    tokenizers = _load_tokenizers(audit)
    pairs: list[dict[str, Any]] = []
    for candidate in selected:
        case_id = candidate["case_id"]
        case = cases.get(case_id)
        if not isinstance(case, dict) or canonical_sha256(case) != candidate.get("case_sha256"):
            raise PreparationError(f"TRAIN case changed: {case_id}")
        if case.get("category") != candidate.get("category") or not isinstance(case.get("question"), str) or not case["question"]:
            raise PreparationError(f"TRAIN case semantics changed: {case_id}")
        if case.get("answer") == case.get("counterfactual_answer") or not case.get("answer") or not case.get("counterfactual_answer"):
            raise PreparationError(f"counterfactual gold is invalid: {case_id}")
        models = candidate.get("models")
        if not isinstance(models, Mapping):
            raise PreparationError(f"model geometry missing: {case_id}")
        variants: dict[str, Any] = {}
        for variant in VARIANTS:
            answer_key = "answer" if variant == "original" else "counterfactual_answer"
            boundary_key = "original_gold" if variant == "original" else "counterfactual_gold"
            source_geometry = _geometry(models["qwen3"][variant], layers=36, width=2048)
            target_geometry = _geometry(models["phi3"][variant], layers=32, width=6144)
            counterfactual = variant == "counterfactual"
            _bind_actual_rendering(
                source_geometry,
                renderer.render_case(tokenizers["qwen3"], case, counterfactual=counterfactual),
                f"{case_id}:{variant}:source",
            )
            _bind_actual_rendering(
                target_geometry,
                renderer.render_case(tokenizers["phi3"], case, counterfactual=counterfactual),
                f"{case_id}:{variant}:target",
            )
            variants[variant] = {
                "counterfactual": variant == "counterfactual",
                "answer": case[answer_key],
                "answer_sha256": canonical_sha256(case[answer_key]),
                "answer_boundary": _answer_boundary(candidate["target_answer_boundaries"][boundary_key]),
                "source_geometry": source_geometry,
                "target_geometry": target_geometry,
            }
        for side in ("source_geometry", "target_geometry"):
            left, right = variants["original"][side], variants["counterfactual"][side]
            for key in ("content_shape", "attention_mask", "token_positions", "suffix_ids", "empty_ids"):
                if left[key] != right[key]:
                    raise PreparationError(f"pair geometry differs for {case_id}: {side}.{key}")
            if left["prefix_ids"]["sha256"] == right["prefix_ids"]["sha256"]:
                raise PreparationError(f"pair prefix content did not change: {case_id}")
        pairs.append(
            {
                "case_id": case_id,
                "category": candidate["category"],
                "schedule_step": candidate["step"],
                "case_sha256": candidate["case_sha256"],
                "question": case["question"],
                "case": case,
                "variants": variants,
            }
        )

    dependency_paths = {
        "study_plan": HERE / "PLAN.md",
        "decision_contract": HERE / "development-decision-contract-v2.json",
        "geometry_audit": geometry_audit_path,
        "previous_prepared": PREVIOUS_PREPARED,
        "train_cases": train_cases_path,
        "renderer": renderer_path,
        "tokenizer_prepare": DIAGNOSTIC / "tokenizer_prepare.py",
        "frozen_source_stage": DIAGNOSTIC / "runtime_stages.py",
        "frozen_artifact_store": DIAGNOSTIC / "runtime_cache.py",
        "cuda_device": DIAGNOSTIC / "cuda-fp32-v1/cuda_device.py",
        "source_campaign": RESULTS / "mps-qwen-phi-train-multiquery-v1-memory4/execution-mesh_campaign.py",
        "pair_prepare": Path(__file__),
        "pair_capture": HERE / "pair_capture.py",
    }
    body = {
        "schema": SCHEMA,
        "scope": "outcome-free TRAIN-only matched-category broader-coverage preparation",
        "quality_certified": False,
        "promotion_allowed": False,
        "runtime": {
            "device": "cuda:0",
            "source_identity": SOURCE_IDENTITY,
            "target_identity": TARGET_IDENTITY,
            "source_execution_dtype": "float16",
            "persisted_content_dtype": "float32",
            "attention": "eager",
            "same_runtime_instance_required": True,
            "source_model_must_exit_before_target_model": True,
        },
        "selection": {
            "broad_case_ids": ids,
            "broad_case_ids_sha256": canonical_sha256(ids),
            "broad_case_count": 29,
            "repetition_case_ids": repetition_ids,
            "repetition_case_ids_sha256": canonical_sha256(repetition_ids),
            "repetition_case_count": 16,
            "category_counts": {
                "broad": dict(EXPECTED_CATEGORY_COUNTS),
                "repetition": {name: 4 for name in CATEGORIES},
            },
        },
        "schedules": schedules,
        "resource_bounds": {
            "raw_source_content_bytes": 8_977_121_280,
            "largest_source_tensor_bytes": 363_921_408,
            "source_prefix_tokens": {"minimum": 185, "maximum": 1234},
            "target_prefix_tokens": {"minimum": 202, "maximum": 1297},
            "maximum_target_teacher_tokens": 1340,
        },
        "bindings": {name: binding(path) for name, path in dependency_paths.items()},
        "pairs": pairs,
    }
    prepared = {**body, "prepared_sha256": canonical_sha256(body)}
    selection_body = {"schema": SELECTION_SCHEMA, **prepared["selection"]}
    selection_artifact = {
        **selection_body,
        "selection_sha256": canonical_sha256(selection_body),
    }
    # Complete all JSON serialization before publishing the first artifact.
    canonical_bytes(prepared)
    canonical_bytes(selection_artifact)
    schedules_body = {"schema": SCHEDULES_SCHEMA, **schedules}
    schedules_artifact = {
        **schedules_body,
        "schedules_sha256": canonical_sha256(schedules_body),
    }
    canonical_bytes(schedules_artifact)
    _write_exclusive(selection_output_path, selection_artifact)
    _write_exclusive(schedules_output_path, schedules_artifact)
    _write_exclusive(output_path, prepared)
    return prepared


def validate_prepared(
    path: Path,
    *,
    binding_overrides: Mapping[str, Path] | None = None,
    verify_bindings: bool = True,
) -> dict[str, Any]:
    value = _read_object(path, "prepared pairs")
    if value.get("schema") != SCHEMA:
        raise PreparationError("prepared-pairs schema changed")
    _check_internal_hash(value, "prepared_sha256", "prepared pairs")
    overrides = dict(binding_overrides or {})
    bindings = value.get("bindings")
    if not isinstance(bindings, dict) or set(overrides) - set(bindings):
        raise PreparationError("prepared binding inventory or overrides changed")
    for name, record in bindings.items():
        if not isinstance(record, dict) or set(record) != {"path", "sha256", "bytes"}:
            raise PreparationError(f"invalid prepared binding: {name}")
        if verify_bindings or name in overrides:
            candidate = Path(overrides.get(name, Path(record["path"]))).resolve()
            if not candidate.is_file() or candidate.stat().st_size != record["bytes"] or file_sha256(candidate) != record["sha256"]:
                raise PreparationError(f"prepared binding changed: {name}")
    selection = value.get("selection", {})
    pairs = value.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 29 or selection.get("broad_case_count") != 29:
        raise PreparationError("prepared pair counts changed")
    ids = [pair.get("case_id") for pair in pairs]
    if ids != selection.get("broad_case_ids") or canonical_sha256(ids) != selection.get("broad_case_ids_sha256"):
        raise PreparationError("prepared pair order changed")
    repetition = selection.get("repetition_case_ids")
    if not isinstance(repetition, list) or len(repetition) != 16 or not set(repetition).issubset(ids):
        raise PreparationError("prepared repetition subset changed")
    schedules = value.get("schedules")
    if not isinstance(schedules, dict):
        raise PreparationError("prepared schedules missing")
    rebuilt = _schedules(ids, repetition, {pair["case_id"]: pair["category"] for pair in pairs})
    if schedules != rebuilt:
        raise PreparationError("prepared schedules changed")
    return value


def _overrides(values: Sequence[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in result:
            raise PreparationError("bindings must be unique NAME=PATH values")
        result[name] = Path(path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry-audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--train-cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--selection-output", type=Path, default=DEFAULT_SELECTION_OUTPUT)
    parser.add_argument("--schedules-output", type=Path, default=DEFAULT_SCHEDULES_OUTPUT)
    parser.add_argument("--validate", type=Path)
    parser.add_argument("--binding", action="append", default=[])
    args = parser.parse_args()
    if args.validate is not None:
        validate_prepared(args.validate, binding_overrides=_overrides(args.binding))
        return
    if args.binding:
        raise PreparationError("--binding applies only to --validate")
    prepare_pairs(
        geometry_audit_path=args.geometry_audit,
        train_cases_path=args.train_cases,
        output_path=args.output,
        selection_output_path=args.selection_output,
        schedules_output_path=args.schedules_output,
    )


if __name__ == "__main__":
    main()
