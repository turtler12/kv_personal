#!/usr/bin/env python3
"""Prepare the fixed TRAIN-only original/counterfactual capture inventory."""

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
SCHEMA = "paired-source-objective-prepared-pairs/v1"
AUDIT_SCHEMA = "cuda-training-pilot-train-pair-geometry/v1"
CATEGORIES = ("comparison", "lookup", "prose", "relation")
VARIANTS = ("original", "counterfactual")
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"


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


def prepare_pairs(
    *, geometry_audit_path: Path, train_cases_path: Path, output_path: Path
) -> dict[str, Any]:
    if output_path.exists():
        raise PreparationError(f"refusing to overwrite prepared pairs: {output_path}")
    audit = _read_object(geometry_audit_path, "geometry audit")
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

    selected = [candidate for candidate in audit.get("candidates", []) if candidate.get("selected") is True]
    selected.sort(key=lambda item: (CATEGORIES.index(item["category"]), item["case_id"]))
    ids = [item["case_id"] for item in selected]
    if ids != audit.get("selected_case_ids") or canonical_sha256(ids) != audit.get("selected_case_ids_sha256"):
        raise PreparationError("selected case inventory changed")
    if len(ids) != 16 or Counter(item["category"] for item in selected) != Counter({name: 4 for name in CATEGORIES}):
        raise PreparationError("selection must contain four cases per factual category")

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
        "proposal": PILOT / "next-scientific-experiment-proposal-v3.md",
        "geometry_audit": geometry_audit_path,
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
        "scope": "outcome-free TRAIN-only matched CUDA source capture preparation",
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
            "case_count": 16,
            "variant_count": 2,
            "capture_count": 32,
            "categories": list(CATEGORIES),
            "per_category": 4,
            "case_ids": ids,
            "case_ids_sha256": canonical_sha256(ids),
        },
        "bindings": {name: binding(path) for name, path in dependency_paths.items()},
        "pairs": pairs,
    }
    prepared = {**body, "prepared_sha256": canonical_sha256(body)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as stream:
        json.dump(prepared, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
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
    if not isinstance(pairs, list) or len(pairs) != 16 or selection.get("capture_count") != 32:
        raise PreparationError("prepared pair counts changed")
    ids = [pair.get("case_id") for pair in pairs]
    if ids != selection.get("case_ids") or canonical_sha256(ids) != selection.get("case_ids_sha256"):
        raise PreparationError("prepared pair order changed")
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
    )


if __name__ == "__main__":
    main()
