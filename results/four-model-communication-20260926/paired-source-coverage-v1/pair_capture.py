#!/usr/bin/env python3
"""Dependency-injected CUDA Qwen capture stage for coverage pairs."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Mapping


VARIANTS = ("original", "counterfactual")
PREPARED_SCHEMA = "paired-source-coverage-prepared/v1"
MANIFEST_SCHEMA = "paired-source-coverage-capture-manifest/v1"
ARTIFACT_SCHEMA = "counterfactual-content-artifact/v2"
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
CaptureOne = Callable[..., dict[str, Any]]
CASE_COUNT = 29
CAPTURE_COUNT = 58
RAW_CONTENT_BYTES = 8_977_121_280
LARGEST_SOURCE_TENSOR_BYTES = 363_921_408


class CaptureError(ValueError):
    """Raised before invalid or ambiguous capture evidence is published."""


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


def _hash_ids(values: list[int]) -> str:
    return canonical_sha256([int(value) for value in values])


def _runtime_device(runtime: Any) -> str:
    value = getattr(runtime, "device", None)
    return str(value)


def _required_execution(execution: Mapping[str, Any], runtime: Any) -> dict[str, Any]:
    required = {
        "plan_sha256",
        "base_plan_sha256",
        "device",
        "source_dtype",
        "attention",
        "source_process_id",
        "source_identity",
        "model_artifacts_sha256",
    }
    if set(execution) != required:
        raise CaptureError("execution evidence fields changed")
    for key in ("plan_sha256", "base_plan_sha256", "model_artifacts_sha256"):
        value = execution[key]
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise CaptureError(f"invalid execution hash: {key}")
    if (
        execution["device"] != "cuda:0"
        or execution["source_dtype"] != "float16"
        or execution["attention"] != "eager"
        or execution["source_identity"] != SOURCE_IDENTITY
        or not isinstance(execution["source_process_id"], int)
        or isinstance(execution["source_process_id"], bool)
        or execution["source_process_id"] <= 1
    ):
        raise CaptureError("CUDA source execution contract changed")
    if getattr(runtime, "identity", None) != SOURCE_IDENTITY or _runtime_device(runtime) != "cuda:0":
        raise CaptureError("runtime is not the bound CUDA Qwen source")
    if getattr(runtime, "model_artifacts_sha256", None) != execution["model_artifacts_sha256"]:
        raise CaptureError("runtime model artifact identity changed")
    return dict(execution)


def _validate_rendered(rendered: Mapping[str, Any], expected: Mapping[str, Any], label: str) -> None:
    try:
        prefix = [int(value) for value in rendered["prefix_ids"]]
        suffix = [int(value) for value in rendered["suffix_ids"]]
        empty = [int(value) for value in rendered["empty_ids"]]
    except (KeyError, TypeError, ValueError) as error:
        raise CaptureError(f"invalid rendered token arrays: {label}") from error
    derived = {
        "prefix_ids": (len(prefix), _hash_ids(prefix)),
        "suffix_ids": (len(suffix), _hash_ids(suffix)),
        "empty_ids": (len(empty), _hash_ids(empty)),
        "attention_mask": (len(prefix), _hash_ids([1] * len(prefix))),
        "token_positions": (len(prefix), _hash_ids(list(range(len(prefix))))),
    }
    for key, (count, digest) in derived.items():
        record = expected.get(key)
        if not isinstance(record, Mapping) or record.get("count") != count or record.get("sha256") != digest:
            raise CaptureError(f"rendered geometry drift: {label}.{key}")
    semantic = rendered.get("geometry")
    if (
        not isinstance(semantic, Mapping)
        or expected.get("semantic_coordinates_sha256") != canonical_sha256(semantic)
    ):
        raise CaptureError(f"rendered semantic geometry drift: {label}")


def _artifact_record(record: Any, expected: Mapping[str, Any], metadata: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(record, dict) or record.get("schema") != ARTIFACT_SCHEMA:
        raise CaptureError("capture did not return the established artifact schema")
    if record.get("shape") != expected["content_shape"] or record.get("dtype") != "torch.float32":
        raise CaptureError("captured content shape or dtype changed")
    actual_metadata = record.get("metadata")
    if not isinstance(actual_metadata, dict):
        raise CaptureError("capture metadata is missing")
    trace = actual_metadata.get("source_forward_trace")
    if set(actual_metadata) != {*metadata, "source_forward_trace"} or any(
        actual_metadata.get(key) != value for key, value in metadata.items()
    ):
        raise CaptureError("capture metadata changed during publication")
    if not isinstance(trace, list) or len(trace) != 1 or not isinstance(trace[0], dict):
        raise CaptureError("capture source-forward trace is invalid")
    for key in ("path", "file_sha256", "content_sha256", "bytes", "serialized_bytes"):
        if key not in record:
            raise CaptureError(f"capture artifact is missing {key}")
    return record


def capture_pairs(
    *,
    prepared: Mapping[str, Any],
    output: Path,
    runtime: Any,
    target_tokenizer: Any,
    campaign: Any,
    renderer: Any,
    capture_one: CaptureOne,
    execution: Mapping[str, Any],
) -> dict[str, Any]:
    """Capture all 58 variants with one already-reviewed CUDA Qwen runtime.

    The caller owns host admission, the inherited lock, CUDA module loading,
    process lifecycle, and proving this source child exits before Phi loads.
    """

    if output.exists():
        raise CaptureError(f"refusing to reuse capture output: {output}")
    if prepared.get("schema") != PREPARED_SCHEMA:
        raise CaptureError("prepared-pairs schema changed")
    body = {key: value for key, value in prepared.items() if key != "prepared_sha256"}
    if prepared.get("prepared_sha256") != canonical_sha256(body):
        raise CaptureError("prepared-pairs internal hash mismatch")
    pairs = prepared.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != CASE_COUNT:
        raise CaptureError("prepared pair count changed")
    selection = prepared.get("selection")
    expected_ids = selection.get("broad_case_ids") if isinstance(selection, Mapping) else None
    if [pair.get("case_id") for pair in pairs] != expected_ids:
        raise CaptureError("prepared broad capture order changed")
    execution_record = _required_execution(execution, runtime)

    output.mkdir(parents=True)
    captures_root = output / "captures"
    captures_root.mkdir()
    captures: list[dict[str, Any]] = []
    for pair in pairs:
        case_id = pair.get("case_id")
        if not isinstance(case_id, str) or re.fullmatch(r"[A-Za-z0-9_-]+", case_id) is None:
            raise CaptureError("unsafe prepared case ID")
        case = pair.get("case")
        if not isinstance(case, dict) or pair.get("question") != case.get("question"):
            raise CaptureError(f"prepared question changed: {case_id}")
        case_root = captures_root / case_id
        case_root.mkdir()
        pair_committed_bytes = 0
        variants = pair.get("variants")
        if not isinstance(variants, dict) or set(variants) != set(VARIANTS):
            raise CaptureError(f"prepared variants changed: {case_id}")
        for variant in VARIANTS:
            variant_record = variants[variant]
            counterfactual = variant == "counterfactual"
            if variant_record.get("counterfactual") is not counterfactual:
                raise CaptureError(f"prepared variant flag changed: {case_id}:{variant}")
            source_rendered = renderer.render_case(runtime.tokenizer, case, counterfactual=counterfactual)
            target_rendered = renderer.render_case(target_tokenizer, case, counterfactual=counterfactual)
            source_geometry = variant_record["source_geometry"]
            target_geometry = variant_record["target_geometry"]
            _validate_rendered(source_rendered, source_geometry, f"{case_id}:{variant}:source")
            _validate_rendered(target_rendered, target_geometry, f"{case_id}:{variant}:target")
            semantic = {
                "source": source_rendered["geometry"],
                "target": target_rendered["geometry"],
            }
            metadata = {
                "case_id": case_id,
                "category": pair["category"],
                "variant": variant,
                "domain": "source",
                "model_identity": SOURCE_IDENTITY,
                "geometry_sha256": source_geometry["geometry_sha256"],
                "prepared_sha256": prepared["prepared_sha256"],
                "case_sha256": pair["case_sha256"],
                "question_sha256": canonical_sha256(pair["question"]),
                "source_geometry": source_geometry,
                "target_geometry": target_geometry,
                "semantic_geometry": semantic,
                "execution": execution_record,
                "derivation": {
                    "kind": "source_prefill",
                    "method": "source-prefill-content",
                    "prefix_ids_sha256": source_geometry["prefix_ids"]["sha256"],
                    "model_artifacts_sha256": execution_record["model_artifacts_sha256"],
                },
                "quality_certified": False,
            }
            expected = {
                "content_shape": source_geometry["content_shape"],
                "prefix_token_count": source_geometry["prefix_ids"]["count"],
            }
            record = capture_one(
                runtime,
                source_rendered,
                expected,
                case_root / f"{variant}.pt",
                metadata,
                campaign,
                committed_bytes=pair_committed_bytes,
            )
            record = _artifact_record(record, source_geometry, metadata)
            pair_committed_bytes = int(record.get("committed_bytes", pair_committed_bytes))
            captures.append(
                {
                    "case_id": case_id,
                    "category": pair["category"],
                    "variant": variant,
                    "artifact": record,
                    "source_geometry": source_geometry,
                    "target_geometry": target_geometry,
                    "answer": variant_record["answer"],
                    "answer_boundary": variant_record["answer_boundary"],
                }
            )

    manifest_body = {
        "schema": MANIFEST_SCHEMA,
        "quality_certified": False,
        "promotion_allowed": False,
        "prepared_sha256": prepared["prepared_sha256"],
        "broad_case_ids_sha256": prepared["selection"]["broad_case_ids_sha256"],
        "execution": execution_record,
        "case_count": CASE_COUNT,
        "capture_count": CAPTURE_COUNT,
        "artifact_schema": ARTIFACT_SCHEMA,
        "artifact_layout": "float32 [source_layer, source_token, key_then_value_width]",
        "native_source_execution_dtype": "float16",
        "raw_content_bytes": sum(int(row["artifact"]["bytes"]) for row in captures),
        "serialized_tensor_bytes": sum(
            int(row["artifact"]["serialized_bytes"]) for row in captures
        ),
        "captures": captures,
    }
    if manifest_body["raw_content_bytes"] != RAW_CONTENT_BYTES:
        raise CaptureError("captured raw source byte bound changed")
    if max(int(row["artifact"]["bytes"]) for row in captures) != LARGEST_SOURCE_TENSOR_BYTES:
        raise CaptureError("largest captured source tensor bound changed")
    manifest = {**manifest_body, "manifest_sha256": canonical_sha256(manifest_body)}
    manifest_path = output / "capture-manifest.json"
    with manifest_path.open("x") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return manifest


def validate_capture_manifest(
    path: Path,
    *,
    prepared: Mapping[str, Any],
    verify_artifact: Callable[[str, dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise CaptureError(f"cannot read capture manifest: {error}") from error
    if not isinstance(value, dict) or value.get("schema") != MANIFEST_SCHEMA:
        raise CaptureError("capture manifest schema changed")
    body = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if value.get("manifest_sha256") != canonical_sha256(body):
        raise CaptureError("capture manifest internal hash mismatch")
    if value.get("prepared_sha256") != prepared.get("prepared_sha256"):
        raise CaptureError("capture manifest prepared binding changed")
    captures = value.get("captures")
    if not isinstance(captures, list) or len(captures) != CAPTURE_COUNT:
        raise CaptureError("capture manifest inventory changed")
    expected = [
        (pair["case_id"], variant)
        for pair in prepared["pairs"]
        for variant in VARIANTS
    ]
    actual = [(row.get("case_id"), row.get("variant")) for row in captures]
    if actual != expected or len(set(actual)) != CAPTURE_COUNT:
        raise CaptureError("capture manifest order or uniqueness changed")
    if value.get("case_count") != CASE_COUNT or value.get("capture_count") != CAPTURE_COUNT:
        raise CaptureError("capture manifest counts changed")
    if value.get("raw_content_bytes") != RAW_CONTENT_BYTES:
        raise CaptureError("capture manifest raw byte bound changed")
    if verify_artifact is not None:
        for row in captures:
            artifact = row.get("artifact")
            if not isinstance(artifact, dict):
                raise CaptureError("capture artifact record missing")
            verify_artifact(str(artifact.get("path")), artifact)
    return value


__all__ = ["CaptureError", "capture_pairs", "validate_capture_manifest"]
