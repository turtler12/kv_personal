#!/usr/bin/env python3
"""Scientific execution for the bounded native/mapped K/V hybrid probe."""

from __future__ import annotations

from contextlib import contextmanager
import copy
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Iterator, Mapping, Sequence

import torch


SCHEMA = "kv-hybrid-measurement/v1"
SUMMARY_SCHEMA = "kv-hybrid-science-result/v1"
CATEGORY_ORDER = ("comparison", "lookup", "prose", "relation")
BASELINE_ARMS = ("split_native", "mapped", "source_zero")
HYBRID_ARMS = (
    "oracle_native_k_mapped_v",
    "oracle_mapped_k_native_v",
)
TEACHER_LOGP_TOLERANCE = 0.01
PREFERENCE_D_TOLERANCE = 0.02


class HybridScienceError(ValueError):
    """Fail-closed scientific or provenance contract violation."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_new(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(dict(value), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    _fsync_directory(path.parent)


def _append(path: Path, value: Mapping[str, Any]) -> None:
    created = not path.exists()
    with path.open("a") as stream:
        stream.write(json.dumps(dict(value), sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    if created:
        _fsync_directory(path.parent)


def select_cases(selection: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Select the lexicographically first two IDs in each fixed category."""

    cases = selection.get("cases")
    if not isinstance(cases, list):
        raise HybridScienceError("selection cases must be an array")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for category in CATEGORY_ORDER:
        candidates = []
        for item in cases:
            if not isinstance(item, dict) or item.get("category") != category:
                continue
            case_id = item.get("id")
            if not isinstance(case_id, str) or not case_id:
                raise HybridScienceError("selection case ID is invalid")
            candidates.append(item)
        candidates.sort(key=lambda item: str(item["id"]))
        if len(candidates) < 2:
            raise HybridScienceError(f"selection lacks two {category} cases")
        for item in candidates[:2]:
            case_id = str(item["id"])
            if case_id in seen:
                raise HybridScienceError("selection case IDs are not unique")
            seen.add(case_id)
            result.append(copy.deepcopy(item))
    if len(result) != 8:
        raise HybridScienceError("hybrid selection must contain exactly eight cases")
    return result


def _validate_hybrid_provenance(value: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "case_id",
        "variant",
        "kind",
        "arm",
        "target_identity",
        "geometry_sha256",
        "prefix_ids_sha256",
        "components",
    }
    if set(value) != required or value.get("kind") != "oracle_hybrid":
        raise HybridScienceError("hybrid cache provenance inventory is invalid")
    if value.get("variant") not in {"original", "counterfactual"}:
        raise HybridScienceError("hybrid cache variant is invalid")
    if value.get("arm") not in HYBRID_ARMS:
        raise HybridScienceError("hybrid cache arm is invalid")
    if not isinstance(value.get("case_id"), str) or not value["case_id"]:
        raise HybridScienceError("hybrid cache case ID is invalid")
    for key in ("target_identity", "geometry_sha256", "prefix_ids_sha256"):
        if not isinstance(value.get(key), str) or not value[key]:
            raise HybridScienceError(f"hybrid cache {key} is invalid")
    components = value.get("components")
    if not isinstance(components, dict) or set(components) != {"key_parent", "value_parent"}:
        raise HybridScienceError("hybrid cache components are invalid")
    expected_kinds = {
        "oracle_native_k_mapped_v": ("split_native", "mapped"),
        "oracle_mapped_k_native_v": ("mapped", "split_native"),
    }[str(value["arm"])]
    for name, expected_kind in zip(("key_parent", "value_parent"), expected_kinds, strict=True):
        parent = components[name]
        if not isinstance(parent, dict) or set(parent) != {
            "kind", "artifact_sha256", "prefix_sha256", "component_sha256"
        }:
            raise HybridScienceError(f"hybrid {name} inventory is invalid")
        if parent["kind"] != expected_kind or any(
            not isinstance(parent[field], str) or not parent[field]
            for field in ("artifact_sha256", "prefix_sha256", "component_sha256")
        ):
            raise HybridScienceError(f"hybrid {name} provenance is invalid")
    return json.loads(json.dumps(value, sort_keys=True))


def hybrid_cache_artifact_class(cache_tools: Any) -> type:
    """Return an FP32 artifact subclass with an honest oracle provenance schema."""

    base = cache_tools.CacheArtifact

    class HybridCacheArtifact(base):  # type: ignore[misc, valid-type]
        def __init__(
            self,
            pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
            *,
            provenance: dict[str, Any],
            artifact_id: str | None = None,
            resident_limit: int | None = None,
        ) -> None:
            if not pairs:
                raise HybridScienceError("hybrid cache needs at least one K/V layer")
            limit = cache_tools.RESIDENT_COPY_LIMIT if resident_limit is None else resident_limit
            total_bytes = 0
            prefix_length: int | None = None
            validated: list[tuple[torch.Tensor, torch.Tensor]] = []
            for index, pair in enumerate(pairs):
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise HybridScienceError(f"hybrid layer {index} is not a K/V pair")
                key, value = pair
                if key.dtype != torch.float32 or value.dtype != torch.float32:
                    raise HybridScienceError("hybrid K/V tensors must be float32")
                if key.ndim != 4 or key.shape != value.shape:
                    raise HybridScienceError("hybrid K/V tensors must share rank-four shape")
                if key.shape[-2] <= 0:
                    raise HybridScienceError("hybrid cache prefix is empty")
                if prefix_length is None:
                    prefix_length = int(key.shape[-2])
                elif int(key.shape[-2]) != prefix_length:
                    raise HybridScienceError("hybrid layers disagree on prefix length")
                cache_tools._validate_finite(key, f"hybrid layer {index} key")
                cache_tools._validate_finite(value, f"hybrid layer {index} value")
                total_bytes += (key.numel() + value.numel()) * key.element_size()
                validated.append((key, value))
            cache_tools.check_resident_budget(total_bytes * 2, limit=limit)
            self._pairs = tuple(
                (cache_tools._cpu_clone(key), cache_tools._cpu_clone(value))
                for key, value in validated
            )
            self._resident_limit = limit
            self._bytes = total_bytes
            self._prefix_length = int(prefix_length or 0)
            self._artifact_id = artifact_id or f"hybrid-{os.urandom(16).hex()}"
            if not self._artifact_id:
                raise HybridScienceError("hybrid artifact ID is empty")
            self._prefix_sha256 = cache_tools._pairs_digest(self._pairs)
            self._provenance = _validate_hybrid_provenance(provenance)
            body = {
                "artifact_id": self._artifact_id,
                "prefix_sha256": self._prefix_sha256,
                "layer_count": len(self._pairs),
                "prefix_length": self._prefix_length,
                "bytes": self._bytes,
                "dtype": "torch.float32",
                "shapes": [list(key.shape) for key, _ in self._pairs],
                "provenance": self._provenance,
            }
            self._artifact_sha256 = hashlib.sha256(_canonical_bytes(body)).hexdigest()

        @property
        def descriptor(self) -> dict[str, Any]:
            return {
                "artifact_id": self._artifact_id,
                "artifact_sha256": self._artifact_sha256,
                "prefix_sha256": self._prefix_sha256,
                "prefix_length": self._prefix_length,
                "layer_count": len(self._pairs),
                "bytes": self._bytes,
                "dtype": "torch.float32",
                "shapes": [list(key.shape) for key, _ in self._pairs],
                "provenance": self.provenance,
            }

    HybridCacheArtifact.__name__ = "HybridCacheArtifact"
    return HybridCacheArtifact


def _component_digest(tensors: Sequence[torch.Tensor], cache_tools: Any) -> str:
    records = [
        {
            "layer": index,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "sha256": cache_tools.tensor_digest(tensor),
        }
        for index, tensor in enumerate(tensors)
    ]
    return hashlib.sha256(_canonical_bytes(records)).hexdigest()


def _save_component(
    path: Path,
    tensors: Sequence[torch.Tensor],
    *,
    component: str,
    parent: Mapping[str, Any],
    kind: str,
    cache_tools: Any,
    committed_bytes: int,
) -> dict[str, Any]:
    if path.exists() or not tensors or component not in {"key", "value"}:
        raise HybridScienceError("component spool destination or inventory is invalid")
    canonical = tuple(tensor.detach().to(device="cpu").contiguous() for tensor in tensors)
    if any(tensor.dtype != torch.float32 or tensor.ndim != 4 for tensor in canonical):
        raise HybridScienceError("component spool requires FP32 rank-four tensors")
    component_sha256 = _component_digest(canonical, cache_tools)
    metadata = {
        "component": component,
        "kind": kind,
        "artifact_sha256": parent["artifact_sha256"],
        "prefix_sha256": parent["prefix_sha256"],
        "component_sha256": component_sha256,
    }
    predicted = sum(t.numel() * t.element_size() for t in canonical) + int(
        cache_tools.SERIALIZATION_OVERHEAD_BYTES
    )
    cache_tools.check_spool_budget(committed_bytes, predicted)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("xb") as stream:
            torch.save({"tensors": canonical, "metadata": metadata}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        serialized = temporary.stat().st_size
        cache_tools.check_spool_budget(committed_bytes, serialized)
        temporary.replace(path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(path.resolve()),
        "file_sha256": _file_sha256(path),
        "serialized_bytes": serialized,
        "committed_bytes": committed_bytes + serialized,
        "metadata": metadata,
        "layer_count": len(canonical),
        "shapes": [list(tensor.shape) for tensor in canonical],
        "dtype": "torch.float32",
    }


def _load_component(record: Mapping[str, Any], cache_tools: Any) -> tuple[torch.Tensor, ...]:
    path = Path(str(record["path"]))
    if not path.is_file() or _file_sha256(path) != record.get("file_sha256"):
        raise HybridScienceError("component spool file is missing or changed")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("metadata") != record.get("metadata"):
        raise HybridScienceError("component spool metadata changed")
    tensors = payload.get("tensors")
    if not isinstance(tensors, tuple) or not tensors:
        raise HybridScienceError("component spool tensors are invalid")
    if (
        len(tensors) != record.get("layer_count")
        or [list(tensor.shape) for tensor in tensors] != record.get("shapes")
        or any(tensor.dtype != torch.float32 or tensor.ndim != 4 for tensor in tensors)
        or _component_digest(tensors, cache_tools)
        != record["metadata"]["component_sha256"]
    ):
        raise HybridScienceError("component spool tensor evidence changed")
    return tuple(tensors)


def _spool_artifact(
    artifact: Any,
    root: Path,
    label: str,
    kind: str,
    cache_tools: Any,
    committed_bytes: int,
) -> tuple[dict[str, Any], int]:
    descriptor = dict(artifact.descriptor)
    fresh_id, cache = artifact.new_cache(device="cpu")
    if not isinstance(fresh_id, str) or not fresh_id:
        raise HybridScienceError("component parent produced no fresh cache ID")
    artifact.verify_instance_prefix(cache)
    pairs = tuple(cache.to_legacy_cache())
    keys = tuple(pair[0] for pair in pairs)
    values = tuple(pair[1] for pair in pairs)
    key_record = _save_component(
        root / f"{label}-keys.pt", keys, component="key", parent=descriptor,
        kind=kind, cache_tools=cache_tools, committed_bytes=committed_bytes,
    )
    value_record = _save_component(
        root / f"{label}-values.pt", values, component="value", parent=descriptor,
        kind=kind, cache_tools=cache_tools, committed_bytes=key_record["committed_bytes"],
    )
    del keys, values, pairs, cache
    return {
        "kind": kind,
        "parent": {
            key: descriptor[key]
            for key in ("artifact_id", "artifact_sha256", "prefix_sha256", "prefix_length", "bytes")
        },
        "key": key_record,
        "value": value_record,
    }, int(value_record["committed_bytes"])


def _parent_component(record: Mapping[str, Any], component: str) -> dict[str, str]:
    item = record[component]
    parent = record["parent"]
    return {
        "kind": str(record["kind"]),
        "artifact_sha256": str(parent["artifact_sha256"]),
        "prefix_sha256": str(parent["prefix_sha256"]),
        "component_sha256": str(item["metadata"]["component_sha256"]),
    }


def _make_hybrid_artifact(
    *,
    arm: str,
    native: Mapping[str, Any],
    mapped: Mapping[str, Any],
    token_case: Mapping[str, Any],
    variant: str,
    runtime: Any,
    cache_tools: Any,
) -> tuple[Any, dict[str, Any]]:
    if arm == "oracle_native_k_mapped_v":
        key_record, value_record = native, mapped
    elif arm == "oracle_mapped_k_native_v":
        key_record, value_record = mapped, native
    else:
        raise HybridScienceError("unknown hybrid arm")
    keys = _load_component(key_record["key"], cache_tools)
    values = _load_component(value_record["value"], cache_tools)
    if len(keys) != len(values) or any(k.shape != v.shape for k, v in zip(keys, values, strict=True)):
        raise HybridScienceError("hybrid parent K/V geometries differ")
    pairs = tuple(zip(keys, values, strict=True))
    total_bytes = sum((key.numel() + value.numel()) * key.element_size() for key, value in pairs)
    cache_tools.check_resident_budget(3 * total_bytes)
    components = {
        "key_parent": _parent_component(key_record, "key"),
        "value_parent": _parent_component(value_record, "value"),
    }
    target = token_case["geometry"][variant]["target"]
    provenance = {
        "case_id": token_case["case_id"],
        "variant": variant,
        "kind": "oracle_hybrid",
        "arm": arm,
        "target_identity": runtime.identity,
        "geometry_sha256": target["geometry_sha256"],
        "prefix_ids_sha256": target["prefix_ids_sha256"],
        "components": components,
    }
    artifact_type = hybrid_cache_artifact_class(cache_tools)
    artifact = artifact_type(
        pairs,
        artifact_id=f"{token_case['case_id']}:{variant}:{arm}",
        provenance=provenance,
    )
    del pairs, keys, values
    return artifact, components


def _preference_d(row: Mapping[str, Any]) -> float:
    teachers = row["teacher_scores"]
    return float(teachers["original"]["mean_logp"]) - float(
        teachers["counterfactual"]["mean_logp"]
    )


def validate_baseline_replay(
    observed: Mapping[str, Any], expected: Mapping[str, Any]
) -> dict[str, float]:
    """Require a new baseline execution to replay the completed CUDA-v4 row."""

    identity = ("case_id", "category", "variant", "arm")
    if any(observed.get(key) != expected.get(key) for key in identity):
        raise HybridScienceError("baseline replay identity differs")
    maximum = 0.0
    for teacher in ("original", "counterfactual"):
        actual_score = observed["teacher_scores"][teacher]
        old_score = expected["teacher_scores"][teacher]
        if actual_score.get("ids") != old_score.get("ids"):
            raise HybridScienceError("baseline replay teacher IDs differ")
        actual_logps = actual_score.get("token_logps")
        old_logps = old_score.get("token_logps")
        if not isinstance(actual_logps, list) or not isinstance(old_logps, list) or len(actual_logps) != len(old_logps):
            raise HybridScienceError("baseline replay teacher logp shape differs")
        for actual, old in zip(actual_logps, old_logps, strict=True):
            difference = abs(float(actual) - float(old))
            if not math.isfinite(difference):
                raise HybridScienceError("baseline replay teacher logp is nonfinite")
            maximum = max(maximum, difference)
    preference_delta = abs(_preference_d(observed) - _preference_d(expected))
    if maximum > TEACHER_LOGP_TOLERANCE or preference_delta > PREFERENCE_D_TOLERANCE:
        raise HybridScienceError("baseline replay teacher tolerance failed")
    for key in ("content_ids", "actual_stop_token_id", "recorded_exact", "recorded_eos"):
        if observed["generation"].get(key) != expected["generation"].get(key):
            raise HybridScienceError(f"baseline replay generation differs: {key}")
    return {"teacher_logp_max_abs": maximum, "preference_d_abs": preference_delta}


def _expected_rows(path: Path, selected_ids: set[str]) -> dict[tuple[str, str, str], dict[str, Any]]:
    result: dict[tuple[str, str, str], dict[str, Any]] = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("case_id") not in selected_ids or row.get("arm") not in BASELINE_ARMS:
                continue
            key = (str(row["case_id"]), str(row["variant"]), str(row["arm"]))
            if key in result:
                raise HybridScienceError("historical baseline rows contain duplicates")
            result[key] = row
    expected = len(selected_ids) * 2 * len(BASELINE_ARMS)
    if len(result) != expected:
        raise HybridScienceError("historical baseline inventory is incomplete")
    return result


def _hybrid_row(
    runtime: Any,
    measurements: Any,
    token_case: Mapping[str, Any],
    variant: str,
    arm: str,
    artifact: Any,
    components: Mapping[str, Any],
    native_prefill_trace: Mapping[str, Any],
    runtime_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    geometry = token_case["geometry"][variant]
    native_component = (
        components["key_parent"]
        if arm == "oracle_native_k_mapped_v"
        else components["value_parent"]
    )
    produced = native_prefill_trace.get("produced_artifact")
    if not isinstance(produced, Mapping) or any(
        produced.get(key) != native_component.get(key)
        for key in ("artifact_sha256", "prefix_sha256")
    ):
        raise HybridScienceError("native prefill artifact differs from hybrid native parent")
    prefix_ids = geometry["target"]["prefix_ids"]
    suffix = token_case["suffix"]
    teacher_scores: dict[str, Any] = {}
    executions: dict[str, Any] = {}
    for teacher in ("original", "counterfactual"):
        score, execution = measurements._teacher_score(
            runtime,
            arm=arm,
            prefix_ids=prefix_ids,
            suffix_ids=suffix["ids"],
            content_ids=token_case["gold"][teacher]["content_ids"],
            cache_artifact=artifact,
        )
        teacher_scores[teacher] = score
        executions[f"teacher-{teacher}"] = execution
    generation, execution = measurements._greedy_generation(
        runtime,
        arm=arm,
        prefix_ids=prefix_ids,
        suffix_ids=suffix["ids"],
        expected_content=token_case["gold"][variant]["content_ids"],
        cache_artifact=artifact,
    )
    executions["generation"] = execution
    descriptor = dict(artifact.descriptor)
    if descriptor.get("provenance", {}).get("components") != components:
        raise HybridScienceError("hybrid descriptor does not commit its components")
    return {
        "schema": SCHEMA,
        "inventory": "oracle",
        "case_id": token_case["case_id"],
        "category": token_case["category"],
        "variant": variant,
        "arm": arm,
        "teacher_scores": teacher_scores,
        "generation": generation,
        "executions": executions,
        "suffix": dict(suffix),
        "geometry": geometry,
        "runtime_provenance": dict(runtime_provenance),
        "row_cache_artifact": descriptor,
        "component_provenance": copy.deepcopy(components),
        "native_prefill_trace": dict(native_prefill_trace),
        "uses_native_target_cache": True,
        "source_only": False,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_allowed": False,
    }


def _source_manifest(source_run: Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source_run, Mapping):
        if isinstance(source_run.get("cases"), dict):
            return copy.deepcopy(dict(source_run))
        path_value = source_run.get("manifest")
        if isinstance(path_value, str):
            return json.loads(Path(path_value).read_text())
        raise HybridScienceError("source run mapping lacks a manifest")
    root = Path(source_run)
    candidates = (
        root if root.is_file() else root / "source/sources/manifest.json",
        root / "sources/manifest.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return json.loads(candidate.read_text())
    raise HybridScienceError("source capture manifest is missing")


@contextmanager
def _scoped_runtime(
    base_plan: dict[str, Any],
    core: dict[str, Any],
    output: Path,
    device_module: Any,
    source_identity: str,
    target_identity: str,
) -> Iterator[tuple[Any, Any, Any, Any, Any]]:
    stages = importlib.import_module("runtime_stages")
    measurements = importlib.import_module("runtime_measure")
    cache_tools = importlib.import_module("runtime_cache")
    original_cache_class = cache_tools.CacheArtifact
    fp32_class = device_module.float32_cache_artifact_class(cache_tools)
    setattr(cache_tools, "CacheArtifact", fp32_class)
    runtime = None
    adapter = None
    try:
        runtime = device_module.build_runtime(base_plan, core, output, "recipient")
        with device_module.wrap_adapter_loader(base_plan, core["mesh_campaign"], output):
            adapter, saved = core["mesh_campaign"].load_adapter(
                Path(base_plan["checkpoint_path"]),
                base_plan["device"],
                source_identity=source_identity,
                target_identity=target_identity,
            )
        if saved.get("step") != 4608 or saved.get("quality_certified") is not False:
            raise HybridScienceError("probe requires failed step-04608 adapter")
        adapter.eval().requires_grad_(False)
        yield runtime, adapter, stages, measurements, cache_tools
    finally:
        setattr(cache_tools, "CacheArtifact", original_cache_class)
        if adapter is not None:
            del adapter
        if runtime is not None:
            handles = getattr(runtime, "_cuda_domain_handles", ())
            for handle in handles:
                handle.remove()
            del runtime
        gc.collect()


def run_probe(
    output: Path,
    base_plan: dict[str, Any],
    core: dict[str, Any],
    bundle: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
    source_run: Path | Mapping[str, Any],
    expected_rows_path: Path,
    device_module: Any,
) -> dict[str, Any]:
    """Run 80 physical rows while keeping each completed case independently bounded."""

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / "raw-rows.jsonl"
    if raw_path.exists():
        raise FileExistsError(raw_path)
    _, selection, tokenization = bundle
    selected = select_cases(selection)
    selected_ids = {str(item["id"]) for item in selected}
    token_cases = {str(item["case_id"]): item for item in tokenization["cases"]}
    if not selected_ids.issubset(token_cases):
        raise HybridScienceError("selected tokenization cases are missing")
    source_manifest = _source_manifest(source_run)
    source_cases = source_manifest.get("cases")
    if not isinstance(source_cases, dict) or not selected_ids.issubset(source_cases):
        raise HybridScienceError("selected source captures are missing")
    historical = _expected_rows(Path(expected_rows_path), selected_ids)
    spool_root = output / "active-case-spool"
    evidence_root = output / "case-evidence"
    spool_root.mkdir(exist_ok=False)
    evidence_root.mkdir(exist_ok=False)
    total_rows = 0
    replay_max = 0.0
    replay_d_max = 0.0
    case_evidence_files: list[dict[str, Any]] = []
    with _scoped_runtime(
        base_plan,
        core,
        output,
        device_module,
        str(tokenization["runtime"]["source_identity"]),
        str(tokenization["runtime"]["target_identity"]),
    ) as (
        runtime, adapter, stages, measurements, cache_tools,
    ):
        for selected_case in selected:
            case_id = str(selected_case["id"])
            token_case = token_cases[case_id]
            stages.require_disk(output, base_plan)
            case_spool = spool_root / case_id
            case_spool.mkdir(exist_ok=False)
            records = stages._map_case(
                case_spool, source_cases[case_id], token_case, runtime, adapter, core, base_plan
            )
            committed = max(int(record["committed_bytes"]) for record in records.values())
            norms = {
                "source": cache_tools.norm_block(
                    source_cases[case_id]["original"]["path"],
                    source_cases[case_id]["counterfactual"]["path"],
                    "source",
                ),
                "mapped": cache_tools.norm_block(
                    records["original:mapped"]["path"],
                    records["counterfactual:mapped"]["path"],
                    "mapped",
                ),
                "zero": cache_tools.norm_block(
                    records["original:source_zero"]["path"],
                    records["counterfactual:source_zero"]["path"],
                    "zero",
                ),
            }
            case_rows: list[dict[str, Any]] = []
            component_evidence: dict[str, Any] = {}
            for variant in ("original", "counterfactual"):
                target = token_case["geometry"][variant]["target"]
                native_artifact, native_prefill = measurements.capture_native(
                    runtime,
                    target["prefix_ids"],
                    artifact_id=f"{case_id}:{variant}:split_native",
                    case_id=case_id,
                    variant=variant,
                    geometry_sha256=target["geometry_sha256"],
                )
                split_row = measurements.measure_row(
                    runtime, token_case, "split_native", variant,
                    cache_artifact=native_artifact,
                    native_prefill_trace=native_prefill,
                    perturbation_norms=norms,
                )
                replay = validate_baseline_replay(
                    split_row, historical[(case_id, variant, "split_native")]
                )
                replay_max = max(replay_max, replay["teacher_logp_max_abs"])
                replay_d_max = max(replay_d_max, replay["preference_d_abs"])
                _append(raw_path, split_row)
                case_rows.append(split_row)
                native_spool, committed = _spool_artifact(
                    native_artifact, case_spool, f"{variant}-native", "split_native",
                    cache_tools, committed,
                )
                del native_artifact
                runtime.cleanup_callback()

                mapped_record = records[f"{variant}:mapped"]
                mapped_artifact, _ = stages._artifact_from_content(
                    mapped_record,
                    runtime,
                    core["mesh_architectures"],
                    f"{case_id}:{variant}:mapped",
                    token_case,
                    variant,
                )
                mapped_row = measurements.measure_row(
                    runtime, token_case, "mapped", variant,
                    cache_artifact=mapped_artifact, perturbation_norms=norms,
                )
                replay = validate_baseline_replay(
                    mapped_row, historical[(case_id, variant, "mapped")]
                )
                replay_max = max(replay_max, replay["teacher_logp_max_abs"])
                replay_d_max = max(replay_d_max, replay["preference_d_abs"])
                _append(raw_path, mapped_row)
                case_rows.append(mapped_row)
                mapped_spool, committed = _spool_artifact(
                    mapped_artifact, case_spool, f"{variant}-mapped", "mapped",
                    cache_tools, committed,
                )
                del mapped_artifact
                runtime.cleanup_callback()

                zero_record = records[f"{variant}:source_zero"]
                zero_artifact, _ = stages._artifact_from_content(
                    zero_record,
                    runtime,
                    core["mesh_architectures"],
                    f"{case_id}:{variant}:source_zero",
                    token_case,
                    variant,
                )
                zero_row = measurements.measure_row(
                    runtime, token_case, "source_zero", variant,
                    cache_artifact=zero_artifact,
                    perturbation_norms=norms,
                    intervention=zero_record["metadata"]["intervention"],
                )
                replay = validate_baseline_replay(
                    zero_row, historical[(case_id, variant, "source_zero")]
                )
                replay_max = max(replay_max, replay["teacher_logp_max_abs"])
                replay_d_max = max(replay_d_max, replay["preference_d_abs"])
                _append(raw_path, zero_row)
                case_rows.append(zero_row)
                del zero_artifact
                runtime.cleanup_callback()

                for arm in HYBRID_ARMS:
                    artifact, components = _make_hybrid_artifact(
                        arm=arm,
                        native=native_spool,
                        mapped=mapped_spool,
                        token_case=token_case,
                        variant=variant,
                        runtime=runtime,
                        cache_tools=cache_tools,
                    )
                    hybrid = _hybrid_row(
                        runtime,
                        measurements,
                        token_case,
                        variant,
                        arm,
                        artifact,
                        components,
                        native_prefill,
                        mapped_row["runtime_provenance"],
                    )
                    _append(raw_path, hybrid)
                    case_rows.append(hybrid)
                    del artifact
                    runtime.cleanup_callback()
                component_evidence[variant] = {
                    "native": native_spool,
                    "mapped": mapped_spool,
                }
            if len(case_rows) != 10:
                raise HybridScienceError("case did not produce exactly ten rows")
            evidence = {
                "schema": "kv-hybrid-case-evidence/v1",
                "case_id": case_id,
                "row_count": len(case_rows),
                "arms": sorted({row["arm"] for row in case_rows}),
                "components": component_evidence,
                "spool_committed_bytes": committed,
                "spool_limit_bytes": cache_tools.SPOOL_LIMIT,
                "raw_rows_sha256_through_case": _file_sha256(raw_path),
                "quality_certified": False,
                "promotion_allowed": False,
                "training_allowed": False,
            }
            if committed > cache_tools.SPOOL_LIMIT:
                raise HybridScienceError("completed case exceeded spool budget")
            evidence_path = evidence_root / f"{case_id}.json"
            _write_new(evidence_path, evidence)
            if json.loads(evidence_path.read_text()) != evidence:
                raise HybridScienceError("case evidence failed durable readback")
            for variant_evidence in component_evidence.values():
                for parent_evidence in variant_evidence.values():
                    for component in ("key", "value"):
                        record = parent_evidence[component]
                        if _file_sha256(Path(record["path"])) != record["file_sha256"]:
                            raise HybridScienceError(
                                "component evidence changed before case commit"
                            )
            case_evidence_files.append({
                "case_id": case_id,
                "path": str(evidence_path.resolve()),
                "sha256": _file_sha256(evidence_path),
                "bytes": evidence_path.stat().st_size,
            })
            shutil.rmtree(case_spool)
            total_rows += len(case_rows)
            del case_rows, records, norms, component_evidence
            runtime.cleanup_callback()
    if total_rows != 80:
        raise HybridScienceError("probe did not produce exactly 80 rows")
    if len(case_evidence_files) != 8:
        raise HybridScienceError("probe did not commit exactly eight case evidence files")
    result = {
        "schema": SUMMARY_SCHEMA,
        "case_ids": [str(item["id"]) for item in selected],
        "physical_rows": total_rows,
        "baseline_rows": 48,
        "oracle_rows": 32,
        "raw_rows": str(raw_path.resolve()),
        "raw_rows_sha256": _file_sha256(raw_path),
        "baseline_replay_teacher_logp_max_abs": replay_max,
        "baseline_replay_preference_d_max_abs": replay_d_max,
        "case_evidence_files": case_evidence_files,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_allowed": False,
    }
    _write_new(output / "science-result.json", result)
    return result


__all__ = [
    "HybridScienceError",
    "hybrid_cache_artifact_class",
    "run_probe",
    "select_cases",
    "validate_baseline_replay",
]
