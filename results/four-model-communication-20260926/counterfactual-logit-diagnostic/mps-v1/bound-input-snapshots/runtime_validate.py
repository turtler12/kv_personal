"""Runtime-only provenance validation layered above the frozen CPU scorer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


CACHED_ARMS = frozenset({"split_native", "mapped", "source_zero", "zero_target"})
PRIMARY_ARMS = frozenset({"split_native", "mapped", "source_zero"})
CACHE_METHODS = {
    "split_native": "native-prefill-kv",
    "mapped": "mapped-content-to-cache",
    "source_zero": "zero-source-mapped-content-to-cache",
    "zero_target": "zero-target-content-to-cache",
}
NORM_METHODS = {
    "source": "source-prefill-content",
    "mapped": "adapter-map-content",
    "zero": "zero-source-adapter-map-content",
}


class RuntimeValidationError(ValueError):
    """Raised when physical runtime evidence contradicts its frozen provenance."""


def token_ids_sha256(ids: Sequence[int]) -> str:
    payload = json.dumps(list(ids), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _string(mapping: Mapping[str, Any], key: str, label: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise RuntimeValidationError(f"{label}.{key} must be a nonempty string")
    return value


def _hash(mapping: Mapping[str, Any], key: str, label: str) -> str:
    value = _string(mapping, key, label)
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise RuntimeValidationError(f"{label}.{key} must be a lowercase SHA-256")
    return value


def _validate_cache_provenance(
    row: Mapping[str, Any], token_case: Mapping[str, Any], runtime: Mapping[str, Any]
) -> None:
    arm = str(row["arm"])
    provenance = row.get("cache_provenance")
    artifact = row.get("row_cache_artifact")
    if arm not in CACHED_ARMS:
        if provenance is not None or artifact is not None:
            raise RuntimeValidationError("uncached arm carries cache provenance")
        return
    if not isinstance(provenance, Mapping) or not isinstance(artifact, Mapping):
        raise RuntimeValidationError("cached arm lacks artifact provenance")
    variant = str(row["variant"])
    target_geometry = token_case["geometry"][variant]["target"]
    expected = {
        "case_id": str(row["case_id"]),
        "variant": variant,
        "kind": arm,
        "target_identity": _string(runtime, "model_identity", "runtime"),
        "geometry_sha256": str(target_geometry["geometry_sha256"]),
        "prefix_ids_sha256": token_ids_sha256(target_geometry["prefix_ids"]),
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise RuntimeValidationError(f"cache provenance mismatch for {key}")
    derivation = provenance.get("derivation")
    if not isinstance(derivation, Mapping) or derivation.get("method") != CACHE_METHODS[arm]:
        raise RuntimeValidationError("cache derivation method mismatch")
    if arm == "split_native" and derivation.get("model_artifacts_sha256") != _hash(
        runtime, "model_artifacts_sha256", "runtime"
    ):
        raise RuntimeValidationError("native cache model artifact binding mismatch")

    prefix_length = int(target_geometry["prefix_token_count"])
    descriptor = {
        key: _string(artifact, key, "row_cache_artifact")
        for key in ("artifact_id", "artifact_sha256", "prefix_sha256")
    }
    executions = row.get("executions")
    if not isinstance(executions, Mapping):
        raise RuntimeValidationError("row executions missing")
    for role, execution_value in executions.items():
        if not isinstance(execution_value, Mapping):
            raise RuntimeValidationError(f"execution {role} is not an object")
        fresh_id = _string(execution_value, "fresh_cache_id", f"execution {role}")
        evidence = execution_value.get("cache_evidence")
        if not isinstance(evidence, Mapping):
            raise RuntimeValidationError(f"execution {role} lacks cache evidence")
        for field, expected_value in descriptor.items():
            for suffix in ("before", "after"):
                if evidence.get(f"{field}_{suffix}") != expected_value:
                    raise RuntimeValidationError(f"execution {role} forged {field}_{suffix}")
        for suffix in ("before", "after"):
            if evidence.get(f"observed_prefix_sha256_{suffix}") != descriptor["prefix_sha256"]:
                raise RuntimeValidationError(f"execution {role} observed prefix mismatch")
        if evidence.get("prefix_length") != prefix_length:
            raise RuntimeValidationError(f"execution {role} prefix length mismatch")
        if evidence.get("sequence_length_before") != prefix_length:
            raise RuntimeValidationError(f"execution {role} initial cache length mismatch")
        after_length = evidence.get("sequence_length_after")
        if not isinstance(after_length, int) or after_length <= prefix_length:
            raise RuntimeValidationError(f"execution {role} cache did not grow")
        if evidence.get("fresh_cache_id") != fresh_id:
            raise RuntimeValidationError(f"execution {role} cache instance mismatch")


def _validate_norms(
    row: Mapping[str, Any], token_case: Mapping[str, Any], runtime: Mapping[str, Any]
) -> None:
    blocks = row.get("perturbation_norms")
    if row["arm"] not in PRIMARY_ARMS:
        if blocks is not None:
            raise RuntimeValidationError("auxiliary row carries primary norm provenance")
        return
    if not isinstance(blocks, Mapping) or set(blocks) != set(NORM_METHODS):
        raise RuntimeValidationError("primary row lacks exact norm bundle")
    expected_models = {
        "source": _string(runtime, "source_identity", "runtime"),
        "mapped": _string(runtime, "model_identity", "runtime"),
        "zero": _string(runtime, "model_identity", "runtime"),
    }
    for domain, method in NORM_METHODS.items():
        block = blocks[domain]
        if not isinstance(block, Mapping):
            raise RuntimeValidationError(f"{domain} norm block is not an object")
        provenance = block.get("provenance")
        if not isinstance(provenance, Mapping):
            raise RuntimeValidationError(f"{domain} norm provenance missing")
        if (
            provenance.get("case_id") != row["case_id"]
            or provenance.get("domain") != domain
            or provenance.get("model") != expected_models[domain]
            or block.get("model") != expected_models[domain]
        ):
            raise RuntimeValidationError(f"{domain} norm identity mismatch")
        side = "source" if domain == "source" else "target"
        expected_geometry = {
            variant: token_case["geometry"][variant][side]["geometry_sha256"]
            for variant in ("original", "counterfactual")
        }
        if provenance.get("geometry") != expected_geometry:
            raise RuntimeValidationError(f"{domain} norm geometry mismatch")
        inputs = provenance.get("inputs")
        if not isinstance(inputs, Mapping) or set(inputs) != {"original", "counterfactual"}:
            raise RuntimeValidationError(f"{domain} norm inputs missing")
        for variant in ("original", "counterfactual"):
            item = inputs[variant]
            if not isinstance(item, Mapping):
                raise RuntimeValidationError(f"{domain}/{variant} norm input missing")
            for key in ("path", "file_sha256", "content_sha256"):
                _string(item, key, f"{domain}/{variant}")
            derivation = item.get("derivation")
            if not isinstance(derivation, Mapping) or derivation.get("method") != method:
                raise RuntimeValidationError(f"{domain}/{variant} derivation mismatch")


def _validate_observed_calls(row: Mapping[str, Any]) -> None:
    arm = str(row["arm"])
    cached = arm in CACHED_ARMS
    prefix_length = int(row["geometry"]["target"]["prefix_token_count"])
    executions = row.get("executions")
    if not isinstance(executions, Mapping) or len(executions) != 3:
        raise RuntimeValidationError("row must contain three executions")
    ids: set[str] = set()
    cache_ids: set[str] = set()
    source_only = arm in {"mapped", "source_zero"}
    for role, execution_value in executions.items():
        if not isinstance(execution_value, Mapping):
            raise RuntimeValidationError(f"execution {role} invalid")
        ids.add(_string(execution_value, "instance_id", f"execution {role}"))
        cache_ids.add(_string(execution_value, "fresh_cache_id", f"execution {role}"))
        trace = execution_value.get("trace")
        if not isinstance(trace, Mapping) or trace.get("source_only") is not source_only:
            raise RuntimeValidationError(f"execution {role} source-only flag mismatch")
        expected_forwarded = prefix_length if arm == "full_native" else 0
        if (
            trace.get("cache_present") is not cached
            or trace.get("initial_cache_length") != (prefix_length if cached else 0)
            or trace.get("prefix_tokens_forwarded") != expected_forwarded
            or trace.get("used_native_prefix") is (expected_forwarded == 0)
            or trace.get("generated_native_prefix") is (expected_forwarded == 0)
        ):
            raise RuntimeValidationError(f"execution {role} top-level trace mismatch")
        calls = trace.get("forward_calls")
        if not isinstance(calls, list) or not calls:
            raise RuntimeValidationError(f"execution {role} observed calls missing")
        for index, call in enumerate(calls):
            if not isinstance(call, Mapping) or call.get("call_index") != index:
                raise RuntimeValidationError(f"execution {role} call order mismatch")
            input_ids = call.get("input_ids")
            if not isinstance(input_ids, list) or call.get("input_sha256") != token_ids_sha256(input_ids):
                raise RuntimeValidationError(f"execution {role} input observation mismatch")
            expected_present_before = cached if index == 0 else True
            expected_length_before = (
                prefix_length
                if index == 0 and cached
                else (0 if index == 0 else calls[index - 1]["cache_length_after"])
            )
            after_length = call.get("cache_length_after")
            if (
                call.get("source_only") is not source_only
                or call.get("cache_present_before") is not expected_present_before
                or call.get("cache_present_after") is not True
                or call.get("cache_length_before") != expected_length_before
                or not isinstance(after_length, int)
                or after_length != expected_length_before + len(input_ids)
                or call.get("prefix_tokens_forwarded")
                != (expected_forwarded if index == 0 else 0)
            ):
                raise RuntimeValidationError(f"execution {role} cache/source observation mismatch")
        if cached:
            evidence = execution_value["cache_evidence"]
            if evidence.get("sequence_length_after") != calls[-1]["cache_length_after"]:
                raise RuntimeValidationError(f"execution {role} cache length evidence mismatch")
    if len(ids) != 3 or len(cache_ids) != 3:
        raise RuntimeValidationError("physical execution/cache IDs are not fresh")


def _validate_crosslinks(row: Mapping[str, Any], runtime: Mapping[str, Any]) -> None:
    checkpoint = _hash(runtime, "checkpoint_sha256", "runtime")
    blocks = row.get("perturbation_norms")
    cache = row.get("cache_provenance")
    if isinstance(blocks, Mapping):
        source_inputs = blocks["source"]["provenance"]["inputs"]
        for domain in ("mapped", "zero"):
            inputs = blocks[domain]["provenance"]["inputs"]
            for variant in ("original", "counterfactual"):
                derivation = inputs[variant]["derivation"]
                if (
                    derivation.get("source_file_sha256")
                    != source_inputs[variant]["file_sha256"]
                    or derivation.get("source_content_sha256")
                    != source_inputs[variant]["content_sha256"]
                    or derivation.get("checkpoint_sha256") != checkpoint
                ):
                    raise RuntimeValidationError(
                        f"{domain}/{variant} norm source or checkpoint crosslink mismatch"
                    )
        if isinstance(cache, Mapping) and row["arm"] in {"mapped", "source_zero"}:
            domain = "mapped" if row["arm"] == "mapped" else "zero"
            variant = str(row["variant"])
            norm_input = blocks[domain]["provenance"]["inputs"][variant]
            source_input = source_inputs[variant]
            derivation = cache["derivation"]
            expected = {
                "source_file_sha256": source_input["file_sha256"],
                "source_content_sha256": source_input["content_sha256"],
                "checkpoint_sha256": checkpoint,
                "content_file_sha256": norm_input["file_sha256"],
                "content_sha256": norm_input["content_sha256"],
            }
            if any(derivation.get(key) != value for key, value in expected.items()):
                raise RuntimeValidationError("cache/norm content provenance crosslink mismatch")
    if isinstance(cache, Mapping) and row["arm"] == "zero_target":
        derivation = cache["derivation"]
        for key in ("parent_content_sha256", "content_file_sha256", "content_sha256"):
            value = derivation.get(key)
            if not isinstance(value, str) or len(value) != 64:
                raise RuntimeValidationError("zero-target stage content crosslink missing")
        if (
            derivation["parent_content_sha256"] != derivation["content_sha256"]
            or derivation.get("checkpoint_sha256") != checkpoint
            or derivation.get("target_zero") is not True
        ):
            raise RuntimeValidationError("zero-target stage content crosslink mismatch")


def validate_runtime_row(
    row: Mapping[str, Any],
    token_case: Mapping[str, Any],
    *,
    expected_runtime: Mapping[str, str] | None = None,
) -> None:
    """Validate runtime-only bindings and physical evidence for one scored row."""

    if row.get("case_id") != token_case.get("case_id"):
        raise RuntimeValidationError("row/token case mismatch")
    runtime = row.get("runtime_provenance")
    if not isinstance(runtime, Mapping):
        raise RuntimeValidationError("runtime provenance missing")
    for key in (
        "model_identity",
        "source_identity",
        "process_artifact_id",
    ):
        _string(runtime, key, "runtime")
    for key in (
        "model_artifacts_sha256",
        "checkpoint_sha256",
        "process_artifact_sha256",
        "runtime_measure_sha256",
    ):
        _hash(runtime, key, "runtime")
    if expected_runtime is not None:
        for key, value in expected_runtime.items():
            if runtime.get(key) != value:
                raise RuntimeValidationError(f"runtime binding mismatch for {key}")
    measure_path = Path(__file__).with_name("runtime_measure.py")
    if runtime.get("runtime_measure_sha256") != file_sha256(measure_path):
        raise RuntimeValidationError("runtime measure source binding mismatch")
    _validate_observed_calls(row)
    _validate_cache_provenance(row, token_case, runtime)
    _validate_norms(row, token_case, runtime)
    _validate_crosslinks(row, runtime)


__all__ = ["RuntimeValidationError", "validate_runtime_row"]
