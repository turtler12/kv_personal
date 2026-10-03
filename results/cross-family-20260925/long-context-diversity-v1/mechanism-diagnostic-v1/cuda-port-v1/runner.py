"""Thin CUDA delegation boundary for the frozen mechanism numerical runner."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

FROZEN_RUNNER_SHA256 = "e8f0a32f6059844f3422470633c9f51ef462b66cda716f3b6aab815c6d4a8b35"
INPUT_MAPPING_SHA256 = "a13edc5cb93672d635c43da8159bf6de8b119dad036ba54b93da61d00cbe118d"
ORDERED_CASE_IDS_SHA256 = "b319475aba0c9d6bf2423c6c73d41fda0b244f724f1b5f03867cccb4025ead6f"
ARMS = ("native", "mapped", "fact_hybrid", "nonfact_hybrid", "native_clone")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_frozen_runner(module: Any, binding: Mapping[str, Any]) -> Path:
    if set(binding) != {"path", "sha256", "bytes"}:
        raise ValueError("frozen numerical runner binding shape changed")
    path = Path(str(binding["path"]))
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or path.stat().st_size != binding["bytes"] or _sha256(path) != binding["sha256"]
            or binding["sha256"] != FROZEN_RUNNER_SHA256
            or Path(module.__file__).resolve() != path.resolve()):
        raise ValueError("frozen numerical runner binding changed")
    if (tuple(module.ARMS) != ARMS or module.REPEATS != 2 or module.EXPECTED_CASES != 24
            or module.MAX_NEW_TOKENS != 16):
        raise ValueError("frozen numerical schedule changed")
    return path


def validate_input_mapping(mapping: Mapping[str, Any], binding: Mapping[str, Any]) -> None:
    if set(binding) != {"path", "sha256", "bytes"}:
        raise ValueError("input mapping binding shape changed")
    path = Path(str(binding["path"]))
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or path.stat().st_size != binding["bytes"] or _sha256(path) != binding["sha256"]
            or binding["sha256"] != INPUT_MAPPING_SHA256
            or json.loads(path.read_text()) != mapping):
        raise ValueError("input mapping binding changed")
    identity = mapping.get("case_identity", {})
    ids = identity.get("ordered_case_ids")
    if (mapping.get("schema") != "cross-family-mechanism-cuda-input-mapping/v1"
            or not isinstance(ids, list) or len(ids) != 24 or len(set(ids)) != 24
            or identity.get("ordered_case_ids_sha256") != ORDERED_CASE_IDS_SHA256
            or identity.get("cases") != 24 or identity.get("arms") != 5
            or identity.get("repeats") != 2 or identity.get("expected_rows") != 240):
        raise ValueError("input mapping case identity changed")
    payload = mapping.get("transfer_payload", {})
    files = payload.get("only_large_or_scientific_binary_inputs_needed")
    if not isinstance(files, list) or len(files) != 25:
        raise ValueError("input mapping transfer closure changed")
    mapper = [row for row in files if row.get("kind") == "selected_mapper_checkpoint"]
    shards = [row for row in files if row.get("kind") == "selected_source_capture_shard"]
    if (len(mapper) != 1 or mapper[0].get("sha256")
            != "fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae"
            or mapper[0].get("bytes") != 331_969_187 or mapper[0].get("step") != 256
            or [row.get("case_id") for row in shards] != ids
            or [row.get("order") for row in shards] != list(range(24))
            or len({row.get("local_path") for row in shards}) != 24
            or sum(row["compressed"]["bytes"] for row in shards) != 1_575_624_826
            or max(row["decoded_raw"]["bytes"] for row in shards) != 174_575_621
            or payload.get("total_transfer_bytes") != 1_907_594_013):
        raise ValueError("input mapping binary closure changed")
    model = mapping.get("target_model", {})
    artifacts = model.get("local_artifacts")
    if (model.get("public_revision") != "cdbee75f17c01a7cc42f958dc650907174af0554"
            or not isinstance(artifacts, list) or len(artifacts) != 10
            or len({row.get("path") for row in artifacts}) != 10
            or sum(row["bytes"] for row in artifacts) != 8_060_896_487):
        raise ValueError("input mapping target model closure changed")


def execute_cuda_diagnostic(
    frozen_runner: Any,
    frozen_runner_binding: Mapping[str, Any],
    input_mapping: Mapping[str, Any],
    input_mapping_binding: Mapping[str, Any],
    runtime: Any,
    cases: Sequence[dict[str, Any]],
    metadata: dict[str, Any],
    output: Path,
    boundary: Any,
) -> dict[str, Any]:
    """Run unchanged numerical code with CUDA admission and synchronization injected."""
    validate_frozen_runner(frozen_runner, frozen_runner_binding)
    validate_input_mapping(input_mapping, input_mapping_binding)
    expected_ids = input_mapping["case_identity"]["ordered_case_ids"]
    if ([case.get("id") for case in cases] != expected_ids
            or [row.get("id") for row in metadata.get("cases", [])] != expected_ids):
        raise ValueError("runtime cases differ from the verified input mapping")
    if boundary.expected_device != "cuda:0" or str(runtime.device) != "cuda:0":
        raise ValueError("CUDA mechanism diagnostic must use logical cuda:0")
    if boundary.state != "preload-admitted":
        raise RuntimeError("before-model-load admission was not completed before construction")
    runtime.sync = lambda: boundary.torch_module.cuda.synchronize(0)
    boundary.after_model_load()
    result = frozen_runner.execute_diagnostic(
        runtime, cases, metadata, output, expected_device="cuda:0",
        admission=boundary.before_repeat,
    )
    boundary.verify_complete()
    if (result.get("rows") != 240 or result.get("logits_files") != 240
            or result.get("native_clone_parity_passed") is not True
            or result.get("source_model_loaded") is not False
            or result.get("training_performed") is not False
            or result.get("quality_certified") is not False):
        raise RuntimeError("frozen numerical result scope or coverage changed")
    return result


__all__ = [
    "ARMS", "FROZEN_RUNNER_SHA256", "INPUT_MAPPING_SHA256", "execute_cuda_diagnostic",
    "validate_frozen_runner", "validate_input_mapping",
]
