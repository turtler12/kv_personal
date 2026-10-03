"""Fail-closed metadata replay and prospective decision for the natural pilot."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "phi-granite-natural-pilot-comparison/v3"
ARMS = (
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "shuffled_source",
    "frozen_untrained_mapper",
)
BUCKETS = ("approximately-256", "approximately-512")
OLD_COMPARATOR_SHA256 = (
    "bb550fab1897a202dea593e8a6179830c37aa1d01b4a872761626fb38c0c2a88"
)
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 6144,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
EXPECTED_PARAMETERS = 152_965_120
OWN_PROCESS_LIMIT_BYTES = 43 * (1 << 30)
ALLOCATOR_LIMIT_BYTES = 44 * (1 << 30)
MODEL_ARTIFACTS = {
    "phi3": "87855ca9e38e9ceb2dc675505d4b4f2cdef80f6972b4e8e64e10f4211f8d0e89",
    "granite": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a",
}
MODEL_IDENTITIES = {
    "phi3": "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77",
    "granite": "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",
}
PARITY = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
INITIALIZER_BACKEND = "torch.linalg.solve/cuda/fp64-guarded/v1"
REPAIR_CODE_SHA256 = "f19ec89eaed33902640f896204690c4c6535f1e97f6b2e042712155fd356dbd6"
MEMORY_PROBE_ACCEPTANCE_SHA256 = "957a1ce64532b30842c5b8041bbcf91bcba7811b9a1d727f70c243b0cdc0286e"
POST_UPDATE_LIFETIME_BARRIER = [
    "gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"
]
CODE_KEYS = {
    "driver",
    "launch",
    "base_driver",
    "runtime",
    "scoring",
    "controls",
    "prepare",
    "training",
    "initializer",
    "cuda_ridge",
    "roster_runtime",
    "resource_guard",
    "mesh_adapter",
    "mesh_architectures",
    "mesh_rendering",
}


class ComparisonError(ValueError):
    """Completed pilot evidence is missing, malformed, or inconsistent."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha(path),
    }


def _json(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        raise ComparisonError(f"missing regular JSON file: {path}")
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSON: {path}") from error


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        raise ComparisonError(f"missing regular JSONL file: {path}")
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSONL: {path}") from error
    if any(not isinstance(row, dict) for row in rows):
        raise ComparisonError(f"JSONL rows must be objects: {path}")
    return rows


def _finite(value: Any, *, positive: bool = False) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ComparisonError("numeric evidence is nonfinite")
    result = float(value)
    if positive and result <= 0:
        raise ComparisonError("numeric evidence must be positive")
    return result


def _bound_remote(record: Any, *, label: str) -> dict[str, Any]:
    if (
        not isinstance(record, dict)
        or set(record) != {"path", "bytes", "sha256"}
        or not isinstance(record["path"], str)
        or not record["path"]
        or isinstance(record["bytes"], bool)
        or not isinstance(record["bytes"], int)
        or record["bytes"] <= 0
        or not isinstance(record["sha256"], str)
        or len(record["sha256"]) != 64
    ):
        raise ComparisonError(f"{label} binding changed")
    return record


def _frozen_binding(
    record: Any, expected: Mapping[str, Any], *, label: str
) -> dict[str, Any]:
    bound = _bound_remote(record, label=label)
    if bound["bytes"] != expected["bytes"] or bound["sha256"] != expected["sha256"]:
        raise ComparisonError(f"{label} frozen artifact changed")
    return bound


def _manifest(path: Path, *, label: str) -> dict[str, Any]:
    value = _json(path)
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} manifest is nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    if observed != canonical(body) or value.get("tensor_count") != len(
        value.get("tensors", [])
    ):
        raise ComparisonError(f"{label} manifest digest changed")
    return value


def _cleanup(path: Path, *, label: str) -> None:
    if _json(path) != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ComparisonError(f"{label} cleanup is not strict zero")


def _load_old_validator() -> Any:
    path = HERE.parent / "native-relative-transfer-v1" / "compare_results.py"
    if sha(path) != OLD_COMPARATOR_SHA256:
        raise ComparisonError("frozen row validator changed")
    name = "natural_pilot_frozen_row_validator"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ComparisonError("cannot load frozen row validator")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


def _inputs(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    data_path = STUDY / "cases-v1.json"
    protocol, payload = _json(protocol_path), _json(data_path)
    if (
        protocol.get("schema") != "phi-granite-natural-pilot-protocol/v3"
        or protocol.get("data", {}).get("sha256") != sha(data_path)
        or protocol.get("worker_id") != "h100"
        or protocol.get("source_alias") != "phi3"
        or protocol.get("target_alias") != "granite"
        or protocol.get("seed") != 2026100103
        or protocol.get("case_count") != 160
        or protocol.get("train_cases") != 128
        or protocol.get("validation_cases") != 32
        or protocol.get("updates") != 128
        or protocol.get("scored_tokens") != 64
        or protocol.get("timeout_seconds") != 3600
        or protocol.get("stage_timeout_seconds")
        != {"source": 900, "initialization_scratch": 1200, "recipient": 1200}
        or protocol.get("checkpoint_load_dtype") != "float16"
        or protocol.get("source_execution_dtype") != "float16"
        or protocol.get("target_execution_dtype") != "float32"
        or protocol.get("attention") != "eager"
        or protocol.get("checkpoint_steps") != [0, 128]
        or protocol.get("sole_evaluation_step") != 128
        or protocol.get("comparison_baselines") != ["initializer"]
        or protocol.get("dimensions") != DIMENSIONS
        or protocol.get("initialization")
        != {"cases": 16, "seed": 2026100103, "ridge": 0.01, "maximum_tokens": 16_384}
        or protocol.get("memory_preflight")
        != {
            "scratch_updates": 1,
            "process_ceiling_bytes": OWN_PROCESS_LIMIT_BYTES,
            "allocator_limit_bytes": ALLOCATOR_LIMIT_BYTES,
            "rebuild_after": True,
        }
        or protocol.get("post_update_lifetime_barrier")
        != {
            "sequence": POST_UPDATE_LIFETIME_BARRIER,
            "every_updates": 1,
            "validated_updates": 16,
            "acceptance_sha256": MEMORY_PROBE_ACCEPTANCE_SHA256,
        }
        or protocol.get("initializer_backend") != INITIALIZER_BACKEND
        or protocol.get("repair_guards")
        != {
            "layers": 40,
            "rows_per_layer": 7715,
            "maximum_backward_error": 1e-10,
            "regularized_objective_no_worse_than_zero": True,
            "postcast_finite": True,
        }
        or protocol.get("arms") != list(ARMS)
        or protocol.get("parity") != PARITY
        or protocol.get("optimizer")
        != {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        }
        or protocol.get("objective")
        != {"ce": 1.0, "kl_native_to_mapped": 1.0, "normalized_prefix_cache_mse": 0.02}
        or protocol.get("validation_gates_per_bucket")
        != {
            "minimum_mean_nll_gap_improvement": 0.1,
            "minimum_mean_teacher_kl_improvement": 0.1,
            "minimum_joint_improved_cases": 10,
            "source_control_mean_nll_and_kl_strict_advantage": True,
            "minimum_cases_beating_all_controls": 10,
        }
        or protocol.get("absolute_diagnostic_gates_per_bucket")
        != {
            "maximum_nll_gap": 0.02,
            "maximum_teacher_kl": 0.02,
        }
        or protocol.get("training_authorized") is not True
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or protocol.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/attempt-v3/h100"
    ):
        raise ComparisonError("frozen protocol decision contract changed")
    data_binding = _bound_remote(protocol.get("data"), label="pilot data")
    if data_binding["bytes"] != data_path.stat().st_size or data_binding[
        "sha256"
    ] != sha(data_path):
        raise ComparisonError("pilot data binding changed")
    manifest_path = STUDY / "roster-manifest-v1.json"
    manifest_binding = _bound_remote(protocol.get("manifest"), label="roster manifest")
    if manifest_binding["bytes"] != manifest_path.stat().st_size or manifest_binding[
        "sha256"
    ] != sha(manifest_path):
        raise ComparisonError("roster manifest binding changed")
    manifest = _json(manifest_path)
    if any(
        manifest.get("models", {})
        .get(alias, {})
        .get("artifact_manifest", {})
        .get("manifest_sha256")
        != digest
        for alias, digest in MODEL_ARTIFACTS.items()
    ):
        raise ComparisonError("model artifact manifest changed")
    prepare_path = STUDY / "prepare_data.py"
    spec = importlib.util.spec_from_file_location("pilot_compare_prepare", prepare_path)
    if spec is None or spec.loader is None:
        raise ComparisonError("cannot load data validator")
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    prepare.validate_payload(payload)
    code = protocol.get("code", {})
    if (
        not isinstance(code, dict)
        or set(code) != CODE_KEYS
        or _bound_remote(code.get("driver"), label="retry driver")["sha256"]
        != sha(HERE / "pilot_driver.py")
        or _bound_remote(code.get("training"), label="retry training core")["sha256"]
        != sha(HERE / "train_core.py")
        or _bound_remote(code.get("cuda_ridge"), label="CUDA ridge code")["sha256"]
        != REPAIR_CODE_SHA256
        or _bound_remote(protocol.get("comparator"), label="retry comparator")["sha256"]
        != sha(Path(__file__))
    ):
        raise ComparisonError("retry comparator code binding changed")
    repair_root = STUDY / "repair-v3"
    prerequisites = {
        "repair_validation": repair_root
        / "retrieved-v1/run-v1/all-layer-validation.json",
        "repair_independent_acceptance": repair_root
        / "repair-independent-acceptance-v1.json",
        "repair_design_review": repair_root / "REPAIR-PROPOSAL.md",
        "failed_v1_protocol": STUDY / "protocol-h100-v1.json",
        "memory_lifetime_probe_acceptance": HERE
        / "memory-lifetime-probe-outcome-acceptance-v1.json",
    }
    for key, local in prerequisites.items():
        expected = _bound_remote(protocol.get(key), label=key)
        if (
            not local.is_file()
            or local.stat().st_size != expected["bytes"]
            or sha(local) != expected["sha256"]
        ):
            raise ComparisonError(f"{key} local evidence changed")
    repair = _json(prerequisites["repair_validation"])
    acceptance = _json(prerequisites["repair_independent_acceptance"])
    memory_acceptance = _json(prerequisites["memory_lifetime_probe_acceptance"])
    _solver_validation(repair)
    if (
        acceptance.get("schema") != "phi-granite-cuda-ridge-independent-acceptance/v1"
        or acceptance.get("verdict") != "PASS_ALL_40_LAYER_NUMERICAL_VALIDATION"
        or acceptance.get("quality_certified") is not False
        or acceptance.get("promotion_allowed") is not False
        or protocol["memory_lifetime_probe_acceptance"]["sha256"]
        != MEMORY_PROBE_ACCEPTANCE_SHA256
        or memory_acceptance.get("schema")
        != "phi-granite-memory-lifetime-probe-independent-outcome/v1"
        or memory_acceptance.get("verdict")
        != "ACCEPT_LIFETIME_BARRIER_FOR_PRODUCTION_RETRY"
        or memory_acceptance.get("checks", {}).get("updates_completed") != 16
        or memory_acceptance.get("checks", {}).get(
            "first_15_all_five_field_max_absolute_delta"
        )
        != 0.0
        or memory_acceptance.get("checks", {}).get("strict_zero_cleanup") is not True
        or memory_acceptance.get("scope", {}).get(
            "production_retry_may_insert_exact_lifetime_barrier"
        )
        is not True
    ):
        raise ComparisonError("repair independent acceptance changed")
    return protocol, payload, protocol_path


def _validate_update_math(row: Mapping[str, Any]) -> None:
    ce = _finite(row.get("ce"))
    kl = _finite(row.get("kl_native_to_mapped"))
    mse = _finite(row.get("normalized_prefix_cache_mse"))
    loss = _finite(row.get("loss"))
    gradient = _finite(row.get("pre_clip_grad_norm"), positive=True)
    if (
        abs(loss - (ce + kl + 0.02 * mse)) > 1e-5
        or row.get("clip_norm") != 1.0
        or row.get("clip_applied") is not (gradient > 1.0)
        or abs(_finite(row.get("clip_scale")) - min(1.0, 1.0 / gradient)) > 1e-7
        or row.get("input_cache_gradient_tensors") != 80
    ):
        raise ComparisonError("training objective or clipping evidence changed")


def _validate_training_summary(
    summary: Mapping[str, Any],
    totals: Mapping[str, int],
    after: Mapping[str, Any],
) -> None:
    if (
        any(summary.get(key) != 128 for key in totals)
        or summary.get("updates") != 128
        or summary.get("epochs") != 1
        or summary.get("blocks") != 1
        or summary.get("cases_per_block") != 128
        or summary.get("unique_cases") != 128
        or summary.get("quality_certified") is not False
        or summary.get("promotion_allowed") is not False
        or summary.get("post_update_lifetime_barriers") != 128
        or summary.get("post_update_lifetime_barrier")
        != POST_UPDATE_LIFETIME_BARRIER
    ):
        raise ComparisonError("training summary call totals changed")
    if summary.get("endpoint_manifest_sha256") != after.get("manifest_sha256"):
        raise ComparisonError("training endpoint manifest binding changed")


def _validate_training_row(
    row: Mapping[str, Any],
    case: Mapping[str, Any],
    capture: Mapping[str, Any],
    *,
    require_source_binding: bool = True,
) -> int:
    for key in (
        "ce",
        "kl_native_to_mapped",
        "normalized_prefix_cache_mse",
        "loss",
        "pre_clip_grad_norm",
        "input_cache_gradient_norm",
    ):
        _finite(
            row.get(key),
            positive=key in {"pre_clip_grad_norm", "input_cache_gradient_norm"},
        )
    _validate_update_math(row)
    granite = case["render_checks"]["granite"]
    teacher = row.get("teacher_full_prefix_proof")
    mapped = row.get("mapped_suffix_only_proof")
    teacher_inputs = (
        teacher.get("consumed_input_ids") if isinstance(teacher, dict) else None
    )
    mapped_inputs = (
        mapped.get("consumed_input_ids") if isinstance(mapped, dict) else None
    )
    targets = teacher.get("target_ids") if isinstance(teacher, dict) else None
    if (
        row.get("scored_tokens") != 64
        or row.get("target_ids_sha256") != granite["target_ids"]["sha256"]
        or (require_source_binding and row.get("source_file") != capture["file"])
        or row.get("source_frozen") is not True
        or row.get("recipient_frozen") is not True
        or row.get("clip_norm") != 1.0
        or not isinstance(teacher, dict)
        or teacher.get("execution_kind") != "native_full"
        or teacher.get("input_tokens") != granite["prefix_tokens"] + 64
        or not isinstance(mapped, dict)
        or mapped.get("execution_kind") != "cached_suffix"
        or mapped.get("input_tokens") != 64
        or mapped.get("cache_tokens_consumed") != granite["prefix_tokens"]
        or not isinstance(teacher_inputs, list)
        or not isinstance(mapped_inputs, list)
        or len(teacher_inputs) != granite["prefix_tokens"] + 64
        or len(mapped_inputs) != 64
        or teacher_inputs[-64:] != mapped_inputs
        or not isinstance(targets, list)
        or len(targets) != 64
        or mapped_inputs[1:] != targets[:-1]
        or targets != mapped.get("target_ids")
        or canonical(targets) != granite["target_ids"]["sha256"]
        or teacher.get("target_ids_sha256") != canonical([targets])
        or mapped.get("target_ids_sha256") != canonical([targets])
        or teacher.get("input_ids_sha256") != canonical([teacher_inputs])
        or mapped.get("input_ids_sha256") != canonical([mapped_inputs])
        or teacher.get("scored_tokens") != 64
        or mapped.get("scored_tokens") != 64
    ):
        raise ComparisonError(
            "Granite training token, proof, or frozen-domain evidence changed"
        )
    teacher_pid = _validate_forward_trace(
        row.get("teacher_forward_trace"),
        proof=teacher,
        model_id="granite",
        purpose="natural_distillation_teacher",
        cache_present=False,
        cache_seq_length=0,
        prefix_tokens=granite["prefix_tokens"],
    )
    mapped_pid = _validate_forward_trace(
        row.get("mapped_forward_trace"),
        proof=mapped,
        model_id="granite",
        purpose="natural_distillation_mapped",
        cache_present=True,
        cache_seq_length=granite["prefix_tokens"],
        prefix_tokens=0,
    )
    if teacher_pid != mapped_pid:
        raise ComparisonError("Granite training forwards crossed process identity")
    return teacher_pid


def _validate_forward_trace(
    trace: Any,
    *,
    proof: Mapping[str, Any],
    model_id: str,
    purpose: str,
    cache_present: bool,
    cache_seq_length: int,
    prefix_tokens: int,
) -> int:
    keys = {
        "model_id",
        "process_id",
        "model_artifacts_sha256",
        "input_tokens",
        "input_ids_sha256",
        "cache_present",
        "cache_seq_length",
        "prefix_tokens_forwarded",
        "used_native_prefix",
        "generated_native_prefix",
        "purpose",
    }
    if not isinstance(trace, list) or len(trace) != 1 or not isinstance(trace[0], dict):
        raise ComparisonError("forward trace inventory changed")
    row = trace[0]
    process_id = row.get("process_id")
    if (
        set(row) != keys
        or row.get("model_id") != model_id
        or row.get("model_artifacts_sha256") != MODEL_ARTIFACTS[model_id]
        or isinstance(process_id, bool)
        or not isinstance(process_id, int)
        or process_id <= 0
        or row.get("purpose") != purpose
        or row.get("input_tokens") != proof.get("input_tokens")
        or row.get("input_ids_sha256") != proof.get("input_ids_sha256")
        or row.get("cache_present") is not cache_present
        or row.get("cache_seq_length") != cache_seq_length
        or row.get("prefix_tokens_forwarded") != prefix_tokens
        or row.get("used_native_prefix") is not bool(prefix_tokens)
        or row.get("generated_native_prefix") is not bool(prefix_tokens)
    ):
        raise ComparisonError(
            "forward trace model, artifact, input, or cache evidence changed"
        )
    return process_id


def _manifest_value(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} adapter manifest is nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    tensors = value.get("tensors")
    if (
        observed != canonical(body)
        or not isinstance(tensors, list)
        or not tensors
        or value.get("tensor_count") != len(tensors)
        or any(
            not isinstance(row, dict) or row.get("finite") is not True
            for row in tensors
        )
    ):
        raise ComparisonError(f"{label} adapter manifest changed")
    return value


def _state_manifest(state: Mapping[str, Any], torch: Any) -> dict[str, Any]:
    tensors = []
    all_finite = True
    for name, tensor in sorted(state.items()):
        if not hasattr(tensor, "is_floating_point") or not tensor.is_floating_point():
            continue
        finite = bool(torch.isfinite(tensor).all())
        all_finite = all_finite and finite
        header = json.dumps(
            {"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        digest = hashlib.sha256(header + b"\0")
        flat = tensor.detach().reshape(-1)
        for start in range(0, flat.numel(), 4 << 20):
            chunk = flat[start : start + (4 << 20)].contiguous().cpu()
            digest.update(chunk.view(torch.uint8).numpy().tobytes())
        tensors.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "count": tensor.numel(),
                "dtype": str(tensor.dtype),
                "device": "cuda",
                "native_sha256": digest.hexdigest(),
                "finite": finite,
            }
        )
    record = {"tensor_count": len(tensors), "finite": all_finite, "tensors": tensors}
    record["manifest_sha256"] = canonical(record)
    return record


def _validate_checkpoint(
    path: Path,
    record: Mapping[str, Any],
    step: int,
    protocol: Mapping[str, Any],
    initialization_sha256: str,
    solver_validation_sha256: str,
    expected_manifest: Mapping[str, Any],
) -> None:
    if record.get("bytes") != path.stat().st_size or record.get("sha256") != sha(path):
        raise ComparisonError(f"step {step} checkpoint local binding changed")
    try:
        import torch

        saved = torch.load(path, weights_only=True, map_location="cpu")
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ComparisonError(f"step {step} checkpoint cannot be replayed") from error
    expected_lineage = {
        "source_identity": MODEL_IDENTITIES["phi3"],
        "target_identity": MODEL_IDENTITIES["granite"],
        "training_data_sha256": protocol["data"]["sha256"],
        "initialization_proof_sha256": initialization_sha256,
        "seed": 2026100103,
        "ridge": 0.01,
        "maximum_tokens": 16_384,
        "initializer_backend": INITIALIZER_BACKEND,
        "solver_validation_sha256": solver_validation_sha256,
        "repair_code_sha256": protocol["code"]["cuda_ridge"]["sha256"],
        "repair_validation_sha256": protocol["repair_validation"]["sha256"],
        "repair_independent_acceptance_sha256": protocol[
            "repair_independent_acceptance"
        ]["sha256"],
    }
    state = saved.get("state_dict") if isinstance(saved, dict) else None
    if (
        not isinstance(saved, dict)
        or set(saved)
        != {
            "schema",
            "step",
            "pilot_update",
            "dimensions",
            "state_dict",
            "position_feature_schema",
            "position_feature_width",
            "lineage",
            "target_supervision",
            "quality_certified",
            "promotion_allowed",
        }
        or saved.get("schema") != "phi-granite-natural-adapter/v3"
        or saved.get("step") != step
        or saved.get("pilot_update") != step
        or saved.get("dimensions") != DIMENSIONS
        or saved.get("position_feature_schema") != "mesh-alignment-geometry/v1"
        or saved.get("position_feature_width") != 8
        or saved.get("lineage") != expected_lineage
        or saved.get("target_supervision") != "online"
        or saved.get("quality_certified") is not False
        or saved.get("promotion_allowed") is not False
        or not isinstance(state, dict)
        or not state
        or _state_manifest(state, torch) != expected_manifest
    ):
        raise ComparisonError(f"step {step} checkpoint lineage or manifest changed")


def _validate_checkpoint_inventory(root: Path) -> None:
    expected = {"step-00000.pt", "step-00000.json", "step-00128.pt", "step-00128.json"}
    observed = {path.name for path in root.glob("step-*.*") if path.is_file()}
    if observed != expected:
        raise ComparisonError("physical checkpoint inventory changed")


def _validate_control_evidence(
    root: Path,
    *,
    expected_candidate_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    before = _json(root / "adapter-before.json")
    after = _json(root / "adapter-after.json")
    if before != after or not isinstance(before, list) or len(before) != 2:
        raise ComparisonError(
            "trained/default adapter manifests changed during validation"
        )
    for index, manifest in enumerate(before):
        _manifest_value(manifest, label=f"validation adapter {index}")
    if (
        expected_candidate_manifest is not None
        and before[0] != expected_candidate_manifest
    ):
        raise ComparisonError(
            "validation candidate manifest differs from frozen checkpoint"
        )
    control = _json(root / "default-weight-control.json")
    if (
        control.get("control") != "frozen_untrained_mapper"
        or control.get("adapter_class") != "PositionAwareAdapter"
        or control.get("dimensions") != DIMENSIONS
        or control.get("seed") != 2026093004
        or control.get("dtype") != "float32"
        or control.get("copied_buffers")
        != ["selected", "x_mean", "x_scale", "y_mean", "y_scale"]
        or control.get("normalization_buffers")
        != ["x_mean", "x_scale", "y_mean", "y_scale"]
        or not isinstance(control.get("normalization_sha256"), str)
        or len(control["normalization_sha256"]) != 64
        or control.get("parameter_initialization")
        != "adapter_class_default_initialization"
        or control.get("parameter_names")
        != [
            "bias",
            "decoder",
            "encoder",
            "film_scale_bias",
            "film_scale_weight",
            "film_shift_bias",
            "film_shift_weight",
            "residual_down",
            "residual_up",
        ]
        or control.get("position_feature_schema") != "mesh-alignment-geometry/v1"
        or control.get("position_feature_width") != 8
        or control.get("endpoint_parameters_copied") is not False
        or control.get("buffer_values_equal") is not True
        or control.get("buffer_storage_aliased") is not False
        or control.get("parameter_storage_aliased") is not False
        or control.get("training") is not False
        or control.get("all_parameters_frozen") is not True
    ):
        raise ComparisonError("default-weight control construction changed")
    return {
        "adapter_before": binding(root / "adapter-before.json"),
        "adapter_after": binding(root / "adapter-after.json"),
        "default_weight_control": binding(root / "default-weight-control.json"),
        "candidate_manifest_sha256": before[0]["manifest_sha256"],
    }


def _digest(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ComparisonError(f"{label} digest changed")
    return value


def _validate_initialization_report(
    report: Any,
    evidence: Any,
    payload: Mapping[str, Any],
    captures: Mapping[str, Any],
) -> None:
    case_ids = payload["initialization_ids"]
    by_id = {case["id"]: case for case in payload["cases"]}
    if (
        not isinstance(report, dict)
        or report.get("schema") != "phi-granite-fresh-adapter-initialization/v1"
        or report.get("case_ids") != case_ids
        or report.get("cases") != 16
        or report.get("training_only") is not True
        or report.get("seed") != 2026100103
        or report.get("dimensions") != DIMENSIONS
        or report.get("parameters") != EXPECTED_PARAMETERS
        or report.get("ridge") != 0.01
        or report.get("maximum_tokens") != 16_384
        or report.get("runtime_io_performed") is not False
        or report.get("quality_certified") is not False
        or report.get("promotion_allowed") is not False
        or not isinstance(report.get("pairs"), list)
        or len(report["pairs"]) != 16
        or not isinstance(report.get("reports"), list)
        or len(report["reports"]) != 40
        or not isinstance(evidence, list)
        or len(evidence) != 16
    ):
        raise ComparisonError("fresh initialization report envelope changed")
    for layer, row in enumerate(report["reports"]):
        if (
            not isinstance(row, dict)
            or row.get("layer") != layer
            or isinstance(row.get("rows"), bool)
            or not isinstance(row.get("rows"), int)
            or row["rows"] < 2
        ):
            raise ComparisonError("ridge initialization layer report changed")
        _finite(row.get("normalized_mse"))
    declaration_keys = {
        "case_id",
        "article_sha256",
        "source_capture_sha256",
        "source_tensor_sha256",
        "source_render_sha256",
        "target_render_sha256",
    }
    evidence_keys = declaration_keys | {
        "study_split",
        "source_prefix_ids",
        "target_prefix_ids",
        "source_geometry",
        "target_geometry",
        "target_native_prefix_proof",
    }
    for case_id, pair, row in zip(case_ids, report["pairs"], evidence, strict=True):
        case = by_id[case_id]
        if (
            not isinstance(pair, dict)
            or not isinstance(row, dict)
            or set(row) != evidence_keys
            or row.get("case_id") != case_id
            or row.get("article_sha256") != case["article_sha256"]
            or row.get("study_split") != "training"
            or row.get("source_capture_sha256") != captures[case_id]["file"]["sha256"]
        ):
            raise ComparisonError(
                "initialization case identity or source capture changed"
            )
        for key in declaration_keys - {"case_id"}:
            _digest(row.get(key), label=f"initialization {key}")
        source_ids, target_ids = (
            row.get("source_prefix_ids"),
            row.get("target_prefix_ids"),
        )
        if (
            not isinstance(source_ids, list)
            or not isinstance(target_ids, list)
            or canonical(source_ids)
            != case["render_checks"]["phi3"]["prefix_ids"]["sha256"]
            or canonical(target_ids)
            != case["render_checks"]["granite"]["prefix_ids"]["sha256"]
            or row["source_render_sha256"]
            != canonical(
                {"prefix_ids": source_ids, "geometry": row.get("source_geometry")}
            )
            or row["target_render_sha256"]
            != canonical(
                {"prefix_ids": target_ids, "geometry": row.get("target_geometry")}
            )
        ):
            raise ComparisonError("initialization source/target render binding changed")
        proof = row.get("target_native_prefix_proof")
        if proof != {
            "input_tokens": len(target_ids),
            "consumed_input_ids": target_ids,
            "input_ids_sha256": canonical([target_ids]),
            "resulting_cache_tokens": len(target_ids),
        }:
            raise ComparisonError("initialization native Granite prefix proof changed")
        expected_pair = {key: row[key] for key in declaration_keys}
        expected_pair.update(
            {"source_tokens": len(source_ids), "target_tokens": len(target_ids)}
        )
        if (
            any(pair.get(key) != value for key, value in expected_pair.items())
            or isinstance(pair.get("alignment_edges"), bool)
            or not isinstance(pair.get("alignment_edges"), int)
            or pair["alignment_edges"] <= 0
            or set(pair) != set(expected_pair) | {"alignment_edges"}
        ):
            raise ComparisonError("initialization proof pair changed")


def _solver_validation(value: Any) -> str:
    if (
        not isinstance(value, dict)
        or value.get("schema") != "phi-granite-cuda-fp64-ridge-validation/v1"
        or value.get("solver") != "torch.linalg.solve/cuda/fp64"
        or value.get("layer_count") != 40
        or value.get("all_backward_errors_at_most_1e-10") is not True
        or value.get("all_regularized_training_objectives_no_worse_than_zero")
        is not True
        or value.get("all_postcast_coefficients_and_reports_finite") is not True
        or value.get("training_performed") is not False
        or value.get("optimizer_created") is not False
        or value.get("dev_accessed") is not False
        or value.get("quality_certified") is not False
        or value.get("promotion_allowed") is not False
        or not isinstance(value.get("layers"), list)
        or len(value["layers"]) != 40
        or [row.get("layer") for row in value["layers"]] != list(range(40))
        or any(row.get("rows") != 7715 for row in value["layers"])
    ):
        raise ComparisonError("CUDA FP64 solver validation changed")
    return canonical(value)


def _repair_journal(
    value: Any,
    protocol: Mapping[str, Any],
    evidence_path: Path,
    solver_validation: dict[str, Any],
) -> str:
    samples = value.get("process_samples") if isinstance(value, dict) else None
    evidence_binding = value.get("solver_evidence") if isinstance(value, dict) else None
    evidence = _jsonl(evidence_path)
    bound_evidence = _bound_remote(evidence_binding, label="CUDA ridge layer journal")
    sample_values = (
        [row.get("own_bytes") for row in samples]
        if isinstance(samples, list) and all(isinstance(row, dict) for row in samples)
        else []
    )
    expected_events = [
        (layer, stage)
        for layer in range(40)
        for stage in (
            "exact_original_system",
            "cuda_fp64_solve",
            "postcast_and_objective",
        )
    ]
    if (
        not isinstance(value, dict)
        or value.get("initializer_backend") != INITIALIZER_BACKEND
        or value.get("layers") != 40
        or value.get("all_backward_errors_at_most_1e-10") is not True
        or not isinstance(samples, list)
        or len(samples) < 2
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0
            for item in sample_values
        )
        or value.get("process_sample_count") != len(samples)
        or value.get("maximum_sampled_own_bytes") != max(sample_values, default=-1)
        or value["maximum_sampled_own_bytes"]
        > protocol["memory_preflight"]["process_ceiling_bytes"]
        or _finite(value.get("torch_peak_allocated_bytes"))
        > protocol["memory_preflight"]["allocator_limit_bytes"]
        or _finite(value.get("torch_peak_reserved_bytes"))
        > protocol["memory_preflight"]["allocator_limit_bytes"]
        or [(row.get("layer"), row.get("stage")) for row in evidence] != expected_events
        or bound_evidence["bytes"] != evidence_path.stat().st_size
        or bound_evidence["sha256"] != sha(evidence_path)
        or value.get("solver_evidence_sha256") != sha(evidence_path)
    ):
        raise ComparisonError("CUDA FP64 repair journal changed")
    spec = importlib.util.spec_from_file_location(
        "retry_v2_solver_replay", HERE / "pilot_driver.py"
    )
    if spec is None or spec.loader is None:
        raise ComparisonError("cannot load retry solver replay")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    try:
        replay._validate_solver_replay(solver_validation, evidence)
    except (TypeError, ValueError, KeyError) as error:
        raise ComparisonError("CUDA FP64 numerical replay changed") from error
    return str(value["solver_evidence_sha256"])


def _initialization_scratch(
    run: Path,
    payload: Mapping[str, Any],
    captures: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    root = run / "initialization_scratch"
    before = _manifest(root / "parameter-before.json", label="scratch Granite before")
    after = _manifest(root / "parameter-after.json", label="scratch Granite after")
    if before != after:
        raise ComparisonError("scratch changed frozen Granite")
    report_path = root / "initialization-report.json"
    evidence_path = root / "initialization-evidence.json"
    scratch_path = root / "scratch-preflight.json"
    barrier_path = root / "scratch-barrier.json"
    solver_path = root / "cuda-ridge-validation.json"
    journal_path = root / "cuda-ridge-journal.json"
    report, evidence, scratch = (
        _json(report_path),
        _json(evidence_path),
        _json(scratch_path),
    )
    solver_validation, repair_journal = _json(solver_path), _json(journal_path)
    _validate_initialization_report(report, evidence, payload, captures)
    solver_validation_sha256 = _solver_validation(solver_validation)
    solver_evidence_sha256 = _repair_journal(
        repair_journal,
        protocol,
        root / "cuda-ridge-layer-evidence.jsonl",
        solver_validation,
    )
    case_id = payload["scratch_train_id"]
    case = next(case for case in payload["cases"] if case["id"] == case_id)
    if (
        not isinstance(scratch, dict)
        or set(scratch)
        != {
            "case_id",
            "row",
            "optimizer_state_tensor_entries",
            "memory",
            "passed",
            "weights_discarded",
        }
        or scratch.get("case_id") != case_id
        or scratch.get("passed") is not True
        or scratch.get("weights_discarded") is not True
        or isinstance(scratch.get("optimizer_state_tensor_entries"), bool)
        or not isinstance(scratch.get("optimizer_state_tensor_entries"), int)
        or scratch["optimizer_state_tensor_entries"] <= 0
    ):
        raise ComparisonError("mandatory scratch update or Adam allocation changed")
    _validate_training_row(
        scratch.get("row", {}), case, captures[case_id], require_source_binding=False
    )
    row = scratch["row"]
    if any(
        row.get(key) != 1
        for key in (
            "teacher_forward_calls",
            "mapped_forward_calls",
            "source_mappings",
            "optimizer_updates",
        )
    ):
        raise ComparisonError("scratch update call counts changed")
    memory = scratch.get("memory")
    if not isinstance(memory, dict):
        raise ComparisonError("scratch memory ceiling evidence changed")
    expected_memory_keys = {
        "process_observation",
        "torch_peak_allocated_bytes",
        "torch_peak_reserved_bytes",
        "torch_allocated_bytes",
        "torch_reserved_bytes",
        "process_samples",
        "process_sample_count",
        "maximum_sampled_own_bytes",
    }
    samples = memory.get("process_samples")
    if (
        set(memory) != expected_memory_keys
        or not isinstance(samples, list)
        or not samples
        or memory.get("process_sample_count") != len(samples)
    ):
        raise ComparisonError("scratch process memory sample inventory changed")
    cuda = protocol["cuda"]
    previous_unix = -math.inf
    sampled_own: list[int] = []
    own_process_id: int | None = None
    for sample in samples:
        if not isinstance(sample, dict) or set(sample) != {
            "gpu",
            "host_memory",
            "processes",
            "own_bytes",
            "free_disk_bytes",
            "unix",
        }:
            raise ComparisonError("scratch process memory sample fields changed")
        gpu, host, processes = sample["gpu"], sample["host_memory"], sample["processes"]
        own = sample["own_bytes"]
        unix = _finite(sample["unix"], positive=True)
        non_protected = [
            item for item in processes if item.get("pid") != cuda["protected_pid"]
        ]
        if (
            not isinstance(gpu, dict)
            or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
            or gpu.get("uuid") != cuda["gpu_uuid"]
            or not isinstance(host, dict)
            or set(host) != {"available_bytes", "process_rss_bytes"}
            or not isinstance(processes, list)
            or not processes
            or any(
                not isinstance(item, dict)
                or set(item) != {"pid", "used_bytes"}
                or isinstance(item["pid"], bool)
                or not isinstance(item["pid"], int)
                or item["pid"] <= 0
                or isinstance(item["used_bytes"], bool)
                or not isinstance(item["used_bytes"], int)
                or item["used_bytes"] < 0
                for item in processes
            )
            or isinstance(own, bool)
            or not isinstance(own, int)
            or own <= 0
            or own > OWN_PROCESS_LIMIT_BYTES
            or len(non_protected) != 1
            or non_protected[0]["used_bytes"] != own
            or any(
                item["pid"] not in {cuda["protected_pid"], non_protected[0]["pid"]}
                for item in processes
            )
            or (
                own_process_id is not None and non_protected[0]["pid"] != own_process_id
            )
            or _finite(gpu.get("free_bytes"), positive=True)
            > _finite(gpu.get("total_bytes"), positive=True)
            or _finite(host.get("available_bytes"), positive=True) <= 0
            or _finite(host.get("process_rss_bytes"), positive=True)
            > cuda["process_rss_ceiling_bytes"]
            or _finite(sample.get("free_disk_bytes"), positive=True)
            < cuda["disk_reserve_bytes"]
            or unix < previous_unix
        ):
            raise ComparisonError(
                "scratch process memory sample or configured bound changed"
            )
        own_process_id = non_protected[0]["pid"]
        previous_unix = unix
        sampled_own.append(own)
    process = memory.get("process_observation")
    if (
        process != samples[-1]
        or memory.get("maximum_sampled_own_bytes") != max(sampled_own)
        or max(sampled_own) > OWN_PROCESS_LIMIT_BYTES
        or _finite(memory.get("torch_peak_allocated_bytes"), positive=True)
        > ALLOCATOR_LIMIT_BYTES
        or _finite(memory.get("torch_peak_reserved_bytes"), positive=True)
        > ALLOCATOR_LIMIT_BYTES
        or _finite(memory.get("torch_allocated_bytes"), positive=True)
        > ALLOCATOR_LIMIT_BYTES
        or _finite(memory.get("torch_reserved_bytes"), positive=True)
        > ALLOCATOR_LIMIT_BYTES
    ):
        raise ComparisonError("scratch memory ceiling evidence changed")
    barrier = _json(barrier_path)
    if barrier != {
        "scratch_preflight_sha256": sha(scratch_path),
        "initialization_report_sha256": sha(report_path),
        "initialization_evidence_sha256": sha(evidence_path),
        "cuda_ridge_validation_sha256": sha(solver_path),
        "cuda_ridge_journal_sha256": sha(journal_path),
        "cuda_ridge_layer_evidence_sha256": sha(
            root / "cuda-ridge-layer-evidence.jsonl"
        ),
        "production_rebuild_required": True,
        "passed": True,
        "quality_certified": False,
    }:
        raise ComparisonError("scratch barrier binding changed")
    return {
        "report": binding(report_path),
        "evidence": binding(evidence_path),
        "scratch": binding(scratch_path),
        "barrier": binding(barrier_path),
        "initialization_sha256": canonical(report),
        "solver_validation": binding(solver_path),
        "solver_validation_sha256": solver_validation_sha256,
        "solver_evidence_sha256": solver_evidence_sha256,
        "granite_manifest_sha256": before["manifest_sha256"],
    }


def _lifecycle(run: Path, protocol_path: Path) -> dict[str, Any]:
    if not run.is_dir() or (run / "FAILED.json").exists():
        raise ComparisonError("run is absent or failed")
    protocol_sha = sha(protocol_path)
    result_path = run / "result.json"
    result, work, done = (
        _json(result_path),
        _json(run / "WORK-COMPLETE.json"),
        _json(run / "DONE.json"),
    )
    exit_record = _json(run.with_suffix(".exit.json"))
    result_sha = sha(result_path)
    if (
        result
        != {
            "schema": "phi-granite-natural-pilot-result/v3",
            "updates": 128,
            "source_captures": 160,
            "initialization_cases": 16,
            "scratch_updates": 1,
            "post_update_lifetime_barriers": 128,
            "post_update_lifetime_barrier": POST_UPDATE_LIFETIME_BARRIER,
            "memory_lifetime_probe_acceptance_sha256": (
                MEMORY_PROBE_ACCEPTANCE_SHA256
            ),
            "validation_cases_per_endpoint": 32,
            "protocol_sha256": protocol_sha,
            "quality_certified": False,
            "promotion_allowed": False,
        }
        or set(work)
        != {
            "unix",
            "pid",
            "result_sha256",
            "protocol_sha256",
            "quality_certified",
            "promotion_allowed",
        }
        or work.get("protocol_sha256") != protocol_sha
        or work.get("result_sha256") != result_sha
        or work.get("quality_certified") is not False
        or work.get("promotion_allowed") is not False
        or done
        != {
            "result_sha256": result_sha,
            "protocol_sha256": protocol_sha,
            "driver_pid": done.get("driver_pid"),
            "exit_code": 0,
            "lock_released": True,
            "quality_certified": False,
        }
        or not isinstance(done.get("driver_pid"), int)
        or work.get("pid") != done["driver_pid"]
        or _finite(work.get("unix"), positive=True) <= 0
        or exit_record.get("pid") != done["driver_pid"]
        or exit_record.get("returncode") != 0
        or exit_record.get("error") is not None
        or exit_record.get("driver_running") is not False
        or exit_record.get("protocol_sha256") != protocol_sha
        or exit_record.get("quality_certified") is not False
    ):
        raise ComparisonError("terminal lifecycle evidence changed")
    _cleanup(run / "source/cleanup.json", label="source")
    _cleanup(
        run / "initialization_scratch/cleanup.json", label="initialization scratch"
    )
    _cleanup(run / "recipient/cleanup.json", label="recipient")
    return {
        "result": binding(result_path),
        "work_complete": binding(run / "WORK-COMPLETE.json"),
        "done": binding(run / "DONE.json"),
        "outer_exit": binding(run.with_suffix(".exit.json")),
    }


def _captures(
    run: Path, payload: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    source = run / "source"
    before = _manifest(source / "parameter-before.json", label="source before")
    after = _manifest(source / "parameter-after.json", label="source after")
    if before != after:
        raise ComparisonError("frozen source model changed")
    captures = _json(source / "captures.json")
    cases = payload["cases"]
    if not isinstance(captures, dict) or set(captures) != {
        case["id"] for case in cases
    }:
        raise ComparisonError("source capture inventory changed")
    process_ids: set[int] = set()
    for case in cases:
        capture = captures[case["id"]]
        prefix = case["render_checks"]["phi3"]["prefix_ids"]
        proof = capture.get("prefill_proof", {})
        _bound_remote(capture.get("file"), label="source capture")
        if (
            capture.get("article_sha256") != case["article_sha256"]
            or capture.get("shape") != [32, prefix["count"], 6144]
            or _finite(capture.get("source_prefill_seconds"), positive=True) <= 0
            or set(proof)
            != {
                "input_tokens",
                "consumed_input_ids",
                "input_ids_sha256",
                "resulting_cache_tokens",
            }
            or proof.get("input_tokens") != prefix["count"]
            or proof.get("resulting_cache_tokens") != prefix["count"]
            or canonical(proof.get("consumed_input_ids")) != prefix["sha256"]
            or proof.get("input_ids_sha256")
            != canonical([proof.get("consumed_input_ids")])
        ):
            raise ComparisonError("source capture identity or prefix proof changed")
        process_ids.add(
            _validate_forward_trace(
                capture.get("source_only_trace"),
                proof=proof,
                model_id="phi3",
                purpose="source-prefix-capture",
                cache_present=False,
                cache_seq_length=0,
                prefix_tokens=prefix["count"],
            )
        )
    if len(process_ids) != 1:
        raise ComparisonError("source captures crossed process identity")
    return captures, {
        "captures": binding(source / "captures.json"),
        "parameter_manifest_sha256": before["manifest_sha256"],
    }


def _training(
    run: Path,
    payload: Mapping[str, Any],
    captures: Mapping[str, Any],
    initialization: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    root = run / "recipient/training"
    rows = _jsonl(root / "updates.jsonl")
    schedule = payload["training_order"]
    if len(rows) != 128 or len(schedule) != 128:
        raise ComparisonError("training update count changed")
    totals = Counter()
    process_ids: set[int] = set()
    for row, expected in zip(rows, schedule, strict=True):
        case = next(
            case for case in payload["cases"] if case["id"] == expected["case_id"]
        )
        if any(row.get(key) != expected[key] for key in ("step", "block", "case_id")):
            raise ComparisonError("training order changed")
        process_ids.add(_validate_training_row(row, case, captures[row["case_id"]]))
        for key in (
            "teacher_forward_calls",
            "mapped_forward_calls",
            "source_mappings",
            "optimizer_updates",
        ):
            if row.get(key) != 1:
                raise ComparisonError("training call count changed")
            totals[key] += 1
    if set(totals.values()) != {128} or len(process_ids) != 1:
        raise ComparisonError("training aggregate calls changed")
    summary = _json(root / "training-summary.json")
    if summary.get("initialization_sha256") != initialization["initialization_sha256"]:
        raise ComparisonError("production initializer lineage changed")
    solver_path = root / "cuda-ridge-validation.json"
    journal_path = root / "cuda-ridge-journal.json"
    solver_validation = _json(solver_path)
    repair_journal = _json(journal_path)
    if (
        _solver_validation(solver_validation)
        != initialization["solver_validation_sha256"]
        or _repair_journal(
            repair_journal,
            protocol,
            root / "cuda-ridge-layer-evidence.jsonl",
            solver_validation,
        )
        != initialization["solver_evidence_sha256"]
        or summary.get("solver_validation_sha256")
        != initialization["solver_validation_sha256"]
        or summary.get("cuda_ridge_validation") != binding(solver_path)
        or summary.get("cuda_ridge_journal") != binding(journal_path)
    ):
        raise ComparisonError("production CUDA solver replay changed")
    for key in (
        "first_loss",
        "last_loss",
        "minimum_pre_clip_grad_norm",
        "maximum_pre_clip_grad_norm",
    ):
        _finite(summary.get(key), positive="grad_norm" in key)
    checkpoints = summary.get("checkpoints")
    if not isinstance(checkpoints, dict) or set(checkpoints) != {"0", "128"}:
        raise ComparisonError("checkpoint inventory changed")
    _validate_checkpoint_inventory(root)
    before = _manifest(root / "adapter-before.json", label="adapter before")
    after = _manifest(root / "adapter-after.json", label="adapter after")
    expected_manifests = {"0": before, "128": after}
    for step, record in checkpoints.items():
        _bound_remote(record, label=f"step {step} checkpoint")
        metadata = _json(root / f"step-{int(step):05d}.json")
        if metadata != record:
            raise ComparisonError("checkpoint metadata differs from training summary")
        _validate_checkpoint(
            root / f"step-{int(step):05d}.pt",
            record,
            int(step),
            protocol,
            initialization["initialization_sha256"],
            initialization["solver_validation_sha256"],
            expected_manifests[step],
        )
    barrier = _json(root / "ENDPOINT-FROZEN.json")
    barrier_time = _finite(barrier.get("unix"), positive=True)
    if (
        barrier.get("checkpoint") != checkpoints["128"]
        or barrier.get("quality_certified") is not False
        or barrier.get("validation_outcomes_observed") is not False
        or summary.get("sole_evaluation_step") != 128
    ):
        raise ComparisonError("sole endpoint freeze barrier changed")
    _validate_training_summary(summary, totals, after)
    if before["manifest_sha256"] == after["manifest_sha256"]:
        raise ComparisonError("trained adapter did not change")
    return {
        "updates": binding(root / "updates.jsonl"),
        "summary": binding(root / "training-summary.json"),
        "barrier": binding(root / "ENDPOINT-FROZEN.json"),
        "barrier_unix": barrier_time,
        "solver_validation": binding(solver_path),
        "repair_journal": binding(journal_path),
        "checkpoints": checkpoints,
        "before_manifest": before,
        "after_manifest": after,
    }


def _recipient_result(
    run: Path, training: Mapping[str, Any], protocol: Mapping[str, Any]
) -> dict[str, Any]:
    path = run / "recipient/result.json"
    value = _json(path)
    results = value.get("results")
    if (
        value.get("models_frozen") is not True
        or value.get("source_files_unchanged") is not True
        or value.get("quality_certified") is not False
        or value.get("promotion_allowed") is not False
        or not isinstance(results, dict)
        or set(results) != {"parent", "endpoint"}
    ):
        raise ComparisonError("recipient result envelope changed")
    for label, checkpoint in (
        ("parent", training["checkpoints"]["0"]),
        ("endpoint", training["checkpoints"]["128"]),
    ):
        result = results[label]
        local = run / f"recipient/{label}/measurements.jsonl"
        if (
            result.get("rows") != 32
            or result.get("checkpoint") != checkpoint
            or result.get("measurements", {}).get("bytes") != local.stat().st_size
            or result.get("measurements", {}).get("sha256") != sha(local)
        ):
            raise ComparisonError(f"{label} recipient result binding changed")
    return binding(path)


def _validate_progress(rows: Sequence[Mapping[str, Any]], barrier_unix: float) -> None:
    stages = {
        "source_capture",
        "initialization_teacher",
        "scratch_update",
        "training",
        "parent",
        "endpoint",
    }
    selected = [row for row in rows if row.get("progress", {}).get("stage") in stages]
    expected = [
        *(("source_capture", completed, 160) for completed in range(1, 161)),
        *(("initialization_teacher", completed, 16) for completed in range(1, 17)),
        ("scratch_update", 1, 1),
        *(("training", completed, 128) for completed in range(1, 129)),
        *(("parent", completed, 32) for completed in range(1, 33)),
        *(("endpoint", completed, 32) for completed in range(1, 33)),
    ]
    observed = [
        (
            row.get("progress", {}).get("stage"),
            row.get("progress", {}).get("completed"),
            row.get("progress", {}).get("total"),
        )
        for row in selected
    ]
    validation = [
        row
        for row in selected
        if row.get("progress", {}).get("stage") in {"parent", "endpoint"}
    ]
    if observed != expected or any(
        _finite(row.get("unix")) < barrier_unix for row in validation
    ):
        raise ComparisonError(
            "ordered execution progress or endpoint freeze barrier changed"
        )


def _validate_measurement_identity(
    rows: Sequence[Mapping[str, Any]],
    cases: Sequence[Mapping[str, Any]],
    label: str,
    checkpoint_sha256: str,
) -> None:
    if (
        len(rows) != 32
        or [row.get("case_id") for row in rows] != [case["id"] for case in cases]
        or any(row.get("endpoint") != label for row in rows)
        or any(row.get("checkpoint_sha256") != checkpoint_sha256 for row in rows)
    ):
        raise ComparisonError(f"{label} validation inventory changed")


def _validate_native_replay(
    parent: Mapping[str, Any],
    endpoint: Mapping[str, Any],
) -> None:
    if (
        parent["case_id"] != endpoint["case_id"]
        or parent["target_ids"] != endpoint["target_ids"]
        or parent["native_argmax"] != endpoint["native_argmax"]
        or not isinstance(parent["native_logits_sha256"], str)
        or len(parent["native_logits_sha256"]) != 64
        or parent["native_logits_sha256"] != endpoint["native_logits_sha256"]
        or abs(parent["native_nll"] - endpoint["native_nll"]) > PARITY["nll_tolerance"]
        or abs(
            parent["arms"]["native_cached"]["kl"]
            - endpoint["arms"]["native_cached"]["kl"]
        )
        > PARITY["kl_tolerance"]
    ):
        raise ComparisonError("parent/endpoint native Granite reference changed")


def _validation(
    run: Path,
    payload: Mapping[str, Any],
    captures: dict[str, Any],
    training: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    validator = _load_old_validator()
    cases = [
        case for case in payload["cases"] if case["id"] in payload["validation_ids"]
    ]
    wrong = {row["case_id"]: row for row in payload["wrong_source_evidence"]}
    progress = _jsonl(run / "resource-observations.jsonl")
    _validate_progress(progress, float(training["barrier_unix"]))
    parsed: dict[str, list[dict[str, Any]]] = {}
    evidence: dict[str, Any] = {}
    recipient = run / "recipient"
    expected_manifests = {
        "parent": training["before_manifest"],
        "endpoint": training["after_manifest"],
    }
    expected_checkpoints = {
        "parent": training["checkpoints"]["0"]["sha256"],
        "endpoint": training["checkpoints"]["128"]["sha256"],
    }
    for label in ("parent", "endpoint"):
        root = recipient / label
        rows = _jsonl(root / "measurements.jsonl")
        _validate_measurement_identity(rows, cases, label, expected_checkpoints[label])
        control_evidence = _validate_control_evidence(
            root, expected_candidate_manifest=expected_manifests[label]
        )
        # The frozen validator's legacy "gh200" argument selects its five-arm schema;
        # actual worker and GPU identity are validated from this pilot's protocol/lifecycle.
        parsed[label] = [
            validator._validate_row(row, case, "granite", "gh200", captures, wrong)
            for row, case in zip(rows, cases, strict=True)
        ]
        evidence[label] = {
            "measurements": binding(root / "measurements.jsonl"),
            **control_evidence,
        }
    for parent, endpoint in zip(parsed["parent"], parsed["endpoint"], strict=True):
        _validate_native_replay(parent, endpoint)
    return parsed, evidence


def score_rows(
    parent: Sequence[Mapping[str, Any]], endpoint: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    if len(parent) != 32 or len(endpoint) != 32:
        raise ComparisonError("decision requires exactly 32 paired rows")
    buckets: dict[str, Any] = {}
    all_pass = True
    for bucket in BUCKETS:
        pairs = [
            (a, b)
            for a, b in zip(parent, endpoint, strict=True)
            if a.get("bucket") == bucket and b.get("bucket") == bucket
        ]
        if len(pairs) != 16:
            raise ComparisonError("decision bucket inventory changed")
        p_map = [a["arms"]["mapped_correct_source"] for a, _ in pairs]
        e_map = [b["arms"]["mapped_correct_source"] for _, b in pairs]
        gap_gain = fmean(row["nll_delta"] for row in p_map) - fmean(
            row["nll_delta"] for row in e_map
        )
        kl_gain = fmean(row["kl"] for row in p_map) - fmean(row["kl"] for row in e_map)
        joint = sum(
            e["nll_delta"] < p["nll_delta"] and e["kl"] < p["kl"]
            for p, e in zip(p_map, e_map, strict=True)
        )
        control_means: dict[str, Any] = {}
        for control in (
            "physical_source_zero",
            "shuffled_source",
            "frozen_untrained_mapper",
        ):
            control_rows = [row["arms"][control] for _, row in pairs]
            control_means[control] = {
                "nll_advantage": fmean(row["arm_nll"] for row in control_rows)
                - fmean(row["arm_nll"] for row in e_map),
                "kl_advantage": fmean(row["kl"] for row in control_rows)
                - fmean(row["kl"] for row in e_map),
            }
        beat_all = sum(
            all(
                e["arms"]["mapped_correct_source"]["arm_nll"]
                < e["arms"][control]["arm_nll"]
                and e["arms"]["mapped_correct_source"]["kl"] < e["arms"][control]["kl"]
                for control in (
                    "physical_source_zero",
                    "shuffled_source",
                    "frozen_untrained_mapper",
                )
            )
            for _, e in pairs
        )
        criteria = {
            "mean_nll_gap_improvement_at_least_0_10": gap_gain >= 0.1,
            "mean_teacher_kl_improvement_at_least_0_10": kl_gain >= 0.1,
            "joint_improved_cases_at_least_10": joint >= 10,
            "mapped_mean_beats_each_control": all(
                values["nll_advantage"] > 0 and values["kl_advantage"] > 0
                for values in control_means.values()
            ),
            "cases_beating_all_controls_at_least_10": beat_all >= 10,
        }
        absolute = {
            "mean_nll_gap_at_most_0_02": fmean(row["nll_delta"] for row in e_map)
            <= 0.02,
            "mean_teacher_kl_at_most_0_02": fmean(row["kl"] for row in e_map) <= 0.02,
        }
        all_pass = all_pass and all(criteria.values())
        buckets[bucket] = {
            "mean_nll_gap_improvement": gap_gain,
            "mean_teacher_kl_improvement": kl_gain,
            "joint_improved_cases": joint,
            "control_mean_advantages": control_means,
            "cases_beating_all_controls": beat_all,
            "relative_criteria": criteria,
            "absolute_diagnostics": absolute,
        }
    return {
        "buckets": buckets,
        "relative_pilot_criteria_passed": all_pass,
        "quality_certified": False,
        "route_qualified": False,
        "promotion_allowed": False,
    }


def compare(run: Path, protocol_path: Path) -> dict[str, Any]:
    protocol, payload, protocol_path = _inputs(protocol_path)
    lifecycle = _lifecycle(run, protocol_path)
    captures, source = _captures(run, payload)
    initialization = _initialization_scratch(run, payload, captures, protocol)
    training = _training(run, payload, captures, initialization, protocol)
    rows, validation = _validation(run, payload, captures, training, protocol)
    validation["recipient_result"] = _recipient_result(run, training, protocol)
    decision = score_rows(rows["parent"], rows["endpoint"])
    recipient = run / "recipient"
    recipient_before = _manifest(
        recipient / "parameter-before.json", label="recipient before"
    )
    recipient_after = _manifest(
        recipient / "parameter-after.json", label="recipient after"
    )
    if (
        recipient_before != recipient_after
        or recipient_before["manifest_sha256"]
        != initialization["granite_manifest_sha256"]
    ):
        raise ComparisonError(
            "frozen Granite recipient changed or differs across phases"
        )
    result = {
        "schema": SCHEMA,
        "protocol": binding(protocol_path),
        "data": binding(STUDY / "cases-v1.json"),
        "run": str(run.resolve()),
        "lifecycle": lifecycle,
        "source": source,
        "initialization": initialization,
        "training": training,
        "validation": validation,
        "decision": decision,
        "recipient_manifest_sha256": recipient_before["manifest_sha256"],
        "quality_certified": False,
        "route_qualified": False,
        "promotion_allowed": False,
    }
    del protocol
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise ComparisonError("comparison output must be exclusive")
    result = compare(args.run, args.protocol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
