"""Independent comparator for the prospective Qwen-to-Phi multisource receiver."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import fmean
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "qwen-phi-multisource-receiver-comparison/v1"
PROTOCOL_SCHEMA = "qwen-phi-multisource-receiver-protocol/v1"
RESULT_SCHEMA = "qwen-phi-multisource-receiver-result/v1"
REFERENCE = "primary_monotone"
TREATMENT = "multisource"
CANDIDATES = (REFERENCE, TREATMENT)
BUCKETS = ("approximately-256", "approximately-512")
CONTROLS = (
    "physical_source_zero",
    "shuffled_source",
    "frozen_untrained_mapper",
)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
VALIDATOR_SHA = "bb550fab1897a202dea593e8a6179830c37aa1d01b4a872761626fb38c0c2a88"
BASELINE_PROTOCOL_SHA = "703f4a14e62a31b0e869287e8b904e07577230bf06ce1f36af11a356c2598262"
BASELINE_CHECKPOINT_SHA = "37159f2362d905f733c29b2ddd175a69b9189b034e9636238f5ef5926cc7d270"
BASELINE_HASHES = {
    "adapter_after": "167285b1281e9476f856ce3f523af6efe19f9c0226fbbb67bef5f6b571190b3f",
    "endpoint": "8563adfc5e995f41c70949ef0f7c78175161c813f4c8447843147945158cb5b5",
    "endpoints_frozen": "fde89ca0e3ebfc4220782f71d8b4f042df5a52adfa43b14d3854ca6cf36a7b43",
    "independent_acceptance": "84dfa2d596393f2445115f39b4baf1b56b497d5d0588c91a4d828b64fcb70fef",
    "initialization_inputs": "2b14d4a555d283602933f72e40eb7d8d46d65cb0abe16c537b0f4108eafe57a9",
    "initialization_layers": "c701afd9237ef4bd8caf929acdc2992aca1f4fad78c0cdee1fbbe15590dfa2d4",
    "initialization_report": "6e2978c4942918f1853ece5a853d157ab762053c9093cd31af496c0ff6c3621e",
    "physical_closure": "0036efde2c083b3310bb17485537723613f1829c3e10125cd9a1d369bd635417",
    "protocol": BASELINE_PROTOCOL_SHA,
    "training_summary": "a6647b641d6e6f7a143aebf34779c64f2d9b549c5ca136479b192e427980e765",
    "updates": "ee866bb37cf482cdc3e360661c8063827fec6754458d429976108777d1eccd87",
}
PROBE_ACCEPTANCE_SHA = "b675c1eb23bab38f272e80fdae41a7992b3187d80742d1066715fb647e616a67"
HERE = Path(__file__).resolve().parent
RETRY_PROTOCOL_SHA = "98df90e88c43feb41322560bba31739d753fbf202ea21e28da9fbb1eace83d98"
RETRY_STUDY_ROOT = "qwen-phi-multisource-receiver-v1-initialization-retry-v1"
ORIGINAL_CONSUMER = HERE.parent / "upload-v1" / "compare_receiver.py"
ORIGINAL_CONSUMER_SHA = "4e321317ff50c0f325a124b4f11e215679a1d2378479cdfe46f39a5622a4fa16"
CONTROL_SCHEMA = "qwen-phi-multisource-untrained-control/v1"
CONTROL_BUFFERS = [
    "selected",
    "x_mean",
    "x_scale",
    "y_mean",
    "y_scale",
    "companion_targets",
    "companion_selected",
    "companion_mean",
    "companion_scale",
]
CONTROL_PARAMETERS = [
    "bias",
    "companion_encoder",
    "decoder",
    "encoder",
    "film_scale_bias",
    "film_scale_weight",
    "film_shift_bias",
    "film_shift_weight",
    "residual_down",
    "residual_up",
]
COMPANION_TARGETS = [
    3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
    23, 24, 25, 26, 28, 29, 30,
]
COMPANION_SOURCES = [
    3, 5, 6, 7, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25,
    26, 27, 28, 29, 32, 33, 34,
]
PRIMARY_MAPPING = [
    1, 1, 2, 2, 7, 7, 8, 8, 9, 9, 9, 22, 22, 22, 22, 23, 23, 23, 23,
    26, 26, 27, 27, 27, 30, 30, 30, 30, 30, 35, 35, 35,
]
DEPTH_MAPPING = [
    0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20,
    21, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35,
]
DIMENSIONS = {
    "source_layers": 36, "source_width": 2048, "target_layers": 32,
    "target_width": 6144, "rank": 256, "residual_rank": 64,
}
MULTISOURCE = {
    "companion_seed": 2026100205,
    "untrained_control_seed": 2026100207,
    "untrained_companion_seed": 2026100207,
    "treated_targets": COMPANION_TARGETS,
    "untreated_targets": [0, 1, 2, 7, 8, 27, 31],
    "companion_map": DEPTH_MAPPING,
    "parameters": 110_444_544,
    "companion_parameters": 13_107_200,
    "combination": "add_companion_to_base_latent_before_alignment",
}
CODE_NAMES = {
    "driver": "pilot_driver.py",
    "selected_layer_training": "selected_layer_training.py",
    "base_driver": "base_driver.py",
    "runtime": "transfer_runtime.py",
    "scoring": "continuation_scoring.py",
    "controls": "transfer_controls.py",
    "prepare": "prepare_data.py",
    "training": "train_core.py",
    "objective_switch": "objective_switch.py",
    "roster_runtime": "roster_runtime.py",
    "resource_guard": "resource_guard.py",
    "mesh_adapter": "mesh_adapter.py",
    "mesh_architectures": "mesh_architectures.py",
    "mesh_rendering": "mesh_rendering.py",
    "fresh_initializer": "fresh_adapter_init.py",
    "multisource_initializer": "multisource_init.py",
    "multisource_adapter": "multisource_adapter.py",
    "reference_driver": "reference_pilot.py",
    "measurement_validator": "frozen_measurement_validator.py",
}


class ReceiverComparisonError(ValueError):
    """Raised when receiver evidence or provenance is incomplete."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha(path)}


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _json(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        raise ReceiverComparisonError(f"missing regular JSON file: {path}")
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ReceiverComparisonError(f"invalid JSON: {path}") from error


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        raise ReceiverComparisonError(f"missing regular JSONL file: {path}")
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    except (OSError, json.JSONDecodeError) as error:
        raise ReceiverComparisonError(f"invalid JSONL: {path}") from error
    if any(not isinstance(row, dict) for row in rows):
        raise ReceiverComparisonError("JSONL row changed")
    return rows


def _bound(value: Any, label: str) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or set(value) != {"path", "bytes", "sha256"}
        or not isinstance(value.get("path"), str)
        or not value["path"]
        or isinstance(value.get("bytes"), bool)
        or not isinstance(value.get("bytes"), int)
        or value["bytes"] <= 0
        or not isinstance(value.get("sha256"), str)
        or len(value["sha256"]) != 64
    ):
        raise ReceiverComparisonError(f"{label} binding changed")
    return value


def _local_binding(value: Any, path: Path, label: str) -> None:
    record = _bound(value, label)
    if record["bytes"] != path.stat().st_size or record["sha256"] != sha(path):
        raise ReceiverComparisonError(f"{label} binding changed")


def _staged(protocol_path: Path, filename: str) -> Path:
    staged = protocol_path.parent / "upload-v1" / filename
    return staged if staged.is_file() else protocol_path.parent / filename


def _nonqualifying(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ReceiverComparisonError(f"{label} publication flags changed")


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReceiverComparisonError(f"{label} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ReceiverComparisonError(f"{label} is not finite")
    return result


def validate_treatment_control(value: Any) -> dict[str, Any]:
    """Validate the exact architecture-matched multisource control receipt."""
    expected_keys = {
        "schema",
        "seed",
        "companion_seed",
        "adapter_class",
        "copied_buffers",
        "fresh_trainable_parameter_names",
        "fresh_trainable_parameters",
        "companion_target_layers",
        "companion_source_layers",
        "companion_parameter_count",
        "normalization_sha256",
        "endpoint_parameters_copied",
        "buffer_storage_aliased",
        "parameter_storage_aliased",
        "all_parameters_frozen",
        "finite",
        *FLAGS,
    }
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ReceiverComparisonError("multisource control schema changed")
    digest = value.get("normalization_sha256")
    if (
        value.get("schema") != CONTROL_SCHEMA
        or value.get("seed") != 2026100207
        or value.get("companion_seed") != 2026100207
        or value.get("adapter_class") != "MultisourcePositionAwareAdapter"
        or value.get("copied_buffers") != CONTROL_BUFFERS
        or value.get("fresh_trainable_parameter_names") != CONTROL_PARAMETERS
        or value.get("fresh_trainable_parameters") != 110_444_544
        or value.get("companion_target_layers") != COMPANION_TARGETS
        or value.get("companion_source_layers") != COMPANION_SOURCES
        or value.get("companion_parameter_count") != 13_107_200
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        or value.get("endpoint_parameters_copied") is not False
        or value.get("buffer_storage_aliased") is not False
        or value.get("parameter_storage_aliased") is not False
        or value.get("all_parameters_frozen") is not True
        or value.get("finite") is not True
        or any(value.get(key) is not False for key in FLAGS)
    ):
        raise ReceiverComparisonError("multisource control construction changed")
    return value


def _manifest_value(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ReceiverComparisonError(f"{label} manifest nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    tensors = value.get("tensors")
    if (
        observed != canonical(body)
        or not isinstance(tensors, list)
        or value.get("tensor_count") != len(tensors)
        or any(not isinstance(row, dict) or row.get("finite") is not True for row in tensors)
    ):
        raise ReceiverComparisonError(f"{label} manifest changed")
    return value


def _load_validator(protocol_path: Path, protocol: Mapping[str, Any]) -> Any:
    path = _staged(protocol_path, "frozen_measurement_validator.py")
    if sha(path) != VALIDATOR_SHA:
        raise ReceiverComparisonError("frozen measurement validator changed")
    code_binding = protocol.get("code", {}).get("measurement_validator")
    if code_binding is not None:
        _local_binding(code_binding, path, "measurement validator")
    spec = importlib.util.spec_from_file_location("receiver_measurement_validator", path)
    if spec is None or spec.loader is None:
        raise ReceiverComparisonError("cannot load measurement validator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _parity(row: Mapping[str, Any]) -> dict[str, Any]:
    value = row.get("arms", {}).get("native_cached", {}).get("parity")
    keys = {
        "maximum_abs_logit_delta",
        "exact_argmax",
        "maximum_abs_nll_delta",
        "kl",
        "passed",
        "original_strict_gate_passed",
    }
    if not isinstance(value, dict) or set(value) != keys:
        raise ReceiverComparisonError("native parity evidence changed")
    nll = abs(_finite(value["maximum_abs_nll_delta"], "parity NLL"))
    kl = abs(_finite(value["kl"], "parity KL"))
    logit = _finite(value["maximum_abs_logit_delta"], "parity logit")
    exact = value["exact_argmax"]
    passed = exact is True and nll <= 1e-4 and kl <= 1e-5
    if (
        logit < 0
        or value["passed"] is not passed
        or value["original_strict_gate_passed"] is not passed
    ):
        raise ReceiverComparisonError("native parity arithmetic changed")
    return {**value, "passed": passed}


def _parsed_row(
    validator: Any,
    row: dict[str, Any],
    case: dict[str, Any],
    captures: dict[str, Any],
    wrong: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    parity = _parity(row)
    clone = dict(row)
    clone["arms"] = dict(row["arms"])
    cached = dict(clone["arms"]["native_cached"])
    cached["parity"] = {**cached["parity"], "passed": True, "exact_argmax": True}
    clone["arms"]["native_cached"] = cached
    parsed = validator._validate_row(clone, case, "phi3", "gh200", captures, wrong)
    parsed["parity"] = parity
    return parsed


def _schedule(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("training_schedule")
    if (
        not isinstance(rows, list)
        or len(rows) != 2048
        or rows != payload.get("training_order")
        or any(
            set(row) != {"step", "block", "case_id"}
            or row.get("step") != step
            or row.get("block") != (step - 1) // 128 + 1
            for step, row in enumerate(rows, 1)
        )
        or len({row["case_id"] for row in rows}) != 2048
    ):
        raise ReceiverComparisonError("one-pass TRAIN schedule changed")
    return [
        {"continuation_step": row["step"], "cumulative_step": row["step"],
         "epoch": 1, "case_id": row["case_id"]}
        for row in rows
    ]


def _proof_targets_match_render(proof: Any, rendered: Mapping[str, Any]) -> bool:
    """Crosslink scoring's nested-list digest to the flat rendered target binding."""

    if not isinstance(proof, dict):
        return False
    targets = proof.get("target_ids")
    target_binding = rendered.get("target_ids")
    return (
        isinstance(targets, list)
        and len(targets) == 64
        and all(not isinstance(token, bool) and isinstance(token, int) and token >= 0
                for token in targets)
        and isinstance(target_binding, dict)
        and target_binding.get("count") == 64
        and canonical(targets) == target_binding.get("sha256")
        and canonical([targets]) == proof.get("target_ids_sha256")
    )


def _protocol(
    value: Any, path: Path, expected_sha256: str, payload: Mapping[str, Any]
) -> Mapping[str, Any]:
    if expected_sha256 != RETRY_PROTOCOL_SHA or sha(path) != RETRY_PROTOCOL_SHA:
        raise ReceiverComparisonError("protocol changed")
    if sha(ORIGINAL_CONSUMER) != ORIGINAL_CONSUMER_SHA:
        raise ReceiverComparisonError("original frozen postprocessor changed")
    if not isinstance(value, dict) or value.get("schema") != PROTOCOL_SCHEMA:
        raise ReceiverComparisonError("protocol schema changed")
    protocol_keys = {
        "schema", "worker_id", "seed", "manifest", "data", "data_readiness", "plan",
        "code", "output_root", "lock", "cuda", "runtime_versions", "source_alias",
        "target_alias", "source_load_dtype", "target_load_dtype", "target_execution_dtype",
        "attention", "dimensions", "scored_tokens", "case_count", "train_cases",
        "dev_cases", "initialization_cases", "initialization_case_ids_sha256",
        "training_schedule_sha256", "evaluation_case_ids_sha256", "training_capture_index",
        "training_arms", "evaluation_candidates", "measurement_arms", "mappings",
        "initialization", "optimizer", "objective", "updates_per_arm", "checkpoint_steps",
        "endpoint_step", "stage_timeout_seconds", "timeout_seconds",
        "operator_timeout_seconds", "parity", "layer_audit_result", "frozen_mappings",
        "layer_audit_acceptance", "data_independent_readiness", "native_domain_reference",
        "postprocessor", "evaluation_before_endpoints_frozen", "training_authorized",
        "comparison_gates", "absolute_references", "baseline_reference", "multisource",
        "probe_acceptance", *FLAGS,
    }
    if set(value) != protocol_keys:
        raise ReceiverComparisonError("protocol key set changed")
    _nonqualifying(value, "protocol")
    expected = {
        "worker_id": "gh200",
        "seed": 2026100111,
        "source_alias": "qwen3",
        "target_alias": "phi3",
        "source_load_dtype": "float16",
        "target_load_dtype": "float16",
        "target_execution_dtype": "float32",
        "attention": "eager",
        "scored_tokens": 64,
        "dimensions": DIMENSIONS,
        "case_count": 2112,
        "train_cases": 2048,
        "dev_cases": 64,
        "initialization_cases": 16,
        "training_arms": [TREATMENT],
        "evaluation_candidates": list(CANDIDATES),
        "updates_per_arm": 2048,
        "objective": "pure_kl",
        "checkpoint_steps": [2048],
        "endpoint_step": 2048,
        "evaluation_before_endpoints_frozen": False,
        "training_authorized": True,
        "measurement_arms": [
            "native_cached", "mapped_correct_source", "physical_source_zero",
            "shuffled_source", "frozen_untrained_mapper",
        ],
        "mappings": {name: PRIMARY_MAPPING for name in CANDIDATES},
        "multisource": MULTISOURCE,
        "stage_timeout_seconds": {"source": 1200, "training": 9000, "evaluation": 1800},
        "timeout_seconds": 14_400,
        "operator_timeout_seconds": 14_460,
        "parity": {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5},
    }
    if any(value.get(key) != wanted for key, wanted in expected.items()):
        raise ReceiverComparisonError("protocol scientific contract changed")
    if (
        value.get("initialization")
        != {"seed": 2026100112, "ridge": 0.01, "maximum_tokens": 16_384}
        or value.get("optimizer")
        != {"name": "AdamW", "lr": 1e-5, "eps": 1e-6,
            "weight_decay": 0.01, "foreach": False, "clip_norm": 1.0}
        or value.get("comparison_gates")
        != {
            "minimum_mean_kl_gain": 0.10,
            "minimum_paired_kl_improvements": 20,
            "maximum_mean_nll_degradation": 0.05,
            "maximum_large_nll_degradations": 8,
            "large_nll_degradation_threshold": 0.10,
            "minimum_cases_beating_all_controls": 20,
            "required_native_parity_passes": 32,
        }
        or value.get("absolute_references")
        != {"maximum_mean_mapped_nll_delta": 0.02, "maximum_mean_native_kl": 0.02}
        or value.get("initialization_case_ids_sha256")
        != canonical(payload["initialization_ids"])
        or value.get("training_schedule_sha256") != canonical(_schedule(payload))
        or value.get("evaluation_case_ids_sha256") != canonical(payload["validation_ids"])
    ):
        raise ReceiverComparisonError("protocol gates or data digests changed")
    for key in (
        "manifest", "data", "data_readiness", "plan", "training_capture_index",
        "layer_audit_result", "frozen_mappings", "layer_audit_acceptance",
        "data_independent_readiness", "native_domain_reference", "postprocessor",
        "probe_acceptance",
    ):
        _bound(value.get(key), key)
    staged_files = {
        "manifest": "roster-manifest-v1.json",
        "data": "cases-v1.json",
        "data_readiness": "data-readiness-v1.json",
        "plan": "PLAN.md",
        "training_capture_index": "training-captures-v1.json",
        "layer_audit_result": "layer-audit-result.json",
        "frozen_mappings": "FROZEN-MAPPINGS.json",
        "layer_audit_acceptance": "layer-audit-acceptance.json",
        "data_independent_readiness": "data-independent-readiness-v1.json",
        "native_domain_reference": "native-domain-reference-v1.json",
        "probe_acceptance": "probe-acceptance.json",
    }
    for key, filename in staged_files.items():
        _local_binding(value[key], _staged(path, filename), key)
    code = value.get("code")
    if not isinstance(code, dict) or set(code) != set(CODE_NAMES):
        raise ReceiverComparisonError("bound code inventory changed")
    for key, filename in CODE_NAMES.items():
        _local_binding(code[key], _staged(path, filename), f"code {key}")
    _local_binding(value["postprocessor"], ORIGINAL_CONSUMER, "original postprocessor")
    output = Path(str(value.get("output_root")))
    expected_cuda = {
        "device": "cuda:0",
        "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "protected_pid": 25085,
        "minimum_free_bytes": 53_687_091_200,
        "allocator_limit_bytes": 47_244_640_256,
        "process_ceiling_bytes": 51_539_607_552,
        "disk_reserve_bytes": 32_212_254_720,
        "minimum_host_available_bytes": 68_719_476_736,
        "process_rss_ceiling_bytes": 68_719_476_736,
    }
    if (
        not output.is_absolute()
        or output.name != "gh200"
        or output.parent.name != "attempt-v1"
        or output.parent.parent.name != RETRY_STUDY_ROOT
        or value.get("lock")
        != {"path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769, "inode": 19190451}
        or value.get("cuda") != expected_cuda
        or value.get("runtime_versions")
        != {"MarkupSafe": "2.0.1", "jinja2": "3.1.6", "tokenizers": "0.22.2",
            "torch": "2.7.0", "transformers": "4.57.3"}
    ):
        raise ReceiverComparisonError("protocol runtime contract changed")
    baseline = value.get("baseline_reference")
    expected_baseline = {
        "protocol", "endpoint", "initialization_report", "initialization_layers",
        "initialization_inputs", "updates", "training_summary", "physical_closure",
        "independent_acceptance", "endpoints_frozen", "adapter_after",
    }
    if not isinstance(baseline, dict) or set(baseline) != expected_baseline:
        raise ReceiverComparisonError("baseline reference inventory changed")
    for key, record in baseline.items():
        _bound(record, f"baseline {key}")
        if record["sha256"] != BASELINE_HASHES[key]:
            raise ReceiverComparisonError("baseline accepted binding changed")
    if (
        baseline["protocol"]["sha256"] != BASELINE_PROTOCOL_SHA
        or value["probe_acceptance"]["sha256"] != PROBE_ACCEPTANCE_SHA
    ):
        raise ReceiverComparisonError("baseline protocol changed")
    probe = _json(_staged(path, "probe-acceptance.json"))
    _nonqualifying(probe, "probe acceptance")
    if probe.get("classification") != "MULTISOURCE_PROBE_SUPPORTED":
        raise ReceiverComparisonError("multisource probe prerequisite changed")
    return value


def _baseline(
    protocol_path: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    records = protocol["baseline_reference"]
    local: dict[str, Path] = {}
    for key, record in records.items():
        suffix = Path(record["path"]).suffix
        local[key] = _staged(protocol_path, f"baseline-{key}{suffix}")
        _local_binding(record, local[key], f"baseline {key}")
    original, endpoint = _json(local["protocol"]), _json(local["endpoint"])
    initialization = _json(local["initialization_report"])
    updates = _jsonl(local["updates"])
    if (
        endpoint.get("arm") != REFERENCE
        or endpoint.get("optimizer_updates") != 2048
        or endpoint.get("checkpoint", {}).get("sha256") != BASELINE_CHECKPOINT_SHA
        or endpoint.get("training_schedule_sha256")
        != protocol["training_schedule_sha256"]
        or endpoint.get("training_capture_index_sha256")
        != protocol["training_capture_index"]["sha256"]
        or endpoint.get("initialization_case_ids_sha256")
        != protocol["initialization_case_ids_sha256"]
        or initialization.get("initialization_case_ids") != payload["initialization_ids"]
        or initialization.get("seed") != 2026100112
        or original.get("optimizer") != protocol["optimizer"]
        or original.get("objective") != "pure_kl"
        or len(updates) != 2048
        or [row.get("case_id") for row in updates]
        != [row["case_id"] for row in _schedule(payload)]
    ):
        raise ReceiverComparisonError("baseline training lineage changed")
    for row in updates:
        _nonqualifying(row, "baseline TRAIN row")
    frozen = _json(local["endpoints_frozen"])
    if frozen.get("endpoints", {}).get(REFERENCE) != endpoint:
        raise ReceiverComparisonError("baseline endpoint freeze changed")
    physical, acceptance = _json(local["physical_closure"]), _json(local["independent_acceptance"])
    adapter_after = _manifest_value(_json(local["adapter_after"]), "baseline adapter after")
    _nonqualifying(physical, "baseline physical closure")
    _nonqualifying(acceptance, "baseline independent acceptance")
    return endpoint, {
        "bindings": records,
        "initialization": initialization,
        "initialization_layers": _jsonl(local["initialization_layers"]),
        "initialization_inputs": _json(local["initialization_inputs"]),
        "training_summary": _json(local["training_summary"]),
        "physical_closure": physical,
        "independent_acceptance": acceptance,
        "adapter_manifest_sha256": adapter_after["manifest_sha256"],
    }


def _captures(
    run: Path, protocol_path: Path, protocol: Mapping[str, Any], payload: Mapping[str, Any]
) -> dict[str, Any]:
    reused_path = _staged(protocol_path, "training-captures-v1.json")
    _local_binding(protocol["training_capture_index"], reused_path, "training captures")
    reused, fresh = _json(reused_path), _json(run / "source/captures.json")
    if not isinstance(reused, dict) or not isinstance(fresh, dict):
        raise ReceiverComparisonError("capture inventory changed")
    if (
        set(reused) != set(payload["training_ids"])
        or set(fresh) != set(payload["validation_ids"])
        or set(reused) & set(fresh)
    ):
        raise ReceiverComparisonError("capture reuse/new partition changed")
    return {**reused, **fresh}


def _manifest(path: Path, label: str) -> dict[str, Any]:
    return _manifest_value(_json(path), label)


def _initialization(
    root: Path,
    protocol: Mapping[str, Any],
    payload: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    report = _json(root / "initialization-report.json")
    inputs = _json(root / "initialization-inputs.json")
    rows = _jsonl(root / "initialization-layers.jsonl")
    _nonqualifying(report, "treatment initialization")
    _nonqualifying(inputs, "treatment initialization inputs")
    if (
        report.get("arm") != TREATMENT
        or report.get("seed") != 2026100112
        or report.get("initialization_case_ids") != payload["initialization_ids"]
        or report.get("evidence_rows") != 32
        or report.get("evidence_sha256") != sha(root / "initialization-layers.jsonl")
        or inputs.get("arm") != TREATMENT
        or inputs.get("initialization_case_ids_sha256")
        != canonical(payload["initialization_ids"])
        or len(inputs.get("rows", [])) != 16
        or len(inputs.get("declarations", [])) != 16
        or len(rows) != 32
    ):
        raise ReceiverComparisonError("treatment initialization inventory changed")
    baseline_inputs = baseline["initialization_inputs"]
    if (
        inputs.get("rows") != baseline_inputs.get("rows")
        or inputs.get("declarations") != baseline_inputs.get("declarations")
    ):
        raise ReceiverComparisonError("treatment initialization inputs differ from baseline")
    base_pre = [
        row for row in report.get("pre_initialize_parameters", [])
        if row.get("name") != "companion_encoder"
    ]
    if base_pre != baseline["initialization"].get("pre_initialize_parameters"):
        raise ReceiverComparisonError("shared base initialization changed")
    untreated = {0, 1, 2, 7, 8, 27, 31}
    for layer, row in enumerate(rows):
        if (
            row.get("layer") != layer
            or row.get("arm") != TREATMENT
            or row.get("mapping_sha256") != canonical(protocol["mappings"][TREATMENT])
            or row.get("source_layer") != protocol["mappings"][TREATMENT][layer]
            or row.get("treated") is not (layer not in untreated)
            or row.get("backward_error_pass") is not True
            or _finite(row.get("backward_error"), "initializer backward error") > 1e-10
            or row.get("objective_no_worse_than_zero_with_1e_10_tolerance") is not True
            or row.get("finite") is not True
            or any(
                not isinstance(row.get(key), str) or len(row[key]) != 64
                for key in (
                    "gram_float32_sha256", "rhs_float32_sha256",
                    "coefficient_float32_sha256", "coefficient_float64_sha256",
                )
            )
        ):
            raise ReceiverComparisonError("treatment initializer evidence changed")
        if layer in untreated and any(
            row.get(key) != value
            for key, value in baseline["initialization_layers"][layer].items()
            if key != "arm"
        ):
            raise ReceiverComparisonError("untreated initializer layer changed")
    manifest = _manifest_value(report.get("adapter_manifest"), "initialized treatment")
    return {
        "report": binding(root / "initialization-report.json"),
        "layers": binding(root / "initialization-layers.jsonl"),
        "inputs": binding(root / "initialization-inputs.json"),
        "manifest_sha256": manifest["manifest_sha256"],
    }


def _training(
    run: Path,
    protocol: Mapping[str, Any],
    payload: Mapping[str, Any],
    captures: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = run / "recipient/training/multisource"
    initialization = _initialization(root, protocol, payload, baseline)
    rows, schedule = _jsonl(root / "updates.jsonl"), _schedule(payload)
    if len(rows) != 2048:
        raise ReceiverComparisonError("treatment TRAIN update count changed")
    indexed = {case["id"]: case for case in payload["cases"]}
    gradients = []
    for expected, row in zip(schedule, rows, strict=True):
        _nonqualifying(row, "treatment TRAIN row")
        case = indexed[expected["case_id"]]
        rendered = case["render_checks"]["phi3"]
        pre_clip = _finite(row.get("pre_clip_grad_norm"), "TRAIN gradient")
        teacher_trace = row.get("teacher_forward_trace")
        mapped_trace = row.get("mapped_forward_trace")
        teacher_proof = row.get("teacher_full_prefix_proof")
        mapped_proof = row.get("mapped_suffix_only_proof")
        row_keys = {
            "continuation_step", "cumulative_step", "epoch", "case_id", "objective",
            "ce", "kl_native_to_mapped", "normalized_prefix_cache_mse", "loss",
            "pre_clip_grad_norm", "clip_norm", "clip_applied", "clip_scale",
            "input_cache_gradient_norm", "input_cache_gradient_tensors", "scored_tokens",
            "target_ids_sha256", "teacher_forward_trace", "teacher_full_prefix_proof",
            "mapped_forward_trace", "mapped_suffix_only_proof", "teacher_forward_calls",
            "mapped_forward_calls", "source_mappings", "optimizer_updates", "source_frozen",
            "recipient_frozen", "arm", "source_file", *FLAGS,
        }
        if (
            set(row) != row_keys
            or {key: row.get(key) for key in expected} != expected
            or row.get("arm") != TREATMENT
            or row.get("objective")
            != {"label": "pure_kl", "ce_weight": 0.0, "kl_weight": 1.0,
                "normalized_prefix_cache_mse_weight": 0.0, "weight_sweep": False}
            or row.get("optimizer_updates") != 1
            or row.get("teacher_forward_calls") != 1
            or row.get("mapped_forward_calls") != 1
            or row.get("source_mappings") != 1
            or row.get("source_frozen") is not True
            or row.get("recipient_frozen") is not True
            or row.get("source_file") != captures[expected["case_id"]]["file"]
            or row.get("scored_tokens") != 64
            or row.get("target_ids_sha256") != rendered["target_ids"]["sha256"]
            or abs(_finite(row.get("loss"), "TRAIN loss")
                   - _finite(row.get("kl_native_to_mapped"), "TRAIN KL")) > 1e-5
            or pre_clip <= 0
            or row.get("clip_norm") != 1.0
            or row.get("clip_applied") is not (pre_clip > 1.0)
            or row.get("clip_scale") != min(1.0, 1.0 / pre_clip)
            or _finite(row.get("input_cache_gradient_norm"), "cache gradient") <= 0
            or row.get("input_cache_gradient_tensors") != 64
            or not isinstance(teacher_trace, list)
            or len(teacher_trace) != 1
            or teacher_trace[0].get("model_id") != "phi3"
            or teacher_trace[0].get("purpose") != "pure_kl_coverage_pure_kl_teacher"
            or teacher_trace[0].get("cache_present") is not False
            or teacher_trace[0].get("input_tokens") != rendered["prefix_tokens"] + 64
            or not isinstance(mapped_trace, list)
            or len(mapped_trace) != 1
            or mapped_trace[0].get("model_id") != "phi3"
            or mapped_trace[0].get("purpose") != "pure_kl_coverage_pure_kl_mapped"
            or mapped_trace[0].get("cache_present") is not True
            or mapped_trace[0].get("cache_seq_length") != rendered["prefix_tokens"]
            or mapped_trace[0].get("input_tokens") != 64
            or not isinstance(teacher_proof, dict)
            or teacher_proof.get("execution_kind") != "native_full"
            or not _proof_targets_match_render(teacher_proof, rendered)
            or teacher_proof.get("scored_tokens") != 64
            or not isinstance(mapped_proof, dict)
            or mapped_proof.get("execution_kind") != "cached_suffix"
            or mapped_proof.get("prefix_tokens") != rendered["prefix_tokens"]
            or mapped_proof.get("cache_tokens_consumed") != rendered["prefix_tokens"]
            or not _proof_targets_match_render(mapped_proof, rendered)
            or mapped_proof.get("scored_tokens") != 64
        ):
            raise ReceiverComparisonError("treatment TRAIN arithmetic changed")
        gradients.append(pre_clip)
    summary = _json(root / "training-summary.json")
    _nonqualifying(summary, "treatment training summary")
    summary_keys = {
        "objective", "updates", "continuation_epochs", "starting_epoch",
        "cumulative_epochs", "starting_cumulative_step", "cumulative_endpoint_step",
        "cases_per_epoch", "unique_cases", "teacher_forward_calls",
        "mapped_forward_calls", "source_mappings", "optimizer_updates", "first_loss",
        "last_loss", "minimum_pre_clip_grad_norm", "maximum_pre_clip_grad_norm",
        "arm", *FLAGS,
    }
    if (
        set(summary) != summary_keys
        or summary.get("arm") != TREATMENT
        or summary.get("objective") != rows[0]["objective"]
        or summary.get("updates") != 2048
        or summary.get("unique_cases") != 2048
        or summary.get("cases_per_epoch") != 2048
        or summary.get("first_loss") != rows[0]["loss"]
        or summary.get("last_loss") != rows[-1]["loss"]
        or summary.get("minimum_pre_clip_grad_norm") != min(gradients)
        or summary.get("maximum_pre_clip_grad_norm") != max(gradients)
    ):
        raise ReceiverComparisonError("treatment training summary changed")
    endpoint = _json(root / "endpoint-02048.json")
    _nonqualifying(endpoint, "treatment endpoint")
    checkpoint = _bound(endpoint.get("checkpoint"), "treatment endpoint")
    endpoint_keys = {
        "schema", "arm", "step", "mapping", "mapping_sha256", "dimensions",
        "multisource", "seed", "objective", "optimizer_updates", "training_data_sha256",
        "training_schedule_sha256", "training_capture_index_sha256", "source_identity",
        "target_identity", "target_execution_domain", "native_domain_manifest_sha256",
        "initialization_seed", "initialization_case_ids_sha256",
        "baseline_checkpoint_sha256", "checkpoint", *FLAGS,
    }
    if (
        set(endpoint) != endpoint_keys
        or endpoint.get("schema") != "qwen-phi-multisource-adapter/v1"
        or endpoint.get("arm") != TREATMENT
        or endpoint.get("step") != 2048
        or endpoint.get("multisource") != protocol["multisource"]
        or endpoint.get("optimizer_updates") != 2048
        or endpoint.get("training_data_sha256") != protocol["data"]["sha256"]
        or endpoint.get("training_schedule_sha256") != protocol["training_schedule_sha256"]
        or endpoint.get("training_capture_index_sha256")
        != protocol["training_capture_index"]["sha256"]
        or endpoint.get("initialization_case_ids_sha256")
        != protocol["initialization_case_ids_sha256"]
        or endpoint.get("baseline_checkpoint_sha256") != BASELINE_CHECKPOINT_SHA
    ):
        raise ReceiverComparisonError("treatment endpoint lineage changed")
    before = _manifest(root / "adapter-before.json", "treatment adapter before")
    after = _manifest(root / "adapter-after.json", "treatment adapter after")
    if before == after:
        raise ReceiverComparisonError("treatment adapter did not train")
    if _json(root / "model-before.json") != _json(root / "model-after.json"):
        raise ReceiverComparisonError("recipient model changed during training")
    cleanup = _json(root / "cleanup.json")
    if cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ReceiverComparisonError("training cleanup changed")
    return endpoint, {
        "initialization": initialization,
        "updates": binding(root / "updates.jsonl"),
        "summary": binding(root / "training-summary.json"),
        "checkpoint": checkpoint,
        "before_manifest_sha256": before["manifest_sha256"],
        "after_manifest_sha256": after["manifest_sha256"],
    }


def _base_control(value: Any) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or value.get("control") != "frozen_untrained_mapper"
        or value.get("seed") != 2026093004
        or value.get("adapter_class") != "PositionAwareAdapter"
        or value.get("endpoint_parameters_copied") is not False
        or value.get("buffer_values_equal") is not True
        or value.get("buffer_storage_aliased") is not False
        or value.get("parameter_storage_aliased") is not False
        or value.get("all_parameters_frozen") is not True
        or value.get("copied_buffers")
        != ["selected", "x_mean", "x_scale", "y_mean", "y_scale"]
        or not isinstance(value.get("normalization_sha256"), str)
        or len(value["normalization_sha256"]) != 64
    ):
        raise ReceiverComparisonError("reference control construction changed")
    return value


def _evaluation(
    run: Path,
    protocol_path: Path,
    protocol: Mapping[str, Any],
    payload: Mapping[str, Any],
    captures: dict[str, Any],
    endpoints: Mapping[str, Mapping[str, Any]],
    treatment: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    validator = _load_validator(protocol_path, protocol)
    wrong_rows = payload.get("wrong_source_evidence")
    if not isinstance(wrong_rows, list) or len(wrong_rows) != 64:
        raise ReceiverComparisonError("wrong-source evidence inventory changed")
    wrong = {row["case_id"]: row for row in wrong_rows}
    validation = [case for case in payload["cases"] if case["study_split"] == "validation"]
    output: dict[str, list[dict[str, Any]]] = {}
    evidence: dict[str, Any] = {}
    for label in CANDIDATES:
        root = run / "recipient/evaluation" / label
        raw = _jsonl(root / "measurements.jsonl")
        if len(raw) != 64 or [row.get("case_id") for row in raw] != payload["validation_ids"]:
            raise ReceiverComparisonError("DEV inventory changed")
        for row in raw:
            _nonqualifying(row, "DEV row")
            if (
                row.get("candidate") != label
                or row.get("checkpoint_sha256") != endpoints[label]["checkpoint"]["sha256"]
                or type(row.get("optimizer_updates")) is not int
                or row.get("optimizer_updates") != 0
            ):
                raise ReceiverComparisonError("DEV endpoint lineage changed")
        output[label] = [
            _parsed_row(validator, row, case, captures, wrong)
            for row, case in zip(raw, validation, strict=True)
        ]
        before, after = _json(root / "adapter-before.json"), _json(root / "adapter-after.json")
        if before != after or not isinstance(before, list) or len(before) != 2:
            raise ReceiverComparisonError("evaluation changed frozen adapters")
        manifests = [
            _manifest_value(value, f"{label} evaluation adapter") for value in before
        ]
        expected_manifest = (
            treatment["after_manifest_sha256"]
            if label == TREATMENT
            else treatment["baseline_manifest_sha256"]
        )
        if manifests[0]["manifest_sha256"] != expected_manifest:
            raise ReceiverComparisonError("evaluation endpoint manifest changed")
        control = _json(root / "default-weight-control.json")
        validate_treatment_control(control) if label == TREATMENT else _base_control(control)
        evidence[label] = {
            "measurements": binding(root / "measurements.jsonl"),
            "adapter_before": binding(root / "adapter-before.json"),
            "adapter_after": binding(root / "adapter-after.json"),
            "default_control": binding(root / "default-weight-control.json"),
            "candidate_manifest_sha256": manifests[0]["manifest_sha256"],
        }
    for left, right in zip(output[REFERENCE], output[TREATMENT], strict=True):
        if (
            left["case_id"] != right["case_id"]
            or left["target_ids"] != right["target_ids"]
            or left["native_logits_sha256"] != right["native_logits_sha256"]
        ):
            raise ReceiverComparisonError("native reference changed between candidates")
    return output, evidence


def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    buckets: dict[str, Any] = {}
    all_pass = True
    kl_pass = True
    nll_pass = True
    harmful_valid = True
    if set(rows) != set(CANDIDATES):
        raise ReceiverComparisonError("candidate row inventory changed")
    for bucket in BUCKETS:
        values = {
            name: [row for row in rows[name] if row.get("bucket") == bucket]
            for name in CANDIDATES
        }
        before, after = values[REFERENCE], values[TREATMENT]
        if (
            len(before) != 32
            or len(after) != 32
            or [row.get("case_id") for row in before]
            != [row.get("case_id") for row in after]
        ):
            raise ReceiverComparisonError("paired DEV bucket inventory changed")
        metrics = {
            name: {
                "mean_mapped_native_kl": fmean(
                    _finite(row["arms"]["mapped_correct_source"]["kl"], "KL")
                    for row in items
                ),
                "mean_mapped_nll_delta": fmean(
                    _finite(
                        row["arms"]["mapped_correct_source"]["nll_delta"],
                        "NLL delta",
                    )
                    for row in items
                ),
                "native_parity_passes": sum(
                    row.get("parity", {}).get("passed") is True for row in items
                ),
            }
            for name, items in values.items()
        }
        kl_gains = [
            old["arms"]["mapped_correct_source"]["kl"]
            - new["arms"]["mapped_correct_source"]["kl"]
            for old, new in zip(before, after, strict=True)
        ]
        nll_degradations = [
            new["arms"]["mapped_correct_source"]["nll_delta"]
            - old["arms"]["mapped_correct_source"]["nll_delta"]
            for old, new in zip(before, after, strict=True)
        ]
        controls = sum(
            all(
                _finite(row["arms"][control][metric], f"{control} {metric}")
                > row["arms"]["mapped_correct_source"][metric]
                for control in CONTROLS
                for metric in ("kl", "nll_delta")
            )
            for row in after
        )
        control_means = {
            control: {
                metric: fmean(
                    _finite(row["arms"][control][metric], f"{control} {metric}")
                    for row in after
                )
                for metric in ("kl", "nll_delta")
            }
            for control in CONTROLS
        }
        selected = metrics[TREATMENT]
        beats_control_means = all(
            selected["mean_mapped_native_kl"] < control_means[control]["kl"]
            and selected["mean_mapped_nll_delta"]
            < control_means[control]["nll_delta"]
            for control in CONTROLS
        )
        gates = {
            "mean_kl_gain": fmean(kl_gains) >= 0.10,
            "paired_kl_improvements": sum(value > 0 for value in kl_gains) >= 20,
            "mean_nll_preservation": fmean(nll_degradations) <= 0.05,
            "large_nll_degradations": sum(value > 0.10 for value in nll_degradations)
            <= 8,
            "beats_all_source_controls": controls >= 20,
            "beats_each_source_control_mean": beats_control_means,
            "native_parity": all(
                metrics[name]["native_parity_passes"] == 32 for name in CANDIDATES
            ),
        }
        passed = all(gates.values())
        all_pass &= passed
        kl_pass &= gates["mean_kl_gain"] and gates["paired_kl_improvements"]
        nll_pass &= gates["mean_nll_preservation"] and gates["large_nll_degradations"]
        harmful_valid &= (
            gates["mean_kl_gain"]
            and gates["paired_kl_improvements"]
            and gates["beats_all_source_controls"]
            and gates["beats_each_source_control_mean"]
            and gates["native_parity"]
        )
        buckets[bucket] = {
            "candidates": metrics,
            "mean_kl_gain": fmean(kl_gains),
            "paired_kl_improvements": sum(value > 0 for value in kl_gains),
            "mean_nll_degradation": fmean(nll_degradations),
            "large_nll_degradations": sum(value > 0.10 for value in nll_degradations),
            "cases_beating_all_controls": controls,
            "source_control_means": control_means,
            "gates": gates,
            "all_gates_passed": passed,
            "absolute_references_by_candidate": {
                name: {
                    "mean_kl_at_most_0_02": metric["mean_mapped_native_kl"] <= 0.02,
                    "absolute_mean_nll_delta_at_most_0_02": abs(
                        metric["mean_mapped_nll_delta"]
                    ) <= 0.02,
                }
                for name, metric in metrics.items()
            },
        }
    classification = (
        "MULTISOURCE_RECEIVER_RELATIVE_IMPROVEMENT_SUPPORTED"
        if all_pass
        else "MULTISOURCE_RECEIVER_NLL_TRADEOFF"
        if harmful_valid and kl_pass and not nll_pass
        else "MULTISOURCE_RECEIVER_RELATIVE_IMPROVEMENT_NOT_SUPPORTED"
    )
    return {
        "classification": classification,
        "buckets": buckets,
        "absolute_references_descriptive_only": True,
        "receiver_capacity_difference_disclosed": True,
        **FLAGS,
    }


def _valid_barrier(value: Any) -> bool:
    if (
        not isinstance(value, dict)
        or value.get("sequence")
        != ["gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"]
        or set(value)
        != {"sequence", "before", "after", "observed_peak_allocated",
            "observed_peak_reserved"}
    ):
        return False
    for key in ("before", "after"):
        row = value.get(key)
        if (
            not isinstance(row, dict)
            or set(row) != {"allocated", "reserved"}
            or any(isinstance(item, bool) or not isinstance(item, int) or item < 0
                   for item in row.values())
            or row["reserved"] < row["allocated"]
        ):
            return False
    return (
        value["after"]["allocated"] <= value["before"]["allocated"]
        and value["after"]["reserved"] <= value["before"]["reserved"]
    )


def _resources(value: Any, protocol: Mapping[str, Any], run_pid: int) -> None:
    if not isinstance(value, dict):
        raise ReceiverComparisonError("resource observation changed")
    cuda = protocol["cuda"]
    gpu, host, processes = value.get("gpu"), value.get("host_memory"), value.get("processes")
    if (
        not isinstance(gpu, dict)
        or gpu.get("uuid") != cuda["gpu_uuid"]
        or not isinstance(host, dict)
        or not isinstance(processes, list)
        or _finite(value.get("unix"), "resource timestamp") <= 0
        or isinstance(value.get("own_bytes"), bool)
        or not isinstance(value.get("own_bytes"), int)
        or value["own_bytes"] < 0
        or value["own_bytes"] > cuda["process_ceiling_bytes"]
        or host.get("process_rss_bytes", cuda["process_rss_ceiling_bytes"] + 1)
        > cuda["process_rss_ceiling_bytes"]
    ):
        raise ReceiverComparisonError("resource limits changed")
    allowed = {cuda["protected_pid"], run_pid}
    if any(
        not isinstance(row, dict)
        or row.get("pid") not in allowed
        or isinstance(row.get("used_bytes"), bool)
        or not isinstance(row.get("used_bytes"), int)
        or row["used_bytes"] < 0
        for row in processes
    ):
        raise ReceiverComparisonError("foreign GPU process observed")


def _progress(
    run: Path, protocol: Mapping[str, Any], freeze_unix: float
) -> dict[str, Any]:
    rows = _jsonl(run / "resource-observations.jsonl")
    expected = (
        [("source_capture", None, index) for index in range(1, 65)]
        + [("initialization_teacher", None, index) for index in range(1, 17)]
        + [("initialization_solver", TREATMENT, index) for index in range(1, 33)]
        + [("training", TREATMENT, index) for index in range(1, 2049)]
        + [("evaluation", label, index) for label in CANDIDATES for index in range(1, 65)]
    )
    if len(rows) != len(expected):
        raise ReceiverComparisonError("progress inventory changed")
    run_pid = _json(run / "RUN.json").get("pid")
    if isinstance(run_pid, bool) or not isinstance(run_pid, int):
        raise ReceiverComparisonError("RUN pid changed")
    for row, (stage, label, completed) in zip(rows, expected, strict=True):
        progress = row.get("progress")
        timestamp = _finite(row.get("unix"), "progress timestamp")
        if (
            not isinstance(progress, dict)
            or progress.get("stage") != stage
            or progress.get("completed") != completed
            or (label is not None
                and progress.get("arm", progress.get("candidate")) != label)
            or (stage == "training"
                and not _valid_barrier(progress.get("post_update_memory_barrier")))
            or (stage == "evaluation"
                and not _valid_barrier(progress.get("post_case_memory_barrier")))
            or ((stage == "evaluation") != (timestamp >= freeze_unix))
        ):
            raise ReceiverComparisonError("ordered progress or freeze boundary changed")
        _resources(row.get("resources"), protocol, run_pid)
    return {"rows": len(rows), "binding": binding(run / "resource-observations.jsonl")}


def _kernel_preflight(value: Any) -> None:
    if (
        not isinstance(value, dict)
        or set(value)
        != {"deterministic_index_add_forward_backward", "strict_zero", "model_loaded",
            "quality_evidence", *FLAGS}
        or value.get("deterministic_index_add_forward_backward") is not True
        or value.get("strict_zero") is not True
        or value.get("model_loaded") is not False
        or value.get("quality_evidence") is not False
    ):
        raise ReceiverComparisonError("additive kernel preflight changed")
    _nonqualifying(value, "additive kernel preflight")


def _terminal(
    run: Path,
    protocol: Mapping[str, Any],
    protocol_sha256: str,
    endpoints: Mapping[str, Any],
    evaluation: Mapping[str, Any],
) -> dict[str, Any]:
    if (run / "FAILED.json").exists() or (run / "recipient/stage-error.json").exists():
        raise ReceiverComparisonError("failure evidence coexists with success")
    recipient = _json(run / "recipient/result.json")
    result = _json(run / "result.json")
    work = _json(run / "WORK-COMPLETE.json")
    run_record = _json(run / "RUN.json")
    launch = _json(run.parent / "launch.json")
    monitor = _json(run.parent / "monitor-launch.json")
    exit_record = _json(run.parent / "exit.json")
    kernel = _json(run / "additive-kernel-preflight.json")
    for value, label in ((recipient, "recipient result"), (result, "result"),
                         (work, "WORK"), (run_record, "RUN"), (launch, "launch"),
                         (monitor, "monitor launch"), (exit_record, "exit")):
        _nonqualifying(value, label)
    _kernel_preflight(kernel)
    expected_keys = {
        "schema", "models_frozen", "source_files_unchanged", "source_files_after",
        "updates_per_arm", "training_arms", "training_cases",
        "baseline_training_reused", "baseline_checkpoint_sha256",
        "evaluation_candidates", "evaluation_rows", "initialization_cases_per_arm",
        "fresh_optimizer_per_arm", "optimizer_state_resumed", "training_endpoints",
        "results", "representation_probe_is_separate", *FLAGS,
    }
    normalized_results: dict[str, Any] = {}
    observed_results = recipient.get("results")
    if not isinstance(observed_results, dict) or set(observed_results) != set(CANDIDATES):
        raise ReceiverComparisonError("terminal evaluation inventory changed")
    for label in CANDIDATES:
        observed = observed_results.get(label)
        expected = evaluation[label]
        if not isinstance(observed, dict) or set(observed) != set(expected):
            raise ReceiverComparisonError("terminal evaluation result changed")
        remote_measurements = observed.get("measurements")
        local_measurements = expected["measurements"]
        expected_remote_path = str(
            Path(str(protocol["output_root"]))
            / "run-v1" / "recipient" / "evaluation" / label / "measurements.jsonl"
        )
        if (
            not isinstance(remote_measurements, dict)
            or remote_measurements.get("path") != expected_remote_path
            or remote_measurements.get("bytes") != local_measurements["bytes"]
            or remote_measurements.get("sha256") != local_measurements["sha256"]
        ):
            raise ReceiverComparisonError("terminal measurement binding changed")
        normalized_results[label] = {**observed, "measurements": local_measurements}
    if (
        set(run_record) != {"pid", "unix", "protocol_sha256", "admission", *FLAGS}
        or set(work) != {"unix", "pid", "protocol_sha256", "result_sha256", *FLAGS}
        or set(launch) != {"pid", "monitor_pid", "started_unix", *FLAGS}
        or set(monitor) != {"monitor_pid", "unix", "output", *FLAGS}
        or set(exit_record)
        != {"unix", "returncode", "timed_out", "pid", "signals_received", "error", *FLAGS}
        or
        set(recipient) != expected_keys
        or set(result) != expected_keys | {"protocol_sha256"}
        or result != {**recipient, "protocol_sha256": protocol_sha256}
        or recipient.get("schema") != RESULT_SCHEMA
        or recipient.get("models_frozen") is not True
        or recipient.get("source_files_unchanged") is not True
        or recipient.get("updates_per_arm") != 2048
        or recipient.get("training_arms") != 1
        or recipient.get("training_cases") != 2048
        or recipient.get("baseline_training_reused") is not True
        or recipient.get("baseline_checkpoint_sha256") != BASELINE_CHECKPOINT_SHA
        or recipient.get("evaluation_candidates") != 2
        or recipient.get("evaluation_rows") != 128
        or recipient.get("initialization_cases_per_arm") != 16
        or recipient.get("fresh_optimizer_per_arm") is not True
        or recipient.get("optimizer_state_resumed") is not False
        or recipient.get("training_endpoints") != endpoints
        or normalized_results != evaluation
        or recipient.get("representation_probe_is_separate") is not True
        or work.get("protocol_sha256") != protocol_sha256
        or work.get("result_sha256") != sha(run / "result.json")
        or work.get("pid") != run_record.get("pid")
        or run_record.get("protocol_sha256") != protocol_sha256
        or launch.get("pid") != run_record.get("pid")
        or monitor.get("monitor_pid") != launch.get("monitor_pid")
        or Path(str(monitor.get("output"))).name != run.name
        or exit_record.get("pid") != run_record.get("pid")
        or exit_record.get("returncode") != 0
        or exit_record.get("timed_out") is not False
        or exit_record.get("error") is not None
        or _finite(launch.get("started_unix"), "launch timestamp")
        > _finite(run_record.get("unix"), "RUN timestamp")
        or _finite(run_record.get("unix"), "RUN timestamp")
        > _finite(work.get("unix"), "WORK timestamp")
        or _finite(work.get("unix"), "WORK timestamp")
        > _finite(exit_record.get("unix"), "exit timestamp")
    ):
        raise ReceiverComparisonError("terminal result contract changed")
    _resources(run_record.get("admission"), protocol, int(run_record["pid"]))
    return {
        "run": binding(run / "RUN.json"),
        "work_complete": binding(run / "WORK-COMPLETE.json"),
        "recipient_result": binding(run / "recipient/result.json"),
        "result": binding(run / "result.json"),
        "additive_kernel_preflight": binding(run / "additive-kernel-preflight.json"),
    }


def _source_receipt(
    value: Any, payload: Mapping[str, Any], captures: Mapping[str, Any]
) -> None:
    ids = [case["id"] for case in payload["cases"]]
    if (
        not isinstance(value, dict)
        or set(value) != {"case_ids", "files", "source_files_unchanged", *FLAGS}
        or value.get("case_ids") != ids
        or value.get("source_files_unchanged") is not True
        or not isinstance(value.get("files"), list)
        or len(value["files"]) != 2112
    ):
        raise ReceiverComparisonError("source capture receipt changed")
    for case, row in zip(payload["cases"], value["files"], strict=True):
        if row != {
            "case_id": case["id"],
            "article_sha256": captures[case["id"]]["article_sha256"],
            "file": captures[case["id"]]["file"],
        }:
            raise ReceiverComparisonError("source capture receipt changed")
    _nonqualifying(value, "source capture receipt")


def compare(run: Path, protocol_path: Path, expected_sha256: str) -> dict[str, Any]:
    payload = _json(_staged(protocol_path, "cases-v1.json"))
    protocol = _protocol(_json(protocol_path), protocol_path, expected_sha256, payload)
    baseline_endpoint, baseline_evidence = _baseline(protocol_path, protocol, payload)
    captures = _captures(run, protocol_path, protocol, payload)
    treatment_endpoint, treatment_evidence = _training(
        run, protocol, payload, captures, baseline_evidence
    )
    treatment_evidence["baseline_manifest_sha256"] = baseline_evidence[
        "adapter_manifest_sha256"
    ]
    endpoints = {REFERENCE: baseline_endpoint, TREATMENT: treatment_endpoint}
    frozen = _json(run / "recipient/ENDPOINTS-FROZEN.json")
    _nonqualifying(frozen, "endpoint freeze")
    if (
        frozen.get("endpoints") != {TREATMENT: treatment_endpoint, REFERENCE: baseline_endpoint}
        or frozen.get("candidates") != endpoints
        or frozen.get("initialization")
        != {
            TREATMENT: _json(run / "recipient/training/multisource/initialization-report.json"),
            REFERENCE: baseline_evidence["initialization"],
        }
        or frozen.get("dev_evaluation_observed") is not False
        or not isinstance(frozen.get("unix"), (int, float))
    ):
        raise ReceiverComparisonError("endpoint freeze changed")
    rows, evaluation = _evaluation(
        run, protocol_path, protocol, payload, captures, endpoints, treatment_evidence
    )
    decision = summarize(rows)
    source_before = _json(run / "recipient/source-files-before.json")
    source_after = _json(run / "recipient/source-files-after.json")
    _source_receipt(source_before, payload, captures)
    _source_receipt(source_after, payload, captures)
    if source_before != source_after:
        raise ReceiverComparisonError("source capture receipt changed")
    cleanup = _json(run / "recipient/cleanup.json")
    if cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ReceiverComparisonError("recipient cleanup changed")
    terminal = _terminal(run, protocol, expected_sha256, endpoints, {
        label: {
            "rows": 64,
            "checkpoint": endpoints[label],
            "measurements": evaluation[label]["measurements"],
            **FLAGS,
        }
        for label in CANDIDATES
    })
    return {
        "schema": SCHEMA,
        "protocol": binding(protocol_path),
        "original_postprocessor": binding(ORIGINAL_CONSUMER),
        "postprocessor": binding(Path(__file__).resolve()),
        "baseline_reference": baseline_evidence,
        "treatment_training": treatment_evidence,
        "endpoints_frozen": binding(run / "recipient/ENDPOINTS-FROZEN.json"),
        "evaluation": evaluation,
        "progress": _progress(run, protocol, float(frozen["unix"])),
        "terminal": terminal,
        "decision": decision,
        **FLAGS,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.run, args.protocol, args.protocol_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ReceiverComparisonError("comparison output already exists")
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
