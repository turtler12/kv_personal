"""Prospective single-treatment multisource receiver study; frozen reference reused."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import contextmanager
import fcntl
import gc
import importlib
import json
import os
from pathlib import Path
import signal
import time
import traceback
from typing import Any, NoReturn
import weakref

import selected_layer_training as selected_training  # pyright: ignore[reportMissingImports]


SCHEMA = "qwen-phi-multisource-receiver-protocol/v1"
RESULT_SCHEMA = "qwen-phi-multisource-receiver-result/v1"
ARMS = ("multisource",)
CANDIDATES = ("primary_monotone", "multisource")
MEASUREMENT_ARMS = (
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "shuffled_source",
    "frozen_untrained_mapper",
)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "winner_selected": False,
    "promotion_allowed": False,
}
OUTPUT_ROOT = "/home/ubuntu/model-mesh-20260926/qwen-phi-multisource-receiver-v1-initialization-retry-v1/attempt-v1/gh200"
LOCK = {
    "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
    "device": 64769,
    "inode": 19190451,
}
CUDA = {
    "device": "cuda:0",
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "protected_pid": 25085,
    "minimum_free_bytes": 53687091200,
    "allocator_limit_bytes": 47244640256,
    "process_ceiling_bytes": 51539607552,
    "disk_reserve_bytes": 32212254720,
    "minimum_host_available_bytes": 68719476736,
    "process_rss_ceiling_bytes": 68719476736,
}
RUNTIME_VERSIONS = {
    "MarkupSafe": "2.0.1", "jinja2": "3.1.6", "tokenizers": "0.22.2",
    "torch": "2.7.0", "transformers": "4.57.3",
}
STAGE_TIMEOUTS = {"source": 1200, "training": 9000, "evaluation": 1800}
PARITY = {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
COMPARISON_GATES = {
    "minimum_mean_kl_gain": 0.10,
    "minimum_paired_kl_improvements": 20,
    "maximum_mean_nll_degradation": 0.05,
    "maximum_large_nll_degradations": 8,
    "large_nll_degradation_threshold": 0.10,
    "minimum_cases_beating_all_controls": 20,
    "required_native_parity_passes": 32,
}
ABSOLUTE_REFERENCES = {
    "maximum_mean_mapped_nll_delta": 0.02,
    "maximum_mean_native_kl": 0.02,
}
DIMENSIONS = selected_training.DIMENSIONS
CODE_FILES = {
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
PROTOCOL_KEYS = {
    "schema", "worker_id", "seed", "manifest", "data", "data_readiness", "plan", "code",
    "output_root", "lock", "cuda", "runtime_versions", "source_alias",
    "target_alias", "source_load_dtype", "target_load_dtype",
    "target_execution_dtype", "attention", "dimensions", "scored_tokens",
    "case_count", "train_cases", "dev_cases", "initialization_cases",
    "initialization_case_ids_sha256", "training_schedule_sha256",
    "evaluation_case_ids_sha256", "training_capture_index", "training_arms",
    "evaluation_candidates", "measurement_arms", "mappings", "initialization",
    "optimizer", "objective", "updates_per_arm", "checkpoint_steps",
    "endpoint_step", "stage_timeout_seconds", "timeout_seconds",
    "operator_timeout_seconds", "parity", "layer_audit_result",
    "frozen_mappings", "layer_audit_acceptance", "data_independent_readiness",
    "native_domain_reference", "postprocessor",
    "evaluation_before_endpoints_frozen", "training_authorized",
    "comparison_gates", "absolute_references", "baseline_reference",
    "multisource", "probe_acceptance", *FLAGS,
}


BASELINE_PROTOCOL = "703f4a14e62a31b0e869287e8b904e07577230bf06ce1f36af11a356c2598262"
BASELINE_CHECKPOINT = "37159f2362d905f733c29b2ddd175a69b9189b034e9636238f5ef5926cc7d270"
MULTISOURCE = {
    "companion_seed": 2026100205, "untrained_control_seed": 2026100207,
    "untrained_companion_seed": 2026100207,
    "treated_targets": [3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                        18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 29, 30],
    "untreated_targets": [0, 1, 2, 7, 8, 27, 31],
    "companion_map": list(selected_training.NORMALIZED_DEPTH),
    "parameters": 110444544, "companion_parameters": 13107200,
    "combination": "add_companion_to_base_latent_before_alignment",
}
BASELINE_KEYS = {
    "protocol", "endpoint", "initialization_report", "initialization_layers",
    "initialization_inputs", "updates", "training_summary", "physical_closure",
    "independent_acceptance", "endpoints_frozen", "adapter_after",
}

BASELINE_HASHES = {
    "adapter_after": "167285b1281e9476f856ce3f523af6efe19f9c0226fbbb67bef5f6b571190b3f",
    "endpoint": "8563adfc5e995f41c70949ef0f7c78175161c813f4c8447843147945158cb5b5",
    "endpoints_frozen": "fde89ca0e3ebfc4220782f71d8b4f042df5a52adfa43b14d3854ca6cf36a7b43",
    "independent_acceptance": "84dfa2d596393f2445115f39b4baf1b56b497d5d0588c91a4d828b64fcb70fef",
    "initialization_inputs": "2b14d4a555d283602933f72e40eb7d8d46d65cb0abe16c537b0f4108eafe57a9",
    "initialization_layers": "c701afd9237ef4bd8caf929acdc2992aca1f4fad78c0cdee1fbbe15590dfa2d4",
    "initialization_report": "6e2978c4942918f1853ece5a853d157ab762053c9093cd31af496c0ff6c3621e",
    "physical_closure": "0036efde2c083b3310bb17485537723613f1829c3e10125cd9a1d369bd635417",
    "protocol": "703f4a14e62a31b0e869287e8b904e07577230bf06ce1f36af11a356c2598262",
    "training_summary": "a6647b641d6e6f7a143aebf34779c64f2d9b549c5ca136479b192e427980e765",
    "updates": "ee866bb37cf482cdc3e360661c8063827fec6754458d429976108777d1eccd87"
}


def parameter_rows(adapter: Any, torch: Any) -> list[dict[str, Any]]:
    return [{"name": name, "shape": list(value.shape), "dtype": str(value.dtype),
             "requires_grad": bool(value.requires_grad),
             "sha256": selected_training._tensor_digest(value, torch)}
            for name, value in adapter.named_parameters()]


def validate_baseline(protocol: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
    references = protocol["baseline_reference"]
    if set(references) != BASELINE_KEYS:
        raise ValueError("baseline reference inventory changed")
    for key, binding in references.items():
        if binding["sha256"] != BASELINE_HASHES[key]:
            raise ValueError("baseline accepted binding changed")
        check(binding)
    original = json.loads(check(references["protocol"]).read_text())
    endpoint = json.loads(check(references["endpoint"]).read_text())
    init = json.loads(check(references["initialization_report"]).read_text())
    updates = [json.loads(line) for line in check(references["updates"]).read_text().splitlines()]
    if references["protocol"]["sha256"] != BASELINE_PROTOCOL:
        raise ValueError("baseline protocol changed")
    if (endpoint["checkpoint"]["sha256"] != BASELINE_CHECKPOINT
        or endpoint["arm"] != "primary_monotone" or endpoint["optimizer_updates"] != 2048
        or endpoint["training_schedule_sha256"] != protocol["training_schedule_sha256"]
        or endpoint["training_capture_index_sha256"] != protocol["training_capture_index"]["sha256"]
        or endpoint["initialization_case_ids_sha256"] != protocol["initialization_case_ids_sha256"]
        or init["initialization_case_ids"] != payload["initialization_ids"]
        or init["seed"] != protocol["initialization"]["seed"]
        or original["optimizer"] != protocol["optimizer"]
        or original["objective"] != protocol["objective"]
        or original["native_domain_reference"]["sha256"] != protocol["native_domain_reference"]["sha256"]
        or len(updates) != 2048
        or [row["case_id"] for row in updates] != [row["case_id"] for row in training_schedule(payload)]):
        raise ValueError("baseline training or initialization differs")
    frozen = json.loads(check(references["endpoints_frozen"]).read_text())
    if frozen["endpoints"]["primary_monotone"] != endpoint:
        raise ValueError("baseline endpoint freeze differs")
    probe = json.loads(check(protocol["probe_acceptance"]).read_text())
    if (protocol["probe_acceptance"]["sha256"] != "b675c1eb23bab38f272e80fdae41a7992b3187d80742d1066715fb647e616a67"
        or probe.get("classification") != "MULTISOURCE_PROBE_SUPPORTED"
        or not _nonqualifying(probe)):
        raise ValueError("diagnostic probe incorrectly qualifies quality")


def validate_initialization_isolation(protocol: Mapping[str, Any], rows: Any,
                                      sink: Mapping[str, Any]) -> None:
    baseline = protocol["baseline_reference"]
    report = json.loads(check(baseline["initialization_report"]).read_text())
    old_rows = [json.loads(line) for line in check(baseline["initialization_layers"]).read_text().splitlines()]
    base_pre = [row for row in sink["pre_initialize_parameters"] if row["name"] != "companion_encoder"]
    if base_pre != report["pre_initialize_parameters"] or len(rows) != 32:
        raise ValueError("shared base initialization changed")
    for layer, row in enumerate(rows):
        if (row["layer"] != layer or row["finite"] is not True
            or row["objective_no_worse_than_zero_with_1e_10_tolerance"] is not True):
            raise ValueError("invalid multisource initializer")
        if layer in MULTISOURCE["untreated_targets"]:
            for key, value in old_rows[layer].items():
                if key != "arm" and row.get(key) != value:
                    raise ValueError(f"untreated initializer changed: {layer} {key}")
    post = {row["name"]: row for row in sink["post_initialize_parameters"]}
    for row in report["post_initialize_parameters"]:
        if row["name"] != "decoder" and post[row["name"]] != row:
            raise ValueError("undeclared base parameter changed during initialization")


def validate_base_normalization(protocol: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    baseline = json.loads(check(protocol["baseline_reference"]["initialization_report"]).read_text())
    actual = {row["name"]: row for row in manifest["tensors"]}
    expected = {row["name"]: row for row in baseline["adapter_manifest"]["tensors"]}
    # ``parameter_manifest`` includes the four floating normalization buffers,
    # but deliberately omits the integral ``selected`` buffer.  The mapping is
    # checked directly immediately before and after the CUDA transfer.
    for name in ("x_mean", "x_scale", "y_mean", "y_scale"):
        if actual[name] != expected[name]:
            raise ValueError(f"base normalization changed: {name}")


class StageTimeoutError(TimeoutError):
    """A producer stage exceeded its prospective wall-time bound."""


@contextmanager
def stage_deadline(seconds: int, label: str) -> Any:
    if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
        raise ValueError("stage deadline changed")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise ValueError("unrelated real-time alarm is active")
    previous = signal.getsignal(signal.SIGALRM)

    def expired(_signum: int, _frame: Any) -> None:
        raise StageTimeoutError(f"{label} stage exceeded {seconds} seconds")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def sha(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return selected_training.canonical(value)


def check(record: Mapping[str, Any]) -> Path:
    path = Path(record["path"])
    if (
        set(record) != {"path", "bytes", "sha256"}
        or not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != record["bytes"]
        or sha(path) != record["sha256"]
    ):
        raise ValueError(f"file binding changed: {path}")
    return path


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_failure_preserving(
    path: Path, primary: BaseException, formatted: str,
) -> NoReturn:
    """Publish failure evidence without replacing the inactive primary error."""

    detached = primary.with_traceback(None)
    try:
        write(path, {"error": str(detached), "traceback": formatted, **FLAGS})
    except BaseException as receipt_error:
        raise detached from receipt_error
    raise detached


def lifetime_barrier(torch: Any) -> dict[str, Any]:
    gc.collect()
    torch.cuda.synchronize()
    before = {
        "allocated": int(torch.cuda.memory_allocated()),
        "reserved": int(torch.cuda.memory_reserved()),
    }
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after = {
        "allocated": int(torch.cuda.memory_allocated()),
        "reserved": int(torch.cuda.memory_reserved()),
    }
    return {
        "sequence": [
            "gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"
        ],
        "before": before,
        "after": after,
        "observed_peak_allocated": int(torch.cuda.max_memory_allocated()),
        "observed_peak_reserved": int(torch.cuda.max_memory_reserved()),
    }


def _nonqualifying(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is expected for key, expected in FLAGS.items())


def training_schedule(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("training_schedule")
    if not isinstance(rows, list) or len(rows) != 2048:
        raise ValueError("TRAIN schedule must contain exactly 2,048 rows")
    order = payload.get("training_order")
    case_ids = [case.get("id") for case in payload.get("cases", []) if case.get("study_split") == "training"]
    observed = []
    for step, row in enumerate(rows, 1):
        if (
            set(row) != {"step", "block", "case_id"}
            or row.get("step") != step
            or row.get("block") != (step - 1) // 128 + 1
            or not isinstance(row.get("case_id"), str)
        ):
            raise ValueError("one-pass TRAIN schedule changed")
        observed.append(row["case_id"])
    if rows != order or len(set(observed)) != 2048 or set(observed) != set(case_ids):
        raise ValueError("TRAIN schedule is not the exact 2,048-case permutation")
    return [
        {"continuation_step": row["step"], "cumulative_step": row["step"],
         "epoch": 1, "case_id": row["case_id"]}
        for row in rows
    ]


def validate_protocol(path: Path, expected_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha(path) != expected_sha256:
        raise ValueError("protocol changed")
    protocol = json.loads(path.read_text())
    if not isinstance(protocol, dict) or set(protocol) != PROTOCOL_KEYS:
        raise ValueError("protocol key set changed")
    if (
        protocol.get("schema") != SCHEMA
        or protocol.get("worker_id") != "gh200"
        or protocol.get("source_alias") != "qwen3"
        or protocol.get("target_alias") != "phi3"
        or protocol.get("source_load_dtype") != "float16"
        or protocol.get("target_load_dtype") != "float16"
        or protocol.get("target_execution_dtype") != "float32"
        or protocol.get("attention") != "eager"
        or protocol.get("output_root") != OUTPUT_ROOT
        or protocol.get("lock") != LOCK
        or protocol.get("cuda") != CUDA
        or protocol.get("runtime_versions") != RUNTIME_VERSIONS
        or protocol.get("dimensions") != DIMENSIONS
        or protocol.get("scored_tokens") != 64
        or protocol.get("case_count") != 2112
        or protocol.get("train_cases") != 2048
        or protocol.get("dev_cases") != 64
        or protocol.get("initialization_cases") != 16
        or protocol.get("updates_per_arm") != 2048
        or protocol.get("training_arms") != list(ARMS)
        or protocol.get("evaluation_candidates") != list(CANDIDATES)
        or protocol.get("measurement_arms") != list(MEASUREMENT_ARMS)
        or protocol.get("mappings")
        != {label: list(selected_training.PRIMARY_MONOTONE) for label in CANDIDATES}
        or protocol.get("multisource") != MULTISOURCE
        or protocol.get("seed") != 2026100111
        or protocol.get("initialization")
        != {"seed": 2026100112, "ridge": 0.01, "maximum_tokens": 16_384}
        or protocol.get("optimizer")
        != {"name": "AdamW", "lr": 1e-5, "eps": 1e-6,
            "weight_decay": 0.01, "foreach": False, "clip_norm": 1.0}
        or protocol.get("objective") != "pure_kl"
        or protocol.get("checkpoint_steps") != [2048]
        or protocol.get("endpoint_step") != 2048
        or protocol.get("stage_timeout_seconds") != STAGE_TIMEOUTS
        or protocol.get("timeout_seconds") != 14400
        or protocol.get("operator_timeout_seconds") != 14460
        or protocol.get("parity") != PARITY
        or protocol.get("comparison_gates") != COMPARISON_GATES
        or protocol.get("absolute_references") != ABSOLUTE_REFERENCES
        or protocol.get("evaluation_before_endpoints_frozen") is not False
        or protocol.get("training_authorized") is not True
        or not _nonqualifying(protocol)
        or set(protocol.get("code", {})) != set(CODE_FILES)
    ):
        raise ValueError("prospective selected-layer contract changed")
    for key, name in CODE_FILES.items():
        if check(protocol["code"][key]).resolve() != Path(__file__).resolve().parent / name:
            raise ValueError("bound code differs from sibling")
    if check(protocol["postprocessor"]).resolve() != Path(__file__).resolve().parent / "compare_receiver.py":
        raise ValueError("bound postprocessor differs from sibling")
    for key in (
        "manifest", "data", "data_readiness", "plan", "training_capture_index", "layer_audit_result",
        "frozen_mappings", "layer_audit_acceptance", "data_independent_readiness",
        "native_domain_reference", "postprocessor",
    ):
        check(protocol[key])
    payload = json.loads(check(protocol["data"]).read_text())
    if not isinstance(payload, dict) or not _nonqualifying(payload):
        raise ValueError("data publication flags changed")
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) != 2112:
        raise ValueError("case inventory changed")
    training = [case for case in cases if case.get("study_split") == "training"]
    validation = [case for case in cases if case.get("study_split") == "validation"]
    init_ids = payload.get("initialization_ids")
    if (
        len(training) != 2048
        or len(validation) != 64
        or payload.get("seed") != 2026100111
        or payload.get("runtime_seed") != 2026100111
        or not isinstance(init_ids, list)
        or len(init_ids) != 16
        or len(set(init_ids)) != 16
        or any(case_id not in {case["id"] for case in training} for case_id in init_ids)
        or payload.get("initialization_seed") != 2026100112
        or protocol["initialization_case_ids_sha256"] != canonical(init_ids)
        or protocol["evaluation_case_ids_sha256"]
        != canonical([case["id"] for case in validation])
    ):
        raise ValueError("initialization or evaluation inventory changed")
    schedule = training_schedule(payload)
    if protocol["training_schedule_sha256"] != canonical(schedule):
        raise ValueError("TRAIN schedule digest changed")
    mappings = json.loads(check(protocol["frozen_mappings"]).read_text())
    selected_map = mappings.get("mappings", {}).get("primary_monotone", {})
    if (
        selected_map.get("source_by_target") != list(selected_training.PRIMARY_MONOTONE)
        or selected_map.get("strategy") != "monotone_maximum_sum"
        or selected_map.get("source_layers") != 36
        or selected_map.get("target_layers") != 32
    ):
        raise ValueError("audit-selected mapping changed")
    layer_result = json.loads(check(protocol["layer_audit_result"]).read_text())
    layer_acceptance = json.loads(check(protocol["layer_audit_acceptance"]).read_text())
    readiness = json.loads(check(protocol["data_readiness"]).read_text())
    independent = json.loads(check(protocol["data_independent_readiness"]).read_text())
    native_reference = json.loads(check(protocol["native_domain_reference"]).read_text())
    native_manifest = native_reference.get("model_manifest", {})
    native_body = dict(native_manifest) if isinstance(native_manifest, dict) else {}
    native_digest = native_body.pop("manifest_sha256", None)
    native_tensors = native_manifest.get("tensors") if isinstance(native_manifest, dict) else None
    independent_bindings = independent.get("bindings", {})
    acceptance_bindings = layer_acceptance.get("bindings", {})
    if (
        layer_result.get("edge") != "qwen3_to_phi3"
        or layer_result.get("frozen_mappings_sha256") != protocol["frozen_mappings"]["sha256"]
        or not _nonqualifying(layer_result)
        or layer_acceptance.get("schema")
        != "layer-audit-gh200-admission-retry-independent-acceptance/v1"
        or layer_acceptance.get("verdict") != "PASS_EXECUTION_VALID_DIAGNOSTIC_RESULT"
        or not _nonqualifying(layer_acceptance)
        or acceptance_bindings.get("result", {}).get("sha256")
        != protocol["layer_audit_result"]["sha256"]
        or acceptance_bindings.get("frozen_mappings", {}).get("sha256")
        != protocol["frozen_mappings"]["sha256"]
        or readiness.get("schema") != "qwen-phi-multisource-receiver-data-readiness/v1"
        or readiness.get("training_order_unchanged") is not True
        or readiness.get("selection_outcome_blind") is not True
        or readiness.get("training_performed") is not False
        or readiness.get("training_capture_tensors_transferred") is not False
        or not _nonqualifying(readiness)
        or independent.get("schema")
        != "qwen-phi-multisource-receiver-data-independent-readiness/v1"
        or independent.get("verdict") != "APPROVE_PROSPECTIVE_DATA"
        or independent.get("checks", {}).get("selection_outcome_blind") is not True
        or not _nonqualifying(independent)
        or any(
            independent_bindings.get(name, {}).get("sha256")
            != protocol[key]["sha256"]
            for name, key in {
                "cases": "data", "data_readiness": "data_readiness",
                "plan": "plan", "training_captures": "training_capture_index",
                "native_domain_reference": "native_domain_reference",
            }.items()
        )
        or independent_bindings.get("prepare_data", {}).get("sha256")
        != protocol["code"]["prepare"]["sha256"]
        or native_reference.get("schema") != "qwen-phi-selected-layer-native-domain-reference/v1"
        or native_reference.get("domain") != "fp16_load_fp32_execution"
        or native_manifest.get("tensor_count") != 195
        or native_manifest.get("finite") is not True
        or native_digest != canonical(native_body)
        or not isinstance(native_tensors, list)
        or len(native_tensors) != 195
        or any(
            row.get("finite") is not True
            or row.get("dtype") != "torch.float32"
            or row.get("device") != "cuda"
            for row in native_tensors
        )
        or native_manifest.get("manifest_sha256") != "a4c0d9a9b633fe53489ca04a47654f945001d8db91546afd25143c560e6d7b64"
        or native_reference.get("source_audit_model_before", {}).get("sha256")
        != acceptance_bindings.get("model_before", {}).get("sha256")
        or not _nonqualifying(native_reference)
    ):
        raise ValueError("bound audit, native-domain, or data evidence changed")
    validate_baseline(protocol, payload)
    return protocol, payload


def native_model_manifest(protocol: Mapping[str, Any]) -> dict[str, Any]:
    reference = json.loads(check(protocol["native_domain_reference"]).read_text())
    manifest = reference.get("model_manifest")
    if not isinstance(manifest, dict):
        raise ValueError("native-domain model manifest changed")
    return manifest


def merge_capture_inventory(
    payload: Mapping[str, Any], reused: Mapping[str, Any], new: Mapping[str, Any]
) -> dict[str, Any]:
    training_ids = [case["id"] for case in payload["cases"] if case["study_split"] == "training"]
    validation_ids = [case["id"] for case in payload["cases"] if case["study_split"] == "validation"]
    if set(reused) != set(training_ids) or set(new) != set(validation_ids):
        raise ValueError("physical capture reuse/new partition changed")
    if set(reused) & set(new):
        raise ValueError("reused and fresh captures overlap")
    return {case_id: reused[case_id] for case_id in training_ids} | {
        case_id: new[case_id] for case_id in validation_ids
    }


def capture_inventory(captures: Mapping[str, Any], ordered_ids: list[str]) -> dict[str, Any]:
    if set(captures) != set(ordered_ids) or len(ordered_ids) != 2112:
        raise ValueError("source capture inventory changed")
    files = []
    for case_id in ordered_ids:
        row = captures[case_id]
        path = check(row["file"])
        files.append({"case_id": case_id, "article_sha256": row["article_sha256"],
                      "file": {"path": str(path), "bytes": row["file"]["bytes"],
                               "sha256": row["file"]["sha256"]}})
    return {"case_ids": ordered_ids, "files": files,
            "source_files_unchanged": True, **FLAGS}


def load_bound_capture(
    case: Mapping[str, Any], capture: Mapping[str, Any], torch: Any
) -> dict[str, Any]:
    saved = torch.load(check(capture["file"]), weights_only=True, map_location="cpu")
    expected = case["render_checks"]["qwen3"]
    proof = capture.get("prefill_proof")
    trace = capture.get("source_only_trace")
    expected_prefix = expected.get("prefix_ids", {})
    if (
        capture.get("article_sha256") != case.get("article_sha256")
        or saved.get("case_id") != case.get("id")
        or saved.get("article_sha256") != case.get("article_sha256")
        or len(saved.get("prefix_ids", [])) != expected_prefix.get("count")
        or canonical(saved.get("prefix_ids")) != expected_prefix.get("sha256")
        or not isinstance(proof, Mapping)
        or proof.get("consumed_input_ids") != saved.get("prefix_ids")
        or proof.get("input_tokens") != expected.get("prefix_tokens")
        or proof.get("resulting_cache_tokens") != expected.get("prefix_tokens")
        or not isinstance(trace, list)
        or len(trace) != 1
        or trace[0].get("model_id") != "qwen3"
        or trace[0].get("purpose") != "source-prefix-capture"
        or trace[0].get("input_tokens") != expected.get("prefix_tokens")
        or trace[0].get("cache_present") is not False
        or trace[0].get("cache_seq_length") != 0
        or trace[0].get("input_ids_sha256") != proof.get("input_ids_sha256")
        or trace[0].get("generated_native_prefix") is not True
        or trace[0].get("used_native_prefix") is not True
        or capture.get("shape") != [36, expected.get("prefix_tokens"), 2048]
        or list(saved["source"].shape)
        != [36, expected.get("prefix_tokens"), 2048]
    ):
        raise ValueError("source capture identity, prefill proof, or geometry changed")
    return saved


def _initialization_pairs(
    runtime: Any,
    payload: Mapping[str, Any],
    captures: Mapping[str, Any],
    torch: Any,
    monitor: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import base_driver as base  # pyright: ignore[reportMissingImports]
    import continuation_scoring as scoring  # pyright: ignore[reportMissingImports]
    import fresh_adapter_init as fresh  # pyright: ignore[reportMissingImports]
    import mesh_architectures as architectures  # pyright: ignore[reportMissingImports]
    import mesh_rendering as rendering  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    import transfer_runtime as runtime_api  # pyright: ignore[reportMissingImports]

    indexed = {case["id"]: case for case in payload["cases"]}
    pairs, declarations = [], []
    for index, case_id in enumerate(payload["initialization_ids"]):
        case, capture = indexed[case_id], captures[case_id]
        saved = load_bound_capture(case, capture, torch)
        rendered = base.checked_render(runtime, case, rendering)
        cache = runtime_api.prefix_cache(runtime, rendered, purpose="initialization_native_prefix")
        scoring.validate_prefill(
            runtime.trace, rendered["prefix_ids"], model_id="phi3",
            purpose="initialization_native_prefix",
        )
        target = architectures.cache_to_content(cache, runtime.model)[
            :, : len(rendered["prefix_ids"]), :
        ].detach().float().cpu()
        source = saved["source"].detach().float().cpu()
        declaration = {
            "case_id": case_id,
            "article_sha256": case["article_sha256"],
            "source_capture_sha256": capture["file"]["sha256"],
            "source_tensor_sha256": fresh._tensor_digest(source),
            "source_render_sha256": fresh._canonical(
                {"prefix_ids": saved["prefix_ids"], "geometry": saved["source_geometry"]}
            ),
            "target_render_sha256": fresh._canonical(
                {"prefix_ids": rendered["prefix_ids"], "geometry": rendered["geometry"]}
            ),
        }
        declarations.append(declaration)
        pairs.append(
            {
                **declaration,
                "study_split": "training",
                "source": source,
                "target": target,
                "source_geometry": saved["source_geometry"],
                "target_geometry": rendered["geometry"],
                "source_prefix_ids": saved["prefix_ids"],
                "target_prefix_ids": rendered["prefix_ids"],
                "target_native_prefix_proof": {
                    "input_tokens": len(rendered["prefix_ids"]),
                    "consumed_input_ids": rendered["prefix_ids"],
                    "input_ids_sha256": roster.canonical_sha256([rendered["prefix_ids"]]),
                    "resulting_cache_tokens": len(rendered["prefix_ids"]),
                },
            }
        )
        del cache, saved
        monitor({"stage": "initialization_teacher", "completed": index + 1, "total": 16})
    return pairs, declarations


def initialize_arm(
    pairs: Any,
    declarations: Any,
    payload: Mapping[str, Any],
    protocol: Mapping[str, Any],
    label: str,
    destination: Path,
    torch: Any,
    load_precision_evidence: Mapping[str, Any],
    monitor: Any,
) -> tuple[Any, dict[str, Any]]:
    import multisource_init as fresh  # pyright: ignore[reportMissingImports]
    import multisource_adapter as multi  # pyright: ignore[reportMissingImports]
    import mesh_rendering as rendering  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]

    initialization_seed = protocol["initialization"]["seed"]
    torch.manual_seed(initialization_seed)
    torch.cuda.manual_seed_all(initialization_seed)
    evidence_path = destination / "initialization-layers.jsonl"
    sink: dict[str, Any] = {}
    with evidence_path.open("x") as stream:
        def persist(row: Mapping[str, Any]) -> None:
            stream.write(json.dumps(dict(row), sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            monitor({"stage": "initialization_solver", "arm": label,
                     "completed": int(row["layer"]) + 1, "total": 32})

        class InitializingMultisourceAdapter(multi.MultisourcePositionAwareAdapter):
            def initialize(self, captures: Any, ridge: float = .01,
                           maximum_tokens: int = 16384) -> Any:
                sink["pre_initialize_parameters"] = parameter_rows(self, torch)
                rows = multi.initialize_multisource(
                    self, captures, ridge=ridge, maximum_tokens=maximum_tokens,
                    evidence_sink=persist,
                )
                sink["post_initialize_parameters"] = parameter_rows(self, torch)
                return [{"layer": row["layer"], "rows": row["rows"],
                         "normalized_mse": row["postcast_normalized_mse"]} for row in rows]
        adapter_class = InitializingMultisourceAdapter
        adapter, proof = fresh.init_from_paired_captures(
            pairs,
            predeclared=declarations,
            training_case_ids=payload["training_ids"],
            adapter_class=adapter_class,
            rendering=rendering,
            torch=torch,
            seed=initialization_seed,
        )
    rows = [json.loads(line) for line in evidence_path.read_text().splitlines()]
    validate_initialization_isolation(protocol, rows, sink)
    observed = tuple(adapter.selected.detach().cpu().tolist())
    if observed != selected_training.PRIMARY_MONOTONE:
        raise ValueError("adapter mapping changed after initialization")
    adapter.to(device="cuda:0", dtype=torch.float32)
    if tuple(adapter.selected.detach().cpu().tolist()) != observed:
        raise ValueError("adapter mapping changed during CUDA transfer")
    manifest = roster.parameter_manifest(torch, adapter)
    validate_base_normalization(protocol, manifest)
    receipt = {
        "arm": label,
        "seed": initialization_seed,
        "initialization_case_ids": payload["initialization_ids"],
        "initialization_case_ids_sha256": canonical(payload["initialization_ids"]),
        "mapping": list(observed),
        "mapping_sha256": canonical(list(observed)),
        "proof": proof,
        "evidence_rows": len(rows),
        "evidence_sha256": sha(evidence_path),
        "adapter_manifest": manifest,
        "load_precision_evidence": load_precision_evidence,
        "pre_initialize_parameters": sink["pre_initialize_parameters"],
        "post_initialize_parameters": sink["post_initialize_parameters"],
        **FLAGS,
    }
    write(destination / "initialization-report.json", receipt)
    return adapter, receipt


def endpoint_metadata(protocol: Mapping[str, Any]) -> dict[str, Any]:
    roster_manifest = json.loads(check(protocol["manifest"]).read_text())
    return {
        "schema": "qwen-phi-multisource-adapter/v1", "arm": "multisource", "step": 2048,
        "mapping": list(selected_training.PRIMARY_MONOTONE),
        "mapping_sha256": canonical(list(selected_training.PRIMARY_MONOTONE)),
        "dimensions": DIMENSIONS, "multisource": MULTISOURCE,
        "seed": protocol["seed"], "objective": "pure_kl", "optimizer_updates": 2048,
        "training_data_sha256": protocol["data"]["sha256"],
        "training_schedule_sha256": protocol["training_schedule_sha256"],
        "training_capture_index_sha256": protocol["training_capture_index"]["sha256"],
        "source_identity": roster_manifest["models"]["qwen3"]["identity"],
        "target_identity": roster_manifest["models"]["phi3"]["identity"],
        "target_execution_domain": "fp16_load_fp32_execution",
        "native_domain_manifest_sha256": native_model_manifest(protocol)["manifest_sha256"],
        "initialization_seed": protocol["initialization"]["seed"],
        "initialization_case_ids_sha256": protocol["initialization_case_ids_sha256"],
        "baseline_checkpoint_sha256": BASELINE_CHECKPOINT, **FLAGS,
    }


def save_endpoint(adapter: Any, label: str, protocol: Mapping[str, Any],
                  destination: Path, torch: Any) -> dict[str, Any]:
    import resource_guard as guard  # pyright: ignore[reportMissingImports]
    if label != "multisource":
        raise ValueError("reference training is prohibited")
    path = destination / "endpoint-02048.pt"
    metadata = endpoint_metadata(protocol)
    payload = {**metadata, "state_dict": {
        key: value.detach().cpu() for key, value in adapter.state_dict().items()}}
    with path.open("xb") as stream:
        torch.save(payload, stream)
    result = {**metadata, "checkpoint": guard.binding(path)}
    write(destination / "endpoint-02048.json", result)
    return result


def load_endpoint(record: Mapping[str, Any], label: str,
                  protocol: Mapping[str, Any], torch: Any) -> Any:
    if label == "primary_monotone":
        import reference_pilot  # pyright: ignore[reportMissingImports]
        original = json.loads(check(protocol["baseline_reference"]["protocol"]).read_text())
        return reference_pilot.load_endpoint(record, label, original, torch)
    if label != "multisource":
        raise ValueError("unknown candidate")
    import multisource_adapter as multi
    expected = endpoint_metadata(protocol)
    if set(record) != set(expected) | {"checkpoint"} or any(
            record.get(key) != value for key, value in expected.items()):
        raise ValueError("treatment endpoint lineage changed")
    saved = torch.load(check(record["checkpoint"]), weights_only=True, map_location="cpu")
    if set(saved) != set(expected) | {"state_dict"} or any(
            saved.get(key) != value for key, value in expected.items()):
        raise ValueError("treatment checkpoint metadata changed")
    adapter = multi.MultisourcePositionAwareAdapter(**DIMENSIONS).to("cuda:0")
    adapter.load_state_dict(saved["state_dict"], strict=True)
    if tuple(adapter.selected.detach().cpu().tolist()) != selected_training.PRIMARY_MONOTONE:
        raise ValueError("treatment mapping changed")
    return adapter.eval().requires_grad_(False)


def train_arm(
    runtime: Any,
    adapter: Any,
    protocol: Mapping[str, Any],
    payload: Mapping[str, Any],
    captures: Mapping[str, Any],
    destination: Path,
    label: str,
    torch: Any,
    monitor: Any,
) -> dict[str, Any]:
    import base_driver as base  # pyright: ignore[reportMissingImports]
    import mesh_rendering as rendering  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    import train_core  # pyright: ignore[reportMissingImports]

    before = roster.parameter_manifest(torch, adapter)
    write(destination / "adapter-before.json", before)
    schedule = training_schedule(payload)
    optimizer = train_core.build_optimizer(adapter, torch)
    indexed = {case["id"]: case for case in payload["cases"]}
    with (destination / "updates.jsonl").open("x") as stream:
        def load_step(record: Mapping[str, Any]) -> tuple[Any, Any, Mapping[str, Any]]:
            case, capture = indexed[record["case_id"]], captures[record["case_id"]]
            saved = load_bound_capture(case, capture, torch)
            rendered = base.checked_render(runtime, case, rendering)
            source = saved["source"].to("cuda:0").detach()
            plan = rendering.alignment_plan(
                saved["source_geometry"], rendered["geometry"], device="cuda:0"
            )
            return source, plan, rendered

        def row_sink(row: Mapping[str, Any]) -> None:
            value = {**row, "arm": label, "source_file": captures[row["case_id"]]["file"], **FLAGS}
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            barrier = lifetime_barrier(torch)
            monitor({"stage": "training", "arm": label,
                     "completed": row["continuation_step"], "total": 2048,
                     "post_update_memory_barrier": barrier})

        def checkpoint_sink(step: int) -> None:
            if step != 2048:
                raise ValueError("intermediate checkpoint requested")

        summary = train_core.train_2048(
            runtime, adapter, schedule, load_step, optimizer, torch, row_sink,
            "pure_kl", checkpoint_sink,
        )
    optimizer.zero_grad(set_to_none=True)
    reference = weakref.ref(optimizer)
    del optimizer
    gc.collect()
    if reference() is not None:
        raise ValueError("optimizer survived endpoint freeze")
    adapter.eval().requires_grad_(False)
    endpoint = save_endpoint(adapter, label, protocol, destination, torch)
    after = roster.parameter_manifest(torch, adapter)
    write(destination / "adapter-after.json", after)
    if before == after or not after["finite"]:
        raise ValueError("training endpoint is unchanged or nonfinite")
    write(destination / "training-summary.json", {**summary, "arm": label, **FLAGS})
    return endpoint


def validate_evaluation_controls(label: str, parent: Any, untrained: Any,
                                 metadata: Mapping[str, Any]) -> None:
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]
    if label == "multisource":
        from multisource_adapter import MultisourcePositionAwareAdapter, CONTROL_SEED
        if (type(parent) is not MultisourcePositionAwareAdapter
            or type(untrained) is not MultisourcePositionAwareAdapter
            or metadata.get("schema") != "qwen-phi-multisource-untrained-control/v1"
            or metadata.get("seed") != CONTROL_SEED
            or metadata.get("endpoint_parameters_copied") is not False):
            raise ValueError("treatment requires exact multisource untrained control")
    elif label == "primary_monotone":
        if not isinstance(parent, PositionAwareAdapter) or type(untrained) is not PositionAwareAdapter:
            raise ValueError("reference control architecture changed")
    else:
        raise ValueError("unknown evaluation candidate")


def evaluate(
    runtime: Any,
    protocol: Mapping[str, Any],
    payload: Mapping[str, Any],
    captures: Mapping[str, Any],
    endpoint: Mapping[str, Any],
    label: str,
    destination: Path,
    torch: Any,
    monitor: Any,
) -> dict[str, Any]:
    import base_driver as base  # pyright: ignore[reportMissingImports]
    import resource_guard as guard  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    import transfer_controls as controls  # pyright: ignore[reportMissingImports]
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]

    validation = [case for case in payload["cases"] if case["study_split"] == "validation"]
    destination.mkdir(parents=True, exist_ok=False)
    adapter = load_endpoint(endpoint, label, protocol, torch)
    if label == "multisource":
        from multisource_adapter import build_multisource_untrained_control
        untrained, metadata = build_multisource_untrained_control(adapter)
    else:
        untrained, metadata = controls.build_untrained_control(adapter, PositionAwareAdapter, torch)
    validate_evaluation_controls(label, adapter, untrained, metadata)
    adapters = (adapter, untrained)
    before = [roster.parameter_manifest(torch, value) for value in adapters]
    write(destination / "adapter-before.json", before)
    write(destination / "default-weight-control.json", metadata)
    rows_path = destination / "measurements.jsonl"
    with rows_path.open("x") as stream:
        for index, case in enumerate(validation, 1):
            with torch.no_grad():
                row = base.measure_case(
                    runtime, case, protocol, payload, captures, adapters, torch
                )
            value = {
                **row, "candidate": label, "checkpoint_sha256": endpoint["checkpoint"]["sha256"],
                "optimizer_updates": 0, **FLAGS,
            }
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            del row, value
            barrier = lifetime_barrier(torch)
            monitor({"stage": "evaluation", "candidate": label,
                     "completed": index, "total": 64,
                     "post_case_memory_barrier": barrier})
    after = [roster.parameter_manifest(torch, value) for value in adapters]
    write(destination / "adapter-after.json", after)
    if before != after:
        raise ValueError("DEV evaluation changed frozen adapters")
    return {"rows": 64, "checkpoint": endpoint,
            "measurements": guard.binding(rows_path), **FLAGS}


def _execute_training_arm(
    runtime: Any, protocol: Mapping[str, Any], payload: Mapping[str, Any],
    captures: Mapping[str, Any], arm: Path, label: str, torch: Any, monitor: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Own every arm-local CUDA object in one clearable exception frame."""

    pairs, declarations = _initialization_pairs(runtime, payload, captures, torch, monitor)
    input_rows = [
        {
            key: pair[key]
            for key in (
                "case_id", "article_sha256", "source_capture_sha256",
                "source_tensor_sha256", "source_render_sha256", "target_render_sha256",
                "study_split", "source_geometry", "target_geometry",
                "source_prefix_ids", "target_prefix_ids", "target_native_prefix_proof",
            )
        }
        for pair in pairs
    ]
    original_inputs = json.loads(check(protocol["baseline_reference"]["initialization_inputs"]).read_text())
    if input_rows != original_inputs["rows"] or declarations != original_inputs["declarations"]:
        raise ValueError("multisource initialization input tensors/renders differ from baseline")
    write(arm / "initialization-inputs.json", {
        "arm": label, "rows": input_rows, "declarations": declarations,
        "initialization_case_ids_sha256": canonical(payload["initialization_ids"]),
        **FLAGS,
    })
    adapter, receipt = initialize_arm(
        pairs, declarations, payload, protocol, label, arm, torch,
        {"domain": "fp16_load_fp32_execution"}, monitor,
    )
    endpoint = train_arm(
        runtime, adapter, protocol, payload, captures, arm, label, torch, monitor,
    )
    return endpoint, receipt


def _cleanup_runtime(
    base: Any, torch: Any, runtime: Any, destination: Path,
    primary: BaseException | None, formatted: str | None,
) -> None:
    """Always clean after inactive numerical frames and retain the primary failure."""

    receipt_error = None
    if primary is not None:
        try:
            write(destination / "primary-error.json", {
                "error_type": type(primary).__name__, "error": str(primary),
                "traceback": formatted, **FLAGS,
            })
        except BaseException as error:
            receipt_error = error
    cleanup_error = None
    try:
        base.cleanup(torch, runtime, destination / "cleanup.json")
    except BaseException as error:
        cleanup_error = error
        try:
            write(destination / "cleanup-error.json", {
                "error_type": type(error).__name__, "error": str(error), **FLAGS,
            })
        except BaseException:
            pass
    if primary is not None:
        if cleanup_error is not None:
            raise primary from cleanup_error
        if receipt_error is not None:
            raise primary from receipt_error
        raise primary
    if cleanup_error is not None:
        raise cleanup_error
    if receipt_error is not None:
        raise receipt_error


def run_recipient(
    protocol: dict[str, Any], payload: dict[str, Any], manifest: dict[str, Any],
    captures: dict[str, Any], output: Path, torch: Any, transformers: Any,
    monitor: Any,
) -> None:
    import base_driver as base  # pyright: ignore[reportMissingImports]
    import mesh_rendering as rendering  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]

    root = output / "recipient"
    root.mkdir()
    ordered_ids = [case["id"] for case in payload["cases"]]
    source_before = capture_inventory(captures, ordered_ids)
    write(root / "source-files-before.json", source_before)
    expected_model = native_model_manifest(protocol)
    endpoints, init_receipts = {}, {}
    try:
        with stage_deadline(protocol["stage_timeout_seconds"]["training"], "training"):
            for label in ARMS:
                arm = root / "training" / label
                arm.mkdir(parents=True)
                runtime = selected_training.build_fp16_runtime(
                    manifest, torch=torch, transformers=transformers,
                    rendering=rendering, roster=roster
                )
                primary = None
                formatted = None
                try:
                    model_before = roster.parameter_manifest(torch, runtime.model)
                    if model_before != expected_model:
                        raise ValueError(
                            "recipient model differs from accepted FP16-load FP32 native domain"
                        )
                    write(arm / "model-before.json", model_before)
                    endpoint, receipt = _execute_training_arm(
                        runtime, protocol, payload, captures, arm, label, torch, monitor
                    )
                    init_receipts[label] = receipt
                    endpoints[label] = endpoint
                    model_after = roster.parameter_manifest(torch, runtime.model)
                    write(arm / "model-after.json", model_after)
                    if model_after != expected_model:
                        raise ValueError("recipient model changed during arm training")
                except BaseException as error:
                    formatted = traceback.format_exc()
                    primary = error.with_traceback(None)
                    if error.__traceback__ is not None:
                        traceback.clear_frames(error.__traceback__)
                _cleanup_runtime(base, torch, runtime, arm, primary, formatted)
        baseline = protocol["baseline_reference"]
        endpoints["primary_monotone"] = json.loads(check(baseline["endpoint"]).read_text())
        init_receipts["primary_monotone"] = json.loads(check(baseline["initialization_report"]).read_text())
        write(root / "ENDPOINTS-FROZEN.json", {
            "unix": time.time(), "endpoints": endpoints,
            "candidates": {label: endpoints[label] for label in CANDIDATES},
            "initialization": init_receipts, "dev_evaluation_observed": False,
            **FLAGS,
        })
        runtime = selected_training.build_fp16_runtime(
            manifest, torch=torch, transformers=transformers,
            rendering=rendering, roster=roster
        )
        primary = None
        formatted = None
        results: dict[str, Any] = {}
        try:
            before = roster.parameter_manifest(torch, runtime.model)
            if before != expected_model:
                raise ValueError("evaluation model differs from accepted FP16-load FP32 native domain")
            write(root / "parameter-before.json", before)
            with stage_deadline(protocol["stage_timeout_seconds"]["evaluation"], "evaluation"):
                results = {
                    label: evaluate(
                        runtime, protocol, payload, captures, endpoints[label], label,
                        root / "evaluation" / label, torch, monitor,
                    ) for label in CANDIDATES
                }
            base.frozen_after(torch, runtime, before, root / "parameter-after.json")
        except BaseException as error:
            formatted = traceback.format_exc()
            primary = error.with_traceback(None)
            if error.__traceback__ is not None:
                traceback.clear_frames(error.__traceback__)
        _cleanup_runtime(base, torch, runtime, root, primary, formatted)
        source_after = capture_inventory(captures, ordered_ids)
        write(root / "source-files-after.json", source_after)
        if source_before != source_after:
            raise ValueError("source captures changed during recipient execution")
        write(root / "result.json", {
            "schema": RESULT_SCHEMA, "models_frozen": True,
            "source_files_unchanged": True, "source_files_after": source_after,
            "updates_per_arm": 2048,
            "training_arms": 1, "training_cases": 2048,
            "baseline_training_reused": True, "baseline_checkpoint_sha256": BASELINE_CHECKPOINT,
            "evaluation_candidates": 2, "evaluation_rows": 128,
            "initialization_cases_per_arm": 16, "fresh_optimizer_per_arm": True,
            "optimizer_state_resumed": False, "training_endpoints": endpoints,
            "results": results, "representation_probe_is_separate": True, **FLAGS,
        })
    except BaseException as error:
        formatted = traceback.format_exc()
        primary = error.with_traceback(None)
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        write_failure_preserving(root / "stage-error.json", primary, formatted)


def check_additive_cuda_kernel(torch: Any) -> dict[str, Any]:
    """Exercise the exact unique-index operation under production determinism."""
    if not torch.are_deterministic_algorithms_enabled():
        raise ValueError("determinism disabled")
    targets = torch.tensor(MULTISOURCE["treated_targets"], device="cuda:0")
    base = torch.zeros((32, 2, 256), device="cuda:0", requires_grad=True)
    addition = torch.ones((25, 2, 256), device="cuda:0", requires_grad=True)
    result = base.index_add(0, targets, addition)
    result.sum().backward()
    if (not bool(torch.equal(base.grad, torch.ones_like(base)))
        or not bool(torch.equal(addition.grad, torch.ones_like(addition)))
        or float(result.sum()) != 25 * 2 * 256):
        raise ValueError("additive CUDA kernel forward/backward differs")
    del targets, base, addition, result
    gc.collect()
    torch.cuda.synchronize()
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is not None:
        clear()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    if torch.cuda.memory_allocated() != 0 or torch.cuda.memory_reserved() != 0:
        raise ValueError("kernel preflight retained device tensors")
    return {"deterministic_index_add_forward_backward": True, "strict_zero": True,
            "model_loaded": False, "quality_evidence": False, **FLAGS}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol, payload = validate_protocol(args.protocol, args.protocol_sha256)
    if args.validate_only:
        print(json.dumps({"protocol_sha256": args.protocol_sha256,
                          "cpu_validation_passed": True, "gpu_started": False}))
        return 0
    import resource_guard as guard  # pyright: ignore[reportMissingImports]

    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (protocol["lock"]["device"], protocol["lock"]["inode"]):
        raise ValueError("persistent GPU lock changed")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol["output_root"]) / "run-v1"
    guard.ROOT = Path(protocol["output_root"])
    admission = guard.resources(protocol, admission=True)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "RUN.json", {"pid": os.getpid(), "unix": time.time(),
          "protocol_sha256": args.protocol_sha256, "admission": admission, **FLAGS})
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": protocol["cuda"]["gpu_uuid"],
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false", "USE_TF": "0", "USE_FLAX": "0",
    })
    try:
        import torch
        import transformers  # pyright: ignore[reportMissingImports]

        for key, name in CODE_FILES.items():
            module = importlib.import_module(name[:-3])
            if module.__file__ is None or Path(module.__file__).resolve() != check(protocol["code"][key]).resolve():
                raise ValueError("loaded module differs from bound code")
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(
            protocol["cuda"]["allocator_limit_bytes"] / torch.cuda.get_device_properties(0).total_memory, 0
        )
        torch.manual_seed(protocol["seed"])
        write(output / "additive-kernel-preflight.json", check_additive_cuda_kernel(torch))
        manifest = json.loads(check(protocol["manifest"]).read_text())
        with (output / "resource-observations.jsonl").open("x") as stream:
            def monitor(progress: Mapping[str, Any]) -> None:
                value = {"unix": time.time(), "progress": dict(progress),
                         "resources": guard.resources(protocol, admission=False)}
                stream.write(json.dumps(value, sort_keys=True) + "\n")
                stream.flush()

            reused = json.loads(check(protocol["training_capture_index"]).read_text())
            reused = reused.get("captures", reused)
            validation_payload = {
                **payload,
                "cases": [case for case in payload["cases"] if case["study_split"] == "validation"],
            }
            import base_driver as base  # pyright: ignore[reportMissingImports]
            with stage_deadline(protocol["stage_timeout_seconds"]["source"], "source"):
                new = base.capture_sources(
                    protocol, validation_payload, manifest, output, torch, transformers, monitor
                )
            captures = merge_capture_inventory(payload, reused, new)
            run_recipient(protocol, payload, manifest, captures, output, torch, transformers, monitor)
        result = json.loads((output / "recipient" / "result.json").read_text())
        write(output / "result.json", {**result, "protocol_sha256": args.protocol_sha256})
        write(output / "WORK-COMPLETE.json", {
            "unix": time.time(), "pid": os.getpid(), "protocol_sha256": args.protocol_sha256,
            "result_sha256": sha(output / "result.json"), **FLAGS,
        })
        return 0
    except BaseException as error:
        formatted = traceback.format_exc()
        primary = error.with_traceback(None)
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        write_failure_preserving(output / "FAILED.json", primary, formatted)


if __name__ == "__main__":
    raise SystemExit(main())
