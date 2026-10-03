"""Matched selected-layer comparison producer for Phi-to-Granite transfer."""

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
from typing import Any
import weakref

import selected_layer_training as selected_training


SCHEMA = "phi-granite-selected-layer-comparison-protocol/v1"
RESULT_SCHEMA = "phi-granite-selected-layer-comparison-result/v1"
ARMS = ("normalized_depth", "primary_monotone")
CANDIDATES = ARMS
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
OUTPUT_ROOT = "/home/ubuntu/model-mesh-20260926/phi-granite-selected-layer-comparison-v1-admission-retry-v1/attempt-v1/h100"
LOCK = {
    "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
    "device": 64769,
    "inode": 30718008,
}
CUDA = {
    "device": "cuda:0",
    "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
    "protected_pid": 68068,
    "minimum_free_bytes": 53687091200,
    "allocator_limit_bytes": 47244640256,
    "process_ceiling_bytes": 46170898432,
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
    "frozen_mappings", "layer_audit_acceptance", "precision_result",
    "precision_acceptance", "target_domain_choice", "data_independent_readiness",
    "native_domain_reference",
    "selected_target_execution_domain",
    "evaluation_before_endpoints_frozen", "training_authorized",
    "comparison_gates", "absolute_references", *FLAGS,
}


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
            set(row) != {"step", "epoch", "case_id"}
            or row.get("step") != step
            or row.get("epoch") != 1
            or not isinstance(row.get("case_id"), str)
        ):
            raise ValueError("one-pass TRAIN schedule changed")
        observed.append(row["case_id"])
    if rows != order or len(set(observed)) != 2048 or set(observed) != set(case_ids):
        raise ValueError("TRAIN schedule is not the exact 2,048-case permutation")
    return [
        {"continuation_step": row["step"], "cumulative_step": row["step"],
         "epoch": row["epoch"], "case_id": row["case_id"]}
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
        or protocol.get("worker_id") != "h100"
        or protocol.get("source_alias") != "phi3"
        or protocol.get("target_alias") != "granite"
        or protocol.get("source_load_dtype") != "float16"
        or protocol.get("target_load_dtype") != "bfloat16"
        or protocol.get("target_execution_dtype") != "float32"
        or protocol.get("selected_target_execution_domain") != "bf16_load_fp32_execution"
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
        != {label: list(selected_training.mapping_for(label)) for label in ARMS}
        or protocol.get("seed") != 2026100111
        or protocol.get("initialization")
        != {"seed": 2026100103, "ridge": 0.01, "maximum_tokens": 16_384}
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
    for key in (
        "manifest", "data", "data_readiness", "plan", "training_capture_index", "layer_audit_result",
        "frozen_mappings", "layer_audit_acceptance", "precision_result",
        "precision_acceptance", "target_domain_choice", "data_independent_readiness",
        "native_domain_reference",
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
        or not isinstance(init_ids, list)
        or len(init_ids) != 16
        or len(set(init_ids)) != 16
        or any(case_id not in {case["id"] for case in training} for case_id in init_ids)
        or payload.get("initialization_seed") != 2026100103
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
        or selected_map.get("source_layers") != 32
        or selected_map.get("target_layers") != 40
    ):
        raise ValueError("audit-selected mapping changed")
    precision = json.loads(check(protocol["precision_result"]).read_text())
    precision_acceptance = json.loads(check(protocol["precision_acceptance"]).read_text())
    layer_acceptance = json.loads(check(protocol["layer_audit_acceptance"]).read_text())
    choice = json.loads(check(protocol["target_domain_choice"]).read_text())
    readiness = json.loads(check(protocol["data_readiness"]).read_text())
    independent = json.loads(check(protocol["data_independent_readiness"]).read_text())
    native_reference = json.loads(check(protocol["native_domain_reference"]).read_text())
    native_manifest = native_reference.get("model_manifest", {})
    native_manifest_body = dict(native_manifest) if isinstance(native_manifest, dict) else {}
    native_manifest_digest = native_manifest_body.pop("manifest_sha256", None)
    native_tensors = native_manifest.get("tensors") if isinstance(native_manifest, dict) else None
    if (
        precision.get("schema") != "granite-native-precision-diagnostic-result/v1"
        or precision.get("domains")
        != ["historical_fp16_load_fp32_execution", "bf16_load_fp32_execution"]
        or precision.get("execution_domains_separate") is not True
        or precision.get("training_performed") is not False
        or precision.get("adapter_used") is not False
        or precision.get("checkpoint_written") is not False
        or not _nonqualifying(precision)
        or precision_acceptance.get("schema")
        != "granite-native-precision-diagnostic-independent-acceptance/v1"
        or precision_acceptance.get("verdict")
        != "PASS_EXECUTION_VALID_NATIVE_PRECISION_DIAGNOSTIC"
        or precision_acceptance.get("checks", {}).get(
            "bf16_implicated_qk_coefficients_nonzero_and_roundtrip_exact"
        ) is not True
        or not _nonqualifying(precision_acceptance)
        or layer_acceptance.get("schema")
        != "layer-correspondence-audit-independent-acceptance/v1"
        or layer_acceptance.get("verdict")
        != "PASS_EXECUTION_VALID_REPRESENTATION_DIAGNOSTIC"
        or layer_acceptance.get("scope", {}).get("execution_valid") is not True
        or layer_acceptance.get("scope", {}).get("representation_diagnostic_valid") is not True
        or not _nonqualifying(layer_acceptance.get("scope", {}))
        or choice.get("schema") != "selected-layer-target-domain-choice/v1"
        or choice.get("chosen_domain") != "bf16_load_fp32_execution"
        or choice.get("load_dtype") != "bfloat16"
        or choice.get("execution_dtype") != "float32"
        or choice.get("validity_criteria") != {
            "bound_bf16_coefficients_preserved": True,
            "deterministic_within_domain_two_repeats": True,
            "finite": True,
            "strict_zero_cleanup": True,
        }
        or choice.get("evidence", {}).get("diagnostic_result", {}).get("sha256")
        != protocol["precision_result"]["sha256"]
        or choice.get("evidence", {}).get("independent_acceptance", {}).get("sha256")
        != protocol["precision_acceptance"]["sha256"]
        or not _nonqualifying(choice)
        or readiness.get("schema") != "selected-layer-data-readiness/v1"
        or readiness.get("training_order_unchanged") is not True
        or readiness.get("selection_outcome_blind") is not True
        or readiness.get("training_performed") is not False
        or readiness.get("training_capture_tensors_transferred") is not False
        or not _nonqualifying(readiness)
        or independent.get("schema")
        != "phi-granite-selected-layer-comparison-data-independent-readiness/v1"
        or independent.get("verdict") != "APPROVE_PROSPECTIVE_DATA_AND_TARGET_DOMAIN"
        or independent.get("training_performed") is not False
        or independent.get("selection_outcome_blind") is not True
        or not _nonqualifying(independent)
        or any(
            independent.get("bindings", {}).get(key, {}).get("sha256")
            != protocol[protocol_key]["sha256"]
            for key, protocol_key in {
                "cases": "data", "data_readiness": "data_readiness",
                "plan": "plan", "prepare_data": "code",
                "target_domain_choice": "target_domain_choice",
                "training_captures": "training_capture_index",
            }.items()
            if key != "prepare_data"
        )
        or independent.get("bindings", {}).get("prepare_data", {}).get("sha256")
        != protocol["code"]["prepare"]["sha256"]
        or native_reference.get("schema") != "selected-layer-native-domain-reference/v1"
        or native_reference.get("domain") != "bf16_load_fp32_execution"
        or native_manifest.get("tensor_count") != 363
        or native_manifest.get("finite") is not True
        or native_manifest_digest != canonical(native_manifest_body)
        or not isinstance(native_tensors, list)
        or len(native_tensors) != 363
        or any(
            row.get("finite") is not True
            or row.get("dtype") != "torch.float32"
            or row.get("device") != "cuda"
            for row in native_tensors
        )
        or native_manifest.get("manifest_sha256")
        != "0d9ed69399631ab266fd35931d6dbdde55de098fa4acf45a04e6d435b2d13da8"
        or not isinstance(native_reference.get("normalized_model_manifest_sha256"), str)
        or len(native_reference["normalized_model_manifest_sha256"]) != 64
        or set(native_reference.get("source_repeat", {})) != {"path", "bytes", "sha256"}
        or native_reference.get("source_repeat", {}).get("sha256")
        != precision_acceptance.get("bindings", {}).get("repeat_1", {}).get("sha256")
        or not _nonqualifying(native_reference)
    ):
        raise ValueError("bound audit, precision, domain-choice, or data evidence changed")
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
    expected = case["render_checks"]["phi3"]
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
        or trace[0].get("model_id") != "phi3"
        or trace[0].get("purpose") != "source-prefix-capture"
        or trace[0].get("input_tokens") != expected.get("prefix_tokens")
        or trace[0].get("cache_present") is not False
        or trace[0].get("cache_seq_length") != 0
        or trace[0].get("input_ids_sha256") != proof.get("input_ids_sha256")
        or trace[0].get("generated_native_prefix") is not True
        or trace[0].get("used_native_prefix") is not True
        or capture.get("shape") != [32, expected.get("prefix_tokens"), 6144]
        or list(saved["source"].shape)
        != [32, expected.get("prefix_tokens"), 6144]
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
            runtime.trace, rendered["prefix_ids"], model_id="granite",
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
    import fresh_adapter_init as fresh  # pyright: ignore[reportMissingImports]
    import mesh_rendering as rendering  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]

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
                     "completed": int(row["layer"]) + 1, "total": 40})

        adapter_class = selected_training.mapped_ridge_adapter_class(
            PositionAwareAdapter, label, torch, sink, persist
        )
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
    selected_training.validate_initialization_evidence(rows, label)
    observed = tuple(adapter.selected.detach().cpu().tolist())
    if observed != selected_training.mapping_for(label):
        raise ValueError("adapter mapping changed after initialization")
    adapter.to(device="cuda:0", dtype=torch.float32)
    if tuple(adapter.selected.detach().cpu().tolist()) != observed:
        raise ValueError("adapter mapping changed during CUDA transfer")
    manifest = roster.parameter_manifest(torch, adapter)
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


def save_endpoint(
    adapter: Any, label: str, protocol: Mapping[str, Any], destination: Path, torch: Any
) -> dict[str, Any]:
    import resource_guard as guard  # pyright: ignore[reportMissingImports]

    path = destination / "endpoint-02048.pt"
    roster_manifest = json.loads(check(protocol["manifest"]).read_text())
    payload = {
        "schema": "phi-granite-selected-layer-adapter/v1",
        "arm": label,
        "step": 2048,
        "mapping": list(selected_training.mapping_for(label)),
        "mapping_sha256": canonical(list(selected_training.mapping_for(label))),
        "dimensions": DIMENSIONS,
        "seed": protocol["seed"],
        "objective": "pure_kl",
        "optimizer_updates": 2048,
        "training_data_sha256": protocol["data"]["sha256"],
        "training_schedule_sha256": protocol["training_schedule_sha256"],
        "training_capture_index_sha256": protocol["training_capture_index"]["sha256"],
        "source_identity": roster_manifest["models"]["phi3"]["identity"],
        "target_identity": roster_manifest["models"]["granite"]["identity"],
        "target_execution_domain": protocol["selected_target_execution_domain"],
        "native_domain_manifest_sha256": native_model_manifest(protocol)[
            "manifest_sha256"
        ],
        "initialization_seed": protocol["initialization"]["seed"],
        "initialization_case_ids_sha256": protocol["initialization_case_ids_sha256"],
        "state_dict": {key: value.detach().cpu() for key, value in adapter.state_dict().items()},
        **FLAGS,
    }
    with path.open("xb") as stream:
        torch.save(payload, stream)
    binding = guard.binding(path)
    metadata = {key: value for key, value in payload.items() if key != "state_dict"} | {
        "checkpoint": binding
    }
    write(destination / "endpoint-02048.json", metadata)
    return metadata


def load_endpoint(
    record: Mapping[str, Any], label: str, protocol: Mapping[str, Any], torch: Any
) -> Any:
    metadata_keys = {
        "schema", "arm", "step", "mapping", "mapping_sha256", "dimensions",
        "seed", "objective", "optimizer_updates", "training_data_sha256",
        "training_schedule_sha256", "training_capture_index_sha256",
        "source_identity", "target_identity", "target_execution_domain",
        "native_domain_manifest_sha256", "initialization_seed",
        "initialization_case_ids_sha256", *FLAGS,
    }
    if set(record) != metadata_keys | {"checkpoint"}:
        raise ValueError("endpoint lineage changed")
    roster_manifest = json.loads(check(protocol["manifest"]).read_text())
    expected = {
        "schema": "phi-granite-selected-layer-adapter/v1",
        "arm": label,
        "step": 2048,
        "mapping": list(selected_training.mapping_for(label)),
        "mapping_sha256": canonical(list(selected_training.mapping_for(label))),
        "dimensions": DIMENSIONS,
        "seed": protocol["seed"],
        "objective": "pure_kl",
        "optimizer_updates": 2048,
        "training_data_sha256": protocol["data"]["sha256"],
        "training_schedule_sha256": protocol["training_schedule_sha256"],
        "training_capture_index_sha256": protocol["training_capture_index"]["sha256"],
        "source_identity": roster_manifest["models"]["phi3"]["identity"],
        "target_identity": roster_manifest["models"]["granite"]["identity"],
        "target_execution_domain": protocol["selected_target_execution_domain"],
        "native_domain_manifest_sha256": native_model_manifest(protocol)[
            "manifest_sha256"
        ],
        "initialization_seed": protocol["initialization"]["seed"],
        "initialization_case_ids_sha256": protocol["initialization_case_ids_sha256"],
        **FLAGS,
    }
    if (
        any(record.get(key) != value for key, value in expected.items())
    ):
        raise ValueError("endpoint lineage changed")
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]

    saved = torch.load(check(record["checkpoint"]), weights_only=True, map_location="cpu")
    if (
        set(saved) != set(expected) | {"state_dict"}
        or any(saved.get(key) != value for key, value in expected.items())
    ):
        raise ValueError("endpoint metadata differs from checkpoint")
    adapter_class = selected_training.mapped_adapter_class(PositionAwareAdapter, label, torch)
    adapter = adapter_class(**DIMENSIONS).to("cuda:0")
    adapter.load_state_dict(saved["state_dict"], strict=True)
    if tuple(adapter.selected.detach().cpu().tolist()) != selected_training.mapping_for(label):
        raise ValueError("loaded endpoint mapping changed")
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
    adapter = load_endpoint(endpoint, label, protocol, torch)
    adapter_class = selected_training.mapped_adapter_class(PositionAwareAdapter, label, torch)
    untrained, metadata = controls.build_untrained_control(adapter, adapter_class, torch)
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
    adapter, receipt = initialize_arm(
        pairs, declarations, payload, protocol, label, arm, torch,
        runtime.load_precision_evidence, monitor,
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
                runtime = selected_training.build_bf16_runtime(
                    manifest["models"]["granite"], torch=torch, transformers=transformers,
                    rendering=rendering, roster=roster,
                )
                primary = None
                formatted = None
                try:
                    model_before = roster.parameter_manifest(torch, runtime.model)
                    if model_before != expected_model:
                        raise ValueError(
                            "recipient model differs from accepted BF16 native domain"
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
        if (
            init_receipts[ARMS[0]]["initialization_case_ids_sha256"]
            != init_receipts[ARMS[1]]["initialization_case_ids_sha256"]
            or init_receipts[ARMS[0]]["seed"] != init_receipts[ARMS[1]]["seed"]
        ):
            raise ValueError("arm initialization inputs or RNG differ")
        if (
            init_receipts[ARMS[0]]["pre_initialize_parameters"]
            != init_receipts[ARMS[1]]["pre_initialize_parameters"]
        ):
            raise ValueError("fresh parameter initialization differed between arms")
        write(root / "ENDPOINTS-FROZEN.json", {
            "unix": time.time(), "endpoints": endpoints,
            "candidates": {label: endpoints[label] for label in CANDIDATES},
            "initialization": init_receipts, "dev_evaluation_observed": False,
            **FLAGS,
        })
        runtime = selected_training.build_bf16_runtime(
            manifest["models"]["granite"], torch=torch, transformers=transformers,
            rendering=rendering, roster=roster,
        )
        primary = None
        formatted = None
        results: dict[str, Any] = {}
        try:
            before = roster.parameter_manifest(torch, runtime.model)
            if before != expected_model:
                raise ValueError("evaluation model differs from accepted BF16 native domain")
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
            "training_arms": 2, "training_cases": 2048,
            "evaluation_candidates": 2, "evaluation_rows": 128,
            "initialization_cases_per_arm": 16, "fresh_optimizer_per_arm": True,
            "optimizer_state_resumed": False, "training_endpoints": endpoints,
            "results": results, "representation_probe_is_separate": True, **FLAGS,
        })
    except BaseException as error:
        write(root / "stage-error.json", {
            "error": str(error), "traceback": traceback.format_exc(), **FLAGS,
        })
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        raise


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
        write(output / "FAILED.json", {"error": str(error),
              "traceback": traceback.format_exc(), **FLAGS})
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        raise error.with_traceback(None)


if __name__ == "__main__":
    raise SystemExit(main())
