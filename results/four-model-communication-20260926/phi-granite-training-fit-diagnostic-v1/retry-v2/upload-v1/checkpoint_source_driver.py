"""Fresh Phi-to-Granite natural-continuation training pilot."""

from __future__ import annotations

import argparse
import fcntl
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import threading
import time
import traceback
from typing import Any

SCHEMA = "phi-granite-natural-pilot-protocol/v3"
RESULT_SCHEMA = "phi-granite-natural-pilot-result/v3"
CHECKPOINT_SCHEMA = "phi-granite-natural-adapter/v3"
CODE_FILES = {
    "driver": "pilot_driver.py",
    "launch": "transfer_launch.py",
    "base_driver": "base_driver.py",
    "runtime": "transfer_runtime.py",
    "scoring": "continuation_scoring.py",
    "controls": "transfer_controls.py",
    "prepare": "prepare_data.py",
    "training": "train_core.py",
    "initializer": "fresh_adapter_init.py",
    "cuda_ridge": "cuda_fp64_ridge.py",
    "roster_runtime": "roster_runtime.py",
    "resource_guard": "resource_guard.py",
    "mesh_adapter": "mesh_adapter.py",
    "mesh_architectures": "mesh_architectures.py",
    "mesh_rendering": "mesh_rendering.py",
}
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 6144,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
ARMS = [
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "shuffled_source",
    "frozen_untrained_mapper",
]
INITIALIZER_BACKEND = "torch.linalg.solve/cuda/fp64-guarded/v1"
REPAIR_CODE_SHA256 = "f19ec89eaed33902640f896204690c4c6535f1e97f6b2e042712155fd356dbd6"
MEMORY_PROBE_ACCEPTANCE_SHA256 = "957a1ce64532b30842c5b8041bbcf91bcba7811b9a1d727f70c243b0cdc0286e"
POST_UPDATE_LIFETIME_BARRIER = [
    "gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"
]


def sha(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(record: dict[str, Any]) -> Path:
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


def validate(path: Path, expected: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha(path) != expected:
        raise ValueError("protocol changed")
    p = json.loads(path.read_text())
    expected_gates = {
        "minimum_mean_nll_gap_improvement": 0.1,
        "minimum_mean_teacher_kl_improvement": 0.1,
        "minimum_joint_improved_cases": 10,
        "source_control_mean_nll_and_kl_strict_advantage": True,
        "minimum_cases_beating_all_controls": 10,
    }
    if (
        p.get("schema") != SCHEMA
        or p.get("worker_id") != "h100"
        or p.get("source_alias") != "phi3"
        or p.get("target_alias") != "granite"
        or p.get("seed") != 2026100103
        or p.get("updates") != 128
        or p.get("train_cases") != 128
        or p.get("validation_cases") != 32
        or p.get("case_count") != 160
        or p.get("scored_tokens") != 64
        or p.get("timeout_seconds") != 3600
        or p.get("stage_timeout_seconds")
        != {"source": 900, "initialization_scratch": 1200, "recipient": 1200}
        or p.get("checkpoint_load_dtype") != "float16"
        or p.get("source_execution_dtype") != "float16"
        or p.get("target_execution_dtype") != "float32"
        or p.get("attention") != "eager"
        or p.get("optimizer")
        != {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        }
        or p.get("objective")
        != {"ce": 1.0, "kl_native_to_mapped": 1.0, "normalized_prefix_cache_mse": 0.02}
        or p.get("dimensions") != DIMENSIONS
        or p.get("initialization")
        != {"cases": 16, "seed": 2026100103, "ridge": 0.01, "maximum_tokens": 16384}
        or p.get("memory_preflight")
        != {
            "scratch_updates": 1,
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
            "rebuild_after": True,
        }
        or p.get("post_update_lifetime_barrier")
        != {
            "sequence": POST_UPDATE_LIFETIME_BARRIER,
            "every_updates": 1,
            "validated_updates": 16,
            "acceptance_sha256": MEMORY_PROBE_ACCEPTANCE_SHA256,
        }
        or p.get("initializer_backend") != INITIALIZER_BACKEND
        or p.get("repair_guards")
        != {
            "layers": 40,
            "rows_per_layer": 7715,
            "maximum_backward_error": 1e-10,
            "regularized_objective_no_worse_than_zero": True,
            "postcast_finite": True,
        }
        or p.get("checkpoint_steps") != [0, 128]
        or p.get("sole_evaluation_step") != 128
        or p.get("comparison_baselines") != ["initializer"]
        or p.get("arms") != ARMS
        or p.get("parity")
        != {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
        or p.get("validation_gates_per_bucket") != expected_gates
        or p.get("absolute_diagnostic_gates_per_bucket")
        != {"maximum_nll_gap": 0.02, "maximum_teacher_kl": 0.02}
        or p.get("training_authorized") is not True
        or p.get("quality_certified") is not False
        or p.get("promotion_allowed") is not False
        or set(p.get("code", {})) != set(CODE_FILES)
        or p.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/attempt-v3/h100"
    ):
        raise ValueError("prospective pilot contract changed")
    lock = p.get("lock", {})
    if (
        set(lock) != {"path", "device", "inode"}
        or lock["path"]
        != "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock"
        or isinstance(lock["device"], bool)
        or not isinstance(lock["device"], int)
        or isinstance(lock["inode"], bool)
        or not isinstance(lock["inode"], int)
    ):
        raise ValueError("persistent lock contract changed")
    for key, name in CODE_FILES.items():
        if check(p["code"][key]).resolve() != Path(__file__).resolve().parent / name:
            raise ValueError("dependency differs from bound sibling")
    for record in (
        p["manifest"],
        p["data"],
        p["plan"],
        p["repair_validation"],
        p["repair_independent_acceptance"],
        p["repair_design_review"],
        p["failed_v1_protocol"],
        p["memory_lifetime_probe_acceptance"],
    ):
        check(record)
    repair_validation = json.loads(check(p["repair_validation"]).read_text())
    repair_acceptance = json.loads(
        check(p["repair_independent_acceptance"]).read_text()
    )
    memory_acceptance = json.loads(
        check(p["memory_lifetime_probe_acceptance"]).read_text()
    )
    if (
        p["code"]["cuda_ridge"]["sha256"] != REPAIR_CODE_SHA256
        or repair_validation.get("schema")
        != "phi-granite-cuda-fp64-ridge-validation/v1"
        or repair_validation.get("layer_count") != 40
        or repair_validation.get("all_backward_errors_at_most_1e-10") is not True
        or repair_validation.get(
            "all_regularized_training_objectives_no_worse_than_zero"
        )
        is not True
        or repair_validation.get("all_postcast_coefficients_and_reports_finite")
        is not True
        or repair_acceptance.get("schema")
        != "phi-granite-cuda-ridge-independent-acceptance/v1"
        or repair_acceptance.get("verdict") != "PASS_ALL_40_LAYER_NUMERICAL_VALIDATION"
        or repair_acceptance.get("quality_certified") is not False
        or repair_acceptance.get("promotion_allowed") is not False
        or p["memory_lifetime_probe_acceptance"]["sha256"]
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
        or memory_acceptance.get("scope", {}).get("quality_certified") is not False
        or memory_acceptance.get("scope", {}).get("promotion_allowed") is not False
    ):
        raise ValueError("CUDA ridge repair prerequisite is not accepted")
    import prepare_data
    import resource_guard as guard

    if (
        p["cuda"]
        != {
            "device": "cuda:0",
            "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "protected_pid": 68068,
            **guard.LIMITS,
        }
        or p["runtime_versions"] != guard.VERSIONS
        or {key: importlib.metadata.version(key) for key in guard.VERSIONS}
        != guard.VERSIONS
    ):
        raise ValueError("CUDA or package contract changed")
    payload = json.loads(check(p["data"]).read_text())
    prepare_data.validate_payload(payload)
    return p, payload


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _lineage(
    protocol: dict[str, Any],
    manifest: dict[str, Any],
    initialization: dict[str, Any],
    solver_validation: dict[str, Any],
) -> dict[str, Any]:
    return {
        "source_identity": manifest["models"]["phi3"]["identity"],
        "target_identity": manifest["models"]["granite"]["identity"],
        "training_data_sha256": protocol["data"]["sha256"],
        "initialization_proof_sha256": _initialization_sha(initialization),
        "seed": 2026100103,
        "ridge": 0.01,
        "maximum_tokens": 16384,
        "initializer_backend": INITIALIZER_BACKEND,
        "solver_validation_sha256": _initialization_sha(solver_validation),
        "repair_code_sha256": protocol["code"]["cuda_ridge"]["sha256"],
        "repair_validation_sha256": protocol["repair_validation"]["sha256"],
        "repair_independent_acceptance_sha256": protocol[
            "repair_independent_acceptance"
        ]["sha256"],
    }


def _initialization_sha(report: Any) -> str:
    import fresh_adapter_init as fresh

    return fresh._canonical(report)


def _validate_solver_replay(
    validation: dict[str, Any], evidence: list[dict[str, Any]]
) -> None:
    layers, reports = validation.get("layers"), validation.get("reports")
    if not isinstance(layers, list) or not isinstance(reports, list):
        raise ValueError("CUDA ridge validation layer inventory changed")

    def summary(
        event: Any, key: str, shape: list[int], dtype: str, device: str
    ) -> dict[str, Any]:
        value = event.get(key) if isinstance(event, dict) else None
        maximum = (
            value.get("maximum_absolute_value") if isinstance(value, dict) else None
        )
        digest = value.get("sha256") if isinstance(value, dict) else None
        if (
            not isinstance(value, dict)
            or value.get("finite") is not True
            or value.get("shape") != shape
            or value.get("dtype") != dtype
            or value.get("device") != device
            or isinstance(maximum, bool)
            or not isinstance(maximum, (int, float))
            or not math.isfinite(float(maximum))
            or float(maximum) < 0
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("CUDA ridge event tensor summary changed")
        result = dict(value)
        result.pop("finite")
        return result

    if len(layers) != 40 or len(reports) != 40 or len(evidence) != 120:
        raise ValueError("CUDA ridge replay inventory changed")
    for index, (layer, report) in enumerate(zip(layers, reports, strict=True)):
        exact, solve, postcast = evidence[index * 3 : index * 3 + 3]
        ratio = layer.get("objective_to_zero_ratio")
        zero = layer.get("zero_coefficient_training_objective")
        regularized = layer.get("regularized_training_objective")
        if (
            exact.get("layer") != index
            or exact.get("stage") != "exact_original_system"
            or solve.get("layer") != index
            or solve.get("stage") != "cuda_fp64_solve"
            or postcast.get("layer") != index
            or postcast.get("stage") != "postcast_and_objective"
            or layer.get("layer") != index
            or layer.get("source_layer") != round(index * 31 / 39)
            or layer.get("rows") != 7715
            or layer.get("ridge") != 0.01
            or layer.get("ridge_diagonal") != 77.15
            or report
            != {
                "layer": index,
                "rows": 7715,
                "normalized_mse": layer.get("postcast_normalized_mse"),
            }
            or summary(exact, "gram_float32", [256, 256], "torch.float32", "cpu")
            != layer.get("gram_float32")
            or summary(exact, "rhs_float32", [256, 2048], "torch.float32", "cpu")
            != layer.get("rhs_float32")
            or summary(exact, "gram_cuda_fp64", [256, 256], "torch.float64", "cuda")
            != layer.get("gram")
            or summary(exact, "rhs_cuda_fp64", [256, 2048], "torch.float64", "cuda")
            != layer.get("rhs")
            or summary(solve, "coefficient_fp64", [256, 2048], "torch.float64", "cuda")
            != layer.get("coefficient_fp64")
            or solve.get("backward_error") != layer.get("backward_error")
            or solve.get("backward_error_maximum") != 1e-10
            or not isinstance(solve.get("backward_error"), (int, float))
            or isinstance(solve.get("backward_error"), bool)
            or not 0 <= float(solve["backward_error"]) <= 1e-10
            or summary(
                postcast, "coefficient_fp32", [256, 2048], "torch.float32", "cpu"
            )
            != layer.get("coefficient_fp32")
            or postcast.get("regularized_training_objective") != regularized
            or postcast.get("zero_coefficient_training_objective") != zero
            or postcast.get("objective_to_zero_ratio") != ratio
            or postcast.get("objective_no_worse_than_zero_with_1e_10_tolerance")
            is not True
            or postcast.get("objective_error") is not None
            or postcast.get("original_float32_normalized_mse")
            != layer.get("postcast_normalized_mse")
            or postcast.get("original_float32_report_finite") is not True
            or layer.get("backward_error_pass") is not True
            or layer.get("objective_no_worse_than_zero_with_1e_10_tolerance")
            is not True
            or layer.get("postcast_report_finite") is not True
            or not isinstance(regularized, (int, float))
            or not isinstance(zero, (int, float))
            or isinstance(regularized, bool)
            or isinstance(zero, bool)
            or not math.isfinite(float(regularized))
            or not math.isfinite(float(zero))
            or not isinstance(ratio, (int, float))
            or isinstance(ratio, bool)
            or not math.isfinite(float(ratio))
            or float(regularized) < 0
            or float(zero) < 0
            or float(regularized) > float(zero) * (1.0 + 1e-10)
            or not math.isclose(
                float(ratio),
                float(regularized) / float(zero) if float(zero) > 0 else 0.0,
                rel_tol=1e-15,
            )
            or (
                index == 0
                and (
                    layer["gram"]["sha256"]
                    != "8e60a5463ebbf00b7946701a65f079db4d276c0d5349cc3c99569e769c5e0d20"
                    or layer["rhs"]["sha256"]
                    != "4e0d063a8d57253383f6728d0be5b9e8281eadd5faa7299a146972b55058ac93"
                    or exact.get("layer0_persisted_system_hashes_match") is not True
                )
            )
        ):
            raise ValueError(f"CUDA ridge layer {index} replay changed")


def save_checkpoint(
    adapter: Any,
    step: int,
    protocol: dict[str, Any],
    manifest: dict[str, Any],
    initialization: dict[str, Any],
    solver_validation: dict[str, Any],
    output: Path,
    torch: Any,
) -> dict[str, Any]:
    import resource_guard as guard
    from mesh_rendering import POSITION_FEATURE_SCHEMA, POSITION_FEATURE_WIDTH

    saved = {
        "schema": CHECKPOINT_SCHEMA,
        "step": step,
        "pilot_update": step,
        "dimensions": dict(adapter.dimensions),
        "state_dict": {
            name: value.detach().cpu().clone()
            for name, value in adapter.state_dict().items()
        },
        "position_feature_schema": POSITION_FEATURE_SCHEMA,
        "position_feature_width": POSITION_FEATURE_WIDTH,
        "lineage": _lineage(protocol, manifest, initialization, solver_validation),
        "target_supervision": "online",
        "quality_certified": False,
        "promotion_allowed": False,
    }
    path = output / f"step-{step:05d}.pt"
    with path.open("xb") as stream:
        torch.save(saved, stream)
        stream.flush()
        os.fsync(stream.fileno())
    record = guard.binding(path)
    write(output / f"step-{step:05d}.json", record)
    return record


def load_endpoint(
    record: dict[str, Any],
    expected_step: int,
    protocol: dict[str, Any],
    manifest: dict[str, Any],
    initialization: dict[str, Any],
    solver_validation: dict[str, Any],
    torch: Any,
) -> Any:
    from mesh_adapter import PositionAwareAdapter
    from mesh_rendering import POSITION_FEATURE_SCHEMA, POSITION_FEATURE_WIDTH

    saved = torch.load(check(record), weights_only=True, map_location="cpu")
    if (
        saved.get("schema") != CHECKPOINT_SCHEMA
        or saved.get("step") != expected_step
        or saved.get("pilot_update") != expected_step
        or saved.get("dimensions") != DIMENSIONS
        or saved.get("lineage")
        != _lineage(protocol, manifest, initialization, solver_validation)
        or saved.get("position_feature_schema") != POSITION_FEATURE_SCHEMA
        or saved.get("position_feature_width") != POSITION_FEATURE_WIDTH
        or saved.get("quality_certified") is not False
        or saved.get("promotion_allowed") is not False
    ):
        raise ValueError("fresh endpoint lineage/schema changed")
    adapter = PositionAwareAdapter(**DIMENSIONS).to("cuda:0")
    adapter.load_state_dict(saved["state_dict"], strict=True)
    return adapter.eval().requires_grad_(False)


def _initialization_pairs(
    runtime: Any,
    payload: dict[str, Any],
    captures: dict[str, Any],
    torch: Any,
    monitor: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import fresh_adapter_init as fresh
    import continuation_scoring as scoring
    import mesh_architectures as architectures
    import mesh_rendering as rendering
    import roster_runtime as roster
    import transfer_runtime as runtime_api
    import base_driver as base

    by_id = {case["id"]: case for case in payload["cases"]}
    pairs: list[dict[str, Any]] = []
    declarations: list[dict[str, Any]] = []
    for index, case_id in enumerate(payload["initialization_ids"]):
        case = by_id[case_id]
        captured = captures[case_id]
        source_saved = torch.load(
            check(captured["file"]), weights_only=True, map_location="cpu"
        )
        expected_source = case["render_checks"]["phi3"]["prefix_ids"]
        if (
            source_saved["case_id"] != case_id
            or source_saved["article_sha256"] != case["article_sha256"]
            or len(source_saved["prefix_ids"]) != expected_source["count"]
            or base.rendering_sha(source_saved["prefix_ids"])
            != expected_source["sha256"]
        ):
            raise ValueError("initialization source identity changed")
        rendered = base.checked_render(runtime, case, rendering)
        cache = runtime_api.prefix_cache(
            runtime, rendered, purpose="initialization_native_prefix"
        )
        scoring.validate_prefill(
            runtime.trace,
            rendered["prefix_ids"],
            model_id="granite",
            purpose="initialization_native_prefix",
        )
        target = (
            architectures.cache_to_content(cache, runtime.model)[
                :, : len(rendered["prefix_ids"]), :
            ]
            .detach()
            .float()
            .cpu()
        )
        proof = {
            "input_tokens": len(rendered["prefix_ids"]),
            "consumed_input_ids": rendered["prefix_ids"],
            "input_ids_sha256": roster.canonical_sha256([rendered["prefix_ids"]]),
            "resulting_cache_tokens": len(rendered["prefix_ids"]),
        }
        source = source_saved["source"].detach().float().cpu()
        source_digest = fresh._tensor_digest(source)
        declaration = {
            "case_id": case_id,
            "article_sha256": case["article_sha256"],
            "source_capture_sha256": captured["file"]["sha256"],
            "source_tensor_sha256": source_digest,
            "source_render_sha256": fresh._canonical(
                {
                    "prefix_ids": source_saved["prefix_ids"],
                    "geometry": source_saved["source_geometry"],
                }
            ),
            "target_render_sha256": fresh._canonical(
                {"prefix_ids": rendered["prefix_ids"], "geometry": rendered["geometry"]}
            ),
        }
        declarations.append(declaration)
        pairs.append(
            {
                **declaration,
                "study_split": case["study_split"],
                "source": source,
                "target": target,
                "source_geometry": source_saved["source_geometry"],
                "target_geometry": rendered["geometry"],
                "source_prefix_ids": source_saved["prefix_ids"],
                "target_prefix_ids": rendered["prefix_ids"],
                "target_native_prefix_proof": proof,
            }
        )
        del cache, source_saved
        monitor(
            {"stage": "initialization_teacher", "completed": index + 1, "total": 16}
        )
    return pairs, declarations


def _initialize(
    pairs: Any, declarations: Any, payload: Any, torch: Any, evidence_sink: Any
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    ridge = importlib.import_module("cuda_fp64_ridge")
    import fresh_adapter_init as fresh
    import mesh_rendering as rendering
    from mesh_adapter import PositionAwareAdapter

    sink: dict[str, Any] = {}
    repaired_class = ridge.repaired_adapter_class(
        PositionAwareAdapter, torch, sink, evidence_sink
    )
    adapter, proof = fresh.init_from_paired_captures(
        pairs,
        predeclared=declarations,
        training_case_ids=payload["training_ids"],
        adapter_class=repaired_class,
        rendering=rendering,
        torch=torch,
        seed=2026100103,
    )
    solver_validation = ridge.validation_record(sink, proof)
    return adapter, proof, solver_validation


def _guarded_initialize(
    pairs: Any,
    declarations: Any,
    payload: Any,
    protocol: Any,
    torch: Any,
    guard: Any,
    evidence_path: Path,
) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run one repaired initializer under the unchanged GPU memory ceilings."""

    observations: list[dict[str, Any]] = []
    sampling_errors: list[str] = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            try:
                observations.append(guard.resources(protocol, admission=False))
            except BaseException as error:
                sampling_errors.append(f"{type(error).__name__}: {error}")
                return
            stop.wait(0.01)

    observations.append(guard.resources(protocol, admission=False))
    torch.cuda.reset_peak_memory_stats()
    sampler = threading.Thread(
        target=sample, name="cuda-ridge-memory-sampler", daemon=True
    )
    sampler.start()
    try:
        with evidence_path.open("x") as evidence_stream:

            def persist_evidence(row: Any) -> None:
                evidence_stream.write(
                    json.dumps(dict(row), sort_keys=True, allow_nan=False) + "\n"
                )
                evidence_stream.flush()
                os.fsync(evidence_stream.fileno())

            adapter, proof, validation = _initialize(
                pairs, declarations, payload, torch, persist_evidence
            )
    finally:
        stop.set()
        sampler.join(timeout=5.0)
    if sampler.is_alive() or sampling_errors:
        raise ValueError(
            "CUDA ridge memory sampler failed closed: "
            f"alive={sampler.is_alive()} errors={sampling_errors}"
        )
    solver_evidence = [
        json.loads(line) for line in evidence_path.read_text().splitlines()
    ]
    _validate_solver_replay(validation, solver_evidence)
    observations.append(guard.resources(protocol, admission=False))
    journal = {
        "initializer_backend": INITIALIZER_BACKEND,
        "process_samples": observations,
        "process_sample_count": len(observations),
        "maximum_sampled_own_bytes": max(int(row["own_bytes"]) for row in observations),
        "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "layers": validation["layer_count"],
        "all_backward_errors_at_most_1e-10": validation[
            "all_backward_errors_at_most_1e-10"
        ],
        "solver_evidence": guard.binding(evidence_path),
        "solver_evidence_sha256": sha(evidence_path),
    }
    ceiling = protocol["memory_preflight"]
    if (
        journal["maximum_sampled_own_bytes"] > ceiling["process_ceiling_bytes"]
        or journal["torch_peak_allocated_bytes"] > ceiling["allocator_limit_bytes"]
        or journal["torch_peak_reserved_bytes"] > ceiling["allocator_limit_bytes"]
        or journal["layers"] != 40
        or journal["all_backward_errors_at_most_1e-10"] is not True
    ):
        raise ValueError("CUDA ridge initializer memory or solver guard failed")
    return adapter, proof, validation, journal


def _scratch(
    runtime: Any,
    adapter: Any,
    protocol: Any,
    payload: Any,
    captures: Any,
    torch: Any,
    guard: Any,
    monitor: Any,
) -> dict[str, Any]:
    import base_driver as base
    import mesh_rendering as rendering
    import train_core

    case = next(
        row for row in payload["cases"] if row["id"] == payload["scratch_train_id"]
    )
    saved = torch.load(
        check(captures[case["id"]]["file"]), weights_only=True, map_location="cpu"
    )
    rendered = base.checked_render(runtime, case, rendering)
    source = saved["source"].to("cuda:0").detach()
    plan = rendering.alignment_plan(
        saved["source_geometry"], rendered["geometry"], device="cuda:0"
    )
    adapter = adapter.to("cuda:0")
    optimizer = train_core.build_optimizer(adapter, torch)
    torch.cuda.reset_peak_memory_stats()
    observations: list[dict[str, Any]] = []
    sampling_errors: list[str] = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            try:
                observations.append(guard.resources(protocol, admission=False))
            except BaseException as error:
                sampling_errors.append(f"{type(error).__name__}: {error}")
                return
            stop.wait(0.01)

    observations.append(guard.resources(protocol, admission=False))
    sampler = threading.Thread(
        target=sample, name="scratch-gpu-memory-sampler", daemon=True
    )
    sampler.start()
    try:
        row = train_core.train_step(
            runtime, adapter, source, plan, rendered, optimizer, torch
        )
    finally:
        stop.set()
        sampler.join(timeout=5.0)
    if sampler.is_alive():
        raise ValueError("scratch memory sampler did not stop")
    if sampling_errors:
        raise ValueError(f"scratch memory sampler failed closed: {sampling_errors}")
    optimizer_state_tensors = sum(len(state) for state in optimizer.state.values())
    resources = guard.resources(protocol, admission=False)
    observations.append(resources)
    memory = {
        "process_observation": resources,
        "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
        "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
        "process_samples": observations,
        "process_sample_count": len(observations),
        "maximum_sampled_own_bytes": max(
            int(sample["own_bytes"]) for sample in observations
        ),
    }
    ceiling = protocol["memory_preflight"]
    own = memory["maximum_sampled_own_bytes"]
    if (
        own > ceiling["process_ceiling_bytes"]
        or memory["torch_peak_allocated_bytes"] > ceiling["allocator_limit_bytes"]
        or memory["torch_peak_reserved_bytes"] > ceiling["allocator_limit_bytes"]
        or optimizer_state_tensors <= 0
    ):
        raise ValueError("scratch memory or Adam-state preflight failed")
    monitor({"stage": "scratch_update", "completed": 1, "total": 1})
    optimizer.zero_grad(set_to_none=True)
    del optimizer, adapter, source, plan, rendered, saved
    return {
        "case_id": case["id"],
        "row": row,
        "optimizer_state_tensor_entries": optimizer_state_tensors,
        "memory": memory,
        "passed": True,
        "weights_discarded": True,
    }


def initialize_and_scratch(
    protocol: Any,
    payload: Any,
    manifest: Any,
    captures: Any,
    output: Path,
    torch: Any,
    transformers: Any,
    monitor: Any,
) -> dict[str, Any]:
    import base_driver as base
    import resource_guard as guard
    import roster_runtime as roster
    import mesh_rendering as rendering

    out = output / "initialization_scratch"
    out.mkdir()
    runtime = roster.NativeRuntime(
        torch, transformers, rendering, manifest, "granite", "cuda:0"
    )
    before = roster.parameter_manifest(torch, runtime.model)
    write(out / "parameter-before.json", before)
    adapter = None
    try:
        pairs, declarations = _initialization_pairs(
            runtime, payload, captures, torch, monitor
        )
        adapter, report, solver_validation, repair_journal = _guarded_initialize(
            pairs,
            declarations,
            payload,
            protocol,
            torch,
            guard,
            out / "cuda-ridge-layer-evidence.jsonl",
        )
        write(out / "initialization-report.json", report)
        write(out / "cuda-ridge-validation.json", solver_validation)
        write(out / "cuda-ridge-journal.json", repair_journal)
        scratch = _scratch(
            runtime, adapter, protocol, payload, captures, torch, guard, monitor
        )
        adapter = None
        write(out / "scratch-preflight.json", scratch)
        evidence = [
            {
                **declaration,
                "study_split": pair["study_split"],
                "source_prefix_ids": pair["source_prefix_ids"],
                "target_prefix_ids": pair["target_prefix_ids"],
                "source_geometry": pair["source_geometry"],
                "target_geometry": pair["target_geometry"],
                "target_native_prefix_proof": pair["target_native_prefix_proof"],
            }
            for pair, declaration in zip(pairs, declarations, strict=True)
        ]
        write(out / "initialization-evidence.json", evidence)
        write(
            out / "scratch-barrier.json",
            {
                "scratch_preflight_sha256": sha(out / "scratch-preflight.json"),
                "initialization_report_sha256": sha(out / "initialization-report.json"),
                "initialization_evidence_sha256": sha(
                    out / "initialization-evidence.json"
                ),
                "cuda_ridge_validation_sha256": sha(out / "cuda-ridge-validation.json"),
                "cuda_ridge_journal_sha256": sha(out / "cuda-ridge-journal.json"),
                "cuda_ridge_layer_evidence_sha256": sha(
                    out / "cuda-ridge-layer-evidence.jsonl"
                ),
                "production_rebuild_required": True,
                "passed": True,
                "quality_certified": False,
            },
        )
        base.frozen_after(torch, runtime, before, out / "parameter-after.json")
        return {
            "pairs": pairs,
            "declarations": declarations,
            "report": report,
            "solver_validation": solver_validation,
            "repair_journal": repair_journal,
            "scratch": scratch,
            "model_manifest": before,
        }
    except BaseException as error:
        if adapter is not None:
            del adapter
        layer_evidence = out / "cuda-ridge-layer-evidence.jsonl"
        write(
            out / "stage-error.json",
            {
                "error": str(error),
                "traceback": traceback.format_exc(),
                "cuda_ridge_layer_evidence": (
                    guard.binding(layer_evidence) if layer_evidence.is_file() else None
                ),
            },
        )
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        base.cleanup(torch, runtime, out / "cleanup.json")


def train(
    runtime: Any,
    protocol: Any,
    payload: Any,
    manifest: Any,
    captures: Any,
    initialization: Any,
    output: Path,
    torch: Any,
    monitor: Any,
) -> dict[str, Any]:
    import base_driver as base
    import mesh_rendering as rendering
    import resource_guard as guard
    import roster_runtime as roster
    import train_core

    out = output / "training"
    out.mkdir()
    adapter, rebuilt, rebuilt_validation, repair_journal = _guarded_initialize(
        initialization["pairs"],
        initialization["declarations"],
        payload,
        protocol,
        torch,
        guard,
        out / "cuda-ridge-layer-evidence.jsonl",
    )
    if rebuilt != initialization["report"]:
        raise ValueError("production initializer differs after scratch rebuild")
    if rebuilt_validation != initialization["solver_validation"]:
        raise ValueError(
            "production CUDA solver validation differs after scratch rebuild"
        )
    if (
        repair_journal["solver_evidence_sha256"]
        != initialization["repair_journal"]["solver_evidence_sha256"]
    ):
        raise ValueError("production CUDA solver journal differs after scratch rebuild")
    write(out / "cuda-ridge-validation.json", rebuilt_validation)
    write(out / "cuda-ridge-journal.json", repair_journal)
    adapter = adapter.to("cuda:0").train().requires_grad_(True)
    before = roster.parameter_manifest(torch, adapter)
    write(out / "adapter-before.json", before)
    checkpoints = {
        "0": save_checkpoint(
            adapter, 0, protocol, manifest, rebuilt, rebuilt_validation, out, torch
        )
    }
    step_zero = load_endpoint(
        checkpoints["0"], 0, protocol, manifest, rebuilt, rebuilt_validation, torch
    )
    if roster.parameter_manifest(torch, step_zero) != before:
        raise ValueError("saved initializer differs from rebuilt state")
    del adapter
    adapter = step_zero.train().requires_grad_(True)
    optimizer = train_core.build_optimizer(adapter, torch)
    by_id = {case["id"]: case for case in payload["cases"]}
    with (out / "updates.jsonl").open("x") as stream:

        def load_step(record: Any) -> tuple[Any, Any, Any]:
            case = by_id[record["case_id"]]
            if case["id"] not in payload["training_ids"]:
                raise ValueError("DEV entered optimization")
            saved = torch.load(
                check(captures[case["id"]]["file"]),
                weights_only=True,
                map_location="cpu",
            )
            rendered = base.checked_render(runtime, case, rendering)
            source = saved["source"].to("cuda:0").detach()
            plan = rendering.alignment_plan(
                saved["source_geometry"], rendered["geometry"], device="cuda:0"
            )
            return source, plan, rendered

        def row_sink(row: Any) -> None:
            row["source_file"] = captures[row["case_id"]]["file"]
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            monitor({"stage": "training", "completed": row["step"], "total": 128})

        summary = train_core.train_128(
            runtime,
            adapter,
            payload["training_order"],
            load_step,
            optimizer,
            torch,
            row_sink,
        )
        if (
            summary.get("post_update_lifetime_barriers") != 128
            or summary.get("post_update_lifetime_barrier")
            != protocol["post_update_lifetime_barrier"]["sequence"]
        ):
            raise ValueError("post-update lifetime barrier evidence changed")
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    adapter.eval().requires_grad_(False)
    after = roster.parameter_manifest(torch, adapter)
    write(out / "adapter-after.json", after)
    if not after["finite"] or before["manifest_sha256"] == after["manifest_sha256"]:
        raise ValueError("endpoint unchanged or nonfinite")
    checkpoints["128"] = save_checkpoint(
        adapter, 128, protocol, manifest, rebuilt, rebuilt_validation, out, torch
    )
    reloaded = load_endpoint(
        checkpoints["128"], 128, protocol, manifest, rebuilt, rebuilt_validation, torch
    )
    if roster.parameter_manifest(torch, reloaded) != after:
        raise ValueError("saved endpoint differs")
    del reloaded, adapter
    write(
        out / "training-summary.json",
        {
            **summary,
            "checkpoints": checkpoints,
            "initialization_sha256": _initialization_sha(rebuilt),
            "solver_validation_sha256": _initialization_sha(rebuilt_validation),
            "cuda_ridge_validation": guard.binding(out / "cuda-ridge-validation.json"),
            "cuda_ridge_journal": guard.binding(out / "cuda-ridge-journal.json"),
            "endpoint_manifest_sha256": after["manifest_sha256"],
            "sole_evaluation_step": 128,
            "quality_certified": False,
            "promotion_allowed": False,
        },
    )
    write(
        out / "ENDPOINT-FROZEN.json",
        {
            "unix": time.time(),
            "checkpoint": checkpoints["128"],
            "quality_certified": False,
            "validation_outcomes_observed": False,
        },
    )
    return checkpoints


def evaluate(
    runtime: Any,
    protocol: Any,
    payload: Any,
    manifest: Any,
    captures: Any,
    initialization: Any,
    output: Path,
    checkpoint: Any,
    label: str,
    torch: Any,
    monitor: Any,
) -> dict[str, Any]:
    import base_driver as base
    import resource_guard as guard
    import roster_runtime as roster
    import transfer_controls as controls
    from mesh_adapter import PositionAwareAdapter

    out = output / label
    out.mkdir()
    candidate = load_endpoint(
        checkpoint,
        {"parent": 0, "endpoint": 128}[label],
        protocol,
        manifest,
        initialization["report"],
        initialization["solver_validation"],
        torch,
    )
    untrained, metadata = controls.build_untrained_control(
        candidate, PositionAwareAdapter, torch
    )
    adapters = (candidate, untrained)
    before = [roster.parameter_manifest(torch, value) for value in adapters]
    write(out / "adapter-before.json", before)
    write(out / "default-weight-control.json", metadata)
    cases = [
        case for case in payload["cases"] if case["id"] in payload["validation_ids"]
    ]
    if len(cases) != 32:
        raise ValueError("validation inventory changed")
    with (out / "measurements.jsonl").open("x") as stream:
        for index, case in enumerate(cases):
            with torch.no_grad():
                row = base.measure_case(
                    runtime, case, protocol, payload, captures, adapters, torch
                )
            row["endpoint"] = label
            row["checkpoint_sha256"] = checkpoint["sha256"]
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            monitor({"stage": label, "completed": index + 1, "total": 32})
    after = [roster.parameter_manifest(torch, value) for value in adapters]
    write(out / "adapter-after.json", after)
    if before != after:
        raise ValueError("evaluation changed frozen adapters")
    del adapters, candidate, untrained
    return {
        "rows": 32,
        "checkpoint": checkpoint,
        "measurements": guard.binding(out / "measurements.jsonl"),
    }


def recipient(
    protocol: Any,
    payload: Any,
    manifest: Any,
    captures: Any,
    initialization: Any,
    output: Path,
    torch: Any,
    transformers: Any,
    monitor: Any,
) -> None:
    import base_driver as base
    import mesh_rendering as rendering
    import resource_guard as guard
    import roster_runtime as roster

    out = output / "recipient"
    out.mkdir()
    runtime = roster.NativeRuntime(
        torch, transformers, rendering, manifest, "granite", "cuda:0"
    )
    before = roster.parameter_manifest(torch, runtime.model)
    write(out / "parameter-before.json", before)
    try:
        checkpoints = train(
            runtime,
            protocol,
            payload,
            manifest,
            captures,
            initialization,
            out,
            torch,
            monitor,
        )
        if not (out / "training/ENDPOINT-FROZEN.json").is_file():
            raise ValueError("validation before freeze")
        results = {
            label: evaluate(
                runtime,
                protocol,
                payload,
                manifest,
                captures,
                initialization,
                out,
                checkpoints[key],
                label,
                torch,
                monitor,
            )
            for label, key in (("parent", "0"), ("endpoint", "128"))
        }
        base.frozen_after(torch, runtime, before, out / "parameter-after.json")
        write(
            out / "result.json",
            {
                "models_frozen": True,
                "source_files_unchanged": True,
                "results": results,
                "quality_certified": False,
                "promotion_allowed": False,
            },
        )
    except BaseException as error:
        layer_evidence = out / "training/cuda-ridge-layer-evidence.jsonl"
        write(
            out / "stage-error.json",
            {
                "error": str(error),
                "traceback": traceback.format_exc(),
                "cuda_ridge_layer_evidence": (
                    guard.binding(layer_evidence) if layer_evidence.is_file() else None
                ),
            },
        )
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        base.cleanup(torch, runtime, out / "cleanup.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol, payload = validate(args.protocol, args.protocol_sha256)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "validated": True,
                    "gpu_started": False,
                    "protocol_sha256": args.protocol_sha256,
                }
            )
        )
        return
    import resource_guard as guard

    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (
        protocol["lock"]["device"],
        protocol["lock"]["inode"],
    ):
        raise ValueError("persistent lock replaced")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol["output_root"]) / "run-v1"
    guard.ROOT = Path(protocol["output_root"])
    created = False
    try:
        admission = guard.resources(protocol, admission=True)
        output.mkdir(exist_ok=False)
        created = True
        write(
            output / "RUN.json",
            {
                "pid": os.getpid(),
                "unix": time.time(),
                "protocol_sha256": args.protocol_sha256,
                "admission": admission,
            },
        )
        os.environ.update(
            {
                "CUDA_VISIBLE_DEVICES": protocol["cuda"]["gpu_uuid"],
                "USE_TF": "0",
                "USE_FLAX": "0",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        import torch
        import transformers
        import base_driver as base

        for key, name in CODE_FILES.items():
            if key not in ("driver", "launch"):
                module = importlib.import_module(name[:-3])
                if (
                    module.__file__ is None
                    or Path(module.__file__).resolve()
                    != check(protocol["code"][key]).resolve()
                ):
                    raise ValueError("loaded module is not bound")
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_device(0)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            protocol["cuda"]["allocator_limit_bytes"] / total, 0
        )
        torch.manual_seed(protocol["seed"])
        manifest = json.loads(check(protocol["manifest"]).read_text())
        projected = sum(
            case["render_checks"]["phi3"]["prefix_tokens"] * 32 * 6144 * 4
            for case in payload["cases"]
        )
        projected += 2 * 700_000_000 + (512 << 20)
        if (
            shutil.disk_usage(output).free
            < projected + protocol["cuda"]["disk_reserve_bytes"]
        ):
            raise ValueError("capture/checkpoint disk budget exceeds reserve")
        write(
            output / "disk-budget.json",
            {
                "projected_bytes": projected,
                "free_bytes": shutil.disk_usage(output).free,
            },
        )
        with (output / "resource-observations.jsonl").open("x") as stream:
            stage = "source"
            phase_start = time.monotonic()

            def monitor(progress: Any) -> None:
                if (
                    time.monotonic() - phase_start
                    > protocol["stage_timeout_seconds"][stage]
                ):
                    raise TimeoutError(f"{stage} time budget exhausted")
                stream.write(
                    json.dumps(
                        {
                            "unix": time.time(),
                            "progress": progress,
                            "resources": guard.resources(protocol, admission=False),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                stream.flush()

            captures = base.capture_sources(
                protocol, payload, manifest, output, torch, transformers, monitor
            )
            stage, phase_start = "initialization_scratch", time.monotonic()
            guard.resources(protocol, admission=True)
            initialization = initialize_and_scratch(
                protocol,
                payload,
                manifest,
                captures,
                output,
                torch,
                transformers,
                monitor,
            )
            if not json.loads(
                (output / "initialization_scratch/cleanup.json").read_text()
            )["strict_zero"]:
                raise ValueError("scratch cleanup barrier failed")
            stage, phase_start = "recipient", time.monotonic()
            guard.resources(protocol, admission=True)
            recipient(
                protocol,
                payload,
                manifest,
                captures,
                initialization,
                output,
                torch,
                transformers,
                monitor,
            )
        for record in [
            *protocol["code"].values(),
            protocol["manifest"],
            protocol["data"],
            protocol["plan"],
            protocol["repair_validation"],
            protocol["repair_independent_acceptance"],
            protocol["repair_design_review"],
            protocol["failed_v1_protocol"],
            protocol["memory_lifetime_probe_acceptance"],
        ]:
            check(record)
        result = {
            "schema": RESULT_SCHEMA,
            "updates": 128,
            "source_captures": 160,
            "initialization_cases": 16,
            "scratch_updates": 1,
            "post_update_lifetime_barriers": 128,
            "post_update_lifetime_barrier": POST_UPDATE_LIFETIME_BARRIER,
            "memory_lifetime_probe_acceptance_sha256": (
                protocol["memory_lifetime_probe_acceptance"]["sha256"]
            ),
            "validation_cases_per_endpoint": 32,
            "protocol_sha256": args.protocol_sha256,
            "quality_certified": False,
            "promotion_allowed": False,
        }
        write(output / "result.json", result)
        write(
            output / "WORK-COMPLETE.json",
            {
                "unix": time.time(),
                "pid": os.getpid(),
                "result_sha256": sha(output / "result.json"),
                "protocol_sha256": args.protocol_sha256,
                "quality_certified": False,
                "promotion_allowed": False,
            },
        )
    except BaseException as error:
        if created:
            write(
                output / "FAILED.json",
                {
                    "unix": time.time(),
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                    "quality_certified": False,
                },
            )
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
