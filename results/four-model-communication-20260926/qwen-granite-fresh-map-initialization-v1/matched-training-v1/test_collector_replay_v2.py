from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent


def load_collector():
    path = ROOT / "collector_replay_v2.py"
    spec = importlib.util.spec_from_file_location(
        "fresh_training_collector_tested", path
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def bound_bytes(value: bytes, path: str) -> dict[str, Any]:
    return {
        "path": path,
        "bytes": len(value),
        "sha256": hashlib.sha256(value).hexdigest(),
    }


def false_flags(collector: Any) -> dict[str, bool]:
    return dict(collector.FLAGS)


def manifest(collector: Any, *, changed: bool = False) -> dict[str, Any]:
    rows = []
    for index, (name, shape) in enumerate(collector.STATE):
        rows.append(
            {
                "name": name,
                "shape": shape,
                "dtype": "torch.int64" if name == "selected" else "torch.float32",
                "sha256": ("f" if changed and index == 0 else "a") * 64,
            }
        )
    return {"rows": rows, "sha256": collector._canonical(rows)}


def optimizer(collector: Any, arm: str, step: int) -> dict[str, Any]:
    return {
        "schema": "qwen-granite-fresh-map-initialization-training-optimizer-state/v1",
        "parameters": len(collector.PARAMETERS),
        "expected_step": step,
        "rows": [
            {"name": name, "shape": shape, "step": float(step)}
            for name, shape in collector.PARAMETERS
        ],
        "group": {
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "betas": [0.9, 0.999],
        },
        "arm": arm,
        "prior_updates": 0,
        "cumulative_update": step,
        **false_flags(collector),
    }


def render(collector: Any) -> tuple[dict[str, Any], list[int], list[int], list[int]]:
    prefix = [91, 92]
    targets = list(range(1, 65))
    suffix = [0, *targets[:-1]]
    continuation = [*suffix, targets[-1]]
    return (
        {
            "prefix_ids": {
                "count": len(prefix),
                "sha256": collector._canonical(prefix),
            },
            "continuation_ids": {"sha256": collector._canonical(continuation)},
            "target_ids": {"sha256": collector._canonical(targets)},
        },
        prefix,
        suffix,
        targets,
    )


def update_row(collector: Any, arm: str, step: int, case_id: str) -> dict[str, Any]:
    rendered, prefix, suffix, targets = render(collector)
    del rendered

    def evidence(cached: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        consumed = suffix if cached else [*prefix, *suffix]
        purpose = (
            f"fresh_map_{arm}_mapped" if cached else f"fresh_map_{arm}_teacher_logits"
        )
        event = {
            "model_id": "granite",
            "model_artifacts_sha256": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a",
            "process_id": 101,
            "purpose": purpose,
            "cache_present": cached,
            "input_tokens": len(consumed),
            "input_ids_sha256": collector._canonical([consumed]),
            "prefix_tokens_forwarded": 0 if cached else len(prefix),
            "used_native_prefix": not cached,
            "generated_native_prefix": not cached,
            "cache_seq_length": len(prefix) if cached else 0,
        }
        proof = {
            "execution_kind": "cached_suffix" if cached else "native_full",
            "input_tokens": len(consumed),
            "input_ids_sha256": collector._canonical([consumed]),
            "prefix_tokens": len(prefix),
            "cache_tokens_consumed": len(prefix) if cached else 0,
            "scored_tokens": 64,
            "target_ids": targets,
            "target_ids_sha256": collector._canonical([targets]),
            "consumed_input_ids": consumed,
        }
        return [event], proof

    teacher_trace, teacher_proof = evidence(False)
    mapped_trace, mapped_proof = evidence(True)
    return {
        "step": step,
        "epoch": 1,
        "case_id": case_id,
        "objective": {
            "label": "pure_kl",
            "ce_weight": 0.0,
            "kl_weight": 1.0,
            "cache_mse_weight": 0.0,
        },
        "ce": 2.0,
        "kl_native_to_mapped": 1.25,
        "loss": 1.25,
        "loss_raw_equal_kl": True,
        "teacher_use_cache": False,
        "teacher_cache_materialized": False,
        "native_prefix_content_used": False,
        "cache_mse_computed": False,
        "cache_supervision_contribution": 0.0,
        "gradients": {
            "arm": arm,
            "parameters": len(collector.PARAMETERS),
            "rows": [
                {"name": name, "shape": shape, "norm": 0.5, "finite": True}
                for name, shape in collector.PARAMETERS
            ],
            "all_finite": True,
        },
        "input_cache_gradient_norm": 0.25,
        "input_cache_gradient_tensors": 80,
        "teacher_forward_calls": 1,
        "teacher_forward_trace": teacher_trace,
        "teacher_full_prefix_proof": teacher_proof,
        "mapped_forward_calls": 1,
        "mapped_forward_trace": mapped_trace,
        "mapped_suffix_only_proof": mapped_proof,
        "source_mappings": 1,
        "scored_tokens": 64,
        "target_ids_sha256": collector._producer_target_digest(targets),
        "source_frozen": True,
        "recipient_frozen": True,
        "arm": arm,
        "mapping_sha256": collector.MAP_SHA256[arm],
        "pre_clip_grad_norm": 2.0,
        "clip_norm": 1.0,
        "clip_scale": 1.0 / (2.0 + 1e-6),
        "clip_applied": True,
        "optimizer_updates": 1,
        "phase_update": step,
        "prior_updates": 0,
        "cumulative_update": step,
        **false_flags(collector),
    }


def config_fixture(collector: Any) -> tuple[dict[str, Any], dict[str, bytes]]:
    context: dict[str, bytes] = {}
    structural = {
        "schema",
        "worker_id",
        "seed",
        "helpers",
        "code",
        "training",
        "cuda",
        "lock",
        "tensor_budget",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "flags",
    }
    config: dict[str, Any] = {
        "schema": collector.CONFIG_SCHEMA,
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": {},
        "code": {},
        "training": json.loads(json.dumps(collector.TRAINING)),
        "cuda": dict(collector.CUDA),
        "lock": dict(collector.LOCK),
        "tensor_budget": dict(collector.TENSOR_BUDGET),
        "output_root": collector.REMOTE_ROOT + "/attempt-v1",
        "timeout_seconds": 3600,
        "inner_timeout_seconds": 3480,
        "flags": false_flags(collector),
    }
    for key in collector.CONFIG_TOP_KEYS - structural:
        value = raw({})
        name = f"top:{key}"
        context[name] = value
        config[key] = bound_bytes(value, f"/code/{key}.json")
    for key in collector.BASE_HELPERS:
        value = b"pass\n"
        name = f"helpers:{key}"
        context[name] = value
        config["helpers"][key] = bound_bytes(value, f"/code/{key}.py")
    for key in ("driver", "launcher", "collector"):
        value = b"pass\n"
        name = f"code:{key}"
        context[name] = value
        path = (
            f"{collector.REMOTE_ROOT}/code-v1/training_phase.py"
            if key == "driver"
            else f"{collector.REMOTE_ROOT}/code-v1/bounded_launcher.py"
            if key == "launcher"
            else f"{collector.REMOTE_ROOT}/code-v1/collect_training.py"
        )
        config["code"][key] = bound_bytes(value, path)
    return config, context


def producer_fixture() -> tuple[
    Any,
    dict[str, Any],
    dict[str, bytes],
    dict[str, Any],
    dict[str, bytes],
]:
    collector = load_collector()
    config, context = config_fixture(collector)
    rendered, _prefix, _suffix, _targets = render(collector)
    cases = []
    order = []
    for step in range(1, 961):
        case_id = f"case-{step:04d}"
        cases.append({"id": case_id, "render_checks": {"granite": rendered}})
        order.append({"step": step, "epoch": 1, "case_id": case_id})
    context["top:training_data"] = raw(
        {"training_cases": cases, "training_order": order}
    )
    config["training_data"] = bound_bytes(
        context["top:training_data"], "/code/training_data.json"
    )
    init_stats = [
        {
            "path": f"/historical/init-{index:02d}.pt",
            "bytes": 10,
            "device": 1,
            "inode": index + 1,
            "mtime_ns": 1,
            "mode": 33188,
            "case_id": f"init-{index // 2}",
            "kind": "source" if index % 2 == 0 else "target",
        }
        for index in range(32)
    ]
    source_records = [
        {
            "stat_identity": {
                "path": f"/historical/train-{index:04d}.pt",
                "bytes": 20,
                "device": 1,
                "inode": index + 100,
                "mtime_ns": 1,
            }
        }
        for index in range(960)
    ]
    context["top:initialization_capture_stats"] = raw({"files": init_stats})
    config["initialization_capture_stats"] = bound_bytes(
        context["top:initialization_capture_stats"], "/code/init-stats.json"
    )
    context["top:training_source_manifest"] = raw({"records": source_records})
    config["training_source_manifest"] = bound_bytes(
        context["top:training_source_manifest"], "/code/source-manifest.json"
    )
    accepted_target = {"schema": "accepted-target", "digest": "1" * 64}
    context["top:accepted_target_model_manifest"] = raw(accepted_target)
    config["accepted_target_model_manifest"] = bound_bytes(
        context["top:accepted_target_model_manifest"], "/code/target.json"
    )
    init_manifests = {arm: manifest(collector) for arm in collector.ARMS}
    diagnostics = {
        arm: {"layers": [{"arm": arm, "layer": layer} for layer in range(40)]}
        for arm in collector.ARMS
    }
    init_proof = {
        "schema": "qwen-granite-fresh-map-initialization-screen-initialization-proof/v1",
        "arms": list(collector.ARMS),
        "diagnostics": diagnostics,
        "post_initialization": init_manifests,
        **false_flags(collector),
    }
    init_raw = raw(init_proof)
    stage1_result = {"initialization_proof": bound_bytes(init_raw, "/stage1/init.json")}
    context["top:stage1_result"] = raw(stage1_result)
    config["stage1_result"] = bound_bytes(
        context["top:stage1_result"], "/code/stage1-result.json"
    )
    config_raw = raw(config)
    config_sha = hashlib.sha256(config_raw).hexdigest()
    payloads: dict[str, bytes] = {
        "monitor.log": b"",
        "run.log": b"",
        "run-v1/RUN.json": raw(
            {
                "schema": "qwen-granite-fresh-map-initialization-paired-training-run/v1",
                "pid": 101,
                "started_unix": 3.0,
                "config_sha256": config_sha,
                "worker_id": "gh200",
            }
        ),
        "dispatch.json": raw(
            {
                "schema": "qwen-granite-fresh-map-initialization-paired-training-dispatch/v1",
                "monitor_pid": 100,
                "unix": 1.0,
                "config_sha256": config_sha,
                "output": config["output_root"] + "/run-v1",
                **false_flags(collector),
            }
        ),
        "monitor-launch.json": raw(
            {
                "schema": "qwen-granite-fresh-map-initialization-paired-training-monitor-launch/v1",
                "monitor_pid": 100,
                "unix": 1.0,
                "config_sha256": config_sha,
                "output": config["output_root"] + "/run-v1",
                "arguments": [
                    collector.RUNTIME_PYTHON,
                    config["code"]["launcher"]["path"],
                    "--config",
                    collector.REMOTE_ROOT + "/code-v1/protocol-gh200-v1.json",
                    "--config-sha256",
                    config_sha,
                    "--monitor",
                ],
                **false_flags(collector),
            }
        ),
    }
    launch = {
        "pid": 101,
        "monitor_pid": 100,
        "started_unix": 2.0,
        "timeout_seconds": 3600.0,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **false_flags(collector),
    }
    payloads["launch.json"] = raw(launch)
    payloads["exit.json"] = raw(
        {
            **launch,
            "finished_unix": 20.0,
            "returncode": 0,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
            "child_reaped": True,
        }
    )
    payloads["run-v1/admission.json"] = raw(
        {
            "schema": "qwen-granite-fresh-map-initialization-paired-training-admission/v1",
            "gpu": {
                "uuid": collector.CUDA["gpu_uuid"],
                "free_bytes": 60 << 30,
                "total_bytes": 80 << 30,
            },
            "host_memory": {"available_bytes": 100 << 30, "process_rss_bytes": 1},
            "processes": [],
            "own_bytes": 0,
            "free_disk_bytes": 100 << 30,
            "unix": 2.5,
        }
    )
    payloads["run-v1/runtime-controls.json"] = raw(
        {
            "schema": "qwen-granite-fresh-map-initialization-paired-training-runtime-controls/v1",
            "seed": 2026100222,
            "arm_order": list(collector.ARMS),
            "teacher_use_cache": False,
            "native_prefix_content_used": False,
            "cache_mse_computed": False,
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **false_flags(collector),
        }
    )
    stages = ["initialization-capture-load-start", "initialization-complete"]
    for arm in collector.ARMS:
        stages.extend(
            [
                f"{arm}-target-model-loaded",
                *(f"{arm}-update-{step}" for step in range(1, 961)),
                f"{arm}-completed",
            ]
        )
    resource_rows = []
    for index, stage in enumerate(stages):
        resource_rows.append(
            {
                "stage": stage,
                "gpu": {
                    "uuid": collector.CUDA["gpu_uuid"],
                    "free_bytes": 50 << 30,
                    "total_bytes": 80 << 30,
                },
                "host_memory": {"available_bytes": 100 << 30, "process_rss_bytes": 1},
                "processes": [{"pid": 101, "used_bytes": 1}],
                "own_bytes": 1,
                "free_disk_bytes": 100 << 30,
                "unix": 3.1 + index / 1000,
                "allocated_bytes": 1,
                "reserved_bytes": 1,
                "peak_allocated_bytes": 1,
                "peak_reserved_bytes": 1,
            }
        )
    payloads["run-v1/resources.jsonl"] = b"".join(raw(row) for row in resource_rows)
    payloads["run-v1/initialization-proof.json"] = init_raw
    for arm, filename in zip(
        collector.ARMS,
        ("initialization-normalized.jsonl", "initialization-direct.jsonl"),
        strict=True,
    ):
        payloads[f"run-v1/{filename}"] = b"".join(
            raw(row) for row in diagnostics[arm]["layers"]
        )
    payloads["run-v1/initialization-cleanup.json"] = raw(
        {
            "schema": "qwen-granite-fresh-map-initialization-paired-training-initialization-cleanup/v1",
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "strict_zero": True,
            **false_flags(collector),
        }
    )
    arm_results = {}
    checkpoints = []
    checkpoint_stats = []
    for arm_index, arm in enumerate(collector.ARMS):
        prefix = f"run-v1/{arm}/"
        payloads[prefix + "updates.jsonl"] = b"".join(
            raw(update_row(collector, arm, step, f"case-{step:04d}"))
            for step in range(1, 961)
        )
        first, final = optimizer(collector, arm, 1), optimizer(collector, arm, 960)
        payloads[prefix + "optimizer-state-after-first-update.json"] = raw(first)
        payloads[prefix + "optimizer-state-final.json"] = raw(final)
        payloads[prefix + "initialization-state-proof.json"] = raw(
            {
                "schema": "qwen-granite-fresh-map-initialization-training-initialization-state/v1",
                "arm": arm,
                "mapping_sha256": collector.MAP_SHA256[arm],
                "initialization_manifest": init_manifests[arm],
                "historical_tensor_files_hashed": 0,
                **false_flags(collector),
            }
        )
        payloads[prefix + "historical-input-identities.json"] = raw(
            {
                "schema": "qwen-granite-fresh-map-initialization-training-historical-identities/v1",
                "arm": arm,
                "initialization_capture_files_statted": 32,
                "training_capture_files_statted": 960,
                "historical_tensor_files_hashed": 0,
                **false_flags(collector),
            }
        )
        payloads[prefix + "model-before.json"] = raw(accepted_target)
        payloads[prefix + "model-after.json"] = raw(accepted_target)
        payloads[prefix + "cleanup.json"] = raw(
            {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        )
        final_manifest = manifest(collector, changed=True)
        checkpoint = {
            "path": f"{config['output_root']}/run-v1/{arm}/adapter-endpoint-{arm}-00960.pt",
            "bytes": 100,
            "sha256": ("1" if arm == collector.ARMS[0] else "2") * 64,
        }
        checkpoints.append(checkpoint)
        checkpoint_stat = {
            "path": checkpoint["path"],
            "bytes": checkpoint["bytes"],
            "device": 1,
            "inode": arm_index + 2000,
            "mtime_ns": 1,
            "mode": 33188,
        }
        checkpoint_stats.append(checkpoint_stat)
        endpoint_value = {
            "schema": "qwen-granite-fresh-map-initialization-training-endpoint/v1",
            "label": f"{arm}_endpoint_00960",
            "arm": arm,
            "step": 960,
            "checkpoint": checkpoint,
            "checkpoint_stat_identity": checkpoint_stat,
            "adapter_manifest": final_manifest,
            "initialization_manifest": init_manifests[arm],
            "new_endpoint_hashes": 1,
            "historical_tensor_files_hashed": 0,
            **false_flags(collector),
        }
        endpoint_name = prefix + f"adapter-endpoint-{arm}-00960.json"
        payloads[endpoint_name] = raw(endpoint_value)
        endpoint = {
            "checkpoint": checkpoint,
            "checkpoint_stat_identity": checkpoint_stat,
            "metadata": bound_bytes(
                payloads[endpoint_name],
                f"{config['output_root']}/run-v1/{arm}/adapter-endpoint-{arm}-00960.json",
            ),
        }
        summary = {
            "schema": "qwen-granite-fresh-map-initialization-arm-training-result/v1",
            "arm": arm,
            "mapping_sha256": collector.MAP_SHA256[arm],
            "updates": 960,
            "optimizer_steps": 960,
            "fresh_optimizer": True,
            "optimizer_state_resumed": False,
            "endpoints_written": 1,
            "historical_tensor_files_hashed": 0,
            "training_capture_files_statted": 960,
            "endpoint": endpoint,
            "optimizer_state_after_first_update": first,
            "optimizer_state_final": final,
            "initialization_manifest": init_manifests[arm],
            "final_manifest": final_manifest,
            "model_before": accepted_target,
            "model_after": accepted_target,
            "strict_zero_cleanup": True,
            "training_seconds": 5.0,
            **false_flags(collector),
        }
        payloads[prefix + "summary.json"] = raw(summary)
        payloads[prefix + "ENDPOINT-FROZEN.json"] = raw(
            {
                "schema": "qwen-granite-fresh-map-initialization-training-endpoint-frozen/v1",
                "arm": arm,
                "endpoint": endpoint,
                "updates": 960,
                "evaluation_observed": False,
                **false_flags(collector),
            }
        )
        arm_results[arm] = summary
    payloads["run-v1/tensor-inventory.json"] = raw(
        {
            "schema": "qwen-granite-fresh-map-initialization-paired-training-tensor-inventory/v1",
            "new_endpoints": checkpoints,
            "new_tensor_files": 2,
            "new_endpoint_hashes": 2,
            "new_endpoint_stat_identities": checkpoint_stats,
            "historical_tensor_files_hashed": 0,
            **false_flags(collector),
        }
    )
    result = {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-result/v1",
        "config_sha256": config_sha,
        "arms": list(collector.ARMS),
        "updates_per_arm": 960,
        "total_updates": 1920,
        "endpoints_written": 2,
        "new_endpoint_hashes": 2,
        "historical_tensor_files_hashed": 0,
        "teacher_use_cache": False,
        "native_prefix_content_used": False,
        "cache_mse_computed": False,
        "arm_results": arm_results,
        "strict_zero_initialization_cleanup": True,
        "strict_zero_arm_cleanups": 2,
        **false_flags(collector),
    }
    payloads["run-v1/result.json"] = raw(result)
    payloads["run-v1/WORK-COMPLETE.json"] = raw(
        {
            "schema": "qwen-granite-fresh-map-initialization-paired-training-work-complete/v1",
            "config_sha256": config_sha,
            "endpoints_written": 2,
            **false_flags(collector),
        }
    )
    historical = [*init_stats, *(row["stat_identity"] for row in source_records)]
    physical = {
        "config": {
            "path": "/code/protocol.json",
            "bytes": len(config_raw),
            "sha256": config_sha,
        },
        "historical_stat_identities": historical,
        "endpoint_stat_identities": checkpoint_stats,
        "task_pids_absent": [100, 101],
    }
    assert set(payloads) == collector.expected_metadata_inventory()
    return collector, config, payloads, physical, context


def test_actual_producer_contract_and_inventory_align() -> None:
    collector = load_collector()
    spec = importlib.util.spec_from_file_location(
        "current_training_phase", ROOT / "training_phase.py"
    )
    assert spec and spec.loader
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    assert producer.CONFIG_SCHEMA == collector.CONFIG_SCHEMA
    assert tuple(producer.ARMS) == collector.ARMS
    assert producer.OUTPUT_ROOT == collector.REMOTE_ROOT + "/attempt-v1"
    assert producer.TRAINING["updates_per_arm"] == 960
    assert producer.TENSOR_BUDGET["new_tensor_files"] == 2
    assert len(collector.expected_metadata_inventory()) == 39


def test_actual_builder_config_validates() -> None:
    collector = load_collector()
    spec = importlib.util.spec_from_file_location(
        "current_training_builder", ROOT / "build_training_bundle.py"
    )
    assert spec and spec.loader
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    files, config = builder.prepare_payload()
    assert set(files) == {
        *builder.FIXED_PAYLOAD,
        *builder.CODE_FILES,
        "resource-review.json",
        "stage1-physical.json",
        "protocol-gh200-v1.json",
    }
    collector._validate_config(config)


def test_full_producer_shaped_metadata_validates() -> None:
    collector, config, payloads, physical, context = producer_fixture()
    collector._validate_payloads(payloads, config, physical, context)


def test_full_filesystem_free_replay_validates() -> None:
    collector, config, payloads, physical, context = producer_fixture()
    config_raw = raw(config)
    config_binding = bound_bytes(config_raw, "/code/protocol.json")
    metadata = {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-collected-metadata/v1",
        "config": config_binding,
        "accepted_context": [
            collector._context_snapshot(name, context[name], binding)
            for name, binding in sorted(collector._binding_context(config).items())
        ],
        "files": [
            collector._snapshot(name, payloads[name]) for name in sorted(payloads)
        ],
        "metadata_files": 39,
        "tensor_files": 0,
        **false_flags(collector),
    }
    closure = {
        **physical,
        "schema": "qwen-granite-fresh-map-initialization-paired-training-physical-closure/v1",
        "verdict": "PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE",
        "config": config_binding,
        "historical_tensor_files_statted": 992,
        "historical_tensor_files_hashed": 0,
        "new_endpoint_files_statted": 2,
        "new_endpoint_files_hashed_by_collector": 0,
        "producer_endpoint_hash_receipts": 2,
        "tensor_files_transported": 0,
        "contains_tensors": False,
        "task_pids_absent": [100, 101],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        **false_flags(collector),
    }
    collector.validate_collected(metadata, closure, config=config)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("teacher_use_cache", True, "pure-KL"),
        ("cache_mse_computed", True, "pure-KL"),
        ("prior_updates", 2496, "pure-KL"),
        ("input_cache_gradient_norm", 0.0, "gradient"),
    ],
)
def test_update_rejects_forbidden_or_nonfresh_evidence(
    field: str, value: Any, message: str
) -> None:
    collector = load_collector()
    target, *_ = render(collector)
    row = update_row(collector, collector.ARMS[0], 1, "case-0001")
    row[field] = value
    expected = {
        "step": 1,
        "epoch": 1,
        "case_id": "case-0001",
        "render_checks": {"granite": target},
    }
    with pytest.raises(collector.TrainingCollectionError, match=message):
        collector._validate_update(row, expected, collector.ARMS[0], 101)


def test_update_rejects_wrong_score_domain_and_recipient_artifact() -> None:
    collector = load_collector()
    target, *_ = render(collector)
    expected = {
        "step": 1,
        "epoch": 1,
        "case_id": "case-0001",
        "render_checks": {"granite": target},
    }
    row = update_row(collector, collector.ARMS[1], 1, "case-0001")
    row["mapped_forward_trace"][0]["model_artifacts_sha256"] = "0" * 64
    with pytest.raises(collector.TrainingCollectionError, match="execution trace"):
        collector._validate_update(row, expected, collector.ARMS[1], 101)
    row = update_row(collector, collector.ARMS[1], 1, "case-0001")
    row["target_ids_sha256"] = "0" * 64
    with pytest.raises(collector.TrainingCollectionError, match="token digest"):
        collector._validate_update(row, expected, collector.ARMS[1], 101)


def test_optimizer_resource_and_manifest_hostiles() -> None:
    collector = load_collector()
    value = optimizer(collector, collector.ARMS[0], 960)
    collector._validate_optimizer(value, collector.ARMS[0], 960)
    value["prior_updates"] = 1
    with pytest.raises(collector.TrainingCollectionError, match="optimizer state"):
        collector._validate_optimizer(value, collector.ARMS[0], 960)
    bad_manifest = manifest(collector)
    bad_manifest["rows"][9]["dtype"] = "torch.float32"
    with pytest.raises(collector.TrainingCollectionError, match="tensor"):
        collector._validate_manifest(bad_manifest, "adapter")
    initial = manifest(collector)
    final = manifest(collector, changed=True)
    collector._validate_state_transition(initial, final)
    frozen_state_changed = json.loads(json.dumps(final))
    x_mean = next(
        row for row in frozen_state_changed["rows"] if row["name"] == "x_mean"
    )
    x_mean["sha256"] = "f" * 64
    frozen_state_changed["sha256"] = collector._canonical(frozen_state_changed["rows"])
    with pytest.raises(collector.TrainingCollectionError, match="trained-state"):
        collector._validate_state_transition(initial, frozen_state_changed)
    row = {
        "stage": "x",
        "gpu": {"uuid": collector.CUDA["gpu_uuid"], "free_bytes": 1, "total_bytes": 2},
        "host_memory": {"available_bytes": 100 << 30, "process_rss_bytes": 1},
        "processes": [{"pid": 101, "used_bytes": 1}],
        "own_bytes": 1,
        "free_disk_bytes": 100 << 30,
        "unix": 1.0,
        "allocated_bytes": 1,
        "reserved_bytes": 1,
        "peak_allocated_bytes": (44 << 30) + 1,
        "peak_reserved_bytes": (44 << 30) + 1,
    }
    with pytest.raises(collector.TrainingCollectionError, match="resource ceiling"):
        collector._validate_resource(row, 101)


def test_endpoint_identity_rejects_same_size_atomic_replacement(
    tmp_path: Path,
) -> None:
    collector = load_collector()
    endpoint = tmp_path / "endpoint.pt"
    replacement = tmp_path / "replacement.pt"
    endpoint.write_bytes(b"original")
    replacement.write_bytes(b"replaced")
    accepted = collector._endpoint_stat(endpoint, expected_bytes=8)
    os.replace(replacement, endpoint)
    observed = collector._endpoint_stat(endpoint, expected_bytes=8)
    assert observed["inode"] != accepted["inode"]
    with pytest.raises(collector.TrainingCollectionError, match="identity"):
        collector._validate_endpoint_identity(accepted, observed)


def test_physical_endpoint_stat_rebind_rejected() -> None:
    collector, config, payloads, physical, context = producer_fixture()
    physical["endpoint_stat_identities"][0]["inode"] += 1
    with pytest.raises(collector.TrainingCollectionError, match="stat closure"):
        collector._validate_payloads(payloads, config, physical, context)


def test_offline_replay_path_has_no_tensor_or_gpu_access() -> None:
    source = (ROOT / "collector_replay_v2.py").read_text()
    start = source.index("def validate_collected(")
    end = source.index("\ndef main(", start)
    replay = source[start:end]
    assert "_read_regular(" not in replay
    assert "_stat_row(" not in replay
    assert "nvidia-smi" not in replay
    assert "torch" not in replay
    assert 'new_endpoint_files_hashed_by_collector") != 0' in replay


def test_paths_match_frozen_producer_contract():
    producer = (ROOT / "training_phase.py").read_text()
    assert 'str(output) != OUTPUT_ROOT + "/run-v1"' in producer
    assert "output / arm" in producer
    old = (ROOT / "collect_training.py").read_text()
    repaired = (ROOT / "collector_replay_v2.py").read_text()
    import ast

    expected = old.replace(
        'Path(config["output_root"]) / arm /',
        'Path(config["output_root"]) / "run-v1" / arm /',
    )
    assert ast.dump(ast.parse(repaired)) == ast.dump(ast.parse(expected))
