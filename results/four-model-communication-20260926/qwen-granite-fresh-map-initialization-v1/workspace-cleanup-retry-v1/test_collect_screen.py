from __future__ import annotations

import copy
import base64
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Mapping

import pytest

ROOT = Path(__file__).resolve().parent


def _module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


collector = _module("screen_collector_under_test", ROOT / "collect_screen.py")
initializer = _module(
    "screen_initializer_for_collector", ROOT.parent / "exact_map_initializer.py"
)
screen_summary = _module(
    "screen_summary_for_collector", ROOT.parent / "summarize_screen.py"
)
normalization_summary = _module(
    "normalization_summary_for_collector",
    ROOT.parent.parent
    / "qwen-granite-input-normalization-diagnostic-v1"
    / "summarize_normalization.py",
)


def _json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _score(target: str, delta: float) -> dict[str, Any]:
    return {
        "native_nll": 2.0,
        "arm_nll": 2.0 + delta,
        "nll_delta": delta,
        "kl_native_to_arm": abs(delta) + 0.01,
        "scored_tokens": 64,
        "vocab_size": 100,
        "target_ids_sha256": target,
    }


def _trace(
    purpose: str, prefix: int, digest: str, pid: int, kind: str
) -> list[dict[str, Any]]:
    native = kind in {"full", "prefix"}
    return [
        {
            "cache_present": kind == "cached",
            "cache_seq_length": prefix if kind == "cached" else 0,
            "generated_native_prefix": native,
            "input_ids_sha256": digest,
            "input_tokens": prefix + 64
            if kind == "full"
            else prefix
            if kind == "prefix"
            else 64,
            "model_artifacts_sha256": collector.TARGET_MODEL_ARTIFACTS_SHA256,
            "model_id": "granite",
            "prefix_tokens_forwarded": prefix if native else 0,
            "process_id": pid,
            "purpose": purpose,
            "used_native_prefix": native,
        }
    ]


def _execution(prefix: list[int], continuation: list[int], kind: str) -> dict[str, Any]:
    targets = continuation[1:]
    consumed = prefix + continuation[:-1] if kind == "full" else continuation[:-1]
    return {
        "execution_kind": "native_full" if kind == "full" else "cached_suffix",
        "prefix_tokens": len(prefix),
        "cache_tokens_consumed": 0 if kind == "full" else len(prefix),
        "input_tokens": len(consumed),
        "consumed_input_ids": consumed,
        "input_ids_sha256": _digest([consumed]),
        "target_ids": targets,
        "target_ids_sha256": _digest([targets]),
        "scored_tokens": 64,
    }


def _selection_and_measurements(
    pid: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    measurement_cases, measurement_records, rows = [], [], []
    for index in range(32):
        case_id = f"measure-{index:02d}"
        bucket = collector.BUCKETS[index // 16]
        prefix = [1000 + index, 2000 + index]
        continuation = [3000 + index + offset for offset in range(65)]
        render_target_sha = _digest(continuation[1:])
        render = {
            "prefix_tokens": 2,
            "prefix_ids": {"count": 2, "sha256": _digest(prefix)},
            "continuation_ids": {"count": 65, "sha256": _digest(continuation)},
            "target_ids": {"count": 64, "sha256": render_target_sha},
        }
        case = {
            "id": case_id,
            "article_sha256": f"{index + 1:064x}",
            "prefix_bucket": bucket,
            "render_checks": {"granite": render},
        }
        stat_row = {
            "path": f"/source/{case_id}.pt",
            "bytes": 10,
            "device": 1,
            "inode": 1000 + index,
            "mtime_ns": 5,
        }
        record = {"case_id": case_id, "shape": [36, 3, 2048], "stat_identity": stat_row}
        full, cached = (
            _execution(prefix, continuation, "full"),
            _execution(prefix, continuation, "cached"),
        )
        prefix_proof = {
            "input_tokens": 2,
            "consumed_input_ids": prefix,
            "input_ids_sha256": _digest([prefix]),
            "resulting_cache_tokens": 2,
        }
        native = {
            "full_trace": _trace(
                "frozen_native_full", 2, full["input_ids_sha256"], pid, "full"
            ),
            "full_proof": full,
            "prefix_trace": _trace(
                "frozen_native_prefix",
                2,
                prefix_proof["input_ids_sha256"],
                pid,
                "prefix",
            ),
            "prefix_proof": prefix_proof,
            "cached_trace": _trace(
                "frozen_native_cached", 2, cached["input_ids_sha256"], pid, "cached"
            ),
            "cached_proof": cached,
            "parity": {
                "kl": 0.0,
                "nll_delta": 0.0,
                "argmax_matches": 64,
                "passed": True,
            },
        }
        arms = []
        for arm_index, arm in enumerate(collector.ARMS):
            metrics = [
                {
                    "layer": layer,
                    "component": component,
                    "sse": float(arm_index + 1),
                    "sst": 10.0,
                    "normalized_error": float(arm_index + 1) / 10.0,
                }
                for layer in range(40)
                for component in ("key", "value")
            ]
            mapped = {
                "metrics": _score(cached["target_ids_sha256"], 0.1 + arm_index / 10),
                "suffix_trace": _trace(
                    f"{arm}_mapped", 2, cached["input_ids_sha256"], pid, "cached"
                ),
                "suffix_proof": cached,
            }
            zero = {
                "metrics": _score(cached["target_ids_sha256"], 0.2 + arm_index / 10),
                "control_proof": {
                    "control": "physical_pre_adapter_source_zero",
                    "method": "zeros_like_float32",
                    "shape": [36, 3, 2048],
                    "dtype": "float32",
                    "nonzero_values": 0,
                    "applied_before_adapter": True,
                    "input_mutated": False,
                },
                "suffix_trace": _trace(
                    f"{arm}_physical_zero", 2, cached["input_ids_sha256"], pid, "cached"
                ),
                "suffix_proof": cached,
            }
            arms.append(
                {
                    "arm": arm,
                    "metric_rows": metrics,
                    "mapped": mapped,
                    "physical_source_zero": zero,
                    "wrong_source_rerun": False,
                    "seeded_control_rerun": False,
                    **collector.FLAGS,
                }
            )
        rows.append(
            {
                "case_id": case_id,
                "article_sha256": case["article_sha256"],
                "bucket": bucket,
                "native": native,
                "arms": arms,
                **collector.FLAGS,
            }
        )
        measurement_cases.append(case)
        measurement_records.append(record)
    calibration_cases, calibration_records = [], []
    for index, (case, record) in enumerate(
        zip(measurement_cases, measurement_records, strict=True)
    ):
        item, rec = copy.deepcopy(case), copy.deepcopy(record)
        item["id"], item["article_sha256"] = (
            f"calibrate-{index:02d}",
            f"{index + 100:064x}",
        )
        rec["case_id"] = item["id"]
        rec["stat_identity"] = {
            **rec["stat_identity"],
            "path": f"/source/{item['id']}.pt",
            "inode": 2000 + index,
        }
        calibration_cases.append(item)
        calibration_records.append(rec)
    counts = {collector.BUCKETS[0]: 16, collector.BUCKETS[1]: 16}
    selection = {
        "schema": "qwen-granite-input-normalization-selection/v1",
        "calibration": {
            "records": calibration_records,
            "cases": calibration_cases,
            "case_ids": [row["id"] for row in calibration_cases],
            "bucket_counts": counts,
        },
        "measurement": {
            "records": measurement_records,
            "cases": measurement_cases,
            "case_ids": [row["id"] for row in measurement_cases],
            "bucket_counts": counts,
        },
        **collector.FLAGS,
    }
    return selection, rows


def _state_row(name: str, token: int) -> dict[str, Any]:
    return {
        "name": name,
        "shape": collector.STATE_SHAPES[name],
        "dtype": "torch.int64" if name == "selected" else "torch.float32",
        "sha256": f"{token:064x}",
    }


def _state_manifest(
    tokens: Mapping[str, int], *, selected_sha256: str
) -> dict[str, Any]:
    rows = [_state_row(name, tokens[name]) for name in collector.STATE_NAMES]
    next(row for row in rows if row["name"] == "selected")["sha256"] = selected_sha256
    return {"rows": rows, "sha256": collector._canonical(rows)}


def _parameter_rows(tokens: Mapping[str, int]) -> list[dict[str, Any]]:
    return [
        {**_state_row(name, tokens[name]), "requires_grad": True}
        for name in collector.PARAMETER_NAMES
    ]


def _evidence(arm: str, route: tuple[int, ...]) -> list[dict[str, Any]]:
    route_sha = collector._canonical(list(route))
    result = []
    for layer, source_layer in enumerate(route):
        result.append(
            {
                "arm": arm,
                "mapping_sha256": route_sha,
                "layer": layer,
                "source_layer": source_layer,
                "rows": 512,
                "ridge": 0.01,
                "ridge_diagonal": 5.12,
                "gram_float32_sha256": f"{layer + 1:064x}",
                "rhs_float32_sha256": f"{layer + 101:064x}",
                "coefficient_float32_sha256": f"{layer + 201:064x}",
                "backward_error": 0.0,
                "backward_error_maximum": initializer.BACKWARD_ERROR_MAX,
                "postcast_normalized_mse": 0.1,
                "regularized_training_objective": 1.0,
                "zero_coefficient_training_objective": 2.0,
                "objective_no_worse_than_zero_with_1e_10_tolerance": True,
                "finite": True,
            }
        )
    return result


def _initialization() -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    base = {name: index + 1 for index, name in enumerate(collector.STATE_NAMES)}
    pre, routed, final, diagnostics, evidence = {}, {}, {}, {}, {}
    routes = {
        collector.ARMS[0]: initializer.NORMALIZED_DEPTH,
        collector.ARMS[1]: initializer.EVALUATED_DIRECT,
    }
    for arm_index, arm in enumerate(collector.ARMS):
        pre[arm] = _state_manifest(
            base, selected_sha256=collector.SELECTED_STATE_SHA256[collector.ARMS[0]]
        )
        route_tokens = dict(base)
        if arm_index:
            route_tokens["selected"] += 100
        routed[arm] = _state_manifest(
            route_tokens, selected_sha256=collector.SELECTED_STATE_SHA256[arm]
        )
        final_tokens = dict(route_tokens)
        for offset, name in enumerate(sorted(collector.INITIALIZED_NAMES)):
            final_tokens[name] += 1000 + 100 * arm_index + offset
        final[arm] = _state_manifest(
            final_tokens, selected_sha256=collector.SELECTED_STATE_SHA256[arm]
        )
        before_parameters = _parameter_rows(route_tokens)
        after_parameter_tokens = dict(route_tokens)
        after_parameter_tokens["decoder"] = final_tokens["decoder"]
        after_parameters = _parameter_rows(after_parameter_tokens)
        arm_evidence = _evidence(arm, routes[arm])
        evidence[arm] = arm_evidence
        diagnostics[arm] = {
            "pre_initialize_parameters": before_parameters,
            "post_initialize_parameters": after_parameters,
            "reports": [
                {"layer": layer, "rows": 512, "normalized_mse": 0.1}
                for layer in range(40)
            ],
            "layers": arm_evidence,
            "arm": arm,
            "mapping_sha256": collector._canonical(list(routes[arm])),
        }
    proof = {
        "schema": "qwen-granite-fresh-map-initialization-screen-initialization-proof/v1",
        "arms": list(collector.ARMS),
        "seed": 2026100222,
        "pre_route": pre,
        "post_route": routed,
        "post_initialization": final,
        "diagnostics": diagnostics,
        "pre_route_byte_identical": True,
        "only_selected_changed_at_route": True,
        "common_unfitted_state_identical": True,
        "new_tensor_files_written": 0,
        **collector.FLAGS,
    }
    return proof, evidence


def _runtime_manifest(state: Mapping[str, Any], arm_index: int) -> dict[str, Any]:
    indexed = {row["name"]: row for row in state["rows"]}
    tensors = []
    for index, name in enumerate(sorted(set(collector.STATE_NAMES) - {"selected"})):
        row = indexed[name]
        tensors.append(
            {
                "name": name,
                "shape": row["shape"],
                "dtype": row["dtype"],
                "device": "cpu",
                "count": math.prod(row["shape"]),
                "finite": True,
                "native_sha256": f"{5000 + arm_index * 100 + index:064x}",
            }
        )
    body = {"tensor_count": 13, "finite": True, "tensors": tensors}
    return {**body, "manifest_sha256": collector._canonical(body)}


def _fixture() -> tuple[
    dict[str, bytes], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, bytes]
]:
    pid, monitor_pid, config_sha = 101, 202, "c" * 64
    selection, measurements = _selection_and_measurements(pid)
    proof, evidence = _initialization()
    output_root, output = Path("/remote/attempt"), Path("/remote/attempt/run-v1")
    limits = dict(collector.LIMITS)
    config = {
        "output_root": str(output_root),
        "limits": limits,
        "cuda": {
            "gpu_uuid": "GPU-X",
            "device": "cuda:0",
            "external_owner_baseline": [],
            **limits,
        },
    }
    init_stats = [
        {
            "path": f"/init/{index}.pt",
            "bytes": 10,
            "device": 1,
            "inode": index + 1,
            "mtime_ns": 5,
            "mode": 33188,
            "case_id": f"init-{index // 2}",
            "kind": "source" if index % 2 == 0 else "target",
        }
        for index in range(32)
    ]
    init_inventory = {
        "schema": "fresh-map-initialization-capture-stat-inventory/v1",
        "count": 32,
        "stable_two_brackets": True,
        "tensor_files_hashed": 0,
        "tensor_files_copied": 0,
        "tensor_values_read": False,
        "files": init_stats,
    }
    screen_raw = (ROOT.parent / "summarize_screen.py").read_bytes()
    norm_raw = (
        ROOT.parent.parent
        / "qwen-granite-input-normalization-diagnostic-v1"
        / "summarize_normalization.py"
    ).read_bytes()
    initializer_raw = (ROOT.parent / "exact_map_initializer.py").read_bytes()
    contexts = {
        "screen_summary": screen_raw,
        "normalization_summary": norm_raw,
        "exact_map_initializer": initializer_raw,
        "initialization_capture_stats": _json(init_inventory),
        "measurement_selection": _json(selection),
    }
    generic_binding = {"path": "/context/generic", "bytes": 1, "sha256": "a" * 64}
    config.update(
        {
            "schema": "qwen-granite-fresh-map-initialization-screen-config/v1",
            "worker_id": "gh200",
            "seed": 2026100222,
            "timeout_seconds": 600,
            "inner_timeout_seconds": 480,
            "flags": dict(collector.FLAGS),
            "lock": {},
            "code": {
                "driver": {
                    **generic_binding,
                    "path": "/remote/code-v1/evaluate_phase.py",
                },
                "launcher": {**generic_binding, "path": collector.REMOTE_LAUNCHER},
                "collector": {
                    **generic_binding,
                    "path": "/remote/code-v1/collect_screen.py",
                },
            },
        }
    )
    for key in {
        "reference_normalization_driver",
        "reference_normalization_config",
        "normalization_acceptance",
        "proposal",
        "proposal_review",
        "initialization_capture_candidate",
        "source_capture_metadata",
        "target_capture_metadata",
        "exact_map_initializer_review",
        "cache_error_metrics",
        "cache_error_metrics_review",
        "normalization_summary_review",
        "screen_summary_review",
        "resource_projection",
        "resource_projection_review",
    }:
        config[key] = {**generic_binding, "path": f"/context/{key}"}
    for key, raw in contexts.items():
        config[key] = collector._binding(raw, f"/context/{key}")
    summary_value = screen_summary.summarize(
        measurements, reference=normalization_summary
    )
    final_states = proof["post_initialization"]
    runtime_manifests = {
        arm: _runtime_manifest(final_states[arm], index)
        for index, arm in enumerate(collector.ARMS)
    }
    producer: dict[str, Any] = {
        "RUN.json": {
            "schema": "qwen-granite-fresh-map-initialization-screen-run/v1",
            "pid": pid,
            "started_unix": 1.0,
            "config_sha256": config_sha,
            "worker_id": "gh200",
        },
        "admission.json": {
            "schema": "qwen-granite-fresh-map-initialization-screen-admission/v1",
            "gpu": {
                "uuid": "GPU-X",
                "free_bytes": collector.LIMITS["minimum_free_bytes"],
                "total_bytes": 96 << 30,
            },
            "host_memory": {
                "available_bytes": collector.LIMITS["minimum_host_available_bytes"],
                "process_rss_bytes": 1,
            },
            "processes": [],
            "own_bytes": 0,
            "free_disk_bytes": collector.LIMITS["disk_reserve_bytes"],
            "unix": 1.0,
        },
        "runtime-controls.json": {
            "schema": "qwen-granite-fresh-map-initialization-screen-runtime-controls/v1",
            "seed": 2026100222,
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **collector.FLAGS,
        },
        "initialization-proof.json": proof,
        "initialization-cleanup.json": {
            "schema": "qwen-granite-fresh-map-initialization-screen-initialization-cleanup/v1",
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "strict_zero": True,
            **collector.FLAGS,
        },
        "model-before.json": {"model": "same"},
        "model-after.json": {"model": "same"},
        "adapter-frozen.json": {
            "schema": "qwen-granite-fresh-map-initialization-screen-adapters-frozen/v1",
            "before": runtime_manifests,
            "after": runtime_manifests,
            "unchanged": True,
            **collector.FLAGS,
        },
        "summary.json": summary_value,
        "initialization-capture-identities.json": {
            "schema": "qwen-granite-fresh-map-initialization-screen-capture-identities/v1",
            "before": init_stats,
            "after": init_stats,
            "unchanged": True,
            **collector.FLAGS,
        },
        "measurement-source-identities.json": {
            "schema": "qwen-granite-fresh-map-initialization-screen-source-identities/v1",
            "before": [
                row["stat_identity"] for row in selection["measurement"]["records"]
            ],
            "after": [
                row["stat_identity"] for row in selection["measurement"]["records"]
            ],
            "unchanged": True,
            **collector.FLAGS,
        },
        "cleanup.json": {
            "strict_zero": True,
            "allocated_bytes": 0,
            "reserved_bytes": 0,
        },
    }
    resources = []
    for stage in collector.GPU_STAGES:
        zero = stage == "initialization-complete"
        resources.append(
            {
                "stage": stage,
                "gpu": {
                    "uuid": "GPU-X",
                    "free_bytes": collector.LIMITS["minimum_free_bytes"],
                    "total_bytes": 96 << 30,
                },
                "host_memory": {
                    "available_bytes": collector.LIMITS["minimum_host_available_bytes"],
                    "process_rss_bytes": 1,
                },
                "processes": [{"pid": pid, "used_bytes": 1}],
                "own_bytes": 1,
                "free_disk_bytes": collector.LIMITS["disk_reserve_bytes"],
                "unix": 1.0,
                "allocated_bytes": 0 if zero else 1,
                "reserved_bytes": 0 if zero else 1,
                "peak_allocated_bytes": 1,
                "peak_reserved_bytes": 1,
            }
        )
    payloads = {f"run-v1/{name}": _json(value) for name, value in producer.items()}
    payloads["run-v1/resources.jsonl"] = b"".join(_json(row) for row in resources)
    payloads["run-v1/measurements.jsonl"] = b"".join(_json(row) for row in measurements)
    payloads["run-v1/initialization-normalized.jsonl"] = b"".join(
        _json(row) for row in evidence[collector.ARMS[0]]
    )
    payloads["run-v1/initialization-direct.jsonl"] = b"".join(
        _json(row) for row in evidence[collector.ARMS[1]]
    )
    result = {
        "schema": "qwen-granite-fresh-map-initialization-screen-result/v1",
        "config_sha256": config_sha,
        "arms": list(collector.ARMS),
        "initialization_cases": 16,
        "measurement_cases": 32,
        "arm_case_executions": 64,
        "measurement_resident_cases_maximum": 1,
        "historical_tensor_files_statted": 97,
        "experiment_tensor_files_statted": 64,
        "historical_tensor_files_hashed": 0,
        "new_tensor_files_written": 0,
        "wrong_source_rerun": False,
        "seeded_control_rerun": False,
        "quality_comparison_performed": False,
        "strict_zero": True,
        "elapsed_seconds": 1.0,
        **collector.FLAGS,
    }
    for key, name in (
        ("initialization_proof", "initialization-proof.json"),
        ("initialization_cleanup", "initialization-cleanup.json"),
        ("adapter_frozen", "adapter-frozen.json"),
        ("measurements", "measurements.jsonl"),
        ("summary", "summary.json"),
        ("initialization_capture_identities", "initialization-capture-identities.json"),
        ("measurement_source_identities", "measurement-source-identities.json"),
        ("resources", "resources.jsonl"),
        ("cleanup", "cleanup.json"),
    ):
        result[key] = collector._binding(payloads[f"run-v1/{name}"], str(output / name))
    payloads["run-v1/result.json"] = _json(result)
    payloads["run-v1/WORK-COMPLETE.json"] = _json(
        {
            "schema": "qwen-granite-fresh-map-initialization-screen-work-complete/v1",
            "pid": pid,
            "completed_unix": 2.0,
            "config_sha256": config_sha,
            "result": collector._binding(
                payloads["run-v1/result.json"], str(output / "result.json")
            ),
            "flags": collector.FLAGS,
        }
    )
    dispatch = {
        "schema": "qwen-granite-fresh-map-initialization-screen-dispatch/v1",
        "monitor_pid": monitor_pid,
        "unix": 1.0,
        "config_sha256": config_sha,
        "output": str(output),
        **collector.FLAGS,
    }
    args = [
        collector.RUNTIME_PYTHON,
        collector.REMOTE_LAUNCHER,
        "--config",
        collector.REMOTE_ROOT + "/code-v1/protocol-gh200-v1.json",
        "--config-sha256",
        config_sha,
        "--monitor",
    ]
    monitor = {
        **dispatch,
        "schema": "qwen-granite-fresh-map-initialization-screen-monitor-launch/v1",
        "arguments": args,
    }
    launch = {
        "pid": pid,
        "monitor_pid": monitor_pid,
        "started_unix": 1.0,
        "timeout_seconds": 600,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **collector.FLAGS,
    }
    exit_row = {
        **launch,
        "finished_unix": 2.0,
        "returncode": 0,
        "timed_out": False,
        "signals_received": [],
        "signals_sent": [],
        "child_reaped": True,
    }
    payloads.update(
        {
            "dispatch.json": _json(dispatch),
            "monitor-launch.json": _json(monitor),
            "launch.json": _json(launch),
            "exit.json": _json(exit_row),
            "monitor.log": b"monitor\n",
            "run.log": b"run\n",
        }
    )
    physical = {
        "config": {"sha256": config_sha},
        "initialization_capture_stat_identities": init_stats,
        "measurement_source_stat_identities": [
            row["stat_identity"] for row in selection["measurement"]["records"]
        ],
    }
    return payloads, config, physical, selection, contexts


def test_full_producer_shaped_replay_recomputes_everything() -> None:
    payloads, config, physical, selection, contexts = _fixture()
    collector._validate_payloads(payloads, config, physical, selection, contexts)


def test_initialization_manifest_and_full_cache_contract_are_fail_closed() -> None:
    payloads, config, physical, selection, contexts = _fixture()
    changed = dict(payloads)
    proof = json.loads(changed["run-v1/initialization-proof.json"])
    proof["post_initialization"][collector.ARMS[1]]["rows"][0]["sha256"] = "f" * 64
    changed["run-v1/initialization-proof.json"] = _json(proof)
    with pytest.raises(collector.ScreenCollectionError):
        collector._validate_payloads(changed, config, physical, selection, contexts)

    changed = dict(payloads)
    proof = json.loads(changed["run-v1/initialization-proof.json"])
    proof["post_route"][collector.ARMS[1]]["rows"][-5]["sha256"] = "e" * 64
    proof["post_route"][collector.ARMS[1]]["sha256"] = collector._canonical(
        proof["post_route"][collector.ARMS[1]]["rows"]
    )
    changed["run-v1/initialization-proof.json"] = _json(proof)
    with pytest.raises(collector.ScreenCollectionError, match="selected route bytes"):
        collector._validate_payloads(changed, config, physical, selection, contexts)

    changed = dict(payloads)
    rows = [
        json.loads(line) for line in changed["run-v1/measurements.jsonl"].splitlines()
    ]
    rows[0]["arms"][0]["mapped"]["suffix_proof"]["cache_tokens_consumed"] = 0
    changed["run-v1/measurements.jsonl"] = b"".join(_json(row) for row in rows)
    with pytest.raises(collector.ScreenCollectionError, match="cache geometry"):
        collector._validate_payloads(changed, config, physical, selection, contexts)


def test_resource_barrier_and_exact_inventory_are_enforced() -> None:
    payloads, config, physical, selection, contexts = _fixture()
    changed = dict(payloads)
    rows = [json.loads(line) for line in changed["run-v1/resources.jsonl"].splitlines()]
    rows[1]["reserved_bytes"] = 1
    changed["run-v1/resources.jsonl"] = b"".join(_json(row) for row in rows)
    with pytest.raises(collector.ScreenCollectionError, match="strict zero"):
        collector._validate_payloads(changed, config, physical, selection, contexts)

    changed = dict(payloads)
    changed["run-v1/extra.json"] = b"{}\n"
    with pytest.raises(collector.ScreenCollectionError, match="inventory"):
        collector._validate_payloads(changed, config, physical, selection, contexts)


def test_cached_replay_uses_bound_context_without_filesystem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads, config, physical_base, selection, contexts = _fixture()
    config.update(
        {
            "measurement_selection": collector._binding(
                contexts["measurement_selection"], "/context/selection.json"
            ),
            "screen_summary": collector._binding(
                contexts["screen_summary"], "/context/screen.py"
            ),
            "normalization_summary": collector._binding(
                contexts["normalization_summary"], "/context/norm.py"
            ),
            "exact_map_initializer": collector._binding(
                contexts["exact_map_initializer"], "/context/init.py"
            ),
            "initialization_capture_stats": collector._binding(
                contexts["initialization_capture_stats"], "/context/stats.json"
            ),
        }
    )
    monkeypatch.setattr(
        collector,
        "SELECTION_SHA256",
        hashlib.sha256(contexts["measurement_selection"]).hexdigest(),
    )
    metadata = {
        "schema": "qwen-granite-fresh-map-initialization-screen-collected-metadata/v1",
        "config": {"sha256": "c" * 64},
        "accepted_context": [
            collector._context_snapshot(
                name,
                contexts[name],
                config[
                    name if name != "measurement_selection" else "measurement_selection"
                ],
            )
            for name in (
                "measurement_selection",
                "screen_summary",
                "normalization_summary",
                "exact_map_initializer",
                "initialization_capture_stats",
            )
        ],
        "files": [
            collector._snapshot(name, raw) for name, raw in sorted(payloads.items())
        ],
        "metadata_files": 24,
        "tensor_files": 0,
        **collector.FLAGS,
    }
    physical = {
        "schema": "qwen-granite-fresh-map-initialization-screen-physical-closure/v1",
        "verdict": "PASS_FRESH_MAP_INITIALIZATION_SCREEN_PHYSICAL_CLOSURE",
        "config": metadata["config"],
        "measurement_selection": config["measurement_selection"],
        "screen_summary": config["screen_summary"],
        "normalization_summary": config["normalization_summary"],
        "exact_map_initializer": config["exact_map_initializer"],
        "initialization_capture_stats": config["initialization_capture_stats"],
        "initialization_capture_stat_identities": physical_base[
            "initialization_capture_stat_identities"
        ],
        "measurement_source_stat_identities": physical_base[
            "measurement_source_stat_identities"
        ],
        "historical_tensor_files_statted": 97,
        "experiment_tensor_files_statted": 64,
        "historical_tensor_files_hashed": 0,
        "new_tensor_files_written": 0,
        "contains_tensors": False,
        "task_pids_absent": [101, 202],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        **collector.FLAGS,
    }
    monkeypatch.setattr(
        collector,
        "_read_regular",
        lambda *_args: (_ for _ in ()).throw(AssertionError("filesystem read")),
    )
    collector.validate_collected(metadata, physical, config=config)

    changed_metadata = json.loads(json.dumps(metadata))
    changed_metadata["accepted_context"][0]["binding"]["path"] = "/other/path"
    with pytest.raises(collector.ScreenCollectionError, match="config binding"):
        collector.validate_collected(changed_metadata, physical, config=config)

    changed_physical = dict(physical)
    changed_physical["task_pids_absent"] = [101, 303]
    with pytest.raises(collector.ScreenCollectionError, match="task PID"):
        collector.validate_collected(metadata, changed_physical, config=config)

    changed_payloads = dict(payloads)
    cleanup = json.loads(changed_payloads["run-v1/cleanup.json"])
    cleanup["extra"] = False
    changed_payloads["run-v1/cleanup.json"] = _json(cleanup)
    changed_metadata = dict(metadata)
    changed_metadata["files"] = [
        collector._snapshot(name, raw) for name, raw in sorted(changed_payloads.items())
    ]
    with pytest.raises(collector.ScreenCollectionError, match="cleanup"):
        collector.validate_collected(changed_metadata, physical, config=config)


def test_actual_initialization_proof_matches_bound_2048_target_contract() -> None:
    """Replay preserved GPU metadata, never tensor files or consumer-built shapes."""
    study = ROOT.parent
    captured = study / "capture-schema-retry-v1/failure-collection-v1.stdout"
    raw = captured.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "b2ab8c4cc6695f4a364510ca19c4534869143d73edde97dd3bb2e374c4eadc83"
    )
    collection = json.loads(raw)
    assert collection["measurement_rows"] == 0
    assert collection["tensor_files_hashed"] == 0
    assert collection["quality_certified"] is False

    def unpack(name: str) -> bytes:
        row = collection["files"]["run-v1/" + name]
        payload = base64.b64decode(row["raw_base64"], validate=True)
        assert len(payload) == row["bytes"]
        assert hashlib.sha256(payload).hexdigest() == row["sha256"]
        return payload

    proof = json.loads(unpack("initialization-proof.json"))
    normalized = [
        json.loads(row)
        for row in unpack("initialization-normalized.jsonl").splitlines()
    ]
    direct = [
        json.loads(row) for row in unpack("initialization-direct.jsonl").splitlines()
    ]
    initializer_raw = (study / "exact_map_initializer.py").read_bytes()
    assert (
        hashlib.sha256(initializer_raw).hexdigest()
        == "777a0c7a30d859b2ae2ae11e221a417bc1edd8cee1a2d505ad4564e521cff562"
    )
    config_raw = (
        study.parent
        / "qwen-granite-direct-map-quality-v1/evaluation-v1/protocol-gh200-v1.json"
    ).read_bytes()
    assert (
        hashlib.sha256(config_raw).hexdigest()
        == "a13b1feeefe404136c70011f5438624a05c29ce1fa66831f3e9cd9c37a631393"
    )
    dimensions = json.loads(config_raw)["dimensions"]
    assert dimensions == {
        "rank": 256,
        "residual_rank": 64,
        "source_layers": 36,
        "source_width": 2048,
        "target_layers": 40,
        "target_width": 2048,
    }
    layers, width, rank = (
        dimensions["target_layers"],
        dimensions["target_width"],
        dimensions["rank"],
    )
    expected = {
        "decoder": [layers, rank, width],
        "bias": [layers, 1, width],
        "residual_up": [layers, dimensions["residual_rank"], width],
        "y_mean": [layers, 1, width],
        "y_scale": [layers, 1, width],
        "encoder": [layers, 2 * dimensions["source_width"], rank],
        "x_mean": [layers, 1, 2 * dimensions["source_width"]],
        "x_scale": [layers, 1, 2 * dimensions["source_width"]],
    }
    for name, shape in expected.items():
        assert collector.STATE_SHAPES[name] == shape
    collector._validate_initialization(proof, normalized, direct, initializer_raw)
    for name in ("decoder", "bias", "residual_up", "y_mean", "y_scale"):
        changed = copy.deepcopy(proof)
        manifest = changed["pre_route"][collector.ARMS[0]]
        row = next(value for value in manifest["rows"] if value["name"] == name)
        row["shape"][-1] = 4096
        manifest["sha256"] = collector._canonical(manifest["rows"])
        with pytest.raises(collector.ScreenCollectionError, match="state row changed"):
            collector._validate_initialization(
                changed, normalized, direct, initializer_raw
            )
