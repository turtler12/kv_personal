from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent


def _module(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


collector = _module("normalization_collector_under_test", "collect_normalization_v2.py")
SUMMARY_SPEC = importlib.util.spec_from_file_location(
    "normalization_summary_for_collector_test",
    ROOT.parent / "summarize_normalization.py",
)
assert SUMMARY_SPEC and SUMMARY_SPEC.loader
summary = importlib.util.module_from_spec(SUMMARY_SPEC)
SUMMARY_SPEC.loader.exec_module(summary)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _trace(
    purpose: str, prefix: int, ids_sha: str, pid: int, kind: str
) -> list[dict[str, Any]]:
    native = kind in {"full", "prefix"}
    return [
        {
            "cache_present": kind == "cached",
            "cache_seq_length": prefix if kind == "cached" else 0,
            "generated_native_prefix": native,
            "input_ids_sha256": ids_sha,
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


def _execution(
    prefix_ids: list[int], continuation: list[int], kind: str
) -> dict[str, Any]:
    targets = continuation[1:]
    consumed = prefix_ids + continuation[:-1] if kind == "full" else continuation[:-1]
    result = {
        "execution_kind": "native_full" if kind == "full" else "cached_suffix",
        "prefix_tokens": len(prefix_ids),
        "cache_tokens_consumed": 0 if kind == "full" else len(prefix_ids),
        "input_tokens": len(consumed),
        "consumed_input_ids": consumed,
        "input_ids_sha256": _digest([consumed]),
        "target_ids": targets,
        "target_ids_sha256": _digest([targets]),
        "scored_tokens": 64,
    }
    return result


def _score(target_sha: str, delta: float) -> dict[str, Any]:
    return {
        "native_nll": 2.0,
        "arm_nll": 2.0 + delta,
        "nll_delta": delta,
        "kl_native_to_arm": abs(delta) + 0.01,
        "scored_tokens": 64,
        "vocab_size": 100,
        "target_ids_sha256": target_sha,
    }


def _fixture() -> tuple[
    dict[str, bytes], dict[str, Any], dict[str, Any], dict[str, Any], bytes
]:
    pid, monitor_pid = 101, 202
    cases, records, rows = [], [], []
    for index in range(32):
        case_id = f"case-{index:02d}"
        bucket = collector.BUCKETS[index // 16]
        prefix_ids = [1000 + index, 2000 + index]
        continuation = [3000 + index + offset for offset in range(65)]
        render = {
            "prefix_tokens": 2,
            "prefix_ids": {"count": 2, "sha256": _digest(prefix_ids)},
            "continuation_ids": {"count": 65, "sha256": _digest(continuation)},
            "target_ids": {"count": 64, "sha256": _digest(continuation[1:])},
        }
        article = f"{index + 1:064x}"
        case = {
            "id": case_id,
            "article_sha256": article,
            "prefix_bucket": bucket,
            "render_checks": {"granite": render},
        }
        stat = {
            "path": f"/source/{case_id}.pt",
            "bytes": 1,
            "device": 1,
            "inode": index + 1,
            "mtime_ns": 1,
        }
        record = {
            "case_id": case_id,
            "shape": [36, 3, 2048],
            "stat_identity": stat,
            "render_check": {"prefix_ids": {"sha256": _digest(prefix_ids)}},
        }
        cases.append(case)
        records.append(record)
        full = _execution(prefix_ids, continuation, "full")
        cached = _execution(prefix_ids, continuation, "cached")
        prefix_proof = {
            "input_tokens": 2,
            "consumed_input_ids": prefix_ids,
            "input_ids_sha256": _digest([prefix_ids]),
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
        arm_rows = []
        for arm_index, arm in enumerate(collector.ARMS):
            metric_rows = [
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
                "metrics": _score(cached["target_ids_sha256"], 0.1 + arm_index / 100),
                "suffix_trace": _trace(
                    f"{arm}_mapped", 2, cached["input_ids_sha256"], pid, "cached"
                ),
                "suffix_proof": cached,
            }
            zero = {
                "metrics": _score(cached["target_ids_sha256"], 0.2 + arm_index / 100),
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
            arm_rows.append(
                {
                    "arm": arm,
                    "metric_rows": metric_rows,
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
                "article_sha256": article,
                "bucket": bucket,
                "native": native,
                "arms": arm_rows,
                **collector.FLAGS,
            }
        )
    calibration_cases = []
    calibration_records = []
    for index, (case, record) in enumerate(zip(cases, records, strict=True)):
        calibration_case = copy.deepcopy(case)
        calibration_case["id"] = f"calibration-{index:02d}"
        calibration_case["article_sha256"] = f"{index + 100:064x}"
        calibration_record = copy.deepcopy(record)
        calibration_record["case_id"] = calibration_case["id"]
        calibration_record["stat_identity"] = {
            **calibration_record["stat_identity"],
            "path": f"/source/{calibration_case['id']}.pt",
            "inode": index + 100,
        }
        calibration_cases.append(calibration_case)
        calibration_records.append(calibration_record)
    counts = {collector.BUCKETS[0]: 16, collector.BUCKETS[1]: 16}
    selection = {
        "schema": "qwen-granite-input-normalization-selection/v1",
        "calibration": {
            "records": calibration_records,
            "cases": calibration_cases,
            "case_ids": [case["id"] for case in calibration_cases],
            "bucket_counts": counts,
        },
        "measurement": {
            "records": records,
            "cases": cases,
            "case_ids": [case["id"] for case in cases],
            "bucket_counts": counts,
        },
        **collector.FLAGS,
    }
    output_root = Path("/remote/attempt")
    output = output_root / "run-v1"
    config_sha = "c" * 64
    config = {
        "output_root": str(output_root),
        "cuda": {
            "gpu_uuid": "GPU-X",
            "minimum_host_available_bytes": 1,
            "process_rss_ceiling_bytes": 1000,
            "minimum_free_bytes": 1,
            "disk_reserve_bytes": 1,
            "process_ceiling_bytes": 1000,
            "allocator_limit_bytes": 1000,
            "external_owner_baseline": [],
        },
        "limits": {
            "process_rss_ceiling_bytes": 1000,
            "minimum_host_available_bytes": 1,
        },
        "common_checkpoint_stat": {
            "path": "/checkpoint.pt",
            "bytes": 1,
            "device": 1,
            "inode": 100,
            "mtime_ns": 1,
        },
    }
    summary_value = summary.summarize(rows)
    state_names = [
        "bias",
        "decoder",
        "encoder",
        "film_scale_bias",
        "film_scale_weight",
        "film_shift_bias",
        "film_shift_weight",
        "residual_down",
        "residual_up",
        "selected",
        "x_mean",
        "x_scale",
        "y_mean",
        "y_scale",
    ]
    state_manifests = {}
    for arm_index, arm in enumerate(collector.ARMS):
        state_manifests[arm] = {}
        for name_index, name in enumerate(state_names):
            changed = (
                name == "selected"
                and arm_index > 0
                or (name in {"x_mean", "x_scale"} and arm_index == 2)
            )
            state_manifests[arm][name] = {
                "kind": "buffer" if name == "selected" else "parameter",
                "shape": [40] if name == "selected" else [1],
                "dtype": "torch.int64" if name == "selected" else "torch.float32",
                "sha256": f"{name_index + (100 if changed else 0):064x}",
            }
    runtime_manifests = {}
    for arm_index, arm in enumerate(collector.ARMS):
        tensors = []
        for name_index, name in enumerate(state_names):
            if name == "selected":
                continue
            changed = name in {"x_mean", "x_scale"} and arm_index == 2
            tensors.append(
                {
                    "name": name,
                    "shape": [1],
                    "dtype": "torch.float32",
                    "device": "cpu",
                    "count": 1,
                    "finite": True,
                    "native_sha256": f"{name_index + (100 if changed else 0):064x}",
                }
            )
        runtime_manifest = {
            "finite": True,
            "tensor_count": 13,
            "tensors": tensors,
        }
        runtime_manifest["manifest_sha256"] = hashlib.sha256(
            json.dumps(runtime_manifest, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        runtime_manifests[arm] = runtime_manifest
    calibration_proof = {
        "schema": "qwen-granite-input-normalization-calibration-proof/v1",
        "outcome_blind_source_only": True,
        "target_values_consumed": False,
        "case_count": 32,
        "case_ids_in_order": [case["id"] for case in calibration_cases],
        "input_ids_sha256_in_order": [
            case["render_checks"]["granite"]["prefix_ids"]["sha256"]
            for case in calibration_cases
        ],
        "maximum_tokens": 16_384,
        "per_document": 512,
        "sampled_rows_per_case": [2] * 32,
        "sampled_rows": 64,
        "sampling": "torch.linspace-inclusive-fixed-order",
        "features": "cat(selected_source_layer,source_layer_0)",
        "selected_map_sha256": "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9",
        "source_geometry": [36, "tokens", 2048],
        "source_width": 2048,
        "feature_width": 4096,
        "statistics_shape": [40, 1, 4096],
        "statistics_device": "cpu",
        "statistics_dtype": "torch.float32",
        "std_correction": 1,
        "scale_floor": 0.01,
    }
    allowed = {
        collector.ARMS[0]: [],
        collector.ARMS[1]: ["selected"],
        collector.ARMS[2]: ["selected", "x_mean", "x_scale"],
    }
    intervention = {
        "schema": "qwen-granite-input-normalization-intervention-proof/v1",
        "strict_common_state_loaded_independently": True,
        "common_state_unchanged": True,
        "optimizer_constructed": False,
        "statistics_device": "cpu",
        "arms_evaluation_mode": True,
        "all_parameters_frozen": True,
        "arm_order": list(collector.ARMS),
        "changed_state_entries": {
            **allowed,
            "direct_map_to_recalibrated": ["x_mean", "x_scale"],
        },
        "allowed_changed_state_entries": allowed,
        "all_parameter_weights_unchanged": True,
        "direct_map_shared_by_arms_b_and_c": True,
        "selected_entry_unchanged_layers": [0],
        "selected_entry_changed_layers": list(range(1, 40)),
        "recalibrated_x_mean_changed_layers": list(range(40)),
        "recalibrated_x_scale_changed_layers": list(range(40)),
        "normalization_changes_extend_beyond_map_changed_layers": True,
        "arm_a_to_c_jointly_changes_map_and_input_statistics": True,
        "calibration": calibration_proof,
        "arm_state_manifests": state_manifests,
        "rng_reset_before_each_arm_construction": True,
        "rng_seed": 2026100222,
    }
    producer: dict[str, Any] = {
        "RUN.json": {
            "schema": "qwen-granite-input-normalization-diagnostic-run/v1",
            "pid": pid,
            "started_unix": 1.0,
            "config_sha256": config_sha,
            "worker_id": "gh200",
        },
        "admission.json": {
            "schema": "qwen-granite-input-normalization-diagnostic-admission/v1",
            "gpu": {"uuid": "GPU-X", "free_bytes": 10, "total_bytes": 10},
            "host_memory": {"available_bytes": 10, "process_rss_bytes": 1},
            "processes": [],
            "own_bytes": 0,
            "free_disk_bytes": 10,
            "unix": 1.0,
        },
        "runtime-controls.json": {
            "schema": "qwen-granite-input-normalization-diagnostic-runtime-controls/v1",
            "seed": 2026100222,
            "calibration_device": "cpu",
            "calibration_target_forward_performed": False,
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **collector.FLAGS,
        },
        "intervention-proof.json": intervention,
        "model-before.json": {"model": "same"},
        "model-after.json": {"model": "same"},
        "adapter-frozen.json": {
            "schema": "qwen-granite-input-normalization-diagnostic-adapters-frozen/v1",
            "before": runtime_manifests,
            "after": runtime_manifests,
            "unchanged": True,
            **collector.FLAGS,
        },
        "summary.json": summary_value,
        "source-identities.json": {
            "schema": "qwen-granite-input-normalization-diagnostic-source-identities/v1",
            "before": [
                record["stat_identity"] for record in calibration_records + records
            ],
            "after": [
                record["stat_identity"] for record in calibration_records + records
            ],
            "unchanged": True,
            **collector.FLAGS,
        },
        "checkpoint-identities.json": {
            "schema": "qwen-granite-input-normalization-diagnostic-checkpoint-identities/v1",
            "before": config["common_checkpoint_stat"],
            "after": config["common_checkpoint_stat"],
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
    for stage in collector.CPU_STAGES:
        resources.append(
            {
                "schema": "qwen-granite-input-normalization-diagnostic-cpu-resource/v1",
                "stage": stage,
                "recorded_unix": 1.0,
                "process_rss_bytes": 1,
                "host_available_bytes": 10,
                "gpu_initialized": False,
                **collector.FLAGS,
            }
        )
    for stage in collector.GPU_STAGES:
        resources.append(
            {
                "stage": stage,
                "gpu": {"uuid": "GPU-X", "free_bytes": 9, "total_bytes": 10},
                "host_memory": {"available_bytes": 10, "process_rss_bytes": 1},
                "processes": [{"pid": pid, "used_bytes": 1}],
                "own_bytes": 1,
                "free_disk_bytes": 10,
                "unix": 1.0,
                "allocated_bytes": 1,
                "reserved_bytes": 1,
                "peak_allocated_bytes": 1,
                "peak_reserved_bytes": 1,
            }
        )
    payloads = {f"run-v1/{name}": _json(value) for name, value in producer.items()}
    payloads["run-v1/resources.jsonl"] = b"".join(_json(row) for row in resources)
    payloads["run-v1/measurements.jsonl"] = b"".join(_json(row) for row in rows)
    result = {
        "schema": "qwen-granite-input-normalization-diagnostic-result/v1",
        "config_sha256": config_sha,
        "arms": list(collector.ARMS),
        "calibration_cases": 32,
        "measurement_cases": 32,
        "measurement_resident_cases_maximum": 1,
        "arm_case_executions": 96,
        "source_files_statted": 64,
        "checkpoint_files_statted": 1,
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
        ("intervention_proof", "intervention-proof.json"),
        ("adapter_frozen", "adapter-frozen.json"),
        ("measurements", "measurements.jsonl"),
        ("summary", "summary.json"),
        ("source_identities", "source-identities.json"),
        ("checkpoint_identities", "checkpoint-identities.json"),
        ("resources", "resources.jsonl"),
        ("cleanup", "cleanup.json"),
    ):
        result[key] = collector._binding(payloads[f"run-v1/{name}"], str(output / name))
    payloads["run-v1/result.json"] = _json(result)
    work = {
        "schema": "qwen-granite-input-normalization-diagnostic-work-complete/v1",
        "pid": pid,
        "completed_unix": 2.0,
        "config_sha256": config_sha,
        "result": collector._binding(
            payloads["run-v1/result.json"], str(output / "result.json")
        ),
        "flags": collector.FLAGS,
    }
    payloads["run-v1/WORK-COMPLETE.json"] = _json(work)
    dispatch = {
        "schema": "qwen-granite-input-normalization-diagnostic-dispatch/v1",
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
        "schema": "qwen-granite-input-normalization-diagnostic-monitor-launch/v1",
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
        "source_stat_identities": [
            record["stat_identity"] for record in calibration_records + records
        ],
        "checkpoint_stat_identities": [config["common_checkpoint_stat"]],
    }
    return (
        payloads,
        config,
        physical,
        selection,
        (ROOT.parent / "summarize_normalization.py").read_bytes(),
    )


def test_actual_producer_shape_replays_and_recomputes_summary() -> None:
    payloads, config, physical, selection, summary_raw = _fixture()
    collector._validate_payloads(payloads, config, physical, selection, summary_raw)


def test_saved_actual_retry_response_replays_without_tensor_access() -> None:
    raw_path = ROOT / "raw-capture-v1.stdout"
    config_path = ROOT / "protocol-gh200-v1.json"
    raw = raw_path.read_bytes()
    config_raw = config_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "fcc0d5feb5c787c773f17517cbb0c913a3834a7fc9a764176b2a55b82e1f7143"
    )
    assert hashlib.sha256(config_raw).hexdigest() == (
        "9f706b792b6d7dc897dbfaaf2a3831ac3ecafbd06b99f7017d90bcfb64bf40ee"
    )
    captured = json.loads(raw)
    assert captured["raw_capture_only"] is True
    assert captured["scientific_validation_pending"] is True
    collector.validate_collected(
        captured["metadata"], captured["physical"], config=json.loads(config_raw)
    )


def test_filesystem_free_cached_response_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads, config, partial, selection, summary_raw = _fixture()
    selection_raw = _json(selection)
    monkeypatch.setattr(
        collector, "SELECTION_SHA256", hashlib.sha256(selection_raw).hexdigest()
    )
    config["selection"] = collector._binding(selection_raw, "/trusted/selection.json")
    config["normalization_summary"] = collector._binding(
        summary_raw, "/trusted/summarize_normalization.py"
    )
    config_binding = {"path": "/remote/protocol.json", "bytes": 1, "sha256": "c" * 64}
    metadata = {
        "schema": "qwen-granite-input-normalization-diagnostic-collected-metadata/v1",
        "config": config_binding,
        "accepted_context": [
            collector._context_snapshot(
                "selection", selection_raw, config["selection"]
            ),
            collector._context_snapshot(
                "normalization_summary", summary_raw, config["normalization_summary"]
            ),
        ],
        "files": [
            collector._snapshot(name, raw) for name, raw in sorted(payloads.items())
        ],
        "metadata_files": 21,
        "tensor_files": 0,
        **collector.FLAGS,
    }
    physical = {
        "schema": "qwen-granite-input-normalization-diagnostic-physical-closure/v1",
        "verdict": "PASS_INPUT_NORMALIZATION_DIAGNOSTIC_PHYSICAL_CLOSURE",
        "config": config_binding,
        "selection": config["selection"],
        "normalization_summary": config["normalization_summary"],
        "source_stat_identities": partial["source_stat_identities"],
        "checkpoint_stat_identities": partial["checkpoint_stat_identities"],
        "historical_tensor_files_statted": 65,
        "historical_tensor_files_hashed": 0,
        "new_tensor_files_written": 0,
        "contains_tensors": False,
        "task_pids_absent": [101, 202],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        **collector.FLAGS,
    }
    collector.validate_collected(metadata, physical, config=config)


@pytest.mark.parametrize(
    "attack",
    [
        "case",
        "summary",
        "resource",
        "resource_rss",
        "resource_disk",
        "resource_peak",
        "artifact",
        "tensor",
        "intervention",
        "full_cache",
        "manifest_digest",
        "manifest_count",
        "manifest_order",
    ],
)
def test_hostile_metadata_is_rejected(attack: str) -> None:
    payloads, config, physical, selection, summary_raw = _fixture()
    changed = copy.deepcopy(payloads)
    if attack == "case":
        rows = collector._decode_jsonl(changed["run-v1/measurements.jsonl"], "rows")
        rows[0]["case_id"] = "rebound"
        changed["run-v1/measurements.jsonl"] = b"".join(_json(row) for row in rows)
    elif attack == "summary":
        value = dict(collector._decode_json(changed["run-v1/summary.json"], "summary"))
        value["normalization_recalibration_supported"] = not value[
            "normalization_recalibration_supported"
        ]
        changed["run-v1/summary.json"] = _json(value)
    elif attack == "resource":
        rows = collector._decode_jsonl(changed["run-v1/resources.jsonl"], "resources")
        rows[-1]["own_bytes"] = -1
        changed["run-v1/resources.jsonl"] = b"".join(_json(row) for row in rows)
    elif attack == "resource_rss":
        rows = collector._decode_jsonl(changed["run-v1/resources.jsonl"], "resources")
        rows[-1]["host_memory"]["process_rss_bytes"] = 1001
        changed["run-v1/resources.jsonl"] = b"".join(_json(row) for row in rows)
    elif attack == "resource_disk":
        rows = collector._decode_jsonl(changed["run-v1/resources.jsonl"], "resources")
        rows[-1]["free_disk_bytes"] = 0
        changed["run-v1/resources.jsonl"] = b"".join(_json(row) for row in rows)
    elif attack == "resource_peak":
        rows = collector._decode_jsonl(changed["run-v1/resources.jsonl"], "resources")
        rows[-1]["allocated_bytes"] = 2
        changed["run-v1/resources.jsonl"] = b"".join(_json(row) for row in rows)
    elif attack == "artifact":
        rows = collector._decode_jsonl(changed["run-v1/measurements.jsonl"], "rows")
        rows[0]["native"]["cached_trace"][0]["model_artifacts_sha256"] = "a" * 64
        changed["run-v1/measurements.jsonl"] = b"".join(_json(row) for row in rows)
    elif attack == "tensor":
        changed["run-v1/unexpected.pt"] = b"tensor"
    elif attack == "intervention":
        proof = dict(
            collector._decode_json(
                changed["run-v1/intervention-proof.json"], "intervention"
            )
        )
        proof["normalization_changes_extend_beyond_map_changed_layers"] = False
        changed["run-v1/intervention-proof.json"] = _json(proof)
    elif attack in {"manifest_digest", "manifest_count", "manifest_order"}:
        frozen = copy.deepcopy(
            collector._decode_json(changed["run-v1/adapter-frozen.json"], "frozen")
        )
        for manifest in frozen["before"].values():
            if attack == "manifest_digest":
                manifest["manifest_sha256"] = "0" * 64
            elif attack == "manifest_count":
                manifest["tensors"][0]["count"] += 1
                body = {
                    key: manifest[key] for key in ("tensor_count", "finite", "tensors")
                }
                manifest["manifest_sha256"] = hashlib.sha256(
                    json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
            else:
                manifest["tensors"][0], manifest["tensors"][1] = (
                    manifest["tensors"][1],
                    manifest["tensors"][0],
                )
                body = {
                    key: manifest[key] for key in ("tensor_count", "finite", "tensors")
                }
                manifest["manifest_sha256"] = hashlib.sha256(
                    json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
        changed["run-v1/adapter-frozen.json"] = _json(frozen)
    else:
        rows = collector._decode_jsonl(changed["run-v1/measurements.jsonl"], "rows")
        rows[0]["native"]["full_proof"]["cache_tokens_consumed"] = 1
        changed["run-v1/measurements.jsonl"] = b"".join(_json(row) for row in rows)
    with pytest.raises(collector.NormalizationCollectionError):
        collector._validate_payloads(changed, config, physical, selection, summary_raw)


def test_cached_response_binding_rejects_raw_mutation() -> None:
    raw = b'{"ok":true}\n'
    record = collector._snapshot("x.json", raw)
    record["raw_base64"] = base64.b64encode(b'{"ok":false}\n').decode()
    with pytest.raises(collector.NormalizationCollectionError, match="binding"):
        collector._unpack_records([record], "files")
