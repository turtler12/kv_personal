from __future__ import annotations

import base64
import copy
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
E = HERE.parent / "qwen-granite-direct-map-quality-v1" / "evaluation-v1"


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "collect_decomposition_under_test", HERE / "collect_decomposition.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, value: Any) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(raw)
    return raw


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(
        (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
        for row in rows
    )
    path.write_bytes(raw)
    return raw


def metric_rows() -> list[dict[str, Any]]:
    return [
        {
            "layer": layer,
            "component": component,
            "sse": 2.0,
            "sst": 4.0,
            "normalized_error": 0.5,
        }
        for layer in range(40)
        for component in ("key", "value")
    ]


def case_row(
    module: ModuleType,
    endpoint: str,
    expected: dict[str, Any],
    accepted_measurement: dict[str, Any],
    native_binding: dict[str, Any],
    pid: int,
) -> dict[str, Any]:
    case_id = expected["id"]
    native_evidence = accepted_measurement["arms"]["native_cached"]["evidence"]
    suffix_proof = native_evidence["suffix_proof"]
    prefix_proof = native_evidence["prefix_proof"]
    prefix = prefix_proof["consumed_input_ids"]

    def trace(purpose: str, native_prefix: bool) -> list[dict[str, Any]]:
        return [
            {
                "cache_present": not native_prefix,
                "cache_seq_length": 0 if native_prefix else len(prefix),
                "generated_native_prefix": native_prefix,
                "input_ids_sha256": (
                    prefix_proof["input_ids_sha256"]
                    if native_prefix
                    else suffix_proof["input_ids_sha256"]
                ),
                "input_tokens": len(prefix) if native_prefix else 64,
                "model_artifacts_sha256": module.TARGET_MODEL_ARTIFACTS_SHA256,
                "model_id": "granite",
                "prefix_tokens_forwarded": len(prefix) if native_prefix else 0,
                "process_id": pid,
                "purpose": purpose,
                "used_native_prefix": native_prefix,
            }
        ]

    return {
        "case_id": case_id,
        "article_sha256": expected["article_sha256"],
        "endpoint": endpoint,
        "prefix_tokens": len(prefix),
        "metric_rows": metric_rows(),
        "native": {
            "prefix_trace": trace("native_prefix", True),
            "prefix_proof": prefix_proof,
            "suffix_trace": trace("native_cached", False),
            "suffix_proof": suffix_proof,
            "parity": {
                "kl": 0.0,
                "nll_delta": 0.0,
                "argmax_matches": 64,
                "passed": True,
            },
            "frozen_reference": native_binding,
        },
        "mapped_correct_source": {
            "source_case_id": case_id,
            "suffix_trace": trace("mapped_correct_source", False),
            "suffix_proof": suffix_proof,
        },
        "physical_source_zero": {
            "source_case_id": case_id,
            "control_proof": {
                "control": "physical_pre_adapter_source_zero",
                "method": "zeros_like_float32",
                "shape": [
                    36,
                    expected["render_checks"]["qwen3"]["prefix_tokens"],
                    2048,
                ],
                "dtype": "float32",
                "nonzero_values": 0,
                "applied_before_adapter": True,
                "input_mutated": False,
            },
            "suffix_trace": trace("physical_source_zero", False),
            "suffix_proof": suffix_proof,
        },
        "wrong_source_rerun": False,
        "seeded_control_rerun": False,
        "efficacy_metrics_computed": False,
        **module.FLAGS,
    }


def make_fixture(tmp_path: Path, module: ModuleType) -> tuple[Path, dict[str, Any]]:
    attempt = tmp_path / "attempt-v1"
    run = attempt / "run-v1"
    decomposition = run / "decomposition"
    decomposition.mkdir(parents=True)
    config_path = tmp_path / "protocol.json"
    lock = tmp_path / "lock"
    lock.touch()
    lock_stat = lock.stat()
    bound = {"path": "/metadata/item.json", "bytes": 1, "sha256": "a" * 64}
    accepted_config_raw = (E / "protocol-gh200-v1.json").read_bytes()
    accepted_data_raw = (E / "upload-v1/data.json").read_bytes()
    accepted_physical_raw = (E / "evaluation-physical-closure-v1.json").read_bytes()
    endpoint_metadata_raw = {
        module.ENDPOINTS[0]: (
            E / "upload-v1/pure-kl-control-metadata.json"
        ).read_bytes(),
        module.ENDPOINTS[1]: (E / "upload-v1/direct-map-metadata.json").read_bytes(),
    }
    accepted_config = json.loads(accepted_config_raw)
    accepted_data = json.loads(accepted_data_raw)
    accepted_physical = json.loads(accepted_physical_raw)
    endpoint_metadata = {
        endpoint: json.loads(raw) for endpoint, raw in endpoint_metadata_raw.items()
    }
    accepted_config_binding = module._binding(
        accepted_config_raw, str(E / "protocol-gh200-v1.json")
    )
    accepted_physical_binding = module._binding(
        accepted_physical_raw, str(E / "evaluation-physical-closure-v1.json")
    )
    config = {
        "schema": "qwen-granite-cache-error-decomposition-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "timeout_seconds": 600,
        "inner_timeout_seconds": 480,
        "flags": module.FLAGS,
        "reference_evaluation_driver": bound,
        "accepted_evaluation": {
            "config": accepted_config_binding,
            "acceptance": bound,
            "physical_closure": accepted_physical_binding,
            "comparison": bound,
            "comparison_review": bound,
        },
        "proposal": bound,
        "proposal_review": bound,
        "resource_projection": bound,
        "resource_projection_review": bound,
        "code": {
            "driver": bound,
            "launcher": {**bound, "path": module.REMOTE_LAUNCHER},
            "collector": bound,
            "metrics": bound,
        },
        "output_root": str(attempt),
        "cuda": {
            "gpu_uuid": "GPU-test",
            "external_owner_baseline": [],
            "allocator_limit_bytes": 1_000_000,
            "process_ceiling_bytes": 1_000_000,
            "process_rss_ceiling_bytes": 1_000_000,
            "minimum_free_bytes": 500,
            "minimum_host_available_bytes": 500,
            "disk_reserve_bytes": 500,
        },
        "lock": {
            "path": str(lock),
            "device": lock_stat.st_dev,
            "inode": lock_stat.st_ino,
        },
    }
    config_raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    config_path.write_bytes(config_raw)
    config_sha = module.hashlib.sha256(config_raw).hexdigest()
    config_binding = module._binding(config_raw, str(config_path))
    pid, monitor_pid = 4242, 4343
    started, completed = 10.0, 20.0
    write_json(
        attempt / "dispatch.json",
        {
            "schema": "qwen-granite-cache-error-decomposition-dispatch/v1",
            "monitor_pid": monitor_pid,
            "unix": 8.0,
            "config_sha256": config_sha,
            "output": str(run),
            **module.FLAGS,
        },
    )
    write_json(
        attempt / "monitor-launch.json",
        {
            "schema": "qwen-granite-cache-error-decomposition-monitor-launch/v1",
            "monitor_pid": monitor_pid,
            "unix": 8.0,
            "config_sha256": config_sha,
            "output": str(run),
            "arguments": [
                module.RUNTIME_PYTHON,
                module.REMOTE_LAUNCHER,
                "--config",
                str(config_path),
                "--config-sha256",
                config_sha,
                "--monitor",
            ],
            **module.FLAGS,
        },
    )
    launch = {
        "pid": pid,
        "monitor_pid": monitor_pid,
        "started_unix": 9.0,
        "timeout_seconds": 600,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **module.FLAGS,
    }
    write_json(attempt / "launch.json", launch)
    write_json(
        attempt / "exit.json",
        {
            **launch,
            "finished_unix": 21.0,
            "returncode": 0,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
            "child_reaped": True,
        },
    )
    (attempt / "monitor.log").write_bytes(b"")
    (attempt / "run.log").write_bytes(b"completed\n")
    write_json(
        run / "RUN.json",
        {
            "schema": "qwen-granite-cache-error-decomposition-run/v1",
            "pid": pid,
            "started_unix": started,
            "config_sha256": config_sha,
            "worker_id": "gh200",
        },
    )
    admission = {
        "schema": "qwen-granite-cache-error-decomposition-admission/v1",
        "gpu": {"uuid": "GPU-test", "free_bytes": 900, "total_bytes": 1000},
        "host_memory": {"available_bytes": 900, "process_rss_bytes": 100},
        "processes": [],
        "own_bytes": 0,
        "free_disk_bytes": 1000,
        "unix": 10.1,
    }
    write_json(run / "admission.json", admission)
    write_json(
        run / "runtime-controls.json",
        {
            "schema": "qwen-granite-cache-error-decomposition-runtime-controls/v1",
            "seed": 2026100222,
            "deterministic_algorithms": True,
            "cuda_visible_devices": "GPU-test",
            "cublas_workspace_config": ":4096:8",
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **module.FLAGS,
        },
    )
    resources = []
    for index, stage in enumerate(module.EXPECTED_RESOURCE_STAGES):
        resources.append(
            {
                "stage": stage,
                "processes": [{"pid": pid, "used_bytes": 100}],
                "own_bytes": 100,
                "gpu": {"uuid": "GPU-test", "free_bytes": 900, "total_bytes": 1000},
                "host_memory": {"available_bytes": 900, "process_rss_bytes": 100},
                "free_disk_bytes": 1000,
                "unix": 10.2 + index / 100,
                "allocated_bytes": 100,
                "reserved_bytes": 100,
                "peak_allocated_bytes": 100,
                "peak_reserved_bytes": 100,
            }
        )
    resources_raw = write_jsonl(run / "resources.jsonl", resources)
    model_raw = write_json(run / "model-before.json", {"model": "unchanged"})
    write_json(run / "model-after.json", {"model": "unchanged"})
    case_raw: dict[str, bytes] = {}
    adapter_proof_raw: dict[str, bytes] = {}
    all_rows = []
    accepted_measurements = {
        row["case_id"]: row
        for row in (
            json.loads(line)
            for line in (
                E
                / "retrieved-evaluation-v1/run-v1/evaluation/pure_kl_control_endpoint_03456-measurements.jsonl"
            )
            .read_text()
            .splitlines()
        )
    }
    for endpoint in module.ENDPOINTS:
        current = [
            case_row(
                module,
                endpoint,
                case,
                accepted_measurements[case["id"]],
                accepted_physical["native_reference_bindings"][index],
                pid,
            )
            for index, case in enumerate(accepted_data["validation_cases"])
        ]
        all_rows.extend(current)
        case_raw[endpoint] = write_jsonl(
            decomposition / f"{endpoint}-cases.jsonl", current
        )
        adapter_proof_raw[endpoint] = write_json(
            decomposition / f"{endpoint}-adapter-frozen.json",
            {
                "schema": "qwen-granite-cache-error-decomposition-adapter-frozen/v1",
                "endpoint": endpoint,
                "before": endpoint_metadata[endpoint]["adapter_manifest"],
                "after": endpoint_metadata[endpoint]["adapter_manifest"],
                "unchanged": True,
                **module.FLAGS,
            },
        )
    metric_sizes = [
        len(json.dumps(metric, sort_keys=True, separators=(",", ":")).encode())
        for row in all_rows
        for metric in row["metric_rows"]
    ]
    summary = {
        "schema": "qwen-granite-cache-error-decomposition-summary/v1",
        "candidate_order": list(module.ENDPOINTS),
        "cases": 64,
        "metric_rows": 10240,
        "buckets": {
            bucket: [
                {
                    "layer": layer,
                    "component": component,
                    "endpoints": {
                        endpoint: {
                            "mean_normalized_error": 0.5,
                            "pooled_sse_over_sst": 0.5,
                            "sum_sse": 64.0,
                            "sum_sst": 128.0,
                        }
                        for endpoint in module.ENDPOINTS
                    },
                    "mean_direct_minus_control": 0.0,
                    "strict_direct_improvements": 0,
                    "paired_cases": 32,
                }
                for layer in range(40)
                for component in ("key", "value")
            ]
            for bucket in ("approximately-256", "approximately-512")
        },
        "ranking_performed": False,
        "quality_claim_allowed": False,
        "serialization_proof": {
            "metric_rows": 10240,
            "metric_row_bytes_maximum": max(metric_sizes),
            "metric_bytes_total": sum(metric_sizes),
            "metric_row_projected_bytes_maximum": 1024,
            "metadata_bytes_maximum": 10485760,
            "within_projection": True,
        },
    }
    summary_raw = write_json(decomposition / "summary.json", summary)
    stat_payloads = {}
    for kind, rows, filename in (
        (
            "source",
            accepted_physical["source_stat_identities"],
            "source-identities.json",
        ),
        (
            "checkpoint",
            accepted_physical["checkpoint_stat_identities"],
            "checkpoint-identities.json",
        ),
        (
            "native-reference",
            accepted_physical["native_reference_stat_identities"],
            "native_reference-identities.json",
        ),
    ):
        stat_payloads[kind] = {
            "schema": f"qwen-granite-cache-error-decomposition-{kind}-stat-identities/v1",
            "before": rows,
            "after": rows,
            "unchanged": True,
            **module.FLAGS,
        }
        write_json(run / filename, stat_payloads[kind])
    cleanup_raw = write_json(
        run / "cleanup.json",
        {"strict_zero": True, "allocated_bytes": 0, "reserved_bytes": 0},
    )

    def remote_binding(raw: bytes, relative: str) -> dict[str, Any]:
        return module._binding(raw, str(attempt / "run-v1" / relative))

    result = {
        "schema": "qwen-granite-cache-error-decomposition-result/v1",
        "candidate_order": list(module.ENDPOINTS),
        "cases": 64,
        "case_executions": 128,
        "wrong_source_controls_inherited": True,
        "seeded_controls_inherited": True,
        "new_efficacy_comparison_performed": False,
        "tensor_outputs_persisted": 0,
        "strict_zero": True,
        "config_sha256": config_sha,
        "summary": remote_binding(summary_raw, "decomposition/summary.json"),
        "case_files": {
            endpoint: remote_binding(
                case_raw[endpoint], f"decomposition/{endpoint}-cases.jsonl"
            )
            for endpoint in module.ENDPOINTS
        },
        "resources": remote_binding(resources_raw, "resources.jsonl"),
        "model_before": remote_binding(model_raw, "model-before.json"),
        "model_after": remote_binding(model_raw, "model-after.json"),
        "adapter_freeze_proofs": {
            endpoint: remote_binding(
                adapter_proof_raw[endpoint],
                f"decomposition/{endpoint}-adapter-frozen.json",
            )
            for endpoint in module.ENDPOINTS
        },
        "adapters_frozen": True,
        "cleanup": remote_binding(cleanup_raw, "cleanup.json"),
        "historical_tensor_files_hashed": 0,
        "new_tensor_files_written": 0,
        "elapsed_seconds": 9.0,
        **module.FLAGS,
    }
    result_raw = write_json(run / "result.json", result)
    write_json(
        run / "WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-cache-error-decomposition-work-complete/v1",
            "pid": pid,
            "completed_unix": completed,
            "config_sha256": config_sha,
            "result": remote_binding(result_raw, "result.json"),
            "flags": module.FLAGS,
        },
    )
    context = {
        "config": config,
        "config_raw": config_raw,
        "config_path": config_path,
        "config_binding": config_binding,
        "resource_projection": {
            "schema": "qwen-granite-cache-error-decomposition-resource-projection/v1",
            "metric_row_projected_bytes_maximum": 1024,
            "metadata_bytes_maximum": 10485760,
        },
        "stat_payloads": stat_payloads,
        "accepted_evaluation_config_raw": accepted_config_raw,
        "accepted_evaluation_config": accepted_config,
        "accepted_data_raw": accepted_data_raw,
        "accepted_data_binding": accepted_config["data"],
        "accepted_physical_raw": accepted_physical_raw,
        **{
            f"{endpoint}_metadata_raw": endpoint_metadata_raw[endpoint]
            for endpoint in module.ENDPOINTS
        },
    }
    return attempt, context


def test_collect_and_filesystem_free_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load()
    attempt, context = make_fixture(tmp_path, module)
    monkeypatch.setattr(
        module,
        "_remote_closure",
        lambda _config, _payloads: {
            "task_pids_absent": [4242, 4343],
            "original_lock_released": True,
            "external_owner_baseline_preserved": True,
        },
    )
    monkeypatch.setattr(module, "_current_stat", lambda row: dict(row))

    metadata, physical = module.collect(attempt, context)
    module.validate_collected(metadata, physical, config=context["config"])

    assert metadata["metadata_files"] == 23
    assert physical["historical_tensor_files_statted"] == 131
    assert physical["historical_tensor_files_hashed"] == 0
    assert physical["new_tensor_files_written"] == 0


def test_replay_rejects_metric_tamper_and_weakened_physical_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load()
    attempt, context = make_fixture(tmp_path, module)
    monkeypatch.setattr(
        module,
        "_remote_closure",
        lambda *_: {
            "task_pids_absent": [4242, 4343],
            "original_lock_released": True,
            "external_owner_baseline_preserved": True,
        },
    )
    monkeypatch.setattr(module, "_current_stat", lambda row: dict(row))
    metadata, physical = module.collect(attempt, context)

    hostile = copy.deepcopy(metadata)
    record = next(
        row
        for row in hostile["files"]
        if row["name"].endswith(f"{module.ENDPOINTS[0]}-cases.jsonl")
    )
    decoded = base64.b64decode(record["raw_base64"])
    lines = decoded.splitlines()
    first = json.loads(lines[0])
    first["metric_rows"][0]["sse"] = "2.0"
    lines[0] = json.dumps(first, sort_keys=True, separators=(",", ":")).encode()
    raw = b"\n".join(lines) + b"\n"
    record["raw_base64"] = base64.b64encode(raw).decode()
    record["binding"] = module._binding(raw, record["name"])
    with pytest.raises(module.DecompositionCollectionError):
        module.validate_collected(hostile, physical, config=context["config"])

    weakened = {**physical, "historical_tensor_files_hashed": 1}
    with pytest.raises(module.DecompositionCollectionError):
        module.validate_collected(metadata, weakened, config=context["config"])


def test_collect_rejects_unexpected_file_before_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load()
    attempt, context = make_fixture(tmp_path, module)
    (attempt / "run-v1" / "unexpected.pt").write_bytes(b"tensor")
    monkeypatch.setattr(module, "_remote_closure", lambda *_: {})
    with pytest.raises(module.DecompositionCollectionError, match="inventory"):
        module.collect(attempt, context)


@pytest.mark.parametrize(
    "failure",
    [
        "unreaped",
        "negative_resource",
        "target_prefix",
        "proof_rebind",
        "case_rebind",
        "zero_shape",
        "model_artifact",
        "parity_limit",
    ],
)
def test_collect_rejects_hostile_lifecycle_resource_and_trace_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    module = load()
    attempt, context = make_fixture(tmp_path, module)
    monkeypatch.setattr(
        module,
        "_remote_closure",
        lambda *_: {
            "task_pids_absent": [4242, 4343],
            "original_lock_released": True,
            "external_owner_baseline_preserved": True,
        },
    )
    monkeypatch.setattr(module, "_current_stat", lambda row: dict(row))
    if failure == "unreaped":
        path = attempt / "exit.json"
        value = json.loads(path.read_text())
        value["child_reaped"] = False
        write_json(path, value)
    elif failure == "negative_resource":
        path = attempt / "run-v1/resources.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[7]["own_bytes"] = -1
        rows[7]["processes"][0]["used_bytes"] = -1
        write_jsonl(path, rows)
    else:
        path = attempt / "run-v1/decomposition" / f"{module.ENDPOINTS[0]}-cases.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if failure == "target_prefix":
            rows[0]["mapped_correct_source"]["suffix_trace"][0][
                "prefix_tokens_forwarded"
            ] = 1
        elif failure == "proof_rebind":
            proof = rows[0]["native"]["suffix_proof"]
            proof["consumed_input_ids"][0] += 1
            proof["input_ids_sha256"] = module._id_digest([proof["consumed_input_ids"]])
            for arm in ("native", "mapped_correct_source", "physical_source_zero"):
                rows[0][arm]["suffix_proof"] = proof
                rows[0][arm]["suffix_trace"][0]["input_ids_sha256"] = proof[
                    "input_ids_sha256"
                ]
        elif failure == "case_rebind":
            rows[0], rows[1] = rows[1], rows[0]
        elif failure == "model_artifact":
            rows[0]["native"]["prefix_trace"][0]["model_artifacts_sha256"] = "c" * 64
        elif failure == "parity_limit":
            rows[0]["native"]["parity"]["kl"] = 1.0
            rows[0]["native"]["parity"]["nll_delta"] = 1.0
        else:
            rows[0]["physical_source_zero"]["control_proof"]["shape"][1] += 1
        hostile_raw = write_jsonl(path, rows)
        result_path = attempt / "run-v1/result.json"
        result = json.loads(result_path.read_text())
        result["case_files"][module.ENDPOINTS[0]] = module._binding(
            hostile_raw, str(path)
        )
        result_raw = write_json(result_path, result)
        work_path = attempt / "run-v1/WORK-COMPLETE.json"
        work = json.loads(work_path.read_text())
        work["result"] = module._binding(result_raw, str(result_path))
        write_json(work_path, work)
    with pytest.raises(module.DecompositionCollectionError):
        module.collect(attempt, context)


@pytest.mark.parametrize("failure", ["summary_rebind", "adapter_rebind"])
def test_collect_rejects_coherent_derived_evidence_rebind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    module = load()
    attempt, context = make_fixture(tmp_path, module)
    monkeypatch.setattr(
        module,
        "_remote_closure",
        lambda *_: {
            "task_pids_absent": [4242, 4343],
            "original_lock_released": True,
            "external_owner_baseline_preserved": True,
        },
    )
    monkeypatch.setattr(module, "_current_stat", lambda row: dict(row))
    result_path = attempt / "run-v1/result.json"
    result = json.loads(result_path.read_text())
    if failure == "summary_rebind":
        path = attempt / "run-v1/decomposition/summary.json"
        value = json.loads(path.read_text())
        aggregate = value["buckets"]["approximately-256"][0]["endpoints"][
            module.ENDPOINTS[0]
        ]
        aggregate["sum_sse"] = 65.0
        aggregate["pooled_sse_over_sst"] = 65.0 / aggregate["sum_sst"]
        raw = write_json(path, value)
        result["summary"] = module._binding(raw, str(path))
    else:
        endpoint = module.ENDPOINTS[0]
        path = attempt / "run-v1/decomposition" / f"{endpoint}-adapter-frozen.json"
        value = json.loads(path.read_text())
        value["before"] = value["after"] = {
            "finite": True,
            "manifest_sha256": "d" * 64,
            "tensor_count": 0,
            "tensors": [],
        }
        raw = write_json(path, value)
        result["adapter_freeze_proofs"][endpoint] = module._binding(raw, str(path))
    result_raw = write_json(result_path, result)
    work_path = attempt / "run-v1/WORK-COMPLETE.json"
    work = json.loads(work_path.read_text())
    work["result"] = module._binding(result_raw, str(result_path))
    write_json(work_path, work)
    with pytest.raises(module.DecompositionCollectionError):
        module.collect(attempt, context)
