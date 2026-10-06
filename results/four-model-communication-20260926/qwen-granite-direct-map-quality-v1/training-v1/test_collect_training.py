from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]


def load() -> Any:
    path = HERE / "collect_training.py"
    spec = importlib.util.spec_from_file_location("direct_map_collector_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_path(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def dump(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def bind(subject: Any, path: Path, raw: bytes) -> dict[str, Any]:
    return subject.raw_binding(path, raw)


def resource(subject: Any, stage: str, pid: int, unix: float) -> dict[str, Any]:
    return {
        "stage": stage,
        "gpu": {
            "uuid": subject.CUDA["gpu_uuid"],
            "free_bytes": 60 << 30,
            "total_bytes": 80 << 30,
        },
        "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 1 << 30},
        "processes": [{"pid": pid, "used_bytes": 1 << 30}],
        "own_bytes": 1 << 30,
        "free_disk_bytes": 40 << 30,
        "unix": unix,
        "allocated_bytes": 1,
        "reserved_bytes": 2,
        "peak_allocated_bytes": 2,
        "peak_reserved_bytes": 2,
    }


def update(subject: Any, scheduled: dict[str, Any]) -> dict[str, Any]:
    prefix = [101, 102]
    targets = list(range(200, 264))
    suffix = [199, *targets[:-1]]

    def evidence(*, cached: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        consumed = suffix if cached else [*prefix, *suffix]
        digest = subject.canonical([consumed])
        event = {
            "model_id": "granite",
            "model_artifacts_sha256": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a",
            "process_id": 1234,
            "purpose": f"cache_supervision_pure_kl_control_{'mapped' if cached else 'teacher'}",
            "cache_present": cached,
            "input_tokens": len(consumed),
            "input_ids_sha256": digest,
            "prefix_tokens_forwarded": 0 if cached else len(prefix),
            "used_native_prefix": not cached,
            "generated_native_prefix": not cached,
            "cache_seq_length": len(prefix) if cached else 0,
        }
        proof = {
            "execution_kind": "cached_suffix" if cached else "native_full",
            "input_tokens": len(consumed),
            "input_ids_sha256": digest,
            "prefix_tokens": len(prefix),
            "cache_tokens_consumed": len(prefix) if cached else 0,
            "scored_tokens": 64,
            "target_ids": targets,
            "target_ids_sha256": subject.canonical([targets]),
            "consumed_input_ids": consumed,
        }
        return event, proof

    teacher, teacher_proof = evidence(cached=False)
    mapped, mapped_proof = evidence(cached=True)
    return {
        "step": scheduled["step"],
        "epoch": scheduled["epoch"],
        "case_id": scheduled["case_id"],
        "objective": dict(subject.OBJECTIVE),
        "objective_arm": "pure_kl_control",
        "mapping": subject.ARM,
        "mapping_sha256": subject.MAP_SHA256,
        "ce": 0.0,
        "kl_native_to_mapped": 0.25,
        "normalized_prefix_cache_mse": 3.0,
        "cache_supervision_contribution": 0.0,
        "objective_arithmetic_raw_equal": True,
        "loss": 0.25,
        "pre_clip_grad_norm": 2.0,
        "clip_norm": 1.0,
        "clip_applied": True,
        "clip_scale": min(1.0, 1.0 / (2.0 + 1e-6)),
        "input_cache_gradient_norm": 1.0,
        "input_cache_gradient_tensors": 1,
        "scored_tokens": 64,
        "target_ids_sha256": subject.canonical(targets),
        "teacher_forward_trace": [teacher],
        "teacher_full_prefix_proof": teacher_proof,
        "mapped_forward_trace": [mapped],
        "mapped_suffix_only_proof": mapped_proof,
        "teacher_forward_calls": 1,
        "mapped_forward_calls": 1,
        "source_mappings": 1,
        "optimizer_updates": 1,
        "source_frozen": True,
        "recipient_frozen": True,
        "arm": subject.ARM,
        "gradients": {
            "parameters": len(subject.PARAMETERS),
            "rows": [
                {"name": name, "shape": shape, "norm": 1.0, "finite": True}
                for name, shape in subject.PARAMETERS
            ],
            "all_finite": True,
        },
        "phase_update": scheduled["step"],
        "prior_updates": subject.PRIOR_UPDATES,
        "cumulative_update": subject.PRIOR_UPDATES + scheduled["step"],
        **subject.FLAGS,
    }


def optimizer(subject: Any, step: int) -> dict[str, Any]:
    return {
        "schema": "qwen-granite-cache-supervision-paired-training-optimizer-state/v1",
        "parameters": len(subject.PARAMETERS),
        "expected_step": step,
        "rows": [
            {"name": name, "shape": shape, "step": float(step)}
            for name, shape in subject.PARAMETERS
        ],
        "group": {
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "betas": [0.9, 0.999],
        },
        **subject.FLAGS,
    }


def manifest(subject: Any) -> dict[str, Any]:
    tensors = [
        {
            "name": name,
            "shape": shape,
            "count": __import__("math").prod(shape),
            "dtype": "torch.float32",
            "device": "cuda",
            "native_sha256": "b" * 64,
            "finite": True,
        }
        for name, shape in subject.FLOAT_STATE
    ]
    body = {"tensor_count": len(tensors), "finite": True, "tensors": tensors}
    return {**body, "manifest_sha256": subject.canonical(body)}


def fixture(
    subject: Any, tmp_path: Path
) -> tuple[Path, dict[str, str], bytes, dict[str, bytes]]:
    remote = tmp_path / "remote"
    code, attempt, run = (
        remote / "code-v1",
        remote / "attempt-v1",
        remote / "attempt-v1/run-v1",
    )
    arm_dir = run / subject.ARM
    arm_dir.mkdir(parents=True)
    code.mkdir(parents=True)
    historical = tmp_path / "historical"
    historical.mkdir()
    start = historical / "start.pt"
    seeded = historical / "seed.pt"
    control = historical / "control.pt"
    for path, raw in ((start, b"start"), (seeded, b"seed"), (control, b"control")):
        path.write_bytes(raw)
    endpoint_path = arm_dir / f"{subject.ENDPOINT_STEM}.pt"
    endpoint_path.write_bytes(b"new endpoint")
    endpoint_binding = bind(subject, endpoint_path, endpoint_path.read_bytes())
    accepted_data_path = (
        CAMPAIGN / "qwen-granite-cache-supervision-v1/training-v1/upload-v1/data.json"
    )
    accepted_data = json.loads(accepted_data_path.read_bytes())
    schedule = accepted_data["training_order"]
    assert subject.canonical(schedule) == subject.SCHEDULE_SHA256
    source_records = []
    for index in range(960):
        path = historical / f"source-{index:04d}.bin"
        path.write_bytes(bytes([index % 251]))
        source_records.append(
            {
                "case_id": schedule[index]["case_id"],
                "file": {"path": str(path)},
                "stat_identity": subject.stat_identity(path),
            }
        )
    source_manifest = dump({"records": source_records})
    proof_target = {
        "prefix_ids": {"count": 2, "sha256": subject.canonical([101, 102])},
        "target_ids": {"count": 64, "sha256": subject.canonical(list(range(200, 264)))},
        "continuation_ids": {
            "count": 65,
            "sha256": subject.canonical([199, *range(200, 264)]),
        },
    }
    data = dump(
        {
            "training_order": schedule,
            "training_cases": [
                {"id": row["case_id"], "render_checks": {"granite": proof_target}}
                for row in schedule
            ],
        }
    )
    target = dump({"manifest": "accepted-target"})
    staged = {
        "data": data,
        "training_source_manifest": source_manifest,
        "accepted_target_model_manifest": target,
    }
    external_paths = {
        "data": historical / "accepted-data.json",
        "training_source_manifest": historical / "accepted-source-manifest.json",
        "accepted_target_model_manifest": historical / "accepted-target.json",
    }
    for key, path in external_paths.items():
        path.write_bytes(staged[key])
    config = {
        "schema": "qwen-granite-direct-map-quality-training-config/v1",
        "timeout_seconds": 1200,
        "inner_timeout_seconds": 1080,
        "output_root": str(remote / "attempt-v1"),
        "training": {
            "arm": subject.ARM,
            "updates": 960,
            "mapping_sha256": subject.MAP_SHA256,
            "objective": "pure_kl",
            "fresh_optimizer": True,
            "optimizer_state_resumed": False,
        },
        "data": bind(subject, external_paths["data"], data),
        "training_source_manifest": bind(
            subject,
            external_paths["training_source_manifest"],
            source_manifest,
        ),
        "accepted_target_model_manifest": bind(
            subject,
            external_paths["accepted_target_model_manifest"],
            target,
        ),
        "starting_checkpoint": {
            "path": str(start),
            "bytes": start.stat().st_size,
            "sha256": "1" * 64,
        },
        "starting_checkpoint_stat": subject.stat_identity(start),
        "seeded_control_checkpoint": {
            "path": str(seeded),
            "bytes": seeded.stat().st_size,
            "sha256": "2" * 64,
        },
        "historical_control": {
            "checkpoint": {
                "path": str(control),
                "bytes": control.stat().st_size,
                "sha256": "3" * 64,
            },
            "stat": subject.stat_identity(control),
        },
        "lock": {"path": str(tmp_path / "lock"), "device": 0, "inode": 0},
        "code": {},
        "helpers": {},
        "flags": dict(subject.FLAGS),
    }
    (tmp_path / "lock").write_text("lock")
    lock_stat = (tmp_path / "lock").stat()
    config["lock"].update(device=lock_stat.st_dev, inode=lock_stat.st_ino)
    payloads = {
        name: (
            (HERE / "collect_training.py").read_bytes()
            if name == "collect_training.py"
            else (f"# payload {name}\n").encode()
        )
        for name in subject.EXPECTED_PAYLOAD_NAMES
        if name != "protocol-gh200-v1.json"
    }
    for name, raw in payloads.items():
        (code / name).write_bytes(raw)
    config["code"] = {
        "driver": bind(
            subject, code / "training_phase.py", payloads["training_phase.py"]
        ),
        "launcher": bind(
            subject, code / "bounded_launcher.py", payloads["bounded_launcher.py"]
        ),
    }
    config["helpers"] = {
        name.removeprefix("helper-").removesuffix(".py"): bind(
            subject, code / name, raw
        )
        for name, raw in payloads.items()
        if name.startswith("helper-")
    }
    config["helpers"].update(
        {
            name.removesuffix(".py"): bind(subject, code / name, payloads[name])
            for name in ("direct_map_initialization.py", "train_one_arm.py")
        }
    )
    config_raw = dump(config)
    (code / "protocol-gh200-v1.json").write_bytes(config_raw)
    installed = {
        name: hashlib.sha256(raw).hexdigest() for name, raw in payloads.items()
    }
    installed["protocol-gh200-v1.json"] = hashlib.sha256(config_raw).hexdigest()
    pid, monitor_pid = 99_999_991, 99_999_992
    base: dict[str, bytes] = {
        "dispatch.json": dump(
            {
                "schema": "qwen-granite-direct-map-quality-training-dispatch/v1",
                "monitor_pid": monitor_pid,
                "unix": 1.0,
                "config_sha256": installed["protocol-gh200-v1.json"],
                "output": str(run),
                **subject.FLAGS,
            }
        ),
        "monitor-launch.json": dump(
            {
                "schema": "qwen-granite-direct-map-quality-training-monitor-launch/v1",
                "monitor_pid": monitor_pid,
                "unix": 1.0,
                "config_sha256": installed["protocol-gh200-v1.json"],
                "output": str(run),
                "arguments": [],
                **subject.FLAGS,
            }
        ),
        "monitor.log": b"monitor\n",
        "launch.json": dump(
            {
                "pid": pid,
                "monitor_pid": monitor_pid,
                "started_unix": 2.0,
                "timeout_seconds": 1200,
                "config_sha256": installed["protocol-gh200-v1.json"],
                "cublas_workspace_config": ":4096:8",
                **subject.FLAGS,
            }
        ),
        "run.log": b"run\n",
        "exit.json": dump(
            {
                "pid": pid,
                "monitor_pid": monitor_pid,
                "started_unix": 2.0,
                "timeout_seconds": 1200,
                "config_sha256": installed["protocol-gh200-v1.json"],
                "cublas_workspace_config": ":4096:8",
                "finished_unix": 5.0,
                "returncode": 0,
                "timed_out": False,
                "signals_received": [],
                "signals_sent": [],
                "child_reaped": True,
                **subject.FLAGS,
            }
        ),
        "run-v1/RUN.json": dump(
            {
                "schema": "qwen-granite-direct-map-quality-training-run/v1",
                "pid": pid,
                "started_unix": 3.0,
                "config_sha256": installed["protocol-gh200-v1.json"],
                "worker_id": "gh200",
                "arm": subject.ARM,
                **subject.FLAGS,
            }
        ),
        "run-v1/admission.json": dump(
            {
                "schema": "qwen-granite-direct-map-quality-training-admission/v1",
                "gpu": {
                    "uuid": subject.CUDA["gpu_uuid"],
                    "free_bytes": 60 << 30,
                    "total_bytes": 80 << 30,
                },
                "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 0},
                "processes": [],
                "own_bytes": 0,
                "free_disk_bytes": 40 << 30,
                "unix": 2.5,
                **subject.FLAGS,
            }
        ),
        "run-v1/runtime-controls.json": dump(
            {
                "schema": "qwen-granite-direct-map-quality-training-runtime-controls/v1",
                "seed": 2026100222,
                "arm": subject.ARM,
                "cuda_visible_devices": subject.CUDA["gpu_uuid"],
                "cublas_workspace_config": ":4096:8",
                "deterministic_algorithms": True,
                "matmul_allow_tf32": False,
                "cudnn_allow_tf32": False,
                "allocator_limit_bytes": 44 << 30,
                **subject.FLAGS,
            }
        ),
    }
    stages = [
        f"{subject.ARM}-target-model-loaded",
        *[f"{subject.ARM}-update-{i}" for i in range(1, 961)],
        "completed",
    ]
    base["run-v1/resources.jsonl"] = b"".join(
        dump(resource(subject, stage, pid, 3.0 + i / 2000))
        for i, stage in enumerate(stages)
    )
    prefix = f"run-v1/{subject.ARM}"
    base[f"{prefix}/updates.jsonl"] = b"".join(
        dump(update(subject, row)) for row in schedule
    )
    base[f"{prefix}/optimizer-state-after-first-update.json"] = dump(
        optimizer(subject, 1)
    )
    base[f"{prefix}/optimizer-state-final.json"] = dump(optimizer(subject, 960))
    adapter_manifest = manifest(subject)
    initialization = {
        "schema": "qwen-granite-direct-map-initialization-proof/v1",
        "strict_common_state_loaded": True,
        "override_stage": "cpu-before-device-optimizer-forward",
        "changed_state_entries": ["selected"],
        "unchanged_state_entry_count": 13,
        "unchanged_parameter_count": 9,
        "unchanged_buffer_count": 4,
        "unchanged_state_manifest_sha256": "4" * 64,
        "selected": {
            "kind": "buffer",
            "shape": [40],
            "dtype": "torch.int64",
            "device": "cpu",
            "source0_anchor": True,
            "before_sha256": "5" * 64,
            "after_sha256": "6" * 64,
            "canonical_map_sha256": subject.MAP_SHA256,
        },
    }
    rng = {
        "schema": "qwen-granite-direct-map-rng-reset-proof/v1",
        "seed": 2026100222,
        "lifecycle_boundary": "before-runtime-and-adapter-construction",
        "cpu": {"before_sha256": "7" * 64, "after_sha256": "8" * 64},
        "visible_cuda_device_count": 1,
        "cuda": [{"index": 0, "before_sha256": "9" * 64, "after_sha256": "a" * 64}],
    }
    endpoint = {
        "schema": "qwen-granite-direct-map-quality-training-checkpoint/v1",
        "label": "direct_map_endpoint_03456",
        "step": 3456,
        "prior_updates": 2496,
        "added_updates": 960,
        "cumulative_updates": 3456,
        "optimizer_steps": 960,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "dimensions": dict(subject.DIMENSIONS),
        "mapping": subject.ARM,
        "mapping_sha256": subject.MAP_SHA256,
        "seed": 2026100222,
        "objective": "pure_kl",
        "historical_control": config["historical_control"]["checkpoint"],
        "raw_tensor_bytes": subject.RAW_TENSOR_BYTES,
        "serialized_bytes_maximum": subject.SERIALIZED_BYTES_MAXIMUM,
        "adapter_manifest": adapter_manifest,
        "initialization_proof": initialization,
        "rng_reset_proof": rng,
        "checkpoint": endpoint_binding,
        **subject.FLAGS,
    }
    base[f"{prefix}/{subject.ENDPOINT_STEM}.json"] = dump(endpoint)
    change = {
        "schema": "qwen-granite-direct-map-quality-endpoint-change-proof/v1",
        "arm": subject.ARM,
        "mapping": subject.ARM,
        "mapping_sha256": subject.MAP_SHA256,
        "selected_buffer_changed": True,
        "starting_manifest_sha256": "c" * 64,
        "endpoint_manifest_sha256": adapter_manifest["manifest_sha256"],
        "base_tensors": 13,
        "added_tensors": 0,
        "changed_base_tensors": 9,
        **subject.FLAGS,
    }
    base[f"{prefix}/endpoint-change-proof.json"] = dump(change)
    historical_row = {
        "schema": "qwen-granite-direct-map-quality-historical-identities/v1",
        "arm": subject.ARM,
        "starting": config["starting_checkpoint_stat"],
        "seeded": subject.stat_identity(seeded),
        "historical_control": config["historical_control"]["stat"],
        "historical_tensor_files_hashed": 0,
        **subject.FLAGS,
    }
    base[f"{prefix}/historical-checkpoint-identities.json"] = dump(historical_row)
    base[f"{prefix}/model-before.json"] = target
    base[f"{prefix}/model-after.json"] = target
    base[f"{prefix}/cleanup.json"] = dump(
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    )
    summary = {
        "schema": "qwen-granite-direct-map-quality-training-arm-summary/v1",
        "arm": subject.ARM,
        "updates": 960,
        "objective": "pure_kl",
        "mapping": subject.ARM,
        "mapping_sha256": subject.MAP_SHA256,
        "schedule_sha256": subject.SCHEDULE_SHA256,
        "prior_updates": 2496,
        "cumulative_updates": 3456,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "training_seconds": 1.0,
        **subject.FLAGS,
    }
    base[f"{prefix}/summary.json"] = dump(summary)

    def rb(name: str) -> dict[str, Any]:
        return bind(subject, attempt / name, base[name])

    frozen = {
        "schema": "qwen-granite-direct-map-quality-training-endpoint-frozen/v1",
        "arm": subject.ARM,
        "endpoint": rb(f"{prefix}/{subject.ENDPOINT_STEM}.json"),
        "summary": rb(f"{prefix}/summary.json"),
        "endpoint_change_proof": rb(f"{prefix}/endpoint-change-proof.json"),
        "final_optimizer_state": rb(f"{prefix}/optimizer-state-final.json"),
        "updates": 960,
        "cumulative_updates": 3456,
        "evaluation_observed": False,
        **subject.FLAGS,
    }
    base[f"{prefix}/ENDPOINT-FROZEN.json"] = dump(frozen)
    inventory = {
        "schema": "qwen-granite-direct-map-quality-training-tensor-inventory/v1",
        "records": [rb(f"{prefix}/{subject.ENDPOINT_STEM}.json")],
        "new_tensor_files": 1,
        "historical_tensor_files_hashed": 0,
        **subject.FLAGS,
    }
    base["run-v1/tensor-inventory.json"] = dump(inventory)
    result = {
        "schema": "qwen-granite-direct-map-quality-training-result/v1",
        "config_sha256": installed["protocol-gh200-v1.json"],
        "arm": subject.ARM,
        "historical_control": config["historical_control"],
        "endpoint": rb(f"{prefix}/{subject.ENDPOINT_STEM}.json"),
        "endpoint_frozen": rb(f"{prefix}/ENDPOINT-FROZEN.json"),
        "endpoint_change_proof": rb(f"{prefix}/endpoint-change-proof.json"),
        "optimizer_state_after_first_update": rb(
            f"{prefix}/optimizer-state-after-first-update.json"
        ),
        "optimizer_state_final": rb(f"{prefix}/optimizer-state-final.json"),
        "historical_checkpoint_identities": rb(
            f"{prefix}/historical-checkpoint-identities.json"
        ),
        "summary": rb(f"{prefix}/summary.json"),
        "updates": 960,
        "optimizer_steps": 960,
        "prior_updates": 2496,
        "cumulative_updates": 3456,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "strict_zero_cleanups": 1,
        "new_endpoint_files_hashed": 1,
        "historical_tensor_files_hashed": 0,
        "training_performed": True,
        "dev_source_values_loaded": False,
        "dev_evaluation_performed": False,
        "tensor_inventory": rb("run-v1/tensor-inventory.json"),
        "resources": rb("run-v1/resources.jsonl"),
        **subject.FLAGS,
    }
    base["run-v1/result.json"] = dump(result)
    base["run-v1/WORK-COMPLETE.json"] = dump(
        {
            "schema": "qwen-granite-direct-map-quality-training-work-complete/v1",
            "pid": pid,
            "completed_unix": 4.0,
            "config_sha256": installed["protocol-gh200-v1.json"],
            "result": rb("run-v1/result.json"),
            **subject.FLAGS,
        }
    )
    assert set(base) == subject.expected_metadata_inventory()
    for name, raw in base.items():
        path = attempt / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return remote, installed, config_raw, staged


def test_remote_closure_and_local_raw_before_decode_success(tmp_path: Path) -> None:
    subject = load()
    remote, installed, config_raw, staged = fixture(subject, tmp_path)
    assert compile(subject.REMOTE, "<remote>", "exec")
    assert set(installed) == subject.EXPECTED_PAYLOAD_NAMES
    assert {path.name for path in (remote / "code-v1").iterdir()} == set(installed)
    envelope = subject.remote_collect(remote, installed)
    raw = dump(envelope)
    decoded, closure = subject.decode_remote_payload(
        raw, installed, remote, json.loads(config_raw), config_raw, staged
    )
    assert len(decoded) == 24
    assert closure["new_endpoint_files_rehashed"] == 1
    assert closure["historical_source_files_rehashed"] == 0
    assert closure["historical_checkpoint_files_rehashed"] == 0


def test_rejects_raw_tamper_gradient_sha_and_endpoint_count(tmp_path: Path) -> None:
    subject = load()
    remote, installed, config_raw, staged = fixture(subject, tmp_path)
    envelope = subject.remote_collect(remote, installed)
    one = "run-v1/RUN.json"
    envelope["files"][one] = base64.b64encode(b"{}\n").decode()
    with pytest.raises(subject.TrainingCollectionError, match="raw metadata"):
        subject.decode_remote_payload(
            dump(envelope),
            installed,
            remote,
            json.loads(config_raw),
            config_raw,
            staged,
        )

    remote, installed, config_raw, staged = fixture(subject, tmp_path / "second")
    envelope = subject.remote_collect(remote, installed)
    updates_name = f"run-v1/{subject.ARM}/updates.jsonl"
    rows = [
        json.loads(line)
        for line in base64.b64decode(envelope["files"][updates_name]).splitlines()
    ]
    rows[0]["gradients"]["rows"][0]["sha256"] = "f" * 64
    changed = b"".join(dump(row) for row in rows)
    envelope["files"][updates_name] = base64.b64encode(changed).decode()
    envelope["closure"]["files"][updates_name] = bind(
        subject, remote / "attempt-v1" / updates_name, changed
    )
    with pytest.raises(subject.TrainingCollectionError, match="gradient row"):
        subject.decode_remote_payload(
            dump(envelope),
            installed,
            remote,
            json.loads(config_raw),
            config_raw,
            staged,
        )
    envelope["closure"]["new_endpoint_files_rehashed"] = 2
    with pytest.raises(subject.TrainingCollectionError, match="physical closure"):
        subject.decode_remote_payload(
            dump(envelope),
            installed,
            remote,
            json.loads(config_raw),
            config_raw,
            staged,
        )


def test_collect_once_rolls_back_tree_when_closure_publication_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subject = load()
    remote, installed, config_raw, staged = fixture(subject, tmp_path / "source")
    response = dump(subject.remote_collect(remote, installed))
    destination = tmp_path / "retrieved"
    physical = tmp_path / "physical.json"
    claim = tmp_path / "claim"
    recovery = tmp_path / "recovery"
    original = subject.publish_exclusive
    calls = 0

    def fail_third(path: Path, raw: bytes) -> tuple[int, int]:
        nonlocal calls
        calls += 1
        if path == physical:
            raise OSError("injected closure failure")
        return original(path, raw)

    monkeypatch.setattr(subject, "publish_exclusive", fail_third)
    with pytest.raises(OSError, match="injected"):
        subject.collect_once(
            lambda: response,
            installed=installed,
            config_raw=config_raw,
            staged_payloads=staged,
            destination=destination,
            physical_closure=physical,
            claim=claim,
            recovery=recovery,
            remote_root=remote,
        )
    assert not destination.exists()
    assert not physical.exists()
    assert claim.exists() and recovery.exists()


def test_inventory_and_stat_helpers_fail_closed(tmp_path: Path) -> None:
    subject = load()
    assert len(subject.expected_metadata_inventory()) == 24
    link_target = tmp_path / "target.json"
    link_target.write_text("{}\n")
    link = tmp_path / "link.json"
    link.symlink_to(link_target)
    with pytest.raises(OSError):
        subject.read_regular(link)


def test_external_staged_metadata_requires_exact_bound_regular_files(
    tmp_path: Path,
) -> None:
    subject = load()
    paths = {key: tmp_path / f"{key}.json" for key in subject.EXTERNAL_METADATA_KEYS}
    raws = {key: dump({"key": key}) for key in subject.EXTERNAL_METADATA_KEYS}
    for key, path in paths.items():
        path.write_bytes(raws[key])
    config = {key: bind(subject, paths[key], raws[key]) for key in paths}
    assert (
        subject.staged_metadata(config, read_bound_callback=subject.read_regular)
        == raws
    )
    paths["data"].write_bytes(b"rebound")
    with pytest.raises(subject.TrainingCollectionError, match="external staged"):
        subject.staged_metadata(config, read_bound_callback=subject.read_regular)
    paths["data"].unlink()
    target = tmp_path / "target.json"
    target.write_bytes(raws["data"])
    paths["data"].symlink_to(target)
    with pytest.raises(OSError):
        subject.staged_metadata(config, read_bound_callback=subject.read_regular)
    paths["data"].unlink()
    with pytest.raises(FileNotFoundError):
        subject.staged_metadata(config, read_bound_callback=subject.read_regular)


def test_actual_builder_config_and_exact32_reach_collector_preflight(
    tmp_path: Path,
) -> None:
    subject = load()
    builder = load_path(HERE / "build_training_bundle.py", "actual_training_builder")
    remote = tmp_path / "remote"
    code_root = remote / "code-v1"
    code_root.mkdir(parents=True)
    code = {
        name: (HERE / name).read_bytes()
        for name in ("training_phase.py", "bounded_launcher.py")
    }
    roles = {"driver": "training_phase.py", "launcher": "bounded_launcher.py"}
    review = {
        "schema": "qwen-granite-direct-map-quality-training-code-review/v1",
        "verdict": "APPROVE_FIXED_ONE_ARM_DIRECT_MAP_TRAINING_CODE",
        "approved": True,
        "files": {
            **{name: builder.binding(raw, Path(name)) for name, raw in code.items()},
            **{
                name: builder.binding((HERE / name).read_bytes(), Path(name))
                for name in builder.REQUIRED_LOCAL_CODE
            },
        },
        **builder.FLAGS,
    }
    capture_gate = json.loads((HERE / "capture-gate-v1.json").read_bytes())
    payload = builder.build_payload(
        capture_gate=capture_gate,
        code_files=code,
        code_roles=roles,
        code_review=review,
        remote_code=code_root,
        output_root=remote / "attempt-v1",
    )
    payload_files = dict(payload["files"])
    payload_files["collect_training.py"] = (HERE / "collect_training.py").read_bytes()
    payload_files["dispatch_training.py"] = (HERE / "dispatch_training.py").read_bytes()
    assert set(payload_files) == subject.EXPECTED_PAYLOAD_NAMES
    for name, raw in payload_files.items():
        (code_root / name).write_bytes(raw)
    installed = {
        name: hashlib.sha256(raw).hexdigest() for name, raw in payload_files.items()
    }
    config = payload["config"]
    config_raw = payload_files["protocol-gh200-v1.json"]
    subject.validate_protocol(config, config_raw, installed, remote)
    historical_upload = (
        CAMPAIGN / "qwen-granite-cache-supervision-v1/training-v1/upload-v1"
    )
    staged = {
        "data": (historical_upload / "data.json").read_bytes(),
        "training_source_manifest": (
            historical_upload / "training_source_manifest.json"
        ).read_bytes(),
        "accepted_target_model_manifest": (
            historical_upload / "accepted_target_model_manifest.json"
        ).read_bytes(),
    }
    assert subject.staged_metadata(config, staged) == staged


def test_rejects_unexpected_tensor_and_coherent_stat_tamper(tmp_path: Path) -> None:
    subject = load()
    remote, installed, _, _ = fixture(subject, tmp_path / "tensor")
    (remote / "attempt-v1/unexpected.pt").write_bytes(b"unexpected")
    with pytest.raises(subject.TrainingCollectionError, match="tensor inventory"):
        subject.remote_collect(remote, installed)

    remote, installed, config_raw, staged = fixture(subject, tmp_path / "stats")
    envelope = subject.remote_collect(remote, installed)
    forged = dict(envelope["closure"]["historical_source_stat_identities"][0])
    forged["mtime_ns"] += 1
    envelope["closure"]["historical_source_stat_identities"][0] = forged
    with pytest.raises(subject.TrainingCollectionError, match="stat-only closure"):
        subject.decode_remote_payload(
            dump(envelope),
            installed,
            remote,
            json.loads(config_raw),
            config_raw,
            staged,
        )


def test_rejects_coherent_negative_resource_response(tmp_path: Path) -> None:
    subject = load()
    remote, installed, config_raw, staged = fixture(subject, tmp_path)
    envelope = subject.remote_collect(remote, installed)
    name = "run-v1/resources.jsonl"
    rows = [
        json.loads(line)
        for line in base64.b64decode(envelope["files"][name]).splitlines()
    ]
    rows[0]["own_bytes"] = -1
    rows[0]["processes"][0]["used_bytes"] = -1
    changed = b"".join(dump(row) for row in rows)
    envelope["files"][name] = base64.b64encode(changed).decode()
    envelope["closure"]["files"][name] = bind(
        subject, remote / "attempt-v1" / name, changed
    )
    with pytest.raises(subject.TrainingCollectionError, match="resource"):
        subject.decode_remote_payload(
            dump(envelope),
            installed,
            remote,
            json.loads(config_raw),
            config_raw,
            staged,
        )


def test_post_link_failures_rollback_owned_outputs_and_preserve_competitors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subject = load()
    destination = tmp_path / "metadata"

    def fail_fsync(_: Path) -> None:
        raise OSError("injected post-link fsync")

    monkeypatch.setattr(subject, "fsync_directory", fail_fsync)
    with pytest.raises(OSError, match="post-link"):
        subject.publish_metadata_tree(destination, {"one.json": b"{}\n"})
    assert not destination.exists()
    publication = tmp_path / "closure.json"
    with pytest.raises(OSError, match="post-link"):
        subject.publish_exclusive(publication, b"{}\n")
    assert not publication.exists()

    monkeypatch.undo()
    owned_tree = tmp_path / "owned-tree"

    def replace_tree(_: Path) -> None:
        if destination.exists():
            destination.rename(owned_tree)
            destination.mkdir()
            (destination / "competitor").write_text("keep")
        raise OSError("tree race")

    monkeypatch.setattr(subject, "fsync_directory", replace_tree)
    with pytest.raises(subject.TrainingCollectionError, match="replacement metadata"):
        subject.publish_metadata_tree(destination, {"one.json": b"{}\n"})
    assert (destination / "competitor").read_text() == "keep"

    monkeypatch.undo()
    publication = tmp_path / "raced-closure.json"

    def replace_file(_: Path) -> None:
        if publication.exists():
            publication.unlink()
            publication.write_bytes(b"competitor")
        raise OSError("file race")

    monkeypatch.setattr(subject, "fsync_directory", replace_file)
    with pytest.raises(
        subject.TrainingCollectionError, match="replacement publication"
    ):
        subject.publish_exclusive(publication, b"ours")
    assert publication.read_bytes() == b"competitor"


def test_final_revalidation_failure_rolls_back_both_owned_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subject = load()
    remote, installed, config_raw, staged = fixture(subject, tmp_path / "source")
    response = dump(subject.remote_collect(remote, installed))
    destination = tmp_path / "retrieved"
    physical = tmp_path / "physical.json"
    original = subject.verify_published_tree
    calls = 0

    def fail_second(
        path: Path, decoded: dict[str, bytes], identity: tuple[int, int]
    ) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected final verification")
        original(path, decoded, identity)

    monkeypatch.setattr(subject, "verify_published_tree", fail_second)
    with pytest.raises(OSError, match="final verification"):
        subject.collect_once(
            lambda: response,
            installed=installed,
            config_raw=config_raw,
            staged_payloads=staged,
            destination=destination,
            physical_closure=physical,
            claim=tmp_path / "claim",
            recovery=tmp_path / "recovery",
            remote_root=remote,
        )
    assert not destination.exists()
    assert not physical.exists()


def test_owned_file_rollback_preserves_competitor_swapped_after_identity_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subject = load()
    publication = tmp_path / "closure.json"
    identity = subject.publish_exclusive(publication, b"ours")
    displaced = tmp_path / "owned-original"
    original = subject._rename_noreplace
    raced = False

    def swap_before_rename(source: Path, destination: Path) -> None:
        nonlocal raced
        if source == publication and not raced:
            raced = True
            source.rename(displaced)
            source.write_bytes(b"competitor")
        original(source, destination)

    monkeypatch.setattr(subject, "_rename_noreplace", swap_before_rename)
    with pytest.raises(subject.TrainingCollectionError, match="raced replacement"):
        subject.rollback_owned_file(publication, identity)
    assert publication.read_bytes() == b"competitor"
    assert displaced.read_bytes() == b"ours"
