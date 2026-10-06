from __future__ import annotations

import copy
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import pytest
import torch

HERE = Path(__file__).resolve().parent
if "operate_training" not in sys.modules:
    operate = ModuleType("operate_training")
    setattr(
        operate,
        "REMOTE",
        Path("/remote/olmo-granite-primary-capacity-v1/training-v1"),
    )
    sys.modules["operate_training"] = operate


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collector = load("primary_capacity_collector_test", HERE / "collect_training.py")
phase = load("primary_capacity_phase_test", HERE / "training_phase.py")
builder = load("primary_capacity_builder_test", HERE / "build_training_bundle.py")

PREFIX = list(range(11))
CONTINUATION = list(range(100, 165))
TARGETS = CONTINUATION[1:]


def render_checks() -> dict[str, Any]:
    return {
        "granite": {
            "prefix_ids": {"count": len(PREFIX), "sha256": collector.canonical(PREFIX)},
            "continuation_ids": {
                "count": 65,
                "sha256": collector.canonical(CONTINUATION),
            },
            "target_ids": {"count": 64, "sha256": collector.canonical(TARGETS)},
        }
    }


def trace(arm: str, cached: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    consumed = CONTINUATION[:-1] if cached else [*PREFIX, *CONTINUATION[:-1]]
    proof = {
        "execution_kind": "cached_suffix" if cached else "native_full",
        "prefix_tokens": len(PREFIX),
        "cache_tokens_consumed": len(PREFIX) if cached else 0,
        "input_tokens": len(consumed),
        "consumed_input_ids": consumed,
        "input_ids_sha256": collector.canonical([consumed]),
        "target_ids": TARGETS,
        "target_ids_sha256": collector.canonical([TARGETS]),
        "scored_tokens": 64,
    }
    event = {
        "model_id": "granite",
        "model_artifacts_sha256": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a",
        "process_id": 101,
        "purpose": f"primary_capacity_{arm}_{'mapped' if cached else 'teacher'}",
        "cache_present": cached,
        "input_tokens": len(consumed),
        "input_ids_sha256": proof["input_ids_sha256"],
        "prefix_tokens_forwarded": 0 if cached else len(PREFIX),
        "used_native_prefix": not cached,
        "generated_native_prefix": not cached,
        "cache_seq_length": len(PREFIX) if cached else 0,
    }
    return [event], proof


def update(arm: str, step: int = 1, case_id: str = "case-1") -> dict[str, Any]:
    teacher, teacher_proof = trace(arm, False)
    mapped, mapped_proof = trace(arm, True)
    gradients = []
    for name, shape in collector.PARAMETERS[arm]:
        norm = 1.0
        if arm == collector.ARMS[1] and name == "capacity_encoder" and step == 1:
            norm = 0.0
        gradients.append(
            {
                "name": name,
                "shape": shape,
                "norm": norm,
                "finite": True,
            }
        )
    measured = {
        "objective": collector.OBJECTIVE,
        "ce": 1.0,
        "kl_native_to_mapped": 0.25,
        "normalized_prefix_cache_mse": 0.5,
        "loss": 0.25,
        "gradients": {
            "parameters": len(gradients),
            "rows": gradients,
            "all_finite": True,
        },
        "input_cache_gradient_norm": 0.4,
        "input_cache_gradient_tensors": 80,
        "teacher_forward_calls": 1,
        "teacher_forward_trace": teacher,
        "teacher_full_prefix_proof": teacher_proof,
        "mapped_forward_calls": 1,
        "mapped_forward_trace": mapped,
        "mapped_suffix_only_proof": mapped_proof,
        "source_mappings": 1,
        "scored_tokens": 64,
        "target_ids_sha256": collector.canonical(TARGETS),
        "source_frozen": True,
        "recipient_frozen": True,
        "arm": arm,
        "pre_clip_grad_norm": 2.0,
        "clip_norm": 1.0,
        "clip_scale": min(1.0, 1.0 / (2.0 + 1e-6)),
        "clip_applied": True,
        "optimizer_updates": 1,
    }
    return phase.training_update_row(
        {"step": step, "epoch": 1, "case_id": case_id}, measured
    )


def expected(arm: str, step: int = 1, case_id: str = "case-1") -> dict[str, Any]:
    return {
        "step": step,
        "epoch": 1,
        "case_id": case_id,
        "arm": arm,
        "render_checks": render_checks(),
    }


@pytest.mark.parametrize("arm", collector.ARMS)
def test_actual_producer_update_is_accepted(arm: str) -> None:
    collector.validate_training_update(update(arm), expected(arm))


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda row: row.update(clip_scale=0.5), "clip evidence"),
        (lambda row: row["gradients"]["rows"].reverse(), "gradient row"),
        (
            lambda row: row["gradients"]["rows"][-2].update(norm=1.0),
            "capacity encoder",
        ),
        (
            lambda row: row["mapped_forward_trace"][0].update(process_id=-1),
            "trace changed",
        ),
    ],
)
def test_update_hostiles(mutator, match: str) -> None:
    row = update(collector.ARMS[1])
    mutator(row)
    with pytest.raises(ValueError, match=match):
        collector.validate_training_update(row, expected(collector.ARMS[1]))


def test_token_proof_requires_exact_scored_token_count() -> None:
    row = update(collector.ARMS[0])
    row["teacher_full_prefix_proof"]["scored_tokens"] = 63
    with pytest.raises(ValueError, match="token digest"):
        collector.validate_training_update(row, expected(collector.ARMS[0]))


def optimizer(arm: str, step: int) -> dict[str, Any]:
    return {
        "schema": "olmo-granite-primary-capacity-paired-training-optimizer-state/v1",
        "parameters": len(collector.PARAMETERS[arm]),
        "expected_step": step,
        "rows": [
            {"name": name, "shape": shape, "step": float(step)}
            for name, shape in collector.PARAMETERS[arm]
        ],
        "group": {
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "betas": [0.9, 0.999],
        },
        **collector.FLAGS,
    }


@pytest.mark.parametrize("arm", collector.ARMS)
def test_optimizer_inventory_matches_actual_capacity_geometry(arm: str) -> None:
    collector.validate_optimizer_state(
        optimizer(arm, collector.UPDATES), arm, collector.UPDATES
    )
    assert collector.PARAMETERS[collector.ARMS[1]][-2:] == [
        ("capacity_encoder", [40, 16384, 64]),
        ("capacity_decoder", [40, 64, 2048]),
    ]


def test_optimizer_rejects_wrong_group_or_shape() -> None:
    row = optimizer(collector.ARMS[1], 1)
    row["group"]["lr"] = 2e-5
    with pytest.raises(ValueError, match="optimizer state"):
        collector.validate_optimizer_state(row, collector.ARMS[1], 1)
    row = optimizer(collector.ARMS[1], 1)
    row["rows"][-2]["shape"] = [40, 4096, 64]
    with pytest.raises(ValueError, match="parameter inventory"):
        collector.validate_optimizer_state(row, collector.ARMS[1], 1)


def resource(pid: int = 101) -> dict[str, Any]:
    return {
        "stage": "fixed_primary_control-update-1",
        "gpu": {
            "uuid": collector.CUDA["gpu_uuid"],
            "free_bytes": 60 << 30,
            "total_bytes": 96 << 30,
        },
        "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 1 << 30},
        "processes": [
            {"pid": collector.CUDA["protected_pid"], "used_bytes": 8 << 30},
            {"pid": pid, "used_bytes": 20 << 30},
        ],
        "own_bytes": 20 << 30,
        "free_disk_bytes": 40 << 30,
        "unix": 10.0,
        "allocated_bytes": 10,
        "reserved_bytes": 20,
        "peak_allocated_bytes": 30,
        "peak_reserved_bytes": 40,
    }


def test_resource_and_admission_preserve_protected_h100_owner() -> None:
    collector.validate_resource_row(resource(), 101)
    admission = {
        "schema": "olmo-granite-primary-capacity-paired-training-admission/v1",
        "gpu": {
            "uuid": collector.CUDA["gpu_uuid"],
            "free_bytes": 60 << 30,
            "total_bytes": 96 << 30,
        },
        "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 1 << 30},
        "processes": [{"pid": collector.CUDA["protected_pid"], "used_bytes": 8 << 30}],
        "own_bytes": 0,
        "free_disk_bytes": 40 << 30,
        "unix": 1.0,
        **collector.FLAGS,
    }
    collector.validate_admission(admission, 101)


@pytest.mark.parametrize(
    "field,value", [("allocated_bytes", -1), ("peak_reserved_bytes", 45 << 30)]
)
def test_resource_rejects_impossible_counters(field: str, value: int) -> None:
    row = resource()
    row[field] = value
    with pytest.raises(ValueError, match="resource"):
        collector.validate_resource_row(row, 101)


def test_resource_rejects_duplicate_child_process_rows() -> None:
    row = resource()
    row["processes"].append(dict(row["processes"][0]))
    row["own_bytes"] *= 2
    with pytest.raises(ValueError, match="owners"):
        collector.validate_resource_row(row, 101)


def test_actual_builder_contract_matches_final_producer(
    monkeypatch, tmp_path: Path
) -> None:
    root = tmp_path / "training-v1"
    root.mkdir()
    for name in builder.REVIEWED:
        (root / name).write_bytes((HERE / name).read_bytes())
    files = {
        name: collector.raw_binding(root / name, (root / name).read_bytes())
        for name in builder.REVIEWED
    }
    review = {
        "schema": "olmo-granite-primary-capacity-paired-training-code-review/v1",
        "verdict": "APPROVE_FIXED_PRIMARY_CAPACITY_PAIRED_TRAINING_CODE",
        "approved": True,
        "files": files,
        "feasibility_acceptance": builder.read_bound(
            builder.FEASIBILITY / "feasibility-independent-acceptance-v1.json"
        )[1],
        "feasibility_result": builder.read_bound(
            builder.FEASIBILITY / "retrieved-feasibility-v1/run-v1/result.json"
        )[1],
        "feasibility_physical_closure": builder.read_bound(
            builder.FEASIBILITY / "feasibility-v1-physical-closure-v1.json"
        )[1],
        **collector.FLAGS,
    }
    (root / "code-review-v1.json").write_text(json.dumps(review))
    monkeypatch.setattr(builder, "ROOT", root)
    config, payload = builder.protocol(builder.inputs())
    assert set(config) == phase.TOP_KEYS
    assert config["schema"] == phase.CONFIG_SCHEMA
    assert (
        config["code"]["driver"]["sha256"]
        == hashlib.sha256((HERE / "training_phase.py").read_bytes()).hexdigest()
    )
    assert config["training"]["arms"] == list(collector.ARMS)
    assert config["training"]["updates_per_arm"] == collector.UPDATES
    assert len(payload) == 10
    assert "protocol-h100-v1.json" not in payload


def test_upload_manifest_requires_final_producer(monkeypatch, tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    remote = Path("/remote/code-v1")
    members = {name: name.encode() for name in collector.EXPECTED_INSTALLED}
    members["training_phase.py"] = (HERE / "training_phase.py").read_bytes()
    members["collect_training.py"] = (HERE / "collect_training.py").read_bytes()
    members["protocol-h100-v1.json"] = b"{}"
    for name, raw in members.items():
        (stage / name).write_bytes(raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(remote),
        "contains_tensors": False,
        "files": {
            name: collector.raw_binding(remote / name, raw)
            for name, raw in members.items()
        },
        **collector.FLAGS,
    }
    current = hashlib.sha256(members["training_phase.py"]).hexdigest()
    monkeypatch.setattr(collector, "PRODUCER_SHA256", current)
    installed = collector.validate_upload_manifest(
        json.dumps(manifest).encode(), stage, remote
    )
    assert installed["training_phase.py"] == current
    (stage / "training_phase.py").write_bytes(b"x" * len(members["training_phase.py"]))
    manifest["files"]["training_phase.py"] = collector.raw_binding(
        remote / "training_phase.py", (stage / "training_phase.py").read_bytes()
    )
    with pytest.raises(ValueError, match="reviewed producer"):
        collector.validate_upload_manifest(json.dumps(manifest).encode(), stage, remote)


def test_remote_checker_compiles_and_uses_public_validators() -> None:
    compile(collector.REMOTE_CHECK, "REMOTE_CHECK", "exec")
    assert "collector.validate_training_update" in collector.REMOTE_CHECK
    assert "collector.validate_optimizer_state" in collector.REMOTE_CHECK
    assert "collector.validate_admission" in collector.REMOTE_CHECK
    assert "collector.validate_resource_row" in collector.REMOTE_CHECK
    assert "source_files_statted':UPDATES" in collector.REMOTE_CHECK
    assert "new_endpoint_files_rehashed':2" in collector.REMOTE_CHECK
    assert "historical_source_files_rehashed':0" in collector.REMOTE_CHECK


def test_exact_metadata_inventory_is_35_and_tensor_free() -> None:
    names = collector.expected_metadata_inventory()
    assert len(names) == 35
    assert all(not name.endswith(".pt") for name in names)
    assert {f"run-v1/{arm}/cleanup.json" for arm in collector.ARMS} <= names


def test_read_regular_rejects_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.write_text("x")
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(OSError):
        collector.read_regular(link)


def test_publish_exclusive_handles_short_writes(monkeypatch, tmp_path: Path) -> None:
    original = os.write
    monkeypatch.setattr(
        os, "write", lambda fd, data: original(fd, data[: max(1, len(data) // 3)])
    )
    out = tmp_path / "receipt.json"
    collector.publish_exclusive(out, b"abcdefghijklmnopqrstuvwxyz")
    assert out.read_bytes() == b"abcdefghijklmnopqrstuvwxyz"


def test_publication_rollback_does_not_delete_replacement(tmp_path: Path) -> None:
    destination = tmp_path / "tree"
    identity = collector.publish_metadata_tree(destination, {"a.json": b"{}"})
    quarantine = tmp_path / "original"
    destination.rename(quarantine)
    destination.mkdir()
    (destination / "competitor").write_text("keep")
    with pytest.raises(RuntimeError, match="unowned"):
        collector.rollback_published_tree(destination, identity)
    assert (destination / "competitor").read_text() == "keep"


def test_local_recovery_requires_durable_claim(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(collector, "ROOT", tmp_path)
    (tmp_path / "training-collector-response-v1.json").write_text("{}")
    with pytest.raises(RuntimeError, match="durable claim"):
        collector._collect()


def test_no_historical_tensor_hash_or_transport_in_remote_contract() -> None:
    assert "historical_source_files_rehashed':0" in collector.REMOTE_CHECK
    assert "starting_checkpoint_rehashed':False" in collector.REMOTE_CHECK
    assert "seeded_control_checkpoint_rehashed':False" in collector.REMOTE_CHECK
    assert "tensor_files!=expected_tensors" in collector.REMOTE_CHECK
    assert "path.suffix!='.pt'" in collector.REMOTE_CHECK


def _binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _stat(path: Path) -> dict[str, Any]:
    value = path.stat()
    return {
        "path": str(path),
        "bytes": value.st_size,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
    }


def _manifest(arm: str) -> dict[str, Any]:
    rows = []
    for index, (name, shape) in enumerate(collector.FLOAT_STATE[arm]):
        rows.append(
            {
                "name": name,
                "shape": shape,
                "count": __import__("math").prod(shape),
                "dtype": "torch.float32",
                "device": "cuda",
                "native_sha256": hashlib.sha256(f"{arm}:{name}".encode()).hexdigest(),
                "finite": True,
            }
        )
    body = {"tensor_count": len(rows), "finite": True, "tensors": rows}
    return {**body, "manifest_sha256": collector.canonical(body)}


def test_endpoint_manifest_contract_comes_from_actual_roster_and_adapter() -> None:
    capacity = load(
        "primary_capacity_collector_adapter_test",
        HERE.parent / "adapter-v1/primary_capacity_adapter.py",
    )
    roster = load(
        "primary_capacity_collector_roster_test",
        HERE.parent
        / "feasibility-source-contract-v2/upload-v1/helper-roster_runtime.py",
    )
    adapters = {
        collector.ARMS[0]: capacity.PositionAwareAdapter(32, 8, 40, 4, 4, 2),
        collector.ARMS[1]: capacity.PrimaryCapacityPositionAwareAdapter(
            32, 8, 40, 4, 4, 2
        ),
    }
    for arm, adapter in adapters.items():
        actual = roster.parameter_manifest(torch, adapter)
        assert [row["name"] for row in actual["tensors"]] == [
            name for name, _ in collector.FLOAT_STATE[arm]
        ]
        assert actual["tensor_count"] == len(collector.FLOAT_STATE[arm])


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def test_deployed_remote_checker_reaches_decoder_with_producer_shaped_tree(
    tmp_path: Path, monkeypatch
) -> None:
    remote = tmp_path / "remote"
    code = remote / "code-v1"
    run = remote / "attempt-v1/run-v1"
    code.mkdir(parents=True)
    run.mkdir(parents=True)
    child, monitor_pid = 98761, 98762
    source_dir = tmp_path / "sources"
    source_dir.mkdir()
    cases, order, records = [], [], []
    for index in range(collector.UPDATES):
        case_id = f"case-{index:04d}"
        path = source_dir / f"{index:04d}.pt"
        path.write_bytes(b"")
        cases.append({"id": case_id, "render_checks": render_checks()})
        order.append({"case_id": case_id})
        records.append(
            {"case_id": case_id, "file": _binding(path), "stat_identity": _stat(path)}
        )
    start = tmp_path / "start.pt"
    seed = tmp_path / "seed.pt"
    start.write_bytes(b"start")
    seed.write_bytes(b"seed")
    validated = {
        "indexed": {str(row["id"]): row for row in cases},
        "schedule": [
            {"step": i, "epoch": 1, "case_id": str(row["case_id"])}
            for i, row in enumerate(order, 1)
        ],
        "source_manifest": {"records": records},
        "starting_manifest": _manifest(collector.ARMS[0]),
        "starting_accepted_stat": _stat(start),
        "seeded_accepted_stat": _stat(seed),
        "predecessor": {
            "initialized_checkpoint": {"path": str(start)},
            "seeded_control_checkpoint": {"path": str(seed)},
        },
    }
    fixture_schedule_sha = collector.canonical(validated["schedule"])
    _write_json(remote / "validated.json", validated)
    config = dict.fromkeys(phase.TOP_KEYS)
    config.update(
        schema=phase.CONFIG_SCHEMA,
        cuda=collector.CUDA,
        timeout_seconds=9000,
        inner_timeout_seconds=8760,
        tensor_budget={
            "endpoint_bytes_maximum": 1 << 20,
            "control_endpoint_serialized_bytes_maximum": 1 << 20,
            "treatment_endpoint_serialized_bytes_maximum": 1 << 20,
        },
        lock={"path": str(tmp_path / "lock"), "device": 0, "inode": 0},
    )
    for key in (
        "proposal",
        "feasibility_acceptance",
        "predecessor_config",
        "serialization_bound_amendment",
    ):
        config[key] = {"path": f"/{key}", "bytes": 1, "sha256": "a" * 64}
    (tmp_path / "lock").write_text("")
    lock_stat = (tmp_path / "lock").stat()
    config["lock"] = {
        "path": str(tmp_path / "lock"),
        "device": lock_stat.st_dev,
        "inode": lock_stat.st_ino,
    }
    _write_json(code / "protocol-h100-v1.json", config)
    for name in collector.EXPECTED_INSTALLED:
        (code / name).write_bytes(name.encode())
    (code / "training_phase.py").write_bytes((HERE / "training_phase.py").read_bytes())
    (code / "collect_training.py").write_bytes(
        (HERE / "collect_training.py").read_bytes()
    )
    (code / "protocol-h100-v1.json").write_text(json.dumps(config) + "\n")
    installed = {
        name: hashlib.sha256((code / name).read_bytes()).hexdigest()
        for name in collector.EXPECTED_INSTALLED
    }
    now = 100.0
    lifecycle = {
        "dispatch.json": {
            "schema": "olmo-granite-primary-capacity-paired-training-dispatch/v1",
            "monitor_pid": monitor_pid,
            "unix": now,
            "config_sha256": _binding(code / "protocol-h100-v1.json")["sha256"],
            "output": str(run),
            **collector.FLAGS,
        },
        "monitor-launch.json": {
            "schema": "olmo-granite-primary-capacity-paired-training-monitor-launch/v1",
            "monitor_pid": monitor_pid,
            "unix": now,
            "config_sha256": _binding(code / "protocol-h100-v1.json")["sha256"],
            "output": str(run),
            "arguments": [],
            **collector.FLAGS,
        },
        "launch.json": {
            "pid": child,
            "monitor_pid": monitor_pid,
            "started_unix": 101.0,
            "timeout_seconds": 9000,
            "config_sha256": _binding(code / "protocol-h100-v1.json")["sha256"],
            "cublas_workspace_config": ":4096:8",
            **collector.FLAGS,
        },
    }
    lifecycle["exit.json"] = {
        **lifecycle["launch.json"],
        "finished_unix": 105.0,
        "returncode": 0,
        "timed_out": False,
        "signals_received": [],
        "signals_sent": [],
        "child_reaped": True,
    }
    for name, value in lifecycle.items():
        _write_json(remote / "attempt-v1" / name, value)
    _write_json(
        run / "RUN.json",
        {
            "schema": "olmo-granite-primary-capacity-paired-training-run/v1",
            "pid": child,
            "started_unix": 102.0,
            "config_sha256": _binding(code / "protocol-h100-v1.json")["sha256"],
            "worker_id": "gh200",
            "arm_order": list(collector.ARMS),
        },
    )
    _write_json(
        run / "admission.json",
        {
            "schema": "olmo-granite-primary-capacity-paired-training-admission/v1",
            "gpu": {
                "uuid": collector.CUDA["gpu_uuid"],
                "free_bytes": 60 << 30,
                "total_bytes": 96 << 30,
            },
            "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 0},
            "processes": [
                {
                    "pid": collector.CUDA["protected_pid"],
                    "used_bytes": 8 << 30,
                }
            ],
            "own_bytes": 0,
            "free_disk_bytes": 40 << 30,
            "unix": 102.0,
            **collector.FLAGS,
        },
    )
    _write_json(
        run / "runtime-controls.json",
        {
            "schema": "olmo-granite-primary-capacity-paired-training-runtime-controls/v1",
            "seed": phase.SEED,
            "arm_order": list(collector.ARMS),
            "cuda_visible_devices": collector.CUDA["gpu_uuid"],
            "cublas_workspace_config": ":4096:8",
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "allocator_limit_bytes": 42 << 30,
            **collector.FLAGS,
        },
    )
    resources = []
    for arm in collector.ARMS:
        resources.append(
            {
                **resource(child),
                "stage": f"{arm}-target-model-loaded",
                "unix": 102.0 + len(resources) / 10000,
            }
        )
        for i in range(1, collector.UPDATES + 1):
            resources.append(
                {
                    **resource(child),
                    "stage": f"{arm}-update-{i}",
                    "unix": 102.0 + len(resources) / 10000,
                }
            )
    resources.append({**resource(child), "stage": "completed", "unix": 103.0})
    (run / "resources.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in resources)
    )
    arm_results = {}
    endpoints = []
    cleanups = {}
    accepted_model = {
        "schema": "selected-layer-model-manifest/v1",
        "identity": "granite",
        "parameters": 1,
        "buffers": 1,
        "digest": "b" * 64,
    }
    for arm in collector.ARMS:
        armroot = run / arm
        armroot.mkdir()
        rows = [
            update(arm, i, f"case-{i - 1:04d}") for i in range(1, collector.UPDATES + 1)
        ]
        [
            (row[key][0].update(process_id=child))
            for row in rows
            for key in ("teacher_forward_trace", "mapped_forward_trace")
        ]
        (armroot / "updates.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        _write_json(
            armroot / "optimizer-state-after-first-update.json", optimizer(arm, 1)
        )
        _write_json(
            armroot / "optimizer-state-final.json", optimizer(arm, collector.UPDATES)
        )
        endpoint_tensor = armroot / f"adapter-endpoint-{arm}-02048.pt"
        import zipfile

        with zipfile.ZipFile(endpoint_tensor, "w") as archive:
            for name in (
                "data.pkl",
                ".format_version",
                ".storage_alignment",
                "byteorder",
                "version",
                ".data/serialization_id",
            ):
                archive.writestr(f"archive/{name}", b"x")
            for index in range(collector.STORAGE_COUNTS[arm]):
                archive.writestr(f"archive/data/{index}", b"x")
        endpoint = {
            "schema": "olmo-granite-primary-capacity-paired-training-checkpoint/v1",
            "label": f"{arm}_endpoint_02048",
            "arm": arm,
            "step": 2048,
            "dimensions": phase.DIMENSIONS,
            "mapping": "primary_monotone",
            "seed": phase.SEED,
            "objective": "pure_kl",
            "checkpoint": _binding(endpoint_tensor),
            "raw_tensor_bytes": 1,
            "serialized_bytes_maximum": 1 << 20,
            "adapter_manifest": _manifest(arm),
            **collector.FLAGS,
        }
        _write_json(armroot / f"adapter-endpoint-{arm}-02048.json", endpoint)
        change = {
            "schema": "olmo-granite-primary-capacity-paired-endpoint-change-proof/v1",
            "arm": arm,
            "starting_manifest_sha256": validated["starting_manifest"][
                "manifest_sha256"
            ],
            "endpoint_manifest_sha256": endpoint["adapter_manifest"]["manifest_sha256"],
            "base_tensors": 13,
            "added_capacity_tensors": 0 if arm == collector.ARMS[0] else 2,
            "changed_base_tensors": 1,
            **collector.FLAGS,
        }
        _write_json(armroot / "endpoint-change-proof.json", change)
        historical = {
            "schema": "olmo-granite-primary-capacity-paired-historical-identities/v1",
            "arm": arm,
            "starting": {"before": _stat(start), "after": _stat(start)},
            "seeded": {"before": _stat(seed), "after": _stat(seed)},
            "historical_tensor_files_hashed": 0,
            **collector.FLAGS,
        }
        _write_json(armroot / "historical-checkpoint-identities.json", historical)
        summary = {
            "schema": "olmo-granite-primary-capacity-paired-training-arm-summary/v1",
            "arm": arm,
            "updates": collector.UPDATES,
            "objective": "pure_kl",
            "schedule_sha256": fixture_schedule_sha,
            "prior_updates": collector.PRIOR_UPDATES,
            "cumulative_updates": collector.CUMULATIVE_UPDATES,
            "fresh_optimizer": True,
            "optimizer_state_resumed": False,
            "training_seconds": 1.0,
            **collector.FLAGS,
        }
        _write_json(armroot / "summary.json", summary)
        _write_json(armroot / "model-before.json", accepted_model)
        _write_json(armroot / "model-after.json", accepted_model)
        _write_json(
            armroot / "cleanup.json",
            {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
        )
        arm_results[arm] = {
            "summary": _binding(armroot / "summary.json"),
            "endpoint": _binding(armroot / f"adapter-endpoint-{arm}-02048.json"),
            "endpoint_frozen": {},
            "endpoint_change_proof": _binding(armroot / "endpoint-change-proof.json"),
            "optimizer_state_after_first_update": _binding(
                armroot / "optimizer-state-after-first-update.json"
            ),
            "optimizer_state_final": _binding(armroot / "optimizer-state-final.json"),
            "historical_checkpoint_identities": _binding(
                armroot / "historical-checkpoint-identities.json"
            ),
        }
        frozen = {
            "schema": "olmo-granite-primary-capacity-paired-training-endpoint-frozen/v1",
            "arm": arm,
            "endpoint": arm_results[arm]["endpoint"],
            "summary": arm_results[arm]["summary"],
            "endpoint_change_proof": arm_results[arm]["endpoint_change_proof"],
            "final_optimizer_state": arm_results[arm]["optimizer_state_final"],
            "updates": collector.UPDATES,
            "cumulative_updates": collector.CUMULATIVE_UPDATES,
            "evaluation_observed": False,
            **collector.FLAGS,
        }
        _write_json(armroot / "ENDPOINT-FROZEN.json", frozen)
        arm_results[arm]["endpoint_frozen"] = _binding(armroot / "ENDPOINT-FROZEN.json")
        endpoints.append(arm_results[arm]["endpoint"])
        cleanups[arm] = _binding(armroot / "cleanup.json")
    inventory = {
        "schema": "olmo-granite-primary-capacity-paired-training-tensor-inventory/v1",
        "records": endpoints,
        "new_tensor_files": 2,
        "historical_tensor_files_hashed": 0,
        **collector.FLAGS,
    }
    _write_json(run / "tensor-inventory.json", inventory)
    result = {
        "schema": "olmo-granite-primary-capacity-paired-training-result/v1",
        "config_sha256": _binding(code / "protocol-h100-v1.json")["sha256"],
        "arm_order": list(collector.ARMS),
        "arms": arm_results,
        "endpoints": endpoints,
        "cleanups": cleanups,
        "updates_per_arm": collector.UPDATES,
        "optimizer_steps": 2 * collector.UPDATES,
        "prior_updates": collector.PRIOR_UPDATES,
        "cumulative_updates": collector.CUMULATIVE_UPDATES,
        "fresh_optimizer_each_arm": True,
        "optimizer_state_resumed": False,
        "strict_zero_cleanups": 2,
        "training_performed": True,
        "dev_source_values_loaded": False,
        "dev_evaluation_performed": False,
        "historical_tensor_files_hashed": 0,
        "new_endpoint_files_hashed": 2,
        "tensor_inventory": _binding(run / "tensor-inventory.json"),
        "resources": _binding(run / "resources.jsonl"),
        **{
            k: config[k]
            for k in (
                "proposal",
                "feasibility_acceptance",
                "predecessor_config",
                "serialization_bound_amendment",
            )
        },
        **collector.FLAGS,
    }
    _write_json(run / "result.json", result)
    _write_json(
        run / "WORK-COMPLETE.json",
        {
            "schema": "olmo-granite-primary-capacity-paired-training-work-complete/v1",
            "pid": child,
            "completed_unix": 104.0,
            "config_sha256": result["config_sha256"],
            "result": _binding(run / "result.json"),
            **collector.FLAGS,
        },
    )
    (remote / "attempt-v1/run.log").write_text("")
    (remote / "attempt-v1/monitor.log").write_text("")
    script = collector.REMOTE_CHECK.replace(
        "validated=phase.validate_config(config,config_path,config_sha,snapshot(config_path))",
        "validated=read(root/'validated.json')",
    )
    script = script.replace(
        f"SCHEDULE_SHA='{collector.SCHEDULE_SHA256}'",
        f"SCHEDULE_SHA='{fixture_schedule_sha}'",
    )
    collector_exec = (
        "collector_path=code/'collect_training.py';collector=types.ModuleType('collector');"
        "collector.__file__=str(collector_path);exec(compile(snapshot(collector_path),"
        "str(collector_path),'exec'),collector.__dict__)"
    )
    script = script.replace(
        collector_exec,
        collector_exec
        + ";collector.RAW_TENSOR_BYTES={ARMS[0]:1,ARMS[1]:1}"
        + f";collector.PRODUCER_SHA256='{installed['training_phase.py']}'",
    )
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    nvidia = fakebin / "nvidia-smi"
    nvidia.write_text(
        "#!/bin/sh\nprintf '%s\\n' '"
        + collector.CUDA["gpu_uuid"]
        + ", "
        + str(collector.CUDA["protected_pid"])
        + ", 8192'\n"
    )
    nvidia.chmod(0o755)
    import subprocess

    completed = subprocess.run(
        [sys.executable, "-c", script, str(remote), json.dumps(installed)],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(fakebin) + os.pathsep + os.environ["PATH"]},
    )
    assert completed.returncode == 0, completed.stderr
    raw = completed.stdout.encode()
    payload = json.loads(raw)
    assert len(payload["files"]) == 35
    localroot = tmp_path / "local"
    (localroot / "upload-v1").mkdir(parents=True)
    (localroot / "upload-v1/protocol-h100-v1.json").write_bytes(
        (code / "protocol-h100-v1.json").read_bytes()
    )
    monkeypatch.setattr(collector, "ROOT", localroot)
    monkeypatch.setattr(
        collector, "RAW_TENSOR_BYTES", {arm: 1 for arm in collector.ARMS}
    )
    monkeypatch.setattr(collector, "SCHEDULE_SHA256", fixture_schedule_sha)
    decoded, receipt = collector.decode_remote_payload(raw, installed, remote, config)
    assert len(decoded) == 35 and receipt["new_endpoint_files_rehashed"] == 2
    forged = copy.deepcopy(payload)
    forged["closure"]["endpoints"][collector.ARMS[0]]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        collector.decode_remote_payload(
            json.dumps(forged).encode(), installed, remote, config
        )

    forged_recovery = copy.deepcopy(payload)
    controls_name = "run-v1/runtime-controls.json"
    controls = json.loads(
        base64.b64decode(forged_recovery["files"][controls_name]).decode()
    )
    controls["allocator_limit_bytes"] = (42 << 30) - 1
    controls_raw = (json.dumps(controls, sort_keys=True) + "\n").encode()
    forged_recovery["files"][controls_name] = base64.b64encode(controls_raw).decode()
    forged_recovery["closure"]["files"][controls_name] = collector.raw_binding(
        remote / "attempt-v1" / controls_name, controls_raw
    )
    with pytest.raises(ValueError, match="runtime controls"):
        collector.decode_remote_payload(
            json.dumps(forged_recovery).encode(), installed, remote, config
        )

    detached_exit = dict(lifecycle["exit.json"])
    detached_exit["started_unix"] = 101.5
    _write_json(remote / "attempt-v1/exit.json", detached_exit)
    (remote / "collector-once.claim").unlink()
    rejected = subprocess.run(
        [sys.executable, "-c", script, str(remote), json.dumps(installed)],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(fakebin) + os.pathsep + os.environ["PATH"]},
    )
    assert rejected.returncode != 0
    assert "lifecycle changed" in rejected.stderr
