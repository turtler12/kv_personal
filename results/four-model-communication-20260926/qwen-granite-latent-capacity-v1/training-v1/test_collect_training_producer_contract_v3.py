from __future__ import annotations

import copy
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
if "operate_training" not in sys.modules:
    operate = ModuleType("operate_training")
    setattr(
        operate,
        "REMOTE",
        Path("/remote/qwen-granite-latent-capacity-v1/training-v1"),
    )
    sys.modules["operate_training"] = operate


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collector = load(
    "latent_capacity_collector_test", HERE / "collect_training_producer_contract_v3.py"
)
phase = load("latent_capacity_phase_test", HERE / "training_phase.py")
builder = load("latent_capacity_builder_test", HERE / "build_training_bundle.py")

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
        "purpose": f"latent_capacity_{arm}_{'mapped' if cached else 'teacher'}",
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
        "schema": "qwen-granite-latent-capacity-paired-training-optimizer-state/v1",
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
    collector.validate_optimizer_state(optimizer(arm, 960), arm, 960)
    assert collector.PARAMETERS[collector.ARMS[1]][-2:] == [
        ("capacity_encoder", [40, 4096, 64]),
        ("capacity_decoder", [40, 64, 2048]),
    ]


def test_optimizer_rejects_wrong_group_or_shape() -> None:
    row = optimizer(collector.ARMS[1], 1)
    row["group"]["lr"] = 2e-5
    with pytest.raises(ValueError, match="optimizer state"):
        collector.validate_optimizer_state(row, collector.ARMS[1], 1)
    row = optimizer(collector.ARMS[1], 1)
    row["rows"][-2]["shape"] = [40, 16384, 64]
    with pytest.raises(ValueError, match="parameter inventory"):
        collector.validate_optimizer_state(row, collector.ARMS[1], 1)


def resource(pid: int = 101) -> dict[str, Any]:
    return {
        "stage": "fixed_capacity_control-update-1",
        "gpu": {
            "uuid": collector.CUDA["gpu_uuid"],
            "free_bytes": 60 << 30,
            "total_bytes": 96 << 30,
        },
        "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 1 << 30},
        "processes": [{"pid": pid, "used_bytes": 20 << 30}],
        "own_bytes": 20 << 30,
        "free_disk_bytes": 40 << 30,
        "unix": 10.0,
        "allocated_bytes": 10,
        "reserved_bytes": 20,
        "peak_allocated_bytes": 30,
        "peak_reserved_bytes": 40,
    }


def test_resource_and_admission_are_gh_owner_isolated() -> None:
    collector.validate_resource_row(resource(), 101)
    admission = {
        "schema": "qwen-granite-latent-capacity-paired-training-admission/v1",
        "gpu": {
            "uuid": collector.CUDA["gpu_uuid"],
            "free_bytes": 60 << 30,
            "total_bytes": 96 << 30,
        },
        "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 1 << 30},
        "processes": [],
        "own_bytes": 0,
        "free_disk_bytes": 40 << 30,
        "unix": 1.0,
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
        "schema": "qwen-granite-latent-capacity-paired-training-code-review/v1",
        "verdict": "APPROVE_FIXED_PAIRED_LATENT_CAPACITY_TRAINING_CODE",
        "approved": True,
        "files": files,
        **collector.FLAGS,
    }
    (root / "training-code-review-v1.json").write_text(json.dumps(review))
    monkeypatch.setattr(builder, "ROOT", root)
    config, payload = builder.inputs()
    assert set(config) == phase.TOP_KEYS
    assert config["schema"] == phase.CONFIG_SCHEMA
    assert (
        config["code"]["driver"]["sha256"]
        == hashlib.sha256((HERE / "training_phase.py").read_bytes()).hexdigest()
    )
    assert set(config["training"]["arm_order"]) == set(collector.ARMS)
    assert config["training"]["updates"] == collector.UPDATES
    assert Path(config["data"]["path"]).parent == builder.REMOTE
    assert "protocol-gh200-v1.json" not in payload


def test_upload_manifest_requires_final_producer(monkeypatch, tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    remote = Path("/remote/code-v1")
    members = {
        "training_phase.py": (HERE / "training_phase.py").read_bytes(),
        "collect_training.py": (
            HERE / "collect_training_producer_contract_v3.py"
        ).read_bytes(),
        "protocol-gh200-v1.json": b"{}",
    }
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
    (
        tmp_path / "paired-training-producer-contract-v3-collector-response.json"
    ).write_text("{}")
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
    for index, (name, shape) in enumerate(collector.FLOATING_STATE[arm]):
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
    recovery = {
        "original_collector_sha256": "4ece1fa69c3bac3e7a9d48b9e37404c88ec529aa129b5d8f9e5474f498c3957b",
        "failure_evidence_sha256": "c65a85dde70d12a8637d6377ae2055f5087a91e9def5647cae0d067f98061e8a",
        "v2_collector_sha256": "a3fb36fc12f74247d327e7f4cfb25350bea8f8f024820be9c7373a282d2ad000",
        "v2_test_sha256": "eaa65911aa0aecbc3aea7a5ce64e94fd29fcd7cb1b65de8504b3a4fffb262fe9",
        "v2_metadata_checker_sha256": "c7cab3443688aaecfa4d2ddf407d099f4493743c5034137d11ec27c52ab3a3b9",
        "v2_review_sha256": "939cce08b52087b5f0dcd03d8c6eeffed52b13dfbb090cd1b649669d04fa9b06",
        "v2_failure_sha256": "3a784682370b139725e4037de156b4d604ee56fa81d37b8e9429ddce6aa7b0f8",
        "collector_sha256": "a" * 64,
        "remote_script_sha256": "b" * 64,
        "review_sha256": "c" * 64,
    }
    _write_json(
        remote / "collector-once.claim",
        {"collector_sha256": recovery["original_collector_sha256"]},
    )
    monkeypatch.setattr(collector, "recovery_context", lambda _script: recovery)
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
    data_path = code / "data.json"
    _write_json(data_path, {"training_cases": cases, "training_order": order})
    start = tmp_path / "start.pt"
    seed = tmp_path / "seed.pt"
    start.write_bytes(b"start")
    seed.write_bytes(b"seed")
    accepted_model = _manifest(collector.ARMS[0])
    validated = {
        "data": {"training_cases": cases, "training_order": order},
        "source_manifest": {"records": records},
        "starting_manifest": _manifest(collector.ARMS[0]),
        "starting_accepted_stat": _stat(start),
        "seeded_accepted_stat": _stat(seed),
        "accepted_target_model_manifest": accepted_model,
    }
    _write_json(code / "validated.json", validated)
    config = dict.fromkeys(phase.TOP_KEYS)
    config.update(
        schema=phase.CONFIG_SCHEMA,
        cuda=collector.CUDA,
        timeout_seconds=3600,
        inner_timeout_seconds=3480,
        data=_binding(data_path),
        starting_checkpoint={"path": str(start)},
        seeded_control_checkpoint={"path": str(seed)},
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
        "latent_capture_acceptance",
        "prior_training_acceptance",
        "training_source_manifest",
    ):
        config[key] = {"path": f"/{key}", "bytes": 1, "sha256": "a" * 64}
    (tmp_path / "lock").write_text("")
    lock_stat = (tmp_path / "lock").stat()
    config["lock"] = {
        "path": str(tmp_path / "lock"),
        "device": lock_stat.st_dev,
        "inode": lock_stat.st_ino,
    }
    _write_json(code / "protocol-gh200-v1.json", config)
    (code / "training_phase.py").write_bytes((HERE / "training_phase.py").read_bytes())
    (code / "collect_training.py").write_bytes(
        (HERE / "collect_training.py").read_bytes()
    )
    installed = {
        name: hashlib.sha256((code / name).read_bytes()).hexdigest()
        for name in (
            "training_phase.py",
            "collect_training.py",
            "protocol-gh200-v1.json",
            "data.json",
        )
    }
    now = 100.0
    lifecycle = {
        "dispatch.json": {
            "schema": "qwen-granite-latent-capacity-paired-training-dispatch/v1",
            "monitor_pid": monitor_pid,
            "unix": now,
            "config_sha256": _binding(code / "protocol-gh200-v1.json")["sha256"],
            "output": str(run),
            **collector.FLAGS,
        },
        "monitor-launch.json": {
            "schema": "qwen-granite-latent-capacity-paired-training-monitor-launch/v1",
            "monitor_pid": monitor_pid,
            "unix": now,
            "config_sha256": _binding(code / "protocol-gh200-v1.json")["sha256"],
            "output": str(run),
            "arguments": [],
            **collector.FLAGS,
        },
        "launch.json": {
            "pid": child,
            "monitor_pid": monitor_pid,
            "started_unix": 101.0,
            "timeout_seconds": 3600,
            "config_sha256": _binding(code / "protocol-gh200-v1.json")["sha256"],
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
            "schema": "qwen-granite-latent-capacity-paired-training-run/v1",
            "pid": child,
            "started_unix": 102.0,
            "config_sha256": _binding(code / "protocol-gh200-v1.json")["sha256"],
            "worker_id": "gh200",
            "arm_order": list(collector.ARMS),
        },
    )
    _write_json(
        run / "admission.json",
        {
            "schema": "qwen-granite-latent-capacity-paired-training-admission/v1",
            "gpu": {
                "uuid": collector.CUDA["gpu_uuid"],
                "free_bytes": 60 << 30,
                "total_bytes": 96 << 30,
            },
            "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 0},
            "processes": [],
            "own_bytes": 0,
            "free_disk_bytes": 40 << 30,
            "unix": 102.0,
        },
    )
    _write_json(
        run / "runtime-controls.json",
        {
            "schema": "qwen-granite-latent-capacity-paired-training-runtime-controls/v1",
            "seed": phase.SEED,
            "arm_order": list(collector.ARMS),
            "cuda_visible_devices": collector.CUDA["gpu_uuid"],
            "cublas_workspace_config": ":4096:8",
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "allocator_limit_bytes": 44 << 30,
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
        endpoint_tensor = armroot / f"adapter-endpoint-{arm}-03456.pt"
        endpoint_tensor.write_bytes(arm.encode())
        endpoint = {
            "schema": "qwen-granite-latent-capacity-paired-training-checkpoint/v1",
            "label": f"{arm}_endpoint_03456",
            "step": 3456,
            "prior_updates": 2496,
            "added_updates": 960,
            "cumulative_updates": 3456,
            "optimizer_steps": 960,
            "fresh_optimizer": True,
            "optimizer_state_resumed": False,
            "dimensions": phase.DIMENSIONS,
            "mapping": "normalized_depth",
            "seed": phase.SEED,
            "objective": "pure_kl",
            "checkpoint": _binding(endpoint_tensor),
            "raw_tensor_bytes": 278282560 if arm == collector.ARMS[0] else 341197120,
            "serialized_bytes_maximum": 1 << 20,
            "adapter_manifest": _manifest(arm),
            **collector.FLAGS,
        }
        _write_json(armroot / f"adapter-endpoint-{arm}-03456.json", endpoint)
        change = {
            "schema": "qwen-granite-latent-capacity-paired-endpoint-change-proof/v1",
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
            "schema": "qwen-granite-latent-capacity-paired-historical-identities/v1",
            "arm": arm,
            "starting": {"before": _stat(start), "after": _stat(start)},
            "seeded": {"before": _stat(seed), "after": _stat(seed)},
            "historical_tensor_files_hashed": 0,
            **collector.FLAGS,
        }
        _write_json(armroot / "historical-checkpoint-identities.json", historical)
        summary = {
            "schema": "qwen-granite-latent-capacity-paired-training-arm-summary/v1",
            "arm": arm,
            "updates": 960,
            "objective": "pure_kl",
            "schedule_sha256": collector.SCHEDULE_SHA256,
            "prior_updates": 2496,
            "cumulative_updates": 3456,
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
            "endpoint": _binding(armroot / f"adapter-endpoint-{arm}-03456.json"),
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
            "schema": "qwen-granite-latent-capacity-paired-training-endpoint-frozen/v1",
            "arm": arm,
            "endpoint": arm_results[arm]["endpoint"],
            "summary": arm_results[arm]["summary"],
            "endpoint_change_proof": arm_results[arm]["endpoint_change_proof"],
            "final_optimizer_state": arm_results[arm]["optimizer_state_final"],
            "updates": 960,
            "cumulative_updates": 3456,
            "evaluation_observed": False,
            **collector.FLAGS,
        }
        _write_json(armroot / "ENDPOINT-FROZEN.json", frozen)
        arm_results[arm]["endpoint_frozen"] = _binding(armroot / "ENDPOINT-FROZEN.json")
        endpoints.append(arm_results[arm]["endpoint"])
        cleanups[arm] = _binding(armroot / "cleanup.json")
    inventory = {
        "schema": "qwen-granite-latent-capacity-paired-training-tensor-inventory/v1",
        "records": endpoints,
        "new_tensor_files": 2,
        "historical_tensor_files_hashed": 0,
        **collector.FLAGS,
    }
    _write_json(run / "tensor-inventory.json", inventory)
    result = {
        "schema": "qwen-granite-latent-capacity-paired-training-result/v1",
        "config_sha256": _binding(code / "protocol-gh200-v1.json")["sha256"],
        "arm_order": list(collector.ARMS),
        "arms": arm_results,
        "endpoints": endpoints,
        "cleanups": cleanups,
        "updates_per_arm": 960,
        "optimizer_steps": 1920,
        "prior_updates": 2496,
        "cumulative_updates": 3456,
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
                "latent_capture_acceptance",
                "prior_training_acceptance",
                "data",
                "training_source_manifest",
            )
        },
        **collector.FLAGS,
    }
    _write_json(run / "result.json", result)
    _write_json(
        run / "WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-latent-capacity-paired-training-work-complete/v1",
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
        "validated=phase.validate_config(config,config_path,config_sha)",
        "validated=read(code/'validated.json')",
    ).replace(
        "if installed.get('training_phase.py')!='5c1a5cbb1b471fd107eb12ed861c217d318b72722ab21ff8e0e081f879778599'",
        f"if installed.get('training_phase.py')!='{installed['training_phase.py']}'",
    )
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    nvidia = fakebin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\nexit 0\n")
    nvidia.chmod(0o755)
    import subprocess

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(remote),
            json.dumps(installed),
            json.dumps(recovery),
        ],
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
    (localroot / "upload-v1/protocol-gh200-v1.json").write_bytes(
        (code / "protocol-gh200-v1.json").read_bytes()
    )
    (localroot / "upload-v1/data.json").write_bytes(data_path.read_bytes())
    monkeypatch.setattr(collector, "ROOT", localroot)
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
    controls["allocator_limit_bytes"] = (44 << 30) - 1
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
    (remote / "producer-contract-v3-collector-once.claim").unlink()
    rejected = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(remote),
            json.dumps(installed),
            json.dumps(recovery),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(fakebin) + os.pathsep + os.environ["PATH"]},
    )
    assert rejected.returncode != 0
    assert "lifecycle changed" in rejected.stderr


def test_actual_producer_signature_and_frozen_cuda_contract_match():
    import inspect

    parameters = list(inspect.signature(phase.validate_config).parameters)
    assert parameters == ["config", "path", "claimed"]
    config = json.loads((HERE / "protocol-gh200-v1.json").read_bytes())
    assert config["cuda"] == collector.CUDA
    assert (
        "validated=phase.validate_config(config,config_path,config_sha)"
        in collector.REMOTE_CHECK
    )
    assert "collector.CUDA['allocator_limit_bytes']=44<<30" in collector.REMOTE_CHECK
    assert (
        hashlib.sha256((HERE / "collect_training.py").read_bytes()).hexdigest()
        == "4ece1fa69c3bac3e7a9d48b9e37404c88ec529aa129b5d8f9e5474f498c3957b"
    )


def test_metadata_only_script_stops_before_endpoint_hashing_and_creates_no_claim():
    checker = load(
        "producer_contract_metadata_checker", HERE / "check_training_metadata_v3.py"
    )
    script = checker.metadata_only_script(collector)
    compile(script, "metadata-prehash", "exec")
    assert "O_CREAT" not in script
    assert "for arm,endpoint,path in endpoint_rows:" not in script
    assert "endpoint-hash-complete" not in script
    assert "source_stats.append(observed)" in script
    assert "'endpoint_files_hashed':0" in script
    assert "\nclaim=root/" not in script
    assert "oldclaim=root/'collector-once.claim'" in script
    assert "FLAGS={'quality_certified':False" in script


def test_metadata_only_script_executes_flags_and_original_claim_validation(
    tmp_path: Path,
):
    checker = load(
        "producer_contract_metadata_checker_execution",
        HERE / "check_training_metadata_v3.py",
    )
    script = checker.metadata_only_script(collector)
    prefix = script[: script.index("CUDA=")]
    recovery = {
        "original_collector_sha256": "4ece1fa69c3bac3e7a9d48b9e37404c88ec529aa129b5d8f9e5474f498c3957b",
        "failure_evidence_sha256": "c65a85dde70d12a8637d6377ae2055f5087a91e9def5647cae0d067f98061e8a",
        "v2_collector_sha256": "a3fb36fc12f74247d327e7f4cfb25350bea8f8f024820be9c7373a282d2ad000",
        "v2_test_sha256": "eaa65911aa0aecbc3aea7a5ce64e94fd29fcd7cb1b65de8504b3a4fffb262fe9",
        "v2_metadata_checker_sha256": "c7cab3443688aaecfa4d2ddf407d099f4493743c5034137d11ec27c52ab3a3b9",
        "v2_review_sha256": "939cce08b52087b5f0dcd03d8c6eeffed52b13dfbb090cd1b649669d04fa9b06",
        "v2_failure_sha256": "3a784682370b139725e4037de156b4d604ee56fa81d37b8e9429ddce6aa7b0f8",
        "collector_sha256": "a" * 64,
        "remote_script_sha256": "b" * 64,
        "review_sha256": "c" * 64,
    }
    _write_json(
        tmp_path / "collector-once.claim",
        {"collector_sha256": recovery["original_collector_sha256"]},
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            prefix + "\nprint(json.dumps(FLAGS,sort_keys=True))\n",
            str(tmp_path),
            "{}",
            json.dumps(recovery),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == collector.FLAGS
    assert not (tmp_path / "producer-contract-v3-collector-once.claim").exists()

    _write_json(
        tmp_path / "collector-once.claim",
        {"collector_sha256": "d" * 64},
    )
    rejected = subprocess.run(
        [
            sys.executable,
            "-c",
            prefix,
            str(tmp_path),
            "{}",
            json.dumps(recovery),
        ],
        capture_output=True,
        text=True,
    )
    assert rejected.returncode != 0
    assert "original failed claim changed" in rejected.stderr


def test_real_producer_validator_invocation_uses_supported_signature(tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}\n")
    with pytest.raises(phase.TrainingPhaseError):
        phase.validate_config(
            {}, config, hashlib.sha256(config.read_bytes()).hexdigest()
        )


def test_prehash_acceptance_binds_exact_response_review_and_configuration(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(collector, "ROOT", tmp_path)
    script = "metadata-only"
    script_sha = hashlib.sha256(script.encode()).hexdigest()
    recovery = {
        key: str(index) * 64
        for index, key in enumerate(
            (
                "original_collector_sha256",
                "failure_evidence_sha256",
                "v2_collector_sha256",
                "v2_test_sha256",
                "v2_metadata_checker_sha256",
                "v2_review_sha256",
                "v2_failure_sha256",
                "collector_sha256",
                "remote_script_sha256",
                "review_sha256",
            )
        )
    }
    prehash_recovery = {**recovery, "remote_script_sha256": script_sha}
    response_path = tmp_path / "prehash-producer-contract-v3-response.json"
    payload = {
        "recovery": prehash_recovery,
        "config_sha256": "a" * 64,
        "contains_tensors": False,
        "endpoint_files_hashed": 0,
        "historical_tensor_files_hashed": 0,
    }
    response_path.write_text(json.dumps(payload))
    receipt_path = tmp_path / "prehash-producer-contract-v3-validation.json"
    receipt = {
        "schema": "qwen-granite-paired-training-producer-contract-v3-prehash/v1",
        "verdict": "PASS_ACTUAL_METADATA_REPLAY_BEFORE_ENDPOINT_HASHES",
        "collector_sha256": recovery["collector_sha256"],
        "remote_script_sha256": script_sha,
        "recovery": prehash_recovery,
        "config_sha256": "a" * 64,
        "response": collector.raw_binding(response_path, response_path.read_bytes()),
        "endpoint_files_hashed": 0,
        "historical_tensor_files_hashed": 0,
        "metadata_files": 35,
        "source_files_statted": 960,
        **collector.FLAGS,
    }
    receipt_path.write_text(json.dumps(receipt))
    collector.validate_prehash_acceptance(recovery, script, "a" * 64)
    for key, value in (
        ("config_sha256", "b" * 64),
        ("recovery", {**prehash_recovery, "review_sha256": "c" * 64}),
        ("response", {**receipt["response"], "sha256": "d" * 64}),
        ("source_files_statted", 959),
        ("historical_tensor_files_hashed", False),
        ("quality_certified", True),
    ):
        receipt_path.write_text(json.dumps({**receipt, key: value}))
        with pytest.raises(ValueError, match="prehash acceptance"):
            collector.validate_prehash_acceptance(recovery, script, "a" * 64)
    receipt_path.write_text(json.dumps(receipt))
    response_path.write_text(json.dumps({**payload, "config_sha256": "b" * 64}))
    with pytest.raises(ValueError, match="prehash acceptance"):
        collector.validate_prehash_acceptance(recovery, script, "a" * 64)
