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

HERE = Path(__file__).resolve().parent
if "operate_training" not in sys.modules:
    operate = ModuleType("operate_training")
    setattr(
        operate,
        "REMOTE",
        Path("/remote/qwen-granite-cache-supervision-v1/training-v1"),
    )
    sys.modules["operate_training"] = operate


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collector = load("cache_supervision_collector_test", HERE / "collect_training.py")
phase = load("cache_supervision_phase_test", HERE / "training_phase.py")
builder = load("cache_supervision_builder_test", HERE / "build_training_bundle.py")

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
        "purpose": f"cache_supervision_{arm}_{'mapped' if cached else 'teacher'}",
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
        gradients.append(
            {
                "name": name,
                "shape": shape,
                "norm": 1.0,
                "sha256": hashlib.sha256(f"{arm}:{step}:{name}".encode()).hexdigest(),
                "finite": True,
            }
        )
    measured = {
        "objective": collector.OBJECTIVES[arm],
        "ce": 1.0,
        "kl_native_to_mapped": 0.25,
        "normalized_prefix_cache_mse": 0.5,
        "cache_supervision_contribution": 0.01 if arm == collector.ARMS[1] else 0.0,
        "objective_arithmetic_raw_equal": True,
        "loss": 0.26 if arm == collector.ARMS[1] else 0.25,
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
        (lambda row: row.update(cache_supervision_contribution=0.0), "arithmetic"),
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
        "schema": "qwen-granite-cache-supervision-paired-training-optimizer-state/v1",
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
def test_optimizer_inventory_matches_actual_base_geometry(arm: str) -> None:
    collector.validate_optimizer_state(optimizer(arm, 960), arm, 960)
    assert (
        collector.PARAMETERS[collector.ARMS[1]]
        == collector.PARAMETERS[collector.ARMS[0]]
    )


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
        "stage": "pure_kl_control-update-1",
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
        "schema": "qwen-granite-cache-supervision-paired-training-admission/v1",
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


def test_builder_and_producer_contract_names_are_aligned() -> None:
    assert "training_phase.py" in builder.REVIEWED
    assert "collect_training.py" in builder.REVIEWED
    assert (
        phase.CONFIG_SCHEMA
        == "qwen-granite-cache-supervision-paired-training-config/v1"
    )
    assert (
        phase.RESULT_SCHEMA
        == "qwen-granite-cache-supervision-paired-training-result/v1"
    )
    assert collector.ARMS == ("pure_kl_control", "kl_cache_0p02_treatment")


def test_upload_manifest_requires_final_producer(monkeypatch, tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    remote = Path("/remote/code-v1")
    members: dict[str, bytes] = {
        "training_phase.py": (HERE / "training_phase.py").read_bytes(),
        "collect_training.py": (HERE / "collect_training.py").read_bytes(),
        "bounded_launcher.py": b"launcher",
        **{f"input-{index:02d}.json": b"{}" for index in range(42)},
        "training-code-review-v1.json": b"{}",
        "operate_training.py": b"operator",
        "build_training_bundle.py": b"builder",
    }
    protocol = {
        "fixture_bindings": [
            collector.raw_binding(remote / name, raw)
            for name, raw in members.items()
            if name
            not in {
                "training-code-review-v1.json",
                "operate_training.py",
                "build_training_bundle.py",
            }
        ]
    }
    members["protocol-gh200-v1.json"] = json.dumps(protocol).encode()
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
    assert len(installed) == 49
    missing = copy.deepcopy(manifest)
    missing["files"].pop("input-00.json")
    with pytest.raises(ValueError, match="inventory"):
        collector.validate_upload_manifest(json.dumps(missing).encode(), stage, remote)
    extra_path = stage / "extra.json"
    extra_path.write_bytes(b"{}")
    extra = copy.deepcopy(manifest)
    extra["files"]["extra.json"] = collector.raw_binding(remote / "extra.json", b"{}")
    with pytest.raises(ValueError, match="inventory"):
        collector.validate_upload_manifest(json.dumps(extra).encode(), stage, remote)
    (stage / "training_phase.py").write_bytes(b"x" * len(members["training_phase.py"]))
    manifest["files"]["training_phase.py"] = collector.raw_binding(
        remote / "training_phase.py", (stage / "training_phase.py").read_bytes()
    )
    with pytest.raises(ValueError, match="reviewed producer"):
        collector.validate_upload_manifest(json.dumps(manifest).encode(), stage, remote)


def test_actual_builder_protocol_gate_rejects_coherent_scientific_mutation(
    monkeypatch, tmp_path: Path
) -> None:
    remote_root = Path("/remote/training-v1")
    remote_code = remote_root / "code-v1"
    placeholder = {"path": "/metadata.json", "bytes": 2, "sha256": "a" * 64}
    config: dict[str, Any] = dict.fromkeys(phase.TOP_KEYS, placeholder)
    helper_names = sorted(phase.HELPERS)
    helpers = {
        name: {
            "path": str(remote_code / f"helper-{name}.py"),
            "bytes": 2,
            "sha256": hashlib.sha256(name.encode()).hexdigest(),
        }
        for name in helper_names
    }
    helpers["feasibility_phase"] = {
        **helpers["feasibility_phase"],
        "sha256": phase.FEASIBILITY_PRODUCER_SHA256,
    }
    code = {
        name: {
            "path": str(remote_code / filename),
            "bytes": 2,
            "sha256": hashlib.sha256(name.encode()).hexdigest(),
        }
        for name, filename in {
            "driver": "training_phase.py",
            "launcher": "bounded_launcher.py",
            "collector": "collect_training.py",
        }.items()
    }
    code["driver"]["sha256"] = collector.PRODUCER_SHA256
    config.update(
        schema=phase.CONFIG_SCHEMA,
        worker_id="gh200",
        seed=phase.SEED,
        helpers=helpers,
        code=code,
        objective_switch=helpers["objective_switch"],
        timeout_seconds=3600,
        inner_timeout_seconds=3480,
        dimensions=phase.DIMENSIONS,
        models={
            "source": {
                "alias": "qwen3",
                "identity": phase.SOURCE_IDENTITY,
                "artifact_manifest_sha256": phase.SOURCE_ARTIFACT,
                "load_dtype": "float16",
                "execution_dtype": "float32",
            },
            "target": {
                "alias": "granite",
                "identity": phase.TARGET_IDENTITY,
                "artifact_manifest_sha256": phase.TARGET_ARTIFACT,
                "load_dtype": "bfloat16",
                "execution_dtype": "float32",
            },
        },
        training={
            "updates": 960,
            "epochs": 1,
            "cases": 960,
            "objectives": {
                "pure_kl_control": "pure_kl",
                "kl_cache_0p02_treatment": "kl_cache_0p02_treatment",
            },
            "scored_tokens": 64,
            "prior_updates": 2496,
            "added_updates": 960,
            "cumulative_updates": 3456,
            "optimizer_steps": 960,
            "total_optimizer_steps": 1920,
            "fresh_optimizer": True,
            "optimizer_state_resumed": False,
            "arm_order": list(collector.ARMS),
            "endpoint_labels": [f"{arm}_endpoint_03456" for arm in collector.ARMS],
        },
        tensor_budget={
            "endpoint_bytes_maximum": 1 << 30,
            "control_endpoint_serialized_bytes_maximum": 311_836_992,
            "treatment_endpoint_serialized_bytes_maximum": 311_836_992,
            "pair_endpoint_serialized_bytes_maximum": 623_673_984,
            "source_serialized_bytes_maximum": 140_397_055_533,
            "study_serialized_bytes_maximum": 172_609_310_253,
            "minimum_free_bytes": 172_609_310_253,
            "disk_reserve_bytes": 30 << 30,
        },
        serialization_sources={
            name: {"path": f"/{name}", "bytes": 1, "sha256": digest}
            for name, digest in phase.SERIALIZATION_SOURCE_SHA256.items()
        },
        cuda=collector.CUDA,
        lock={
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        },
        output_root=str(remote_root / "attempt-v1"),
        flags=collector.FLAGS,
    )
    config_raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    files = {"training_phase.py": (HERE / "training_phase.py").read_bytes()}
    stage = tmp_path / "upload-v1"
    stage.mkdir()
    for name, raw in files.items():
        (stage / name).write_bytes(raw)
    monkeypatch.setattr(collector, "ROOT", tmp_path)
    installed = {
        **{Path(record["path"]).name: record["sha256"] for record in helpers.values()},
        **{Path(record["path"]).name: record["sha256"] for record in code.values()},
        "protocol-gh200-v1.json": hashlib.sha256(config_raw).hexdigest(),
    }
    installed["training_phase.py"] = collector.PRODUCER_SHA256
    collector.validate_protocol_contract(config, config_raw, installed, remote_root)
    hostile = copy.deepcopy(config)
    hostile["training"]["scored_tokens"] = 63
    hostile_raw = (json.dumps(hostile, sort_keys=True) + "\n").encode()
    with pytest.raises(ValueError, match="scientific contract"):
        collector.validate_protocol_contract(
            hostile,
            hostile_raw,
            {
                **installed,
                "protocol-gh200-v1.json": hashlib.sha256(hostile_raw).hexdigest(),
            },
            remote_root,
        )
    extra = copy.deepcopy(config)
    extra["unreviewed"] = True
    extra_raw = (json.dumps(extra, sort_keys=True) + "\n").encode()
    with pytest.raises(ValueError, match="scientific contract"):
        collector.validate_protocol_contract(
            extra,
            extra_raw,
            {
                **installed,
                "protocol-gh200-v1.json": hashlib.sha256(extra_raw).hexdigest(),
            },
            remote_root,
        )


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


def test_publish_exclusive_does_not_delete_postlink_replacement(
    monkeypatch, tmp_path: Path
) -> None:
    original_link = os.link
    competitor = b"competitor"

    def swap_after_link(source: Path, destination: Path) -> None:
        original_link(source, destination)
        Path(destination).unlink()
        Path(destination).write_bytes(competitor)

    monkeypatch.setattr(os, "link", swap_after_link)
    output = tmp_path / "receipt.json"
    with pytest.raises(RuntimeError, match="replaced"):
        collector.publish_exclusive(output, b"reviewed")
    assert output.read_bytes() == competitor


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
    (tmp_path / "paired-training-collector-response-v1.json").write_text("{}")
    with pytest.raises(RuntimeError, match="durable claim"):
        collector._collect()


def test_durable_claim_rejects_tamper_and_same_size_replacement(tmp_path: Path) -> None:
    path = tmp_path / "claim"
    expected = b'{"schema":"reviewed"}\n'
    path.write_bytes(expected)
    identity = collector.read_claim(path, expected)
    path.write_bytes(b"x" * len(expected))
    with pytest.raises(RuntimeError, match="claim changed"):
        collector.read_claim(path, expected)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(expected)
    replacement.replace(path)
    with pytest.raises(RuntimeError, match="identity changed"):
        collector.revalidate_identity(path, identity)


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
    for name, shape in collector.FLOAT_STATE:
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


def test_endpoint_manifest_uses_exact_roster_float_state_contract() -> None:
    value = _manifest(collector.ARMS[0])
    collector.validate_endpoint_manifest(value)
    assert [row["name"] for row in value["tensors"]] == [
        name for name, _ in collector.FLOAT_STATE
    ]
    hostile = copy.deepcopy(value)
    hostile["tensors"][0]["device"] = "cuda:0"
    body = {key: hostile[key] for key in ("tensor_count", "finite", "tensors")}
    hostile["manifest_sha256"] = collector.canonical(body)
    with pytest.raises(ValueError, match="manifest tensor"):
        collector.validate_endpoint_manifest(hostile)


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
        "runtime_serialization_amendment",
        "runtime_serialization_review",
        "feasibility_acceptance",
        "cache_capture_acceptance",
        "prior_training_acceptance",
    ):
        config[key] = {"path": f"/{key}", "bytes": 1, "sha256": "a" * 64}
    staged_inputs = {
        "training_source_manifest": {"records": records},
        "starting_adapter_manifest": validated["starting_manifest"],
        "accepted_target_model_manifest": accepted_model,
        "prior_training_physical_closure": {
            "endpoint_stat": _stat(start),
            "seeded_control_stat": _stat(seed),
        },
    }
    for key, value in staged_inputs.items():
        path = code / f"{key}.json"
        _write_json(path, value)
        config[key] = _binding(path)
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
            "schema": "qwen-granite-cache-supervision-paired-training-dispatch/v1",
            "monitor_pid": monitor_pid,
            "unix": now,
            "config_sha256": _binding(code / "protocol-gh200-v1.json")["sha256"],
            "output": str(run),
            **collector.FLAGS,
        },
        "monitor-launch.json": {
            "schema": "qwen-granite-cache-supervision-paired-training-monitor-launch/v1",
            "monitor_pid": monitor_pid,
            "unix": now,
            "config_sha256": _binding(code / "protocol-gh200-v1.json")["sha256"],
            "output": str(run),
            "arguments": [
                "/home/ubuntu/model-mesh-20260926/venv/bin/python",
                str(code / "bounded_launcher.py"),
                "--config",
                str(code / "protocol-gh200-v1.json"),
                "--config-sha256",
                _binding(code / "protocol-gh200-v1.json")["sha256"],
                "--monitor",
            ],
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
            "schema": "qwen-granite-cache-supervision-paired-training-run/v1",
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
            "schema": "qwen-granite-cache-supervision-paired-training-admission/v1",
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
            **collector.FLAGS,
        },
    )
    _write_json(
        run / "runtime-controls.json",
        {
            "schema": "qwen-granite-cache-supervision-paired-training-runtime-controls/v1",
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
            "schema": "qwen-granite-cache-supervision-paired-training-checkpoint/v1",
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
            "objective": arm,
            "checkpoint": _binding(endpoint_tensor),
            "raw_tensor_bytes": 278282560,
            "serialized_bytes_maximum": 1 << 20,
            "adapter_manifest": _manifest(arm),
            **collector.FLAGS,
        }
        _write_json(armroot / f"adapter-endpoint-{arm}-03456.json", endpoint)
        change = {
            "schema": "qwen-granite-cache-supervision-paired-endpoint-change-proof/v1",
            "arm": arm,
            "starting_manifest_sha256": validated["starting_manifest"][
                "manifest_sha256"
            ],
            "endpoint_manifest_sha256": endpoint["adapter_manifest"]["manifest_sha256"],
            "base_tensors": 13,
            "added_tensors": 0,
            "changed_base_tensors": 1,
            **collector.FLAGS,
        }
        _write_json(armroot / "endpoint-change-proof.json", change)
        historical = {
            "schema": "qwen-granite-cache-supervision-paired-historical-identities/v1",
            "arm": arm,
            "starting": {"before": _stat(start), "after": _stat(start)},
            "seeded": {"before": _stat(seed), "after": _stat(seed)},
            "historical_tensor_files_hashed": 0,
            **collector.FLAGS,
        }
        _write_json(armroot / "historical-checkpoint-identities.json", historical)
        summary = {
            "schema": "qwen-granite-cache-supervision-paired-training-arm-summary/v1",
            "arm": arm,
            "updates": 960,
            "objective": arm,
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
            "schema": "qwen-granite-cache-supervision-paired-training-endpoint-frozen/v1",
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
        "schema": "qwen-granite-cache-supervision-paired-training-tensor-inventory/v1",
        "records": endpoints,
        "new_tensor_files": 2,
        "historical_tensor_files_hashed": 0,
        **collector.FLAGS,
    }
    _write_json(run / "tensor-inventory.json", inventory)
    result = {
        "schema": "qwen-granite-cache-supervision-paired-training-result/v1",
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
                "runtime_serialization_amendment",
                "runtime_serialization_review",
                "feasibility_acceptance",
                "cache_capture_acceptance",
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
            "schema": "qwen-granite-cache-supervision-paired-training-work-complete/v1",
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
        "validated=read(code/'validated.json')",
    ).replace(
        "if installed.get('training_phase.py')!='c041ee5b699e117536edbf6c7277b6ba9fd307a47aa601f7a214f57fd7d05172'",
        f"if installed.get('training_phase.py')!='{installed['training_phase.py']}'",
    )
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    nvidia = fakebin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\nexit 0\n")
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
    (localroot / "upload-v1/protocol-gh200-v1.json").write_bytes(
        (code / "protocol-gh200-v1.json").read_bytes()
    )
    (localroot / "upload-v1/data.json").write_bytes(data_path.read_bytes())
    for key in staged_inputs:
        source = code / f"{key}.json"
        (localroot / "upload-v1" / source.name).write_bytes(source.read_bytes())
    monkeypatch.setattr(collector, "ROOT", localroot)
    monkeypatch.setattr(collector, "validate_protocol_contract", lambda *_args: None)
    config_raw = (code / "protocol-gh200-v1.json").read_bytes()
    decoded, receipt = collector.decode_remote_payload(
        raw, installed, remote, config, config_raw
    )
    assert len(decoded) == 35 and receipt["new_endpoint_files_rehashed"] == 2
    forged = copy.deepcopy(payload)
    forged["closure"]["endpoints"][collector.ARMS[0]]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        collector.decode_remote_payload(
            json.dumps(forged).encode(), installed, remote, config, config_raw
        )

    forged_source = copy.deepcopy(payload)
    forged_source["closure"]["source_stat_identities"][0] = dict(
        forged_source["closure"]["source_stat_identities"][0], inode=999999
    )
    with pytest.raises(ValueError, match="historical identity crosslink"):
        collector.decode_remote_payload(
            json.dumps(forged_source).encode(), installed, remote, config, config_raw
        )

    forged_model = copy.deepcopy(payload)
    model_name = f"run-v1/{collector.ARMS[0]}/model-after.json"
    model = json.loads(base64.b64decode(forged_model["files"][model_name]))
    model["manifest_sha256"] = "0" * 64
    model_raw = (json.dumps(model, sort_keys=True) + "\n").encode()
    forged_model["files"][model_name] = base64.b64encode(model_raw).decode()
    forged_model["closure"]["files"][model_name] = collector.raw_binding(
        remote / "attempt-v1" / model_name, model_raw
    )
    with pytest.raises(ValueError, match="endpoint evidence"):
        collector.decode_remote_payload(
            json.dumps(forged_model).encode(), installed, remote, config, config_raw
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
            json.dumps(forged_recovery).encode(), installed, remote, config, config_raw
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
