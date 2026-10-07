from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import types
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


phase = load(ROOT / "training_phase.py", "fresh_map_matched_training_phase_test")
trainer = load(ROOT / "train_initialized_arm.py", "fresh_map_matched_arm_test")
initializer = load(ROOT.parent / "exact_map_initializer.py", "accepted_exact_map_test")


def test_fixed_paired_training_contract_and_budgets() -> None:
    assert phase.TRAINING == {
        "arms": list(phase.ARMS),
        "objectives": {arm: "pure_kl" for arm in phase.ARMS},
        "cases_per_arm": 960,
        "updates_per_arm": 960,
        "total_updates": 1920,
        "scored_tokens": 64,
        "seed": 2026100222,
        "schedule_sha256": "c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32",
        "fresh_optimizer_per_arm": True,
        "optimizer_state_resumed": False,
        "save_only_final_endpoints": True,
        "endpoint_labels": [f"{arm}_endpoint_00960" for arm in phase.ARMS],
        "optimizer": {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "foreach": False,
            "clip_norm": 1.0,
        },
    }
    assert phase.TENSOR_BUDGET == {
        "endpoint_bytes_maximum": 311836992,
        "pair_endpoint_serialized_bytes_maximum": 623673984,
        "new_tensor_files": 2,
        "historical_tensor_files_hashed": 0,
        "minimum_free_bytes": (30 << 30) + 623673984,
        "disk_reserve_bytes": 30 << 30,
    }
    assert set(phase.BASE_HELPERS) == {
        "continuation_scoring",
        "fit_probe",
        "mesh_adapter",
        "mesh_architectures",
        "mesh_rendering",
        "resource_guard",
        "roster_runtime",
        "selected_layer_training",
        "train_core",
        "transfer_runtime",
    }


def test_fresh_update_and_optimizer_proofs_do_not_inherit_2496() -> None:
    assert trainer.MAP_SHA256 == {
        trainer.ARMS[0]: initializer.NORMALIZED_DEPTH_SHA256,
        trainer.ARMS[1]: initializer.EVALUATED_DIRECT_SHA256,
    }
    row = trainer._training_update_row(
        {"step": 17, "epoch": 1, "case_id": "case"}, {"loss": 1.0}
    )
    assert row["prior_updates"] == 0
    assert row["cumulative_update"] == 17
    inherited = {
        "schema": "old",
        "parameters": 1,
        "expected_step": 17,
        "rows": [],
        "group": {},
        **trainer.FLAGS,
    }
    reference = type(
        "Reference",
        (),
        {"optimizer_state_proof": staticmethod(lambda *_args: inherited)},
    )
    proof = trainer._optimizer_state_proof(
        reference, object(), object(), object(), trainer.ARMS[0], 17
    )
    assert proof["schema"] == (
        "qwen-granite-fresh-map-initialization-training-optimizer-state/v1"
    )
    assert proof["arm"] == trainer.ARMS[0]
    assert proof["prior_updates"] == 0
    assert proof["cumulative_update"] == 17


def test_prerequisite_path_is_bounded_to_32_plus_960_stats() -> None:
    tree = ast.parse((ROOT / "training_phase.py").read_bytes())
    validate = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "validate_prerequisites"
    )
    calls = {
        node.func.attr
        for node in ast.walk(validate)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "validate_prerequisites" not in calls
    assert (
        "validate_config" in calls
    )  # Stage1 envelope only; no Stage1 prerequisite scan.
    source = (ROOT / "training_phase.py").read_text()
    assert '"historical_tensor_files_statted": 992' in source
    assert '"historical_tensor_files_hashed": 0' in source


def test_validate_config_rejects_cuda_or_lock_drift(tmp_path: Path) -> None:
    # Bindings can be empty regular metadata for this structural gate; content replay is separate.
    raw_file = tmp_path / "binding.json"
    raw_file.write_text("{}\n")
    bound = phase.binding(raw_file.read_bytes(), raw_file)
    config = {key: bound for key in phase.TOP_KEYS}
    config.update(
        schema=phase.CONFIG_SCHEMA,
        worker_id="gh200",
        seed=phase.SEED,
        helpers={name: bound for name in phase.BASE_HELPERS},
        code={name: bound for name in ("driver", "launcher", "collector")},
        training=phase.TRAINING,
        cuda=phase.CUDA,
        lock=phase.LOCK,
        tensor_budget=phase.TENSOR_BUDGET,
        output_root=phase.OUTPUT_ROOT,
        timeout_seconds=3600,
        inner_timeout_seconds=3480,
        flags=phase.FLAGS,
    )
    encoded = ("{}\n").encode()
    # Exercise the structural predicate using a canonical config serialization.
    import hashlib
    import json

    encoded = (
        json.dumps(config, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    phase.validate_config(config, encoded, hashlib.sha256(encoded).hexdigest())
    changed = dict(config)
    changed["lock"] = {**phase.LOCK, "inode": phase.LOCK["inode"] + 1}
    changed_raw = (
        json.dumps(changed, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    with pytest.raises(phase.TrainingPhaseError, match="config changed"):
        phase.validate_config(
            changed, changed_raw, hashlib.sha256(changed_raw).hexdigest()
        )


def test_prearm_cuda_failure_runs_strict_zero_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    class Cuda:
        @staticmethod
        def manual_seed_all(_seed: int) -> None:
            return None

        @staticmethod
        def set_device(_device: int) -> None:
            events.append("cuda-set")

        @staticmethod
        def get_device_properties(_device: int) -> Any:
            return types.SimpleNamespace(total_memory=100)

        @staticmethod
        def set_per_process_memory_fraction(_fraction: float, _device: int) -> None:
            return None

    torch = types.SimpleNamespace(
        cuda=Cuda(),
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True)),
            cudnn=types.SimpleNamespace(allow_tf32=True),
        ),
        use_deterministic_algorithms=lambda _value: None,
        manual_seed=lambda _seed: None,
    )
    stage1 = types.SimpleNamespace(
        _canonical_empty_cleanup=lambda *_args, **_kwargs: (
            events.append("cleanup") or {"strict_zero": True}
        )
    )
    validated = {"reference": object(), "stage1": stage1}
    modules = {"roster_runtime": object()}
    original = phase._write_json

    def fail_runtime(path: Path, value: Any) -> Any:
        if path.name == "runtime-controls.json":
            raise RuntimeError("post-cuda-primary")
        return original(path, value)

    monkeypatch.setattr(phase, "_write_json", fail_runtime)
    with pytest.raises(RuntimeError, match="post-cuda-primary"):
        phase._initialize_arms(
            {"cuda": {"allocator_limit_bytes": 44}},
            validated,
            modules,
            torch,
            tmp_path,
        )
    assert events == ["cuda-set", "cleanup"]
    assert (tmp_path / "initialization-cleanup.json").exists()


def test_endpoint_writer_rolls_back_oversized_and_metadata_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Torch:
        @staticmethod
        def save(_payload: Any, path: Path) -> None:
            path.write_bytes(b"endpoint-bytes")

    arm = phase.ARMS[0]
    arm_dir = tmp_path / arm
    arm_dir.mkdir()
    monkeypatch.setitem(phase.TENSOR_BUDGET, "endpoint_bytes_maximum", 1)
    with pytest.raises(phase.TrainingPhaseError, match="storage bound"):
        phase._endpoint_writer(
            Torch(),
            arm,
            {"adapter_manifest": {}, "initialization_manifest": {}},
            arm_dir,
        )
    assert list(arm_dir.iterdir()) == []

    monkeypatch.setitem(phase.TENSOR_BUDGET, "endpoint_bytes_maximum", 1024)
    original = phase._write_exclusive

    def fail_metadata(path: Path, raw: bytes) -> tuple[int, int]:
        if path.suffix == ".json":
            raise RuntimeError("metadata-primary")
        return original(path, raw)

    monkeypatch.setattr(phase, "_write_exclusive", fail_metadata)
    with pytest.raises(RuntimeError, match="metadata-primary"):
        phase._endpoint_writer(
            Torch(),
            arm,
            {"adapter_manifest": {}, "initialization_manifest": {}},
            arm_dir,
        )
    assert list(arm_dir.iterdir()) == []


def test_endpoint_writer_records_same_fd_stat_identity(tmp_path: Path) -> None:
    class Torch:
        @staticmethod
        def save(_payload: Any, path: Path) -> None:
            path.write_bytes(b"endpoint-bytes")

    arm = phase.ARMS[0]
    arm_dir = tmp_path / arm
    arm_dir.mkdir()
    endpoint = phase._endpoint_writer(
        Torch(),
        arm,
        {"adapter_manifest": {}, "initialization_manifest": {}},
        arm_dir,
    )
    assert set(endpoint["checkpoint"]) == {"path", "bytes", "sha256"}
    stat_identity = endpoint["checkpoint_stat_identity"]
    assert set(stat_identity) == {
        "path",
        "bytes",
        "device",
        "inode",
        "mtime_ns",
        "mode",
    }
    metadata = json.loads(Path(endpoint["metadata"]["path"]).read_bytes())
    assert metadata["checkpoint_stat_identity"] == stat_identity
    checkpoint = Path(endpoint["checkpoint"]["path"])
    replacement = checkpoint.with_suffix(".replacement")
    replacement.write_bytes(b"changed-bytes!")
    assert replacement.stat().st_size == checkpoint.stat().st_size
    os.replace(replacement, checkpoint)
    _, current_identity = phase.read_regular_with_identity(checkpoint)
    assert current_identity != stat_identity


def test_owned_rollback_quarantines_and_preserves_raced_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "endpoint.pt"
    path.write_bytes(b"owned-output")
    owned = path.lstat()
    replacement = tmp_path / "replacement.pt"
    replacement.write_bytes(b"competitor!!")
    original = phase._rename_noreplace
    calls = 0

    def swap_then_rename(source: Path, destination: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            os.replace(replacement, source)
        original(source, destination)

    monkeypatch.setattr(phase, "_rename_noreplace", swap_then_rename)
    with pytest.raises(phase.TrainingPhaseError, match="replaced output"):
        phase._rollback_owned(path, (owned.st_dev, owned.st_ino))
    assert path.read_bytes() == b"competitor!!"
    assert not replacement.exists()
    assert not list(tmp_path.glob(".*.rollback-*"))


def test_actual_builder_payload_replays_metadata_and_992_stat_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    campaign = ROOT.parent.parent
    screen = ROOT.parent / "workspace-cleanup-retry-v1"
    reference_root = campaign / "qwen-granite-cache-supervision-v1/training-v1"
    builder = load(ROOT / "build_training_bundle.py", "actual_stage2_builder_test")
    files, config = builder.prepare_payload()
    current_remote = (
        "/home/ubuntu/model-mesh-20260926/"
        "qwen-granite-fresh-map-initialization-v1/matched-training-v1/code-v1/"
    )
    raw_by_path = {current_remote + name: raw for name, raw in files.items()}

    def add_upload(remote: str, local: Path) -> None:
        for path in local.iterdir():
            if path.is_file() and path.suffix in {".py", ".json", ".md"}:
                raw_by_path[remote + path.name] = path.read_bytes()

    add_upload(
        "/home/ubuntu/model-mesh-20260926/"
        "qwen-granite-fresh-map-initialization-v1/"
        "screen-workspace-cleanup-retry-v1/code-v1/",
        screen / "upload-v1",
    )
    add_upload(
        "/home/ubuntu/model-mesh-20260926/"
        "qwen-granite-cache-supervision-v1/training-v1/code-v1/",
        reference_root / "upload-v1",
    )
    raw_by_path[config["stage1_config"]["path"]] = (
        screen / "protocol-gh200-v1.json"
    ).read_bytes()
    raw_by_path[config["reference_training_config"]["path"]] = (
        reference_root / "protocol-gh200-v1.json"
    ).read_bytes()
    retry = campaign / "qwen-granite-adapter-fit-map-retry-v1"
    raw_by_path[
        "/home/ubuntu/model-mesh-20260926/"
        "qwen-granite-adapter-fit-map-retry-v1/code-v1/roster-manifest-v1.json"
    ] = (retry / "upload-v1/roster-manifest-v1.json").read_bytes()
    raw_by_path[config["source_capture_metadata"]["path"]] = (
        retry / "retrieved-v1/run-v1/source/captures.json"
    ).read_bytes()
    raw_by_path[config["target_capture_metadata"]["path"]] = (
        retry / "retrieved-v1/run-v1/initialization/target-captures.json"
    ).read_bytes()

    def alias(path: Path) -> bytes:
        return raw_by_path[str(path)]

    capture_stats = json.loads(
        raw_by_path[config["initialization_capture_stats"]["path"]]
    )
    stat_by_path = {
        row["path"]: {
            key: row[key]
            for key in ("path", "device", "inode", "bytes", "mtime_ns", "mode")
        }
        for row in capture_stats["files"]
    }
    source_manifest = json.loads(
        raw_by_path[config["training_source_manifest"]["path"]]
    )
    accepted_source_stats = {
        row["file"]["path"]: dict(row["stat_identity"])
        for row in source_manifest["records"]
    }
    source_stat_calls: list[str] = []
    original_load = phase.load_module

    def wrapped(name: str, path: Path, raw: bytes) -> Any:
        module = original_load(name, path, raw)
        if hasattr(module, "read_regular"):
            module.read_regular = alias
        if name == "reviewed_fresh_map_stage1_driver":
            module.stat_identity = lambda path: dict(stat_by_path[str(path)])
        if name == "reviewed_cache_supervision_training_phase":

            def verify(path: Path, accepted: Any) -> Any:
                assert dict(accepted) == accepted_source_stats[str(path)]
                source_stat_calls.append(str(path))
                return dict(accepted)

            module.verify_stat_identity = verify
        return module

    monkeypatch.setattr(phase, "read_regular", alias)
    monkeypatch.setattr(phase, "load_module", wrapped)
    protocol = files["protocol-gh200-v1.json"]
    protocol_path = Path("/private/tmp/stage2-actual-protocol.json")
    raw_by_path[str(protocol_path)] = protocol
    claimed = phase.binding(protocol, protocol_path)["sha256"]
    phase.validate_config(config, protocol, claimed)
    validated = phase.validate_prerequisites(config)
    cpu = phase.cpu_validate(protocol_path, claimed)
    assert len(files) == 16 and len(config) == 40
    assert len(validated["capture"]["stat_rows"]) == 32
    assert len(validated["schedule"]) == 960
    assert len(source_stat_calls) == len(set(source_stat_calls)) == 960
    assert cpu == {
        "schema": phase.CPU_SCHEMA,
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "training_cases_verified": 960,
        "arms_verified": 2,
        "total_updates_planned": 1920,
        "historical_tensor_files_statted": 992,
        "historical_tensor_files_hashed": 0,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": sorted(phase.BASE_HELPERS),
        "torch_imported": True,
        "cuda_initialized": False,
        **phase.FLAGS,
    }
