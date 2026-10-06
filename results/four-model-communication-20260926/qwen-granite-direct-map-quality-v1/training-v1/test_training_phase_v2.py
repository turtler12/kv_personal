from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
import weakref

import pytest


HERE = Path(__file__).resolve().parent
SUBJECT = HERE / "training_phase_v2.py"
BUILDER = HERE / "build_training_bundle.py"


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def reviewed_builder_config(subject, builder) -> dict[str, Any]:
    files = builder.fixed_files()
    code = {
        "training_phase.py": SUBJECT.read_bytes(),
        "bounded_launcher.py": (HERE / "bounded_launcher.py").read_bytes(),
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
    item = {"path": "/accepted/item.json", "bytes": 1, "sha256": "a" * 64}
    gate = {
        "schema": "qwen-granite-direct-map-quality-capture-gate/v1",
        "verdict": "ACCEPT_ACTUAL_CAPTURE_FOR_TRAINING_PREREQUISITE",
        "approved": True,
        "actual_capture": True,
        "acceptance": dict(item),
        "result": dict(item),
        "physical_closure": dict(item),
        **builder.FLAGS,
    }
    config = builder.build_config(
        files,
        capture_gate=gate,
        code_files=code,
        code_roles=roles,
        code_review=review,
    )
    subject._fixed_config(config)
    return config


def helper_config(subject: Any, tmp_path: Path) -> dict[str, Any]:
    historical = (
        HERE.parents[1] / "qwen-granite-cache-supervision-v1/training-v1/upload-v1"
    )
    helpers: dict[str, dict[str, Any]] = {}
    for name in subject.HELPERS - {"training_phase"}:
        source = (
            HERE / f"{name}.py"
            if name in {"direct_map_initialization", "train_one_arm"}
            else historical / f"helper-{name}.py"
        )
        raw = source.read_bytes()
        destination = tmp_path / f"helper-{name}.py"
        destination.write_bytes(raw)
        helpers[name] = {
            "path": str(destination),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    helpers["training_phase"] = {
        "path": "/accepted/training_phase.py",
        "bytes": 1,
        "sha256": "a" * 64,
    }
    return {"helpers": helpers}


def test_reviewed_helper_dependency_order_loads_exact_plain_aliases(
    tmp_path: Path,
) -> None:
    subject = load(SUBJECT, "direct_map_training_phase_v2_helpers")
    config = helper_config(subject, tmp_path)
    accepted = ModuleType("accepted_training_phase")
    names = set(subject.HELPER_IMPORT_ORDER)
    previous = {name: sys.modules.get(name) for name in names}
    try:
        modules = subject._load_helper_modules(config, subject.Snapshots(), accepted)
        assert set(modules) == subject.HELPERS
        assert modules["training_phase"] is accepted
        assert sys.modules["mesh_rendering"] is modules["mesh_rendering"]
        assert (
            modules["mesh_adapter"].AlignmentPlan
            is modules["mesh_rendering"].AlignmentPlan
        )
        assert (
            modules["transfer_runtime"].mesh_architectures
            is modules["mesh_architectures"]
        )
        assert modules["transfer_runtime"].roster_runtime is modules["roster_runtime"]
        assert modules["train_core"].objective_switch is modules["objective_switch"]
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def test_helper_import_order_is_the_accepted_dependency_order() -> None:
    subject = load(SUBJECT, "direct_map_training_phase_v2_order")
    order = subject.HELPER_IMPORT_ORDER
    assert set(order) == subject.HELPERS - {"training_phase"}
    assert order.index("mesh_rendering") < order.index("mesh_adapter")
    assert order.index("mesh_architectures") < order.index("transfer_runtime")
    assert order.index("roster_runtime") < order.index("transfer_runtime")
    assert order.index("continuation_scoring") < order.index("train_core")
    assert order.index("mesh_adapter") < order.index("train_core")
    assert order.index("objective_switch") < order.index("train_core")


def test_actual_builder_config_matches_driver_top_and_fixed_contract() -> None:
    subject = load(SUBJECT, "direct_map_training_phase_test")
    builder = load(BUILDER, "direct_map_training_builder_test")
    config = reviewed_builder_config(subject, builder)
    assert set(config) == subject.TOP_KEYS
    assert set(config["helpers"]) == subject.HELPERS
    assert config["training"] == subject._expected_training()
    assert config["timeout_seconds"] == 1200
    assert config["inner_timeout_seconds"] == 1080
    assert config["historical_control"]["retraining_allowed"] is False
    assert config["historical_source_policy"]["tensor_hashes"] == 0


def test_fixed_config_rejects_control_retraining_and_map_drift() -> None:
    subject = load(SUBJECT, "direct_map_training_phase_hostile_test")
    builder = load(BUILDER, "direct_map_training_builder_hostile_test")
    config = reviewed_builder_config(subject, builder)
    config["training"] = dict(config["training"])
    config["training"]["mapping_sha256"] = "0" * 64
    with pytest.raises(subject.TrainingPhaseError, match="fixed one-arm"):
        subject._fixed_config(config)


def test_cpu_receipt_has_exact_root_dispatch_contract(
    monkeypatch, tmp_path: Path
) -> None:
    subject = load(SUBJECT, "direct_map_training_phase_cpu_test")
    config = {"schema": subject.CONFIG_SCHEMA}
    raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    path = tmp_path / "protocol.json"
    path.write_bytes(raw)

    class Snapshots:
        final_calls = 0

        def final(self):
            self.final_calls += 1

    snapshots = Snapshots()
    monkeypatch.setattr(
        subject,
        "validate_config",
        lambda *_args: {
            "snapshots": snapshots,
            "config_identity": subject._identity(path.lstat()),
        },
    )
    receipt = subject.cpu_validate(path, subject.hashlib.sha256(raw).hexdigest())
    assert receipt == {
        "schema": "qwen-granite-direct-map-quality-training-cpu-validation/v1",
        "config_sha256": subject.hashlib.sha256(raw).hexdigest(),
        "cpu_validation_passed": True,
        "torch_imported": True,
        "cuda_initialized": False,
        "training_cases_verified": 960,
        "new_arms": 1,
        "historical_controls_bound": 1,
        "tensors_loaded": 0,
        "imported_helpers": sorted(subject.HELPERS),
        **subject.FLAGS,
    }
    assert snapshots.final_calls == 1


def test_endpoint_writer_is_exclusive_single_direct_checkpoint(
    monkeypatch, tmp_path: Path
) -> None:
    subject = load(SUBJECT, "direct_map_training_phase_endpoint_test")
    torch = pytest.importorskip("torch")
    state = {f"value_{index}": torch.zeros(1) for index in range(13)}
    state["selected"] = torch.tensor([0], dtype=torch.int64)
    subject.RAW_TENSOR_BYTES = sum(
        value.numel() * value.element_size() for value in state.values()
    )
    written: dict[str, Any] = {}

    class Phase:
        @staticmethod
        def _write_checkpoint(path, payload, _torch, **kwargs):
            written["checkpoint_path"] = path
            written["payload"] = payload
            written["checkpoint_kwargs"] = kwargs
            path.write_bytes(b"checkpoint")

        @staticmethod
        def binding(path):
            raw = path.read_bytes()
            return {
                "path": str(path),
                "bytes": len(raw),
                "sha256": subject.hashlib.sha256(raw).hexdigest(),
            }

        @staticmethod
        def write(path, value):
            path.write_text(json.dumps(value, sort_keys=True) + "\n")
            return Phase.binding(path)

    roster = type(
        "Roster",
        (),
        {"parameter_manifest": staticmethod(lambda *_args: {"tensor_count": 13})},
    )
    monkeypatch.setattr(
        subject.shutil,
        "disk_usage",
        lambda _path: type("Usage", (), {"free": 1 << 50})(),
    )

    class Adapter:
        pass

    adapter = Adapter()
    adapter_holder = {"adapter": weakref.ref(adapter)}
    writer = subject._endpoint_writer(
        phase=Phase,
        roster=roster,
        torch=torch,
        config={
            "tensor_budget": {
                "direct_endpoint_serialized_bytes_maximum": 311_836_992,
                "disk_reserve_bytes": 30 << 30,
            }
        },
        adapter_holder=adapter_holder,
    )
    arm_dir = tmp_path / subject.ARM
    arm_dir.mkdir()
    payload = {
        "schema": "qwen-granite-direct-map-quality-training-checkpoint/v1",
        "label": subject.ENDPOINT_LABEL,
        "state_dict": state,
    }
    result = writer(payload, arm_dir)
    assert written["checkpoint_path"].name == subject.ENDPOINT_TENSOR
    assert (arm_dir / subject.ENDPOINT_METADATA).is_file()
    assert written["payload"] is not payload
    assert written["payload"]["label"] == "direct_map_endpoint_03456"
    assert written["checkpoint_kwargs"]["storage_count"] == 14
    assert result["metadata"]["path"].endswith(subject.ENDPOINT_METADATA)
    assert result["adapter_manifest"] == {"tensor_count": 13}
