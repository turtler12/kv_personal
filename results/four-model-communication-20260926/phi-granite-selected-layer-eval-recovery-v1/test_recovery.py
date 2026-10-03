from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import types
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load("selected_layer_recovery_driver_tests", ROOT / "recovery_driver.py")
builder = load("selected_layer_recovery_builder_tests", ROOT / "build_bundle.py")


class PositionAwareAdapter:
    pass


class Candidate(PositionAwareAdapter):
    pass


class NoGrad:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: Any) -> None:
        return None


class FakeTorch:
    def no_grad(self) -> NoGrad:
        return NoGrad()


def test_evaluation_uses_stable_base_class_and_creates_directory_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    candidate = Candidate()
    untrained = PositionAwareAdapter()

    def load_endpoint(*_args: Any) -> Candidate:
        assert destination.is_dir()
        seen["loaded_after_mkdir"] = True
        return candidate

    def build_untrained(
        parent: Any, adapter_class: Any, _torch: Any
    ) -> tuple[Any, Any]:
        seen["adapter_class"] = adapter_class
        assert isinstance(parent, adapter_class)
        return untrained, {"adapter_class": "PositionAwareAdapter"}

    base = types.ModuleType("base_driver")
    setattr(
        base,
        "measure_case",
        lambda *_args: {"case_id": "dev-1", "quality_certified": False},
    )
    guard = types.ModuleType("resource_guard")
    setattr(guard, "resources", lambda *_args, **_kwargs: {"own_bytes": 1})
    roster = types.ModuleType("roster_runtime")
    setattr(
        roster,
        "parameter_manifest",
        lambda _torch, value: {"kind": type(value).__name__},
    )
    controls = types.ModuleType("transfer_controls")
    setattr(controls, "build_untrained_control", build_untrained)
    adapter_module = types.ModuleType("mesh_adapter")
    setattr(adapter_module, "PositionAwareAdapter", PositionAwareAdapter)
    for name, module in {
        "base_driver": base,
        "resource_guard": guard,
        "roster_runtime": roster,
        "transfer_controls": controls,
        "mesh_adapter": adapter_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    source_protocol = tmp_path / "original.json"
    source_protocol.write_text("{}\n")
    monkeypatch.setattr(driver, "check", lambda record: Path(record["path"]))
    monkeypatch.setattr(
        driver,
        "lifetime_barrier",
        lambda _torch: {"sequence": driver.BARRIER, "before": {}, "after": {}},
    )
    destination = tmp_path / "evaluation" / "normalized_depth"
    progress_path = tmp_path / "progress.jsonl"
    endpoint = {"checkpoint": {"sha256": "a" * 64}}
    with progress_path.open("x") as progress:
        result = driver.evaluate_label(
            "normalized_depth",
            object(),
            {
                "original_execution": {
                    "protocol": {
                        "path": str(source_protocol),
                        "bytes": 3,
                        "sha256": "x",
                    }
                }
            },
            {"cases": [{"id": "dev-1", "study_split": "validation"}]},
            {},
            endpoint,
            types.SimpleNamespace(load_endpoint=load_endpoint),
            destination,
            FakeTorch(),
            progress,
        )
    assert seen == {
        "loaded_after_mkdir": True,
        "adapter_class": PositionAwareAdapter,
    }
    assert result["checkpoint"] == endpoint
    row = json.loads(progress_path.read_text())
    assert row["progress"]["post_case_memory_barrier"]["sequence"] == driver.BARRIER
    assert row["progress"]["candidate"] == "normalized_depth"


@pytest.mark.parametrize("label", ["normalized_depth", "primary_monotone"])
def test_real_mapped_factory_reproduces_failure_and_base_class_repairs_it(
    monkeypatch: pytest.MonkeyPatch, label: str
) -> None:
    torch = pytest.importorskip("torch")
    support = (
        ROOT.parent / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1"
    )
    monkeypatch.syspath_prepend(str(support))
    for name in (
        "mesh_adapter",
        "mesh_rendering",
        "selected_layer_training",
        "transfer_controls",
    ):
        sys.modules.pop(name, None)
    mesh_adapter = importlib.import_module("mesh_adapter")
    selected = importlib.import_module("selected_layer_training")
    controls = importlib.import_module("transfer_controls")
    base_class = mesh_adapter.PositionAwareAdapter
    factory_a = selected.mapped_adapter_class(base_class, label, torch)
    factory_b = selected.mapped_adapter_class(base_class, label, torch)
    dimensions = {
        "source_layers": 32,
        "source_width": 2,
        "target_layers": 40,
        "target_width": 3,
        "rank": 2,
        "residual_rank": 1,
    }
    parent = factory_a(**dimensions)
    with pytest.raises(
        controls.TransferControlError, match="instance of adapter_class"
    ):
        controls.build_untrained_control(parent, factory_b, torch)
    control, metadata = controls.build_untrained_control(parent, base_class, torch)
    assert metadata["adapter_class"] == "PositionAwareAdapter"
    assert metadata["buffer_values_equal"] is True
    assert metadata["buffer_storage_aliased"] is False
    assert metadata["parameter_storage_aliased"] is False
    assert metadata["endpoint_parameters_copied"] is False
    assert tuple(control.selected.tolist()) == selected.mapping_for(label)
    assert all(
        torch.equal(dict(control.named_buffers())[name], value)
        for name, value in parent.named_buffers()
    )


def test_capture_inventory_rehashes_only_dev_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = tmp_path / "train.pt"
    dev = tmp_path / "dev.pt"
    train.write_bytes(b"train")
    dev.write_bytes(b"dev")
    calls: list[Path] = []

    def counted(path: Path) -> str:
        calls.append(path)
        return "d" * 64

    monkeypatch.setattr(driver, "sha", counted)
    captures = {
        **{
            f"train-{index}": {
                "article_sha256": "1" * 64,
                "file": {"path": str(train), "bytes": 5, "sha256": "bad"},
            }
            for index in range(2048)
        },
        **{
            f"dev-{index}": {
                "article_sha256": "2" * 64,
                "file": {"path": str(dev), "bytes": 3, "sha256": "d" * 64},
            }
            for index in range(64)
        },
    }
    ordered = [f"train-{index}" for index in range(2048)] + [
        f"dev-{index}" for index in range(64)
    ]
    validation = {f"dev-{index}" for index in range(64)}
    before = driver.capture_inventory(
        captures, ordered, validation, rehash_validation=False
    )
    assert calls == []
    after = driver.capture_inventory(
        captures, ordered, validation, rehash_validation=True
    )
    assert calls == [dev] * 64
    assert before == after


def test_original_failure_is_pre_dev_and_endpoints_are_reusable() -> None:
    if not builder.SOURCE_RUN_LOCAL.is_dir():
        pytest.skip("H original execution has not reached a terminal collected state")
    original, endpoints = builder._original_evidence()
    assert original["schema"] == "phi-granite-selected-layer-comparison-protocol/v1"
    assert set(endpoints) == set(driver.LABELS)
    assert all(value["step"] == 2048 for value in endpoints.values())


def test_actual_collected_fresh_and_frozen_training_captures_merge_exactly() -> None:
    fresh_path = (
        ROOT.parent
        / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/retrieved-v1/h100/"
        "run-v1/source/captures.json"
    )
    if not fresh_path.is_file():
        pytest.skip("H original source metadata has not been collected")
    payload = json.loads(
        (
            ROOT.parent
            / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1/cases-v1.json"
        ).read_text()
    )
    reused = json.loads(
        (
            ROOT.parent
            / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1/training-captures-v1.json"
        ).read_text()
    )
    fresh = json.loads(fresh_path.read_text())
    merged = driver.merge_captures(payload, reused, fresh)
    assert len(reused) == 2048
    assert len(fresh) == 64
    assert len(merged) == 2112
    assert list(merged) == [case["id"] for case in payload["cases"]]


def test_result_contract_never_synthesizes_original_success() -> None:
    source = (ROOT / "recovery_driver.py").read_text()
    assert '"original_execution_failed": True' in source
    assert '"original_success_synthesized": False' in source
    assert '"training_performed": False' in source
    assert "build_untrained_control(adapter,PositionAwareAdapter,torch)" in "".join(
        source.split()
    )


def test_primary_error_preserves_receipt_publication_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_base = SimpleNamespace(cleanup=lambda *_args: None)
    monkeypatch.setitem(sys.modules, "base_driver", fake_base)

    def fail_body(*args: Any) -> dict[str, Any]:
        args[-1]["torch"] = SimpleNamespace()
        raise ValueError("numerical primary")

    monkeypatch.setattr(driver, "_execute_body", fail_body)
    original_write = driver.write

    def fail_receipt(path: Path, value: Any) -> None:
        if path.name == "primary-error.json":
            raise OSError("receipt publication failed")
        original_write(path, value)

    monkeypatch.setattr(driver, "write", fail_receipt)
    with pytest.raises(ValueError, match="numerical primary") as raised:
        driver.execute({}, {}, SimpleNamespace(), {}, tmp_path)
    assert isinstance(raised.value.__cause__, OSError)
    assert str(raised.value.__cause__) == "receipt publication failed"


def test_builder_requires_independent_physical_closure() -> None:
    source = (ROOT / "build_bundle.py").read_text()
    assert "original-physical-closure-v1.json" in source
    assert 'source_files_rehashed") != 64' in source
    assert 'reused_train_files_statted") != 2048' in source
    assert 'endpoint_files_rehashed") != 2' in source


def test_built_protocol_and_archive_are_exactly_closed() -> None:
    protocol_path = ROOT / "protocol-h100-v1.json"
    manifest_path = ROOT / "upload-manifest-v1.json"
    archive_path = ROOT / "code-config-data-v1.tar.gz"
    if not protocol_path.is_file():
        pytest.skip("H recovery bundle awaits the terminal failure and physical closure")
    protocol = json.loads(protocol_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    assert set(protocol) == driver.PROTOCOL_KEYS
    assert protocol["code"]["driver"]["sha256"] == driver.sha(
        ROOT / "upload-v1/recovery_driver.py"
    )
    assert protocol["original_protocol"] == protocol["original_execution"]["protocol"]
    assert (
        protocol["physical_closure"]
        == protocol["original_execution"]["physical_closure"]
    )
    assert manifest["remote_directory"].endswith(
        "/phi-granite-selected-layer-eval-recovery-v1/code-v1"
    )
    assert manifest["contains_tensors"] is False
    with tarfile.open(archive_path) as archive:
        members = {member.name: member for member in archive.getmembers()}
        assert set(members) == set(manifest["files"])
        assert all(member.isfile() for member in members.values())
        for name, member in members.items():
            stream = archive.extractfile(member)
            assert stream is not None
            payload = stream.read()
            assert len(payload) == manifest["files"][name]["bytes"]
            assert (
                driver.hashlib.sha256(payload).hexdigest()
                == manifest["files"][name]["sha256"]
            )
    assert (
        manifest["files"]["frozen_measurement_validator.py"]["sha256"]
        == "bb550fab1897a202dea593e8a6179830c37aa1d01b4a872761626fb38c0c2a88"
    )
