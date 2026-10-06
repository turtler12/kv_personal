from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
FIT_TRAINING = (
    HERE.parent
    / "olmo-granite-adapter-fit-v1/retrieved-v4/run-v1/training"
)
OUTPUT_ROOT = (
    "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
    "evaluation-manifest-device-retry-v1/attempt-v1"
)


def _load_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = _load_path(
    "route_eval_manifest_retry", HERE / "eval_phase_manifest_device_retry.py"
)
native_shape_tests = _load_path(
    "route_manifest_native_shape_tests",
    HERE / "test_eval_phase_native_shape_retry.py",
)


def _metadata(name: str) -> dict[str, Any]:
    return json.loads((FIT_TRAINING / name).read_text())


def _relocate_to_cuda(manifest: dict[str, Any]) -> dict[str, Any]:
    relocated = copy.deepcopy(manifest)
    for row in relocated["tensors"]:
        row["device"] = "cuda"
    core = {key: value for key, value in relocated.items() if key != "manifest_sha256"}
    relocated["manifest_sha256"] = subject.canonical(core)
    return relocated


def _binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": subject.sha256(path),
    }


class FakeAdapter:
    def __init__(self, **_dimensions: Any) -> None:
        self.loaded = False

    def to(self, *_args: Any, **_kwargs: Any) -> FakeAdapter:
        return self

    def eval(self) -> FakeAdapter:
        return self

    def requires_grad_(self, _enabled: bool) -> FakeAdapter:
        return self

    def load_state_dict(self, state: dict[str, Any], *, strict: bool) -> None:
        assert strict is True
        assert state == {"sentinel": 1}
        self.loaded = True


class FakeTorch:
    float32 = "float32"

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def load(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return self.payload


def test_retry_preserves_native_shape_code_and_uses_isolated_root() -> None:
    original = (HERE / "eval_phase_native_shape_retry.py").read_text()
    retry = (HERE / "eval_phase_manifest_device_retry.py").read_text()
    old_root = (
        "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/"
        "evaluation-native-shape-retry-v1/attempt-v1"
    )
    assert old_root not in retry
    assert OUTPUT_ROOT in retry
    assert 'int(cpu.shape[2]) != 49159' in retry
    assert "same_manifest_after_cpu_to_cuda" not in original
    assert "same_manifest_after_cpu_to_cuda" in retry


def test_actual_frozen_metadata_validates_with_manifest_retry_bindings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    readiness = native_shape_tests.readiness_tests
    config, config_path = readiness._actual_config(tmp_path)
    driver = HERE / "eval_phase_manifest_device_retry.py"
    config["output_root"] = OUTPUT_ROOT
    config["code"]["driver"] = readiness._binding(
        driver,
        OUTPUT_ROOT.rsplit("/attempt-v1", 1)[0] + "/code-v1/eval_phase.py",
    )
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    resolver = readiness.ActualMetadataResolver(config)
    resolver.cache[
        (
            int(config["code"]["driver"]["bytes"]),
            str(config["code"]["driver"]["sha256"]),
        )
    ] = driver
    monkeypatch.setattr(subject, "check", resolver.check)
    monkeypatch.setattr(subject, "stat_check", resolver.stat_check)

    validated = subject.validate_config(config, config_path, readiness._sha(config_path))

    assert len(validated["dev"]) == 64


def test_actual_seeded_manifest_allows_only_cpu_to_cuda_relocation() -> None:
    expected = _metadata("adapter-seeded-untrained.json")["adapter_manifest"]
    observed = _relocate_to_cuda(expected)

    assert expected["tensor_count"] == 13
    assert {row["device"] for row in expected["tensors"]} == {"cpu"}
    assert {row["device"] for row in observed["tensors"]} == {"cuda"}
    assert subject.same_manifest_after_cpu_to_cuda(expected, observed)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "changed"),
        ("shape", [1]),
        ("count", 1),
        ("dtype", "torch.float16"),
        ("native_sha256", "0" * 64),
        ("finite", False),
        ("device", "cpu"),
    ],
)
def test_relocation_rejects_content_or_execution_device_drift(
    field: str, value: Any
) -> None:
    expected = _metadata("adapter-seeded-untrained.json")["adapter_manifest"]
    observed = _relocate_to_cuda(expected)
    observed["tensors"][0][field] = value
    core = {key: item for key, item in observed.items() if key != "manifest_sha256"}
    observed["manifest_sha256"] = subject.canonical(core)

    assert not subject.same_manifest_after_cpu_to_cuda(expected, observed)


def test_relocation_rejects_invalid_internal_manifest_hash() -> None:
    expected = _metadata("adapter-seeded-untrained.json")["adapter_manifest"]
    observed = _relocate_to_cuda(expected)
    observed["manifest_sha256"] = "0" * 64
    assert not subject.same_manifest_after_cpu_to_cuda(expected, observed)


def test_actual_initialized_and_endpoint_manifests_remain_cuda_exact() -> None:
    initialized = _metadata("adapter-initialized-start.json")["adapter_manifest"]
    endpoint = _metadata("adapter-fit-endpoint.json")["adapter_manifest"]

    assert {row["device"] for row in initialized["tensors"]} == {"cuda"}
    assert {row["device"] for row in endpoint["tensors"]} == {"cuda"}
    assert initialized == copy.deepcopy(initialized)
    assert endpoint == copy.deepcopy(endpoint)
    assert not subject.same_manifest_after_cpu_to_cuda(initialized, initialized)
    assert not subject.same_manifest_after_cpu_to_cuda(endpoint, endpoint)


def test_load_adapter_accepts_actual_seeded_cpu_manifest_only_after_cuda_move(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata_path = FIT_TRAINING / "adapter-seeded-untrained.json"
    expected = _metadata("adapter-seeded-untrained.json")["adapter_manifest"]
    observed = _relocate_to_cuda(expected)
    payload = {
        "label": "seeded-untrained",
        "step": 0,
        "dimensions": subject.DIMENSIONS,
        "mapping": "normalized_depth",
        "seed": subject.SEED,
        "state_dict": {"sentinel": 1},
    }
    checkpoint = {"path": "/accepted/seeded.pt", "bytes": 1, "sha256": "a" * 64}
    config = {
        "seeded_untrained_checkpoint": checkpoint,
        "seeded_untrained_metadata": _binding(metadata_path),
    }
    mods = {
        "mesh_adapter": type("Mesh", (), {"PositionAwareAdapter": object}),
        "selected_layer_training": type(
            "Training",
            (),
            {"mapped_adapter_class": staticmethod(lambda *_args: FakeAdapter)},
        ),
        "fit_probe": type(
            "Fit", (), {"_manifest": staticmethod(lambda *_args: observed)}
        ),
    }
    monkeypatch.setattr(subject, "stat_check", lambda record: Path(str(record["path"])))

    adapter = subject.load_adapter(
        config, "seeded_untrained", mods, FakeTorch(payload), object()
    )

    assert adapter.loaded is True


def test_load_adapter_rejects_seeded_content_change_after_cuda_move(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata_path = FIT_TRAINING / "adapter-seeded-untrained.json"
    expected = _metadata("adapter-seeded-untrained.json")["adapter_manifest"]
    observed = _relocate_to_cuda(expected)
    observed["tensors"][0]["native_sha256"] = "0" * 64
    observed["manifest_sha256"] = subject.canonical(
        {key: value for key, value in observed.items() if key != "manifest_sha256"}
    )
    payload = {
        "label": "seeded-untrained",
        "step": 0,
        "dimensions": subject.DIMENSIONS,
        "mapping": "normalized_depth",
        "seed": subject.SEED,
        "state_dict": {"sentinel": 1},
    }
    config = {
        "seeded_untrained_checkpoint": {
            "path": "/accepted/seeded.pt",
            "bytes": 1,
            "sha256": "a" * 64,
        },
        "seeded_untrained_metadata": _binding(metadata_path),
    }
    mods = {
        "mesh_adapter": type("Mesh", (), {"PositionAwareAdapter": object}),
        "selected_layer_training": type(
            "Training",
            (),
            {"mapped_adapter_class": staticmethod(lambda *_args: FakeAdapter)},
        ),
        "fit_probe": type(
            "Fit", (), {"_manifest": staticmethod(lambda *_args: observed)}
        ),
    }
    monkeypatch.setattr(subject, "stat_check", lambda record: Path(str(record["path"])))

    with pytest.raises(subject.EvaluationPhaseError, match="manifest changed"):
        subject.load_adapter(
            config, "seeded_untrained", mods, FakeTorch(payload), object()
        )
