from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent
SOURCE_MANIFEST = (
    ROOT.parent
    / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1/"
    "roster-manifest-v1.json"
)


def load_driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "h_recovery_receiver_spec_tests", ROOT / "recovery_driver.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load_driver()


class BoundaryReached(RuntimeError):
    pass


def module(name: str, **values: Any) -> ModuleType:
    result = ModuleType(name)
    for key, value in values.items():
        setattr(result, key, value)
    return result


def test_execute_body_passes_exact_frozen_granite_spec_not_top_level_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen_manifest = json.loads(SOURCE_MANIFEST.read_text())
    manifest_path = tmp_path / "roster-manifest-v1.json"
    manifest_path.write_text(json.dumps(frozen_manifest) + "\n")
    empty = tmp_path / "empty.json"
    empty.write_text("{}\n")
    seen: dict[str, Any] = {}

    def build_runtime(model_spec: Any, **_kwargs: Any) -> None:
        if model_spec == frozen_manifest:
            raise AssertionError("top-level manifest reached receiver constructor")
        assert model_spec == frozen_manifest["models"]["granite"]
        assert set(model_spec) == set(frozen_manifest["models"]["granite"])
        seen["model_spec"] = model_spec
        raise BoundaryReached("receiver specification verified")

    fake_torch = module(
        "torch",
        set_num_threads=lambda _value: None,
        set_float32_matmul_precision=lambda _value: None,
        use_deterministic_algorithms=lambda _value: None,
        manual_seed=lambda _value: None,
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True, benchmark=True),
        ),
        cuda=SimpleNamespace(
            set_device=lambda _value: None,
            set_per_process_memory_fraction=lambda *_args: None,
            get_device_properties=lambda _value: SimpleNamespace(total_memory=100),
        ),
    )
    stubs = {
        "mesh_rendering": module("mesh_rendering"),
        "resource_guard": module(
            "resource_guard", ROOT=tmp_path, resources=lambda *_args, **_kwargs: {}
        ),
        "roster_runtime": module("roster_runtime"),
        "selected_layer_training": module(
            "selected_layer_training", build_bf16_runtime=build_runtime
        ),
        "torch": fake_torch,
        "transformers": module("transformers"),
    }
    for name, value in stubs.items():
        monkeypatch.setitem(sys.modules, name, value)
    monkeypatch.setattr(driver, "merge_captures", lambda *_args: {})
    monkeypatch.setattr(
        driver,
        "capture_inventory",
        lambda *_args, **_kwargs: {
            "case_ids": [],
            "files": [],
            "source_files_unchanged": True,
            **driver.FLAGS,
        },
    )
    protocol = {
        "output_root": str(tmp_path / "remote-output"),
        "protocol_sha256": "a" * 64,
        "cuda": {"allocator_limit_bytes": 50},
        "seed": 2026100111,
        "manifest": driver.binding(manifest_path),
        "training_capture_index": driver.binding(empty),
        "original_execution": {"captures": driver.binding(empty)},
    }
    output = tmp_path / "run-v1"
    output.mkdir()
    state = {"torch": None, "runtime": None}
    with pytest.raises(BoundaryReached, match="specification verified"):
        driver._execute_body(protocol, {"cases": []}, object(), {}, output, state)
    assert seen["model_spec"] == frozen_manifest["models"]["granite"]
    assert seen["model_spec"] != frozen_manifest
