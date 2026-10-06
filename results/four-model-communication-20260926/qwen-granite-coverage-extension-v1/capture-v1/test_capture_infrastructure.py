from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str):
    spec = importlib.util.spec_from_file_location("capture_test_" + name, HERE / (name + ".py"))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_builder_rejects_mutation_after_independent_review(tmp_path, monkeypatch):
    builder = load("build_capture_bundle")
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "STUDY", tmp_path)
    monkeypatch.setattr(builder, "REVIEWED_FILES", ("data.json",))
    data = tmp_path / "data.json"
    data.write_text("{}")
    review = {"schema": "qwen-granite-coverage-extension-capture-code-review/v1",
              "verdict": "APPROVE_SOURCE_CAPTURE_IMPLEMENTATION", "approved": True,
              "files": {"data.json": builder.binding(data)}, **builder.FLAGS}
    (tmp_path / "capture-code-review-v1.json").write_text(json.dumps(review))
    builder.validate_review()
    data.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="input changed after review"):
        builder.validate_review()


def test_protocol_matches_real_frozen_producer_and_data(monkeypatch):
    builder = load("build_capture_bundle")
    producer = load("capture_phase")
    monkeypatch.setattr(builder, "validate_review", lambda: None)
    config = builder.protocol()
    assert set(config) == producer.TOP_KEYS
    assert config["capture"] == producer.CAPTURE
    assert config["tensor_budget"] == producer.TENSOR_BUDGET
    assert config["model"] == producer.MODEL
    assert config["cuda"] == producer.CUDA
    assert config["lock"] == producer.LOCK
    assert "helpers" not in config
    base = json.loads((builder.BASE / "protocol-gh200-v1.json").read_text())
    assert len(base["helpers"]) == 10
    assert config["code"]["collector"]["path"].endswith("/collect_capture.py")


def test_operator_surfaces_actual_cpu_preflight_error():
    operator = load("operate_capture")

    def fail(*_args, **_kwargs):
        raise subprocess.CalledProcessError(1, ["python"], stderr="missing underlying helpers")

    base = SimpleNamespace(REMOTE_PYTHON="python", _remote_command=fail)
    with pytest.raises(RuntimeError, match="missing underlying helpers"):
        operator.cpu_preflight(base, operator.REMOTE / "config.json", "a" * 64)


@pytest.mark.parametrize("mutation", [{"cuda_initialized": True}, {"reused_source_files_verified": 1}, {"config_sha256": "b" * 64}, {"imported_helpers": []}, {"cases_verified": 575}, {"quality_certified": True}])
def test_operator_rejects_invalid_cpu_receipt(mutation):
    operator = load("operate_capture")
    receipt = {"config_sha256": "a" * 64, "cpu_validation_passed": True,
               "torch_imported": True, "cuda_initialized": False,
               "reused_source_files_verified": 0, "cases_verified": 576,
               **{key: False for key in ("quality_certified", "qualification_allowed", "route_qualified", "promotion_allowed", "winner_selected")},
               "imported_helpers": sorted(["continuation_scoring", "mesh_architectures", "mesh_rendering", "resource_guard", "roster_runtime", "transfer_runtime", "mesh_adapter", "selected_layer_training", "transfer_controls", "fit_probe"])}
    receipt.update(mutation)
    base = SimpleNamespace(REMOTE_PYTHON="python", _remote_command=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(receipt)))
    with pytest.raises(ValueError, match="CPU preflight failed"):
        operator.cpu_preflight(base, operator.REMOTE / "config.json", "a" * 64)
