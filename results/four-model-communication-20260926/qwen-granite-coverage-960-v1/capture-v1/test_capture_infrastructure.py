from __future__ import annotations

import hashlib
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
    review = {"schema": "qwen-granite-coverage-960-capture-code-review/v1",
              "verdict": "APPROVE_SOURCE_CAPTURE_IMPLEMENTATION", "approved": True,
              "files": {"data.json": builder.binding(data)}, **builder.FLAGS}
    (tmp_path / "capture-code-review-v1.json").write_text(json.dumps(review))
    builder.validate_review()
    data.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="input changed after review"):
        builder.validate_review()


def test_protocol_binds_exact_frozen_data_and_clarification(monkeypatch):
    builder = load("build_capture_bundle")
    assert "data-audit-v1/select_data.py" not in builder.REVIEWED_FILES
    assert "prepare_data.py" in builder.REVIEWED_FILES
    assert "freeze_data.py" in builder.REVIEWED_FILES
    assert "clarify_quartiles.py" in builder.REVIEWED_FILES
    assert "test_clarify_quartiles.py" in builder.REVIEWED_FILES
    assert "quartile-clarification-review-v1.json" in builder.REVIEWED_FILES
    assert "freezer-code-review-clarification-v1.json" in builder.REVIEWED_FILES
    assert "freezer-code-review-v1.json" not in builder.REVIEWED_FILES
    assert builder.INPUTS["data"].startswith("data-v1/")
    assert builder.INPUTS["data_audit"].startswith(
        "data-audit-v1/"
    )
    assert builder.INPUTS["quartile_clarification"] == (
        "quartile-clarification-v1.json"
    )
    monkeypatch.setattr(builder, "validate_review", lambda: None)
    config = builder.protocol()
    assert config["quartile_clarification"]["sha256"] == (
        "e389c860a70d5b3be1cf3181b12e9d3446b5299c4cd409a565cfd05a31ed3509"
    )


def test_actual_protocol_replays_clarified_frozen_metadata(monkeypatch):
    builder = load("build_capture_bundle")
    driver = load("capture_phase")
    monkeypatch.setattr(builder, "validate_review", lambda: None)
    config = builder.protocol()
    coverage = {
        Path(relative).name: (builder.STUDY / relative).resolve()
        for relative in builder.INPUTS.values()
    }
    coverage.update(
        {
            name: (builder.ROOT / name).resolve()
            for name in builder.CODE.values()
        }
    )
    base = {
        path.name: path.resolve()
        for path in (builder.BASE / "upload-v1").iterdir()
        if path.is_file()
    }
    base.update(
        {
            "eval_phase.py": (builder.BASE / "eval_phase.py").resolve(),
            "protocol-gh200-v1.json": (
                builder.BASE / "protocol-gh200-v1.json"
            ).resolve(),
        }
    )

    def resolve(binding):
        remote = binding["path"]
        paths = coverage if "qwen-granite-coverage-960-v1" in remote else base
        path = paths[Path(remote).name]
        raw = path.read_bytes()
        assert len(raw) == binding["bytes"]
        assert hashlib.sha256(raw).hexdigest() == binding["sha256"]
        return path

    monkeypatch.setattr(driver, "check", resolve)
    driver.validate_config(config)
    values = driver.load_inputs(config)
    assert len(values["ordered_ids"]) == 1024
    assert values["quartile_clarification"]["cohort_changed"] is False
    assert set(values["data"]["granite_prefix_quartile_matching"]) == {
        "approximately-256",
        "approximately-512",
    }


def test_operator_surfaces_actual_cpu_preflight_error():
    operator = load("operate_capture")

    def fail(*_args, **_kwargs):
        raise subprocess.CalledProcessError(1, ["python"], stderr="missing underlying helpers")

    base = SimpleNamespace(REMOTE_PYTHON="python", _remote_command=fail)
    with pytest.raises(RuntimeError, match="missing underlying helpers"):
        operator.cpu_preflight(base, operator.REMOTE / "config.json", "a" * 64)


@pytest.mark.parametrize("mutation", [{"cuda_initialized": True}, {"reused_source_files_verified": 1}, {"config_sha256": "b" * 64}, {"imported_helpers": []}, {"cases_verified": 1023}, {"quality_certified": True}])
def test_operator_rejects_invalid_cpu_receipt(mutation):
    operator = load("operate_capture")
    receipt = {"config_sha256": "a" * 64, "cpu_validation_passed": True,
               "torch_imported": True, "cuda_initialized": False,
               "reused_source_files_verified": 0, "cases_verified": 1024,
               **{key: False for key in ("quality_certified", "qualification_allowed", "route_qualified", "promotion_allowed", "winner_selected")},
               "imported_helpers": sorted(["continuation_scoring", "mesh_architectures", "mesh_rendering", "resource_guard", "roster_runtime", "transfer_runtime", "mesh_adapter", "selected_layer_training", "transfer_controls", "fit_probe"])}
    receipt.update(mutation)
    base = SimpleNamespace(REMOTE_PYTHON="python", _remote_command=lambda *_a, **_k: SimpleNamespace(stdout=json.dumps(receipt)))
    with pytest.raises(ValueError, match="CPU preflight failed"):
        operator.cpu_preflight(base, operator.REMOTE / "config.json", "a" * 64)
