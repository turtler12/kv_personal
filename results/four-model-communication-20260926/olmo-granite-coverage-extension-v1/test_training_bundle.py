from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil

import pytest


HERE = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load_module("coverage_training_builder_test", HERE / "build_training_bundle.py")
producer = load_module("coverage_training_producer_test", HERE / "train_phase.py")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


@pytest.fixture
def accepted_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for relative in (
        "PLAN.md", "data-v1/cases-v1.json", "data-v1/data-readiness-v1.json",
        "train_phase.py", "launch_training.py", "operate_training.py",
        "collect_training.py", "build_training_bundle.py", "prepare_training_sources.py",
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / relative, target)
    capture = tmp_path / "capture-v1"
    capture.mkdir()
    shutil.copyfile(HERE / "capture-v1/protocol-h100-v1.json", capture / "protocol-h100-v1.json")
    source_path = capture / "retrieved-capture-v1/run-v1/source/combined-manifest.json"
    records = [
        {
            "case_id": f"train-{index:04d}", "study_split": "training",
            "file": {"path": f"/capture/{index:04d}.pt", "bytes": 1, "sha256": "a" * 64},
            **builder.FLAGS,
        }
        for index in range(2048)
    ] + [
        {
            "case_id": f"dev-{index:02d}", "study_split": "candidate_validation",
            "file": {"path": f"/capture/{2048 + index:04d}.pt", "bytes": 1, "sha256": "b" * 64},
            **builder.FLAGS,
        }
        for index in range(64)
    ]
    source = {
        "schema": "olmo-granite-coverage-extension-source-combined-manifest/v1",
        "records": records, **builder.FLAGS,
    }
    write_json(source_path, source)
    result_path = capture / "retrieved-capture-v1/run-v1/result.json"
    result = {
        "schema": "olmo-granite-coverage-extension-source-capture-result/v1",
        "config_sha256": builder.CAPTURE_CONFIG_SHA256,
        "combined_manifest": builder.binding(source_path, source_path),
        **builder.FLAGS,
    }
    write_json(result_path, result)
    physical_path = capture / "capture-physical-closure-v1.json"
    physical = {
        "schema": "olmo-granite-coverage-extension-source-capture-physical-closure/v1",
        "verdict": "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "config": {"path": "/config", "bytes": 1, "sha256": builder.CAPTURE_CONFIG_SHA256},
        "result": builder.binding(result_path, result_path),
        "new_tensor_files_rehashed": 2112, "historical_files_rehashed": 0,
        "strict_zero_cleanup": True, **builder.FLAGS,
    }
    write_json(physical_path, physical)
    acceptance_path = capture / "capture-independent-acceptance-v1.json"
    acceptance = {
        "schema": "olmo-granite-coverage-extension-source-capture-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_SOURCE_CAPTURE_PHASE", "approved": True,
        "config_sha256": builder.CAPTURE_CONFIG_SHA256,
        "result": builder.binding(result_path, result_path),
        "physical_closure": builder.binding(physical_path, physical_path),
        **builder.FLAGS,
    }
    write_json(acceptance_path, acceptance)
    training = tmp_path / "training-v1"
    training.mkdir()
    training_source = {
        "schema": "olmo-granite-coverage-extension-training-source-manifest/v1",
        "source_manifest": builder.binding(source_path, source_path),
        "records": records[:2048], "case_ids": [row["case_id"] for row in records[:2048]],
        "cases": 2048,
        "dev_case_ids_excluded": [row["case_id"] for row in records[2048:]],
        "dev_paths_excluded": [row["file"]["path"] for row in records[2048:]],
        "source_only": True, **builder.FLAGS,
    }
    write_json(training / "training-source-manifest-v1.json", training_source)
    approval = {
        "schema": "olmo-granite-coverage-extension-training-plan-approval/v1",
        "verdict": "APPROVE_FROZEN_COVERAGE_EXTENSION_TRAINING",
        "approved": True, "launch_approved": False,
        "plan_sha256": builder.digest(tmp_path / "PLAN.md"),
        "data_sha256": builder.digest(tmp_path / "data-v1/cases-v1.json"),
        "readiness_sha256": builder.digest(tmp_path / "data-v1/data-readiness-v1.json"),
        **builder.FLAGS,
    }
    write_json(training / "training-plan-approval-v1.json", approval)
    review = {
        "schema": "olmo-granite-coverage-extension-training-code-review/v1",
        "verdict": "APPROVE_COVERAGE_EXTENSION_TRAINING_IMPLEMENTATION",
        "approved": True,
        "files": {
            name: builder.binding(tmp_path / name, tmp_path / name)
            for name in builder.REVIEWED_FILES
        },
        **builder.FLAGS,
    }
    write_json(training / "training-code-review-v1.json", review)
    monkeypatch.setattr(builder, "STUDY", tmp_path)
    monkeypatch.setattr(builder, "ROOT", training)
    monkeypatch.setattr(builder, "CAPTURE", capture)
    return tmp_path


def test_protocol_uses_real_accepted_prior_endpoint_and_train_only_capture(
    accepted_inputs: Path,
) -> None:
    resolved = builder.inputs()
    config = builder.protocol(resolved)
    assert set(config) == producer.TOP_KEYS
    assert config["starting_checkpoint"]["sha256"] == builder.STARTING_CHECKPOINT_SHA256
    assert config["prior_evaluation_physical_closure"]["sha256"] == builder.PRIOR_EVALUATION_PHYSICAL_SHA256
    assert config["training"]["fresh_optimizer"] is True
    assert config["training"]["optimizer_state_resumed"] is False
    assert config["training_source_manifest"]["path"].endswith("training-source-manifest-v1.json")
    assert config["output_root"].endswith("coverage-extension-v1/training-v1/attempt-v1")


def test_builder_rejects_mutated_capture_acceptance(accepted_inputs: Path) -> None:
    path = builder.CAPTURE / "capture-independent-acceptance-v1.json"
    value = json.loads(path.read_text())
    value["approved"] = False
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="accepted physical closure"):
        builder.inputs()


def test_exact_payload_is_metadata_only_and_nonoverwriting(accepted_inputs: Path) -> None:
    receipt = builder.build()
    manifest = json.loads((builder.ROOT / "upload-manifest-v1.json").read_text())
    assert manifest["contains_tensors"] is False
    assert all(not name.endswith(".pt") for name in manifest["files"])
    assert len(manifest["files"]) == len(set(manifest["files"]))
    assert receipt["config"]["sha256"] == builder.digest(builder.ROOT / "protocol-h100-v1.json")
    with pytest.raises(FileExistsError):
        builder.build()
