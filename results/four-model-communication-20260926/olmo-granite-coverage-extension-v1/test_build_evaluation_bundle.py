from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


builder = load(
    "coverage_extension_build_evaluation_test", HERE / "build_evaluation_bundle.py"
)


def test_builder_fails_closed_before_payload_without_training_acceptance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    training = tmp_path / "training-v1"
    training.mkdir()
    shutil.copyfile(
        HERE / "training-v1/protocol-h100-v1.json",
        training / "protocol-h100-v1.json",
    )
    monkeypatch.setattr(builder, "TRAIN", training)
    with pytest.raises(FileNotFoundError):
        builder.inputs()
    assert not (builder.ROOT / "upload-v1").exists()


def test_training_validator_requires_endpoint_stat_physical_closure() -> None:
    flags = builder.FLAGS
    result_ref = {"path": "/result.json", "bytes": 7, "sha256": "1" * 64}
    physical_ref = {"path": "/physical.json", "bytes": 9, "sha256": "2" * 64}
    result = {
        "schema": "olmo-granite-coverage-extension-training-result/v1",
        "config_sha256": builder.TRAIN_CONFIG_SHA,
        "training_performed": True,
        "evaluation_performed": False,
        "dev_source_values_loaded": False,
        "updates": 2048,
        "prior_updates": 2048,
        "added_updates": 2048,
        "cumulative_updates": 4096,
        "optimizer_steps": 2048,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        **flags,
    }
    acceptance = {
        "schema": "olmo-granite-coverage-extension-training-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE",
        "approved": True,
        "config_sha256": builder.TRAIN_CONFIG_SHA,
        "result": result_ref,
        "physical_closure": physical_ref,
        **flags,
    }
    physical = {
        "schema": "olmo-granite-coverage-extension-training-physical-closure/v1",
        "verdict": "PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE",
        "config": {"sha256": builder.TRAIN_CONFIG_SHA},
        "result": result_ref,
        "new_endpoint_files_rehashed": 1,
        "source_files_statted": 2048,
        "dev_source_files_statted": 0,
        "source_files_rehashed": 0,
        "starting_checkpoint_rehashed": False,
        "strict_zero_cleanup": True,
        "prehash_metadata_validated": True,
        "contains_tensors": False,
        **flags,
    }
    builder.validate_training(acceptance, result, physical, result_ref, physical_ref)
    # The builder's endpoint linkage stage, not the generic acceptance validator,
    # must require the hash-time stat receipt before constructing a payload.
    assert physical.get("endpoint_stat") is None


def test_builder_source_requires_endpoint_stat_match() -> None:
    source = (HERE / "build_evaluation_bundle.py").read_text()
    assert "physical.get('endpoint_stat', {}).get('path')" in source
    assert "physical.get('endpoint_stat', {}).get('bytes')" in source
    assert "anchor['files'][1] != physical['endpoint_stat']" in source
