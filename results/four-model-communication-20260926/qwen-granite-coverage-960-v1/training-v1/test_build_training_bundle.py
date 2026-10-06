from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "coverage_960_training_builder", HERE / "build_training_bundle.py"
)
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = subject
SPEC.loader.exec_module(subject)


def test_protocol_matches_driver_top_level_contract_without_tensor_reads() -> None:
    prior = json.loads(
        (HERE.parent.parent / "qwen-granite-coverage-extension-v1/training-v1/protocol-gh200-v1.json").read_text()
    )
    capture = json.loads((HERE.parent / "capture-v1/protocol-gh200-v1.json").read_text())
    start = json.loads(
        (HERE.parent.parent / "qwen-granite-coverage-extension-v1/training-v1/retrieved-training-v1/run-v1/training/adapter-endpoint-00576.json").read_text()
    )
    seed = json.loads(
        (HERE.parent.parent / "qwen-granite-adapter-fit-map-retry-v1/retrieved-v1/run-v1/training/adapter-seeded-untrained.json").read_text()
    )
    metadata = HERE.parent / "quartile-clarification-v1.json"
    paths = {
        key: (metadata, f"{key}.json")
        for key in (
            "data", "data_readiness", "capture_acceptance", "capture_result",
            "capture_physical_closure", "source_manifest", "training_source_manifest",
            "quartile_clarification", "prior_training_acceptance",
            "prior_training_result", "prior_training_physical_closure",
            "starting_checkpoint_metadata", "seeded_control_metadata",
            "accepted_target_model_manifest", "plan", "plan_approval",
        )
    }
    config = subject.protocol({
        "paths": paths,
        "values": {
            "starting_checkpoint_metadata": start,
            "seeded_control_metadata": seed,
        },
        "prior": prior,
        "capture": capture,
    })
    phase_spec = importlib.util.spec_from_file_location(
        "coverage_960_training_phase_contract", HERE / "training_phase.py"
    )
    assert phase_spec and phase_spec.loader
    phase = importlib.util.module_from_spec(phase_spec)
    phase_spec.loader.exec_module(phase)
    assert set(config) == phase.TOP_KEYS
    assert config["training"] == {
        "updates": 960, "epochs": 1, "cases": 960, "objective": "pure_kl",
        "scored_tokens": 64, "prior_updates": 576, "added_updates": 960,
        "cumulative_updates": 1536, "optimizer_steps": 960,
        "fresh_optimizer": True, "optimizer_state_resumed": False,
    }
    assert config["starting_checkpoint"]["sha256"] == subject.START_SHA256
    assert config["cuda"]["external_owner_baseline"] == []


def test_sources_bind_future_capture_and_accepted_prior_endpoint_paths() -> None:
    paths = subject.sources()
    assert paths["capture_acceptance"][0] == HERE.parent / "capture-v1/capture-independent-acceptance-v1.json"
    assert paths["source_manifest"][0] == HERE.parent / "capture-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
    assert paths["prior_training_physical_closure"][0].name == "training-physical-closure-v1.json"
    assert paths["starting_checkpoint_metadata"][0].name == "adapter-endpoint-00576.json"
    assert paths["quartile_clarification"][0] == HERE.parent / "quartile-clarification-v1.json"


def test_inputs_fail_closed_until_capture_acceptance_and_code_review_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(subject, "validate_review", lambda: None)
    with pytest.raises(RuntimeError, match="metadata is not a regular file"):
        subject.inputs()


def test_review_requires_exact_owned_file_inventory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    review = {
        "schema": "qwen-granite-coverage-960-training-code-review/v1",
        "verdict": "APPROVE_COVERAGE_960_TRAINING_IMPLEMENTATION",
        "approved": True,
        "files": {},
        **subject.FLAGS,
    }
    path = tmp_path / "training-code-review-v1.json"
    path.write_text(json.dumps(review))
    monkeypatch.setattr(subject, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="code review missing"):
        subject.validate_review()


def test_build_refuses_any_existing_immutable_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(subject, "ROOT", tmp_path)
    (tmp_path / "protocol-gh200-v1.json").write_text("{}")
    with pytest.raises(FileExistsError, match="immutable build output"):
        subject.build()
