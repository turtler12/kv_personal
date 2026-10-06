from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).parent
STUDY = ROOT.parent
TRAIN = STUDY / "training-v1"
BASE = STUDY.parent / "qwen-granite-generalization-v1"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def flags() -> dict:
    return {
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }


def synthetic_training(builder, tmp_path: Path) -> dict:
    train = builder.read(TRAIN / "protocol-gh200-v1.json")
    checkpoint = {
        "path": "/remote/adapter-endpoint-01536.pt",
        "bytes": 278_287_545,
        "sha256": "1" * 64,
    }
    start_stat = {"path": train["starting_checkpoint"]["path"], "bytes": train["starting_checkpoint"]["bytes"],
                  "device": 64769, "inode": 101, "mtime_ns": 201}
    end_stat = {"path": checkpoint["path"], "bytes": checkpoint["bytes"],
                "device": 64769, "inode": 102, "mtime_ns": 202}
    seed_stat = {"path": train["seeded_control_checkpoint"]["path"], "bytes": train["seeded_control_checkpoint"]["bytes"],
                 "device": 64769, "inode": 103, "mtime_ns": 203}
    endpoint = {
        "schema": "qwen-granite-coverage-960-training-checkpoint/v1",
        "label": "endpoint-01536", "step": 1536,
        "dimensions": train["dimensions"], "mapping": "normalized_depth",
        "seed": 2026100222, "objective": "pure_kl", "checkpoint": checkpoint,
        "adapter_manifest": {"manifest_sha256": "2" * 64},
        "prior_updates": 576, "added_updates": 960, "cumulative_updates": 1536,
        "optimizer_steps": 960, "fresh_optimizer": True,
        "optimizer_state_resumed": False, **flags(),
    }
    endpoint_path = tmp_path / "adapter-endpoint-01536.json"
    write_json(endpoint_path, endpoint)
    frozen_path = tmp_path / "ENDPOINT-FROZEN.json"
    result_path = tmp_path / "result.json"
    physical_path = tmp_path / "physical.json"
    acceptance_path = tmp_path / "acceptance.json"
    endpoint_ref = builder.binding(endpoint_path)
    frozen = {
        "schema": "qwen-granite-coverage-960-training-endpoint-frozen/v1",
        "endpoint": endpoint_ref, "training_summary": {"sha256": "3" * 64},
        "endpoint_change_proof": {"changed": True},
        "final_optimizer_state": {"step": 960},
        "starting_checkpoint_identity": start_stat,
        "seeded_control_identity": seed_stat,
        "updates": 960, "prior_updates": 576, "added_updates": 960,
        "cumulative_updates": 1536, "optimizer_steps": 960,
        "fresh_optimizer": True, "optimizer_state_resumed": False,
        "evaluation_observed": False, **flags(),
    }
    write_json(frozen_path, frozen)
    result = {
        "schema": "qwen-granite-coverage-960-training-result/v1",
        "config_sha256": builder.TRAIN_SHA, "endpoint": endpoint_ref,
        "endpoint_frozen": builder.binding(frozen_path),
        "model_before": train["accepted_target_model_manifest"],
        "updates": 960, "prior_updates": 576, "added_updates": 960,
        "cumulative_updates": 1536, "optimizer_steps": 960,
        "operative_source_cases": 960, "training_performed": True,
        "evaluation_performed": False, "dev_evaluation_performed": False,
        "dev_source_values_loaded": False, "fresh_optimizer": True,
        "optimizer_state_resumed": False, **flags(),
    }
    write_json(result_path, result)
    result_ref = builder.binding(result_path)
    physical = {
        "schema": "qwen-granite-coverage-960-training-physical-closure/v1",
        "verdict": "PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE",
        "config": {"path": "/remote/protocol.json", "bytes": 1, "sha256": builder.TRAIN_SHA},
        "result": result_ref, "strict_zero_cleanup": True, "contains_tensors": False,
        "prehash_metadata_validated": True, "new_endpoint_files_rehashed": 1,
        "source_files_statted": 960, "dev_source_files_statted": 0,
        "source_files_rehashed": 0, "historical_checkpoint_files_rehashed": 0,
        "starting_checkpoint_rehashed": False, "seeded_control_rehashed": False,
        "starting_checkpoint_stat": start_stat, "endpoint_stat": end_stat,
        "seeded_control_stat": seed_stat, "endpoint": checkpoint, **flags(),
    }
    write_json(physical_path, physical)
    physical_ref = builder.binding(physical_path)
    acceptance = {
        "schema": "qwen-granite-coverage-960-training-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE",
        "approved": True, "config_sha256": builder.TRAIN_SHA,
        "result": result_ref, "physical_closure": physical_ref, **flags(),
    }
    write_json(acceptance_path, acceptance)
    paths = {
        "training_acceptance": acceptance_path,
        "training_result": result_path,
        "training_physical_closure": physical_path,
        "extended_endpoint_01536_metadata": endpoint_path,
        "endpoint_frozen": frozen_path,
    }
    values = {"training_acceptance": acceptance, "training_result": result,
              "training_physical_closure": physical,
              "extended_endpoint_01536_metadata": endpoint, "endpoint_frozen": frozen}
    anchors = {
        "schema": "qwen-granite-coverage-960-evaluation-checkpoint-stat-anchors/v1",
        "training_physical_closure_sha256": builder.digest(physical_path),
        "fit_physical_closure_sha256": builder.read(builder.PRIOR / "protocol-gh200-v1.json")["fit_physical_closure"]["sha256"],
        "historical_files_hashed": 0, "files": [start_stat, end_stat, seed_stat],
    }
    return {"train": train, "base": builder.read(BASE / "protocol-gh200-v1.json"),
            "paths": paths, "values": values, "anchors": anchors}


def test_protocol_matches_producer_and_is_metadata_only(tmp_path: Path) -> None:
    builder = load("coverage_eval_builder_test", ROOT / "build_evaluation_bundle.py")
    producer = load("coverage_eval_producer_test", ROOT / "eval_phase.py")
    config, sources, derived = builder.protocol(synthetic_training(builder, tmp_path))
    assert set(config) == producer.TOP_KEYS
    assert set(config["code"]) == {"driver", "launcher", "collector"}
    assert set(config["helpers"]) == set(producer.HELPER_IMPORT_ORDER)
    assert config["models"]["source"]["identity"] == producer.SOURCE_IDENTITY
    assert config["models"]["target"]["identity"] == producer.TARGET_IDENTITY
    assert config["parity"] == {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64}
    assert config["tensor_budget"] == {"native_reference_bytes_maximum": 1 << 30,
                                       "disk_reserve_bytes": 30 << 30}
    assert "postprocessor" in config and "comparator" in config
    assert {
        "prior_training_acceptance",
        "prior_training_result",
        "prior_training_physical_closure",
        "prior_evaluation_acceptance",
        "prior_evaluation_result",
        "prior_evaluation_physical_closure",
        "prior_evaluation_comparison",
    } <= set(config)
    assert all(
        name in sources
        for name in (
            "prior-evaluation-acceptance-v1.json",
            "prior-evaluation-result.json",
            "prior-evaluation-physical-closure-v1.json",
            "prior-evaluation-comparison-v1.json",
        )
    )
    assert config["current_endpoint_00576_checkpoint"]["sha256"] == (
        "3bf235b5d37c0d5229b823ae642696b791ad1f4e577f5f10e692fc1650bc6f98"
    )
    assert config["extended_endpoint_01536_metadata"]["path"].endswith(
        "/training/adapter-endpoint-01536.json"
    )
    assert set(derived) == {"checkpoint-stat-identities-v1.json"}
    assert all(path.suffix != ".pt" for path in sources.values())


def test_missing_training_acceptance_fails_before_build_outputs(monkeypatch, tmp_path: Path) -> None:
    builder = load("coverage_eval_builder_missing", ROOT / "build_evaluation_bundle.py")
    monkeypatch.setattr(builder, "validate_review", lambda: None)
    (tmp_path / "protocol-gh200-v1.json").write_bytes(
        (TRAIN / "protocol-gh200-v1.json").read_bytes()
    )
    monkeypatch.setattr(builder, "TRAIN", tmp_path)
    with pytest.raises(ValueError, match="only regular code/metadata"):
        builder.inputs()
    assert not any(tmp_path.glob("upload-v1"))
    assert not any(tmp_path.glob("*.tar.gz"))


def test_code_review_rejects_a_pin_mutation(monkeypatch) -> None:
    builder = load("coverage_eval_builder_review", ROOT / "build_evaluation_bundle.py")
    review = {
        "schema": "qwen-granite-coverage-960-evaluation-code-review/v1",
        "verdict": "APPROVE_FROZEN_EVALUATION_CODE", "approved": True,
        "files": {name: builder.binding(ROOT / name) for name in builder.REVIEWED_FILES},
        **flags(),
    }
    review["files"]["eval_phase.py"] = {**review["files"]["eval_phase.py"], "sha256": "0" * 64}
    monkeypatch.setattr(builder, "read", lambda _path: review)
    with pytest.raises(ValueError, match="code changed after review"):
        builder.validate_review()
