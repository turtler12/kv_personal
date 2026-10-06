"""Production-metadata boundary test for the future training payload."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import build_training_bundle
import prepare_training_sources
import training_phase as subject


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAPTURE = STUDY / "capture-v1"
FIT = STUDY.parent / "qwen-granite-adapter-fit-map-retry-v1"
GENERALIZATION = STUDY.parent / "qwen-granite-generalization-v1"


def dump(path: Path, value: Any) -> dict[str, Any]:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return subject.binding(path)


def test_validate_config_accepts_actual_metadata_without_tensor_access(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_path = STUDY / "data-v1/cases-v1.json"
    readiness_path = STUDY / "data-v1/data-readiness-v1.json"
    capture_result_path = CAPTURE / "retrieved-capture-v1/run-v1/result.json"
    capture_physical_path = CAPTURE / "capture-physical-closure-v1.json"
    source_manifest_path = (
        CAPTURE / "retrieved-capture-v1/run-v1/source/combined-manifest.json"
    )
    capture_physical = json.loads(capture_physical_path.read_text())
    capture_acceptance_path = CAPTURE / "capture-independent-acceptance-v1.json"
    operative_path = ROOT / "training-source-manifest-v1.json"
    assert json.loads(operative_path.read_text()) == prepare_training_sources.prepare(
        data_path, source_manifest_path, capture_acceptance_path,
        capture_physical_path,
    )

    start_path = FIT / "retrieved-v1/run-v1/training/adapter-fit-endpoint.json"
    seed_path = FIT / "retrieved-v1/run-v1/training/adapter-seeded-untrained.json"
    start = json.loads(start_path.read_text())
    seed = json.loads(seed_path.read_text())
    start_manifest_path = tmp_path / "starting-manifest.json"
    seed_manifest_path = tmp_path / "seeded-manifest.json"
    dump(start_manifest_path, start["adapter_manifest"])
    dump(seed_manifest_path, seed["adapter_manifest"])
    target_manifest_path = FIT / "retrieved-v1/run-v1/model-before.json"
    manifest_path = FIT / "upload-v1/roster-manifest-v1.json"
    plan_path = STUDY / "PLAN.md"
    approval_path = STUDY / "prospective-plan-review-v1.json"
    driver = Path(subject.__file__).resolve()
    helper = driver
    config: dict[str, Any] = {
        "schema": subject.CONFIG_SCHEMA,
        "worker_id": "gh200",
        "seed": subject.SEED,
        "helpers": {name: subject.binding(helper) for name in subject.HELPERS},
        "data": subject.binding(data_path),
        "data_readiness": subject.binding(readiness_path),
        "capture_acceptance": subject.binding(capture_acceptance_path),
        "capture_result": subject.binding(capture_result_path),
        "capture_physical_closure": subject.binding(capture_physical_path),
        "source_manifest": subject.binding(source_manifest_path),
        "training_source_manifest": subject.binding(operative_path),
        "fit_acceptance": subject.binding(FIT / "independent-acceptance-v1.json"),
        "fit_result": subject.binding(FIT / "retrieved-v1/run-v1/result.json"),
        "fit_physical_closure": subject.binding(FIT / "physical-closure-v1.json"),
        "checkpoint_stat_anchors": subject.binding(
            GENERALIZATION / "checkpoint-stat-identities-v1.json"
        ),
        "starting_checkpoint": start["checkpoint"],
        "starting_checkpoint_metadata": subject.binding(start_path),
        "starting_adapter_manifest": subject.binding(start_manifest_path),
        "seeded_control_checkpoint": seed["checkpoint"],
        "seeded_control_metadata": subject.binding(seed_path),
        "seeded_control_manifest": subject.binding(seed_manifest_path),
        "accepted_target_model_manifest": subject.binding(target_manifest_path),
        "manifest": subject.binding(manifest_path),
        "plan": subject.binding(plan_path),
        "plan_approval": subject.binding(approval_path),
        "code": {
            "driver": subject.binding(driver),
            "launcher": subject.binding(ROOT / "launch_training.py"),
            "collector": subject.binding(ROOT / "collect_training.py"),
        },
        "cuda": {
            "device": "cuda:0",
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "external_owner_baseline": [],
            "minimum_free_bytes": 50 << 30,
            "allocator_limit_bytes": 44 << 30,
            "process_ceiling_bytes": 43 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        },
        "output_root": "/home/ubuntu/model-mesh-20260926/qwen-granite-coverage-extension-v1/training-v1/attempt-v1",
        "timeout_seconds": 3600,
        "inner_timeout_seconds": 3480,
        "models": {
            "source": {
                "alias": "qwen3", "identity": subject.SOURCE_IDENTITY,
                "artifact_manifest_sha256": subject.SOURCE_ARTIFACT,
                "load_dtype": "float16", "execution_dtype": "float32",
            },
            "target": {
                "alias": "granite", "identity": subject.TARGET_IDENTITY,
                "artifact_manifest_sha256": subject.TARGET_ARTIFACT,
                "load_dtype": "bfloat16", "execution_dtype": "float32",
            },
        },
        "dimensions": subject.DIMENSIONS,
        "training": {
            "updates": 512, "epochs": 1, "cases": 512,
            "objective": "pure_kl", "scored_tokens": 64,
            "prior_updates": 64, "added_updates": 512,
            "cumulative_updates": 576, "optimizer_steps": 512,
            "fresh_optimizer": True, "optimizer_state_resumed": False,
        },
        "tensor_budget": {
            "endpoint_bytes_maximum": 1 << 30,
            "endpoint_serialized_bytes_maximum": 308_207_968,
            "minimum_free_bytes": 32_520_462_688,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": subject.FLAGS,
    }
    config_path = tmp_path / "protocol-gh200-v1.json"
    dump(config_path, config)
    monkeypatch.setattr(build_training_bundle, "validate_review", lambda: None)
    built = build_training_bundle.protocol(build_training_bundle.inputs())
    assert set(built) == subject.TOP_KEYS
    for key in (
        "schema", "worker_id", "seed", "cuda", "lock", "output_root",
        "timeout_seconds", "inner_timeout_seconds", "models", "dimensions",
        "training", "tensor_budget", "flags",
    ):
        assert built[key] == config[key]
    for key in (
        "data", "data_readiness", "capture_acceptance", "capture_result",
        "capture_physical_closure", "source_manifest", "training_source_manifest",
        "fit_acceptance", "fit_result", "fit_physical_closure",
        "checkpoint_stat_anchors", "starting_checkpoint_metadata",
        "seeded_control_metadata", "accepted_target_model_manifest", "plan",
        "plan_approval",
    ):
        assert built[key]["bytes"] == config[key]["bytes"]
        assert built[key]["sha256"] == config[key]["sha256"]
    for name, helper_binding in built["helpers"].items():
        helper_path = (
            FIT / "fit_probe.py" if name == "fit_probe"
            else FIT / "upload-v1" / f"{name}.py"
        )
        accepted = subject.binding(helper_path)
        assert helper_binding["bytes"] == accepted["bytes"]
        assert helper_binding["sha256"] == accepted["sha256"]
    checkpoint_stat_calls: list[Path] = []

    def stat_only(value: dict[str, Any]) -> Path:
        path = Path(str(value["path"]))
        checkpoint_stat_calls.append(path)
        return path

    monkeypatch.setattr(
        subject, "stat_check", stat_only,
    )
    validated = subject.validate_config(config, config_path, subject.sha256(config_path))
    assert len(validated["schedule"]) == 512
    assert validated["source_manifest"]["case_ids"] == [
        row["case_id"] for row in validated["schedule"]
    ]
    assert checkpoint_stat_calls == [
        Path(start["checkpoint"]["path"]), Path(seed["checkpoint"]["path"])
    ]
    assert capture_physical["new_tensor_files_rehashed"] == 576
