from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import pytest


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


subject = load("coverage_extension_eval_phase_test", HERE / "eval_phase.py")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def bind(path: Path, remote: str | None = None) -> dict[str, Any]:
    return {
        "path": remote or str(path),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
    }


def write(path: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return bind(path)


class MetadataResolver:
    """Resolve immutable metadata by bytes/SHA without reading tensor contents."""

    def __init__(self) -> None:
        self.cache: dict[tuple[int, str], Path] = {}

    def check(self, record: Mapping[str, Any]) -> Path:
        key = (int(record["bytes"]), str(record["sha256"]))
        if key in self.cache:
            return self.cache[key]
        name = Path(str(record["path"])).name
        candidates = [
            path
            for path in RESULTS.rglob(name)
            if path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == key[0]
            and digest(path) == key[1]
        ]
        assert candidates, f"no local metadata mirror for {record}"
        candidates.sort(key=lambda path: ("retrieved" not in str(path), len(str(path))))
        self.cache[key] = candidates[0]
        return candidates[0]


def future_config(tmp_path: Path) -> tuple[dict[str, Any], MetadataResolver, dict[str, dict[str, Any]]]:
    train = json.loads((HERE / "training-v1/protocol-h100-v1.json").read_text())
    old = json.loads(
        (
            RESULTS
            / "olmo-granite-route-v1/evaluation-manifest-device-retry-v1/"
            "protocol-h100-v1.json"
        ).read_text()
    )
    resolver = MetadataResolver()
    flags = subject.FLAGS
    remote = "/home/ubuntu/model-mesh-20260926/olmo-granite-coverage-extension-v1"

    data = json.loads(resolver.check(train["data"]).read_text())
    wrong = {
        "schema": "olmo-granite-coverage-extension-wrong-source-plan/v1",
        "data_sha256": train["data"]["sha256"],
        "resampling_helper_sha256": old["helpers"]["transfer_controls"]["sha256"],
        "donor_ids": data["wrong_source_ids"],
        "evidence": data["wrong_source_evidence"],
        **flags,
    }
    wrong_ref = write(tmp_path / "wrong.json", wrong)
    plan_approval = {
        "schema": "olmo-granite-coverage-extension-evaluation-plan-approval/v1",
        "verdict": "APPROVE_FIXED_EXTENSION_EVALUATION",
        "approved": True,
        "launch_approved": False,
        "plan_sha256": train["plan"]["sha256"],
        "data_sha256": train["data"]["sha256"],
        **flags,
    }
    plan_ref = write(tmp_path / "plan-approval.json", plan_approval)

    extended_checkpoint = {
        "path": remote + "/training-v1/attempt-v1/run-v1/training/adapter-endpoint-04096.pt",
        "bytes": 17,
        "sha256": "e" * 64,
    }
    extended_metadata = {
        "schema": "olmo-granite-coverage-extension-training-checkpoint/v1",
        "label": "endpoint-04096",
        "step": 4096,
        "dimensions": subject.DIMENSIONS,
        "mapping": "normalized_depth",
        "seed": subject.SEED,
        "objective": "pure_kl",
        "checkpoint": extended_checkpoint,
        "adapter_manifest": {"manifest_sha256": "a" * 64},
        "prior_updates": 2048,
        "added_updates": 2048,
        "cumulative_updates": 4096,
        "optimizer_steps": 2048,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        **flags,
    }
    extended_meta_ref = write(tmp_path / "adapter-endpoint-04096.json", extended_metadata)
    endpoint_change = {"sha256": "1" * 64}
    optimizer_final = {"sha256": "2" * 64}
    starting_identity = {"sha256": "3" * 64}
    summary = {"sha256": "4" * 64}
    frozen = {
        "schema": "olmo-granite-coverage-extension-training-endpoint-frozen/v1",
        "endpoint": extended_meta_ref,
        "training_summary": summary,
        "endpoint_change_proof": endpoint_change,
        "final_optimizer_state": optimizer_final,
        "starting_checkpoint_identity": starting_identity,
        "updates": 2048,
        "prior_updates": 2048,
        "added_updates": 2048,
        "cumulative_updates": 4096,
        "optimizer_steps": 2048,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "evaluation_observed": False,
        **flags,
    }
    frozen_ref = write(tmp_path / "ENDPOINT-FROZEN.json", frozen)
    training_result = {
        "schema": "olmo-granite-coverage-extension-training-result/v1",
        "config_sha256": "c1ef7c4d1da4a4ea94f9181efa559157cb67525b04aed3c6bdb53aed4a293bc1",
        "updates": 2048,
        "prior_updates": 2048,
        "added_updates": 2048,
        "cumulative_updates": 4096,
        "optimizer_steps": 2048,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "training_performed": True,
        "evaluation_performed": False,
        "dev_source_values_loaded": False,
        "operative_source_cases": 2048,
        "endpoint": extended_meta_ref,
        "endpoint_frozen": frozen_ref,
        "training_summary": summary,
        "endpoint_change_proof": endpoint_change,
        "optimizer_state_final": optimizer_final,
        "starting_checkpoint_identity": starting_identity,
        "model_before": train["accepted_target_model_manifest"],
        **flags,
    }
    result_ref = write(tmp_path / "training-result.json", training_result)

    old_closure = json.loads(resolver.check(train["prior_evaluation_physical_closure"]).read_text())
    old_stats = {row["path"]: row for row in old_closure["checkpoint_stat_identities"]}
    current_checkpoint = train["starting_checkpoint"]
    seeded_checkpoint = old["seeded_untrained_checkpoint"]
    current_stat = old_stats[current_checkpoint["path"]]
    seeded_stat = old_stats[seeded_checkpoint["path"]]
    extended_stat = {
        "path": extended_checkpoint["path"],
        "bytes": extended_checkpoint["bytes"],
        "device": 64769,
        "inode": 987654,
        "mtime_ns": 1791000000000000000,
    }
    physical = {
        "schema": "olmo-granite-coverage-extension-training-physical-closure/v1",
        "verdict": "PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE",
        "config": {"sha256": training_result["config_sha256"]},
        "result": result_ref,
        "new_endpoint_files_rehashed": 1,
        "source_files_statted": 2048,
        "dev_source_files_statted": 0,
        "source_files_rehashed": 0,
        "starting_checkpoint_rehashed": False,
        "starting_checkpoint_stat": current_stat,
        "endpoint": extended_checkpoint,
        "endpoint_stat": extended_stat,
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        **flags,
    }
    physical_ref = write(tmp_path / "training-physical.json", physical)
    acceptance = {
        "schema": "olmo-granite-coverage-extension-training-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE",
        "approved": True,
        "config_sha256": training_result["config_sha256"],
        "result": result_ref,
        "physical_closure": physical_ref,
        **flags,
    }
    acceptance_ref = write(tmp_path / "training-acceptance.json", acceptance)
    anchor = {
        "schema": "olmo-granite-coverage-extension-evaluation-checkpoint-stat-anchors/v1",
        "training_physical_closure_sha256": physical_ref["sha256"],
        "historical_files_hashed": 0,
        "files": [current_stat, extended_stat, seeded_stat],
    }
    anchor_ref = write(tmp_path / "checkpoint-stats.json", anchor)

    config = {
        **train,
        **{key: old[key] for key in (
            "fit_acceptance", "fit_result", "fit_physical_closure",
            "initialization_report", "seeded_control_proof",
            "seeded_untrained_checkpoint", "seeded_untrained_metadata",
        )},
        "training_acceptance": acceptance_ref,
        "training_result": result_ref,
        "training_physical_closure": physical_ref,
        "baseline_training_acceptance": train["prior_training_acceptance"],
        "baseline_training_result": train["prior_training_result"],
        "baseline_training_physical_closure": train["prior_training_physical_closure"],
        "baseline_evaluation_acceptance": train["prior_evaluation_acceptance"],
        "baseline_evaluation_physical_closure": train["prior_evaluation_physical_closure"],
        "current_endpoint_checkpoint": current_checkpoint,
        "current_endpoint_metadata": train["starting_checkpoint_metadata"],
        "extended_endpoint_checkpoint": extended_checkpoint,
        "extended_endpoint_metadata": extended_meta_ref,
        "endpoint_frozen": frozen_ref,
        "checkpoint_stat_identities": anchor_ref,
        "wrong_source_plan": wrong_ref,
        "plan_approval": plan_ref,
        "helpers": old["helpers"],
    }
    for record in (acceptance_ref, result_ref, physical_ref, extended_meta_ref, frozen_ref, anchor_ref, wrong_ref, plan_ref):
        resolver.cache[(record["bytes"], record["sha256"])] = Path(record["path"])
    stats = {row["path"]: row for row in anchor["files"]}
    return config, resolver, stats


def test_actual_prerequisites_and_synthetic_future_training_validate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, resolver, stats = future_config(tmp_path)
    monkeypatch.setattr(subject, "check", resolver.check)
    monkeypatch.setattr(subject, "stat_check", lambda record: Path(record["path"]))
    monkeypatch.setattr(subject, "stat_identity", lambda path: stats[str(path)])
    validated = subject.validate_prerequisites(config)
    assert len(validated["dev"]) == 64
    assert list(validated["checkpoint_stats"]) == [
        "current_endpoint_checkpoint",
        "extended_endpoint_checkpoint",
        "seeded_untrained_checkpoint",
    ]


def test_missing_training_acceptance_fails_before_data_or_source_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, resolver, _stats = future_config(tmp_path)
    missing = tmp_path / "missing-acceptance.json"
    config["training_acceptance"] = {
        "path": str(missing), "bytes": 1, "sha256": "0" * 64
    }
    touched: list[str] = []

    def observed(record: Mapping[str, Any]) -> Path:
        touched.append(str(record["path"]))
        return resolver.check(record)

    monkeypatch.setattr(subject, "check", observed)
    with pytest.raises((AssertionError, subject.EvaluationPhaseError)):
        subject.validate_prerequisites(config)
    assert touched == [str(missing)]


def test_same_size_extended_endpoint_stat_drift_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, resolver, stats = future_config(tmp_path)
    drifted = dict(stats[config["extended_endpoint_checkpoint"]["path"]])
    drifted["inode"] += 1
    monkeypatch.setattr(subject, "check", resolver.check)
    monkeypatch.setattr(subject, "stat_check", lambda record: Path(record["path"]))
    monkeypatch.setattr(
        subject,
        "stat_identity",
        lambda path: drifted
        if str(path) == config["extended_endpoint_checkpoint"]["path"]
        else stats[str(path)],
    )
    with pytest.raises(subject.EvaluationPhaseError, match="current checkpoint stat"):
        subject.validate_prerequisites(config)
