from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mechanism_driver", HERE / "mechanism_driver.py")
assert spec and spec.loader
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def write(path: Path, value) -> dict:
    path.write_text(json.dumps(value) if not isinstance(value, str) else value)
    return {
        "path": str(path.resolve()), "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def record(path: Path) -> dict:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def fixture(tmp_path: Path, monkeypatch) -> tuple[Path, dict]:
    driver_path = HERE / "mechanism_driver.py"
    driver = {
        "path": str(driver_path.resolve()), "bytes": driver_path.stat().st_size,
        "sha256": hashlib.sha256(driver_path.read_bytes()).hexdigest(),
    }
    case_ids = [f"case-{index:02d}" for index in range(29)]
    prepared = write(tmp_path / "prepared.json", {
        "prepared_sha256": "prepared-internal",
        "schedules": {"broad": case_ids * 4},
        "pairs": [{"case_id": case_id, "category": "lookup"} for case_id in case_ids],
    })
    capture_rows = []
    verification_rows = []
    for case_id in case_ids:
        for variant in ("original", "counterfactual"):
            path = f"/captures/{case_id}/{variant}.pt"
            sha = hashlib.sha256(f"{case_id}:{variant}".encode()).hexdigest()
            capture_rows.append({"case_id": case_id, "variant": variant,
                                 "artifact": {"path": path, "file_sha256": sha,
                                              "serialized_bytes": 100}})
            verification_rows.append({"case_id": case_id, "variant": variant,
                                      "path": path, "sha256": sha, "bytes": 100})
    manifest = write(tmp_path / "capture-manifest.json", {
        "manifest_sha256": "internal", "captures": capture_rows,
    })
    capture_verification = write(tmp_path / "capture-verification.json", {
        "all58hashes_verified": True, "quality_certified": False,
        "manifest_sha256": manifest["sha256"], "captures": verification_rows,
    })
    capture_protocol = write(tmp_path / "capture-protocol.json", {"inputs": {"prepared": prepared}})
    capture_result = write(tmp_path / "capture-result.json", {"manifest": manifest})
    capture_done = write(tmp_path / "capture-DONE.json", {
        "pid": 999_999_991, "result_sha256": capture_result["sha256"],
        "protocol_sha256": capture_protocol["sha256"],
    })
    capture_exit = write(tmp_path / "capture-exit.json", {
        "pid": 999_999_991, "returncode": 0, "driver_running": False,
    })
    capture_release = write(tmp_path / "capture-release.json", {
        "source_pid": 999_999_991, "gpu_lane_released": True,
    })
    comparison = write(tmp_path / "comparison.json", {
        "schema": "paired-source-coverage-development-comparison/v1",
        "advance_larger_development": False, "quality_certified": False,
        "promotion_allowed": False, "failed_criteria": ["coverage"],
    })
    parent = write(tmp_path / "parent.pt", "parent")
    rank1 = write(tmp_path / "rank1.pt", "rank1")
    monkeypatch.setattr(D, "PARENT_SHA256", parent["sha256"])
    monkeypatch.setattr(D, "RANK1_SHA256", rank1["sha256"])
    contract = write(tmp_path / "contract.json", {
        "schema": "paired-source-ranking-strength-mechanism-decision/v1",
        "defined_before_rank4_execution": True, "dev_evaluation_allowed": False,
        "heldout_evaluation_allowed": False,
        "inventory": {"training_updates": 116, "training_forward_calls": 812,
                      "total_forward_calls": 1160, "new_captures": 0},
        "optimizer": {"epsilon": 1e-6, "foreach": False, "fresh_state": True,
                      "gradient_clip_norm": 1.0, "learning_rate": 3e-5,
                      "name": "AdamW", "weight_decay": 0.01},
        "baseline_clipping_context": {"pre_clip_norm_observation_count": 116,
                                      "pre_clip_norm_above_clip_count": 116},
        "source_bindings": {"parent_sha256": parent["sha256"],
                            "rank1_endpoint_sha256": rank1["sha256"],
                            "prepared_file_sha256": prepared["sha256"],
                            "capture_manifest_file_sha256": manifest["sha256"],
                            "prepared_internal_sha256": "prepared-internal",
                            "capture_manifest_internal_sha256": "internal"},
    })
    generic = write(tmp_path / "generic.json", {})
    training_path = tmp_path / "rank1-training.jsonl"
    training_rows = []
    component = {name: 1.0 for name in (
        "loss", "ce", "kl", "mse", "ranking", "own_nll", "crossed_nll", "margin"
    )}
    for step, case_id in enumerate(case_ids * 4, 1):
        training_rows.append({
            "step": step, "epoch": 1 + (step - 1) // 29, "case_id": case_id,
            "category": "lookup", "arm": "broad",
            "ranking_coefficient": 1.0, "ranking_margin": 1.0,
            "grad_norm": 2.0, "mapped_forward_count": 4,
            "teacher_forward_count": 2, "optimizer_updates": 1,
            "original": component, "counterfactual": component,
        })
    training_path.write_text("".join(json.dumps(row) + "\n" for row in training_rows))
    rank1_training = {"path": str(training_path.resolve()),
                      "sha256": hashlib.sha256(training_path.read_bytes()).hexdigest(),
                      "bytes": training_path.stat().st_size}
    queue = write(tmp_path / "queue-DONE.json", {
        "schema": "paired-source-coverage-evaluation-queue-done/v1",
        "pid": 999_999_981, "quality_certified": False, "promotion_allowed": False,
        "completed": [{"arm": "broad", "strict_zero_cleanup": True},
                      {"arm": "repetition", "strict_zero_cleanup": True}],
    })
    global_release = write(tmp_path / "global-release.json", {
        "schema": "paired-source-coverage-global-release/v1",
        "gpu_lane_released": True, "quality_certified": False,
        "queue_done": queue, "owned_pids_absent": [999_999_981],
        "persistent_lock": {"acquired_after_evaluation": True, "device": 64769,
                            "inode": 19190451,
                            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
                            "unlinked": False},
    })
    acceptance = write(tmp_path / "acceptance.json", {
        "schema": "paired-source-coverage-independent-acceptance/v1",
        "verdict": "ACCEPT_COMPLETE_FAILED_COMPARISON",
        "failed_criteria": ["coverage"],
        "bindings": {"saved_comparison": {"sha256": comparison["sha256"]},
                     "queue_done": {"sha256": queue["sha256"]},
                     "evaluation_queue_release": {"sha256": global_release["sha256"]}},
        "lifecycle": {"advance_larger_development": False, "quality_certified": False,
                      "promotion_allowed": False},
    })
    code = {key: dict(driver if key in {"launch", "study_driver", "mechanism_driver"} else generic)
            for key in D.CODE_KEYS}
    inputs = {key: dict(generic) for key in D.INPUT_KEYS}
    inputs.update({
        "prepared": prepared, "capture_manifest": manifest,
        "capture_protocol": capture_protocol, "capture_result": capture_result,
        "capture_done": capture_done, "capture_exit": capture_exit,
        "capture_release": capture_release, "coverage_completion_comparator": comparison,
        "parent_checkpoint": parent, "rank1_endpoint": rank1, "decision_contract": contract,
        "coverage_queue_done": queue, "coverage_global_release": global_release,
        "coverage_comparison_acceptance": acceptance,
        "rank1_training_rows": rank1_training, "capture_verification": capture_verification,
    })
    base = {}
    for key, expected in D.BASE_BINDINGS.items():
        local = tmp_path / f"base-{key}"
        local.write_bytes((key.encode() * (expected["bytes"] // len(key) + 1))[:expected["bytes"]])
        base[key] = write(local, local.read_text())
    monkeypatch.setattr(D, "BASE_BINDINGS", base)
    protocol = {
        "schema": D.SCHEMA, "output": str(D.OUTPUT), "arm": "rank4",
        "updates": 116, "total_forwards": 1160, "timeout_seconds": 1800,
        "seed": 20260929, "no_dev_evaluation": True,
        "quality_certified": False, "promotion_allowed": False,
        "code": code, "inputs": inputs, "base": base,
    }
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol))
    return path, protocol


def test_validate_exact_mechanism_protocol_without_torch(tmp_path, monkeypatch) -> None:
    path, _ = fixture(tmp_path, monkeypatch)
    monkeypatch.delitem(D.sys.modules, "torch", raising=False)
    validated = D.validate(path)
    assert validated["total_forwards"] == 1160
    assert "torch" not in D.sys.modules


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (("total_forwards", 1159, "scope"), ("no_dev_evaluation", False, "scope")),
)
def test_validate_rejects_inventory_or_dev_scope(tmp_path, monkeypatch, field, value, message) -> None:
    path, protocol = fixture(tmp_path, monkeypatch)
    protocol[field] = value
    path.write_text(json.dumps(protocol))
    with pytest.raises(D.MechanismDriverError, match=message):
        D.validate(path)


def test_validate_requires_failed_coverage_advancement(tmp_path, monkeypatch) -> None:
    path, protocol = fixture(tmp_path, monkeypatch)
    comparison_path = Path(protocol["inputs"]["coverage_completion_comparator"]["path"])
    comparison = json.loads(comparison_path.read_text())
    comparison["advance_larger_development"] = True
    protocol["inputs"]["coverage_completion_comparator"] = write(comparison_path, comparison)
    path.write_text(json.dumps(protocol))
    with pytest.raises(D.MechanismDriverError, match="completion decision"):
        D.validate(path)


@pytest.mark.parametrize("mutation", ("norm", "order"))
def test_validate_replays_rank1_schedule_and_clipping(tmp_path, monkeypatch, mutation) -> None:
    path, protocol = fixture(tmp_path, monkeypatch)
    record = protocol["inputs"]["rank1_training_rows"]
    rows_path = Path(record["path"])
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    if mutation == "norm":
        rows[0]["grad_norm"] = 1.0
    else:
        rows[0]["case_id"], rows[1]["case_id"] = rows[1]["case_id"], rows[0]["case_id"]
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    protocol["inputs"]["rank1_training_rows"] = write(rows_path, rows_path.read_text())
    path.write_text(json.dumps(protocol))
    with pytest.raises(D.MechanismDriverError, match="schedule, clipping"):
        D.validate(path)


def test_actual_retrieved_capture_verification_uses_manifest_file_hash(tmp_path) -> None:
    coverage = HERE.parent / "paired-source-coverage-v1" / "retrieved-capture-v1"
    verification = coverage / "capture-artifact-verification-v1.json"
    manifest = coverage / "capture-v1" / "source" / "capture-manifest.json"
    D._validate_capture_verification(record(verification), record(manifest))

    changed = json.loads(verification.read_text())
    changed["manifest_sha256"] = "0" * 64
    changed_record = write(tmp_path / "changed-verification.json", changed)
    with pytest.raises(D.MechanismDriverError, match="capture verification inventory"):
        D._validate_capture_verification(changed_record, record(manifest))


def test_validate_requires_same_bound_file_for_driver_aliases(tmp_path, monkeypatch) -> None:
    path, protocol = fixture(tmp_path, monkeypatch)
    protocol["code"]["study_driver"] = protocol["code"]["endpoint_stage"]
    path.write_text(json.dumps(protocol))
    with pytest.raises(D.MechanismDriverError, match="alias"):
        D.validate(path)


def test_validate_rejects_base_plan_binding_mutation(tmp_path, monkeypatch) -> None:
    path, protocol = fixture(tmp_path, monkeypatch)
    protocol["base"]["plan"] = dict(protocol["base"]["plan"])
    protocol["base"]["plan"]["sha256"] = "0" * 64
    path.write_text(json.dumps(protocol))
    with pytest.raises(D.MechanismDriverError, match="scope|changed input"):
        D.validate(path)


def test_driver_and_actual_frozen_launcher_accept_same_review_verdict(tmp_path, monkeypatch) -> None:
    path, _ = fixture(tmp_path, monkeypatch)
    review = tmp_path / "review.json"
    review.write_text(json.dumps({
        "verdict": "APPROVE_TRAINING_EXECUTION",
        "protocol_sha256": D.file_sha256(path), "quality_certified": False,
    }))
    assert D.validate(path, review)["arm"] == "rank4"

    launcher_path = HERE.parent / "paired-source-coverage-v1" / "launch_study.py"
    launch_spec = importlib.util.spec_from_file_location("actual_coverage_launcher", launcher_path)
    assert launch_spec and launch_spec.loader
    launcher = importlib.util.module_from_spec(launch_spec)
    launch_spec.loader.exec_module(launcher)
    launch_protocol = tmp_path / "launch-protocol.json"
    launch_protocol.write_text(json.dumps({
        "code": {"launch": {"sha256": launcher.sha(launcher_path)},
                 "study_driver": {"path": str(HERE / "mechanism_driver.py")}},
        "output": str(tmp_path / "launch-run"), "timeout_seconds": 1800,
    }))
    launch_review = tmp_path / "launch-review.json"
    launch_review.write_text(json.dumps({
        "verdict": "APPROVE_TRAINING_EXECUTION",
        "protocol_sha256": launcher.sha(launch_protocol),
    }))

    class Process:
        pid = 12345

    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *_args, **_kwargs: Process())
    monkeypatch.setattr(sys, "argv", [
        str(launcher_path), "--protocol", str(launch_protocol),
        "--review", str(launch_review), "--protocol-sha256", launcher.sha(launch_protocol),
        "--review-sha256", launcher.sha(launch_review),
    ])
    launcher.main()
    dispatch = json.loads((tmp_path / "launch-run.dispatch.json").read_text())
    assert dispatch["protocol_sha256"] == launcher.sha(launch_protocol)
