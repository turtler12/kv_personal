from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "run_completed_v11_audits_under_test", HERE / "run_completed_v11_audits.py"
)
assert spec and spec.loader
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def fixture(tmp_path: Path, *, status: str = "development_rejected") -> Path:
    root = tmp_path / "root"
    campaign = root / "campaign-v11"
    parent = root / "campaign-v10"
    source = root / "src-v10"
    source.mkdir(parents=True)
    (source / "deployment-manifest.json").write_text("{}\n")
    (source / "verify_residual_two_pass_v1.py").write_text("# proof\n")
    write(campaign / "config.json", {"steps": 1024})
    write(campaign / "prepare/independent-tokenizer-audit.json", {
        "schema_version": "scale72-residual-two-pass-preparation-validation/v1",
        "validation_passed": True,
        "gpu_used": False,
        "rows_per_split": {
            "train": 512, "dev": 64, "test": 256, "warmup": 16, "final": 256,
        },
        "total_frozen_rows_checked": 1104,
        "evaluation_data_byte_identical": True,
        "config_sha256": audit.digest(campaign / "config.json"),
    })
    checkpoints = {
        f"step-{step:05d}.pt": f"{index:x}" * 64
        for index, step in enumerate(audit.CHECKPOINT_STEPS, start=1)
    }
    parent_checkpoints = {"step-00000.pt": "a" * 64, "step-00512.pt": "b" * 64}
    write(campaign / "train/DONE.json", {"checkpoint_sha256": checkpoints})
    write(parent / "train/DONE.json", {"checkpoint_sha256": parent_checkpoints})
    policy_hashes = {}
    for stage in ("smoke", "train"):
        path = campaign / stage / "training-policy.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{stage}\n")
        policy_hashes[stage] = audit.digest(path)
    reports = [
        {
            "step": step,
            "frozen_state_bit_identical": True,
            "all_floating_state_finite": True,
            "changed_residual_parameters": [] if step == 0 else ["down", "up"],
        }
        for step in audit.CHECKPOINT_STEPS
    ]
    proof = {
        "schema_version": "scale72-residual-two-pass-checkpoint-proof/v1",
        "validation_passed": True,
        "cpu_only": True,
        "campaign": "campaign-v11",
        "parent_campaign": "campaign-v10",
        "training_updates": 1024,
        "checkpoint_steps": list(audit.CHECKPOINT_STEPS),
        "step0_matches_v10_all_state": True,
        "step512_matches_v10_all_state": True,
        "first_pass_case_order_matches_v10": True,
        "each_training_case_visited_twice": True,
        "frozen_state_bit_identical_all_checkpoints": True,
        "all_floating_state_finite": True,
        "checkpoint_payloads_remain_in_place": True,
        "models_captures_or_evaluation_loaded": False,
        "checkpoint_sha256": checkpoints,
        "config_sha256": audit.digest(campaign / "config.json"),
        "train_done_sha256": audit.digest(campaign / "train/DONE.json"),
        "parent_train_done_sha256": audit.digest(parent / "train/DONE.json"),
        "parent_checkpoint_sha256": parent_checkpoints,
        "source_manifest_sha256": audit.digest(source / "deployment-manifest.json"),
        "script_sha256": audit.digest(source / "verify_residual_two_pass_v1.py"),
        "training_policy_sha256": policy_hashes,
        "checkpoints": reports,
        "training_order": {
            "candidate_training_events": 1024,
            "parent_training_events": 512,
            "distinct_training_cases": 512,
            "visits_per_case": 2,
            "first_pass_matches_v10": True,
            "deterministic_two_pass_order_matches_config_seed": True,
            "all_training_metrics_finite": True,
        },
    }
    proof_path = campaign / "train/residual-two-pass-checkpoint-proof.json"
    write(proof_path, proof)
    selected = "step-01024.pt"
    write(campaign / "development/selection.json", {
        "step": 1024,
        "checkpoint": str(campaign / "train/checkpoints" / selected),
        "checkpoint_sha256": checkpoints[selected],
    })
    supervisor = {
        "status": status,
        "residual_two_pass_validation": {
            "exit_code": 0,
            "pid": 123,
            "artifact_sha256": audit.digest(proof_path),
            "command": [
                "/home/ubuntu/cross-family-scale72-20261003/runtime-v2/bin/python", "-u",
                "/home/ubuntu/cross-family-scale72-20261003/src-v10/verify_residual_two_pass_v1.py",
                "--root", "/home/ubuntu/cross-family-scale72-20261003",
                "--output", "/home/ubuntu/cross-family-scale72-20261003/campaign-v11/train/residual-two-pass-checkpoint-proof.json",
            ],
        },
    }
    write(root / "campaign-v11-supervisor.json", supervisor)
    write(root / "campaign-v11-development-exit.json", {
        "exit_code": 2 if status == "development_rejected" else 0
    })
    if status == "complete":
        write(root / "campaign-v11-final-exit.json", {"exit_code": 0})
    return root


def test_admits_rejected_campaign_after_gpu_timing(tmp_path: Path) -> None:
    root = fixture(tmp_path)
    result = audit.admit_completed_campaign(root)
    assert result["final_completed"] is False
    assert len(result["expected_checkpoints"]) == 9
    assert result["selected_step"] == 1024


def test_admits_successfully_completed_campaign(tmp_path: Path) -> None:
    root = fixture(tmp_path, status="complete")
    assert audit.admit_completed_campaign(root)["final_completed"] is True


def test_refuses_running_campaign(tmp_path: Path) -> None:
    root = fixture(tmp_path, status="running")
    with pytest.raises(AssertionError, match="GPU timing must finish"):
        audit.admit_completed_campaign(root)


def test_rejects_tampered_two_pass_proof(tmp_path: Path) -> None:
    root = fixture(tmp_path)
    path = root / "campaign-v11/train/residual-two-pass-checkpoint-proof.json"
    proof = audit.read(path)
    proof["checkpoint_sha256"]["step-01024.pt"] = "f" * 64
    write(path, proof)
    with pytest.raises(AssertionError):
        audit.admit_completed_campaign(root)


def test_outputs_are_versioned_and_write_is_exclusive(tmp_path: Path) -> None:
    paths = audit.output_paths(tmp_path)
    assert [path.name for path in paths] == [
        "campaign-v11-development-tokenizer-audit.json",
        "campaign-v11-checkpoint-hash-validation-v1.json",
        "campaign-v11-completed-cpu-audits.json",
    ]
    audit.write(paths[0], {"first": True})
    with pytest.raises(FileExistsError):
        audit.write(paths[0], {"second": True})
