from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import random

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "validate_results_v11_two_pass_test", HERE / "validate_results_v11.py"
)
assert spec and spec.loader
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def policy(stage: str, config_sha256: str) -> dict:
    counts = validator.RESIDUAL_PARAMETER_COUNTS
    residual_count = counts["down"] + counts["up"]
    return {
        "schema_version": "scale72-mapper-training-policy/v1",
        "stage": stage,
        "config_sha256": config_sha256,
        **validator.RESIDUAL_ONLY_POLICY,
        "parameter_counts": counts,
        "total_parameters": sum(counts.values()),
        "trainable_parameter_count": residual_count,
        "frozen_parameter_count": counts["weight"] + counts["bias"],
        "optimizer_parameter_count": residual_count,
    }


def order_hash(values: list[str]) -> str:
    payload = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    return __import__("hashlib").sha256(payload).hexdigest()


def build_proof_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    evidence = tmp_path / "evidence"
    assets = tmp_path / "validator-assets"
    assets.mkdir()
    (assets / "deployment-manifest-v10.json").write_text("{}\n")
    (assets / "verify_residual_two_pass_v1.py").write_text("# fixture\n")
    monkeypatch.setattr(validator, "HERE", assets)
    monkeypatch.setattr(validator, "EVIDENCE", evidence)
    parent = evidence / "campaign-v10"
    root = evidence / "campaign-v11"
    candidate_config = {
        "steps": 1024,
        "seed": 23,
        "mapper_training_policy": validator.RESIDUAL_ONLY_POLICY,
    }
    write(root / "config.json", candidate_config)
    write(parent / "config.json", {**candidate_config, "steps": 512})
    parent_checkpoints = {"step-00000.pt": "1" * 64, "step-00512.pt": "2" * 64}
    candidate_checkpoints = {
        f"step-{step:05d}.pt": f"{index:x}" * 64
        for index, step in enumerate(validator.TWO_PASS_STEPS, start=1)
    }
    write(parent / "train/DONE.json", {"checkpoint_sha256": parent_checkpoints})
    write(root / "train/DONE.json", {"checkpoint_sha256": candidate_checkpoints})

    policy_hashes = {}
    for stage in ("smoke", "train"):
        path = root / stage / "training-policy.json"
        write(path, policy(stage, validator.contract.sha(root / "config.json")))
        policy_hashes[stage] = validator.contract.sha(path)
        done = {"training_policy_sha256": policy_hashes[stage]}
        if stage == "train":
            done["checkpoint_sha256"] = candidate_checkpoints
        write(root / stage / "DONE.json", done)

    cases = [{"id": f"case-{index}"} for index in range(512)]
    write(root / "data/train.json", cases)
    rng = random.Random(candidate_config["seed"] + 100)
    ids: list[str] = []
    for _ in range(2):
        order = list(range(512))
        rng.shuffle(order)
        ids.extend(cases[index]["id"] for index in reversed(order))
    write_jsonl(root / "events.jsonl", [{"stage": "training", "case_id": value} for value in ids])
    write_jsonl(
        parent / "events.jsonl",
        [{"stage": "training", "case_id": value} for value in ids[:512]],
    )

    reports = [
        {
            "step": step,
            "frozen_state_bit_identical": True,
            "all_floating_state_finite": True,
            "changed_residual_parameters": [] if step == 0 else ["down", "up"],
        }
        for step in validator.TWO_PASS_STEPS
    ]
    proof = {
        "schema_version": "scale72-residual-two-pass-checkpoint-proof/v1",
        "validation_passed": True,
        "cpu_only": True,
        "campaign": "campaign-v11",
        "parent_campaign": "campaign-v10",
        "step0_matches_v10_all_state": True,
        "step512_matches_v10_all_state": True,
        "first_pass_case_order_matches_v10": True,
        "each_training_case_visited_twice": True,
        "frozen_state_bit_identical_all_checkpoints": True,
        "all_floating_state_finite": True,
        "checkpoint_payloads_remain_in_place": True,
        "models_captures_or_evaluation_loaded": False,
        "training_updates": 1024,
        "checkpoint_steps": list(validator.TWO_PASS_STEPS),
        "frozen_fields": validator.RESIDUAL_FROZEN_FIELDS,
        "parameter_counts": validator.RESIDUAL_PARAMETER_COUNTS,
        "config_sha256": validator.contract.sha(root / "config.json"),
        "train_done_sha256": validator.contract.sha(root / "train/DONE.json"),
        "parent_train_done_sha256": validator.contract.sha(parent / "train/DONE.json"),
        "source_manifest_sha256": validator.contract.sha(assets / "deployment-manifest-v10.json"),
        "script_sha256": validator.contract.sha(assets / "verify_residual_two_pass_v1.py"),
        "checkpoint_sha256": candidate_checkpoints,
        "parent_checkpoint_sha256": parent_checkpoints,
        "training_policy_sha256": policy_hashes,
        "checkpoints": reports,
        "training_order": {
            "candidate_training_events": 1024,
            "parent_training_events": 512,
            "distinct_training_cases": 512,
            "visits_per_case": 2,
            "first_pass_case_order_sha256": order_hash(ids[:512]),
            "second_pass_case_order_sha256": order_hash(ids[512:]),
            "full_case_order_sha256": order_hash(ids),
            "first_pass_matches_v10": True,
            "deterministic_two_pass_order_matches_config_seed": True,
            "all_training_metrics_finite": True,
        },
    }
    proof_path = root / "train/residual-two-pass-checkpoint-proof.json"
    write(proof_path, proof)
    remote = Path("/home/ubuntu/cross-family-scale72-20261003")
    write(
        evidence / "campaign-v11-supervisor.json",
        {
            "residual_two_pass_validation": {
                "exit_code": 0,
                "pid": 123,
                "artifact_sha256": validator.contract.sha(proof_path),
                "command": [
                    str(remote / "runtime-v2/bin/python"), "-u",
                    str(remote / "src-v10/verify_residual_two_pass_v1.py"),
                    "--root", str(remote),
                    "--output", str(remote / "campaign-v11/train/residual-two-pass-checkpoint-proof.json"),
                ],
            }
        },
    )
    return evidence, root


def test_checkpoint_schedules_preserve_legacy_and_require_residual_two_pass() -> None:
    assert validator._checkpoint_steps({"steps": 512}) == (0, 128, 256, 384, 512)
    assert validator._checkpoint_steps({
        "steps": 1024, "mapper_training_policy": validator.RESIDUAL_ONLY_POLICY
    }) == validator.TWO_PASS_STEPS
    with pytest.raises(ValueError, match="update budget"):
        validator._checkpoint_steps({"steps": 768})
    with pytest.raises(ValueError, match="residual-only"):
        validator._checkpoint_steps({"steps": 1024})


def test_training_checkpoint_manifest_rejects_missing_and_bad_hash() -> None:
    config = {"steps": 1024, "mapper_training_policy": validator.RESIDUAL_ONLY_POLICY}
    manifest = {f"step-{step:05d}.pt": "a" * 64 for step in validator.TWO_PASS_STEPS}
    validator._require_training_checkpoints({"checkpoint_sha256": manifest}, config)
    missing = dict(manifest)
    missing.pop("step-01024.pt")
    with pytest.raises(ValueError, match="schedule"):
        validator._require_training_checkpoints({"checkpoint_sha256": missing}, config)
    invalid = dict(manifest)
    invalid["step-01024.pt"] = "short"
    with pytest.raises(ValueError, match="hash"):
        validator._require_training_checkpoints({"checkpoint_sha256": invalid}, config)


def test_two_pass_proof_accepts_bound_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, root = build_proof_fixture(tmp_path, monkeypatch)
    result = validator._require_residual_two_pass_checkpoint_proof(root)
    assert result["validation_passed"] is True


@pytest.mark.parametrize("mutation", ["missing_state", "hash", "order"])
def test_two_pass_proof_rejects_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    _, root = build_proof_fixture(tmp_path, monkeypatch)
    proof_path = root / "train/residual-two-pass-checkpoint-proof.json"
    if mutation == "order":
        rows = validator.contract.jsonl(root / "events.jsonl")
        rows[512]["case_id"] = rows[0]["case_id"]
        write_jsonl(root / "events.jsonl", rows)
    else:
        proof = validator.contract.read(proof_path)
        if mutation == "missing_state":
            proof["checkpoints"][3].pop("all_floating_state_finite")
        else:
            proof["checkpoint_sha256"]["step-01024.pt"] = "f" * 64
        write(proof_path, proof)
    with pytest.raises(ValueError):
        validator._require_residual_two_pass_checkpoint_proof(root)
