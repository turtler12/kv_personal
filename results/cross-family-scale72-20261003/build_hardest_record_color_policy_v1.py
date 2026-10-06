"""Freeze the prospective hardest-record-color policy from audited metadata."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PREDECESSOR_POLICY_SHA256 = "05dde3fe2d99c04abc45d108a6098b2308eaba33555535fbc58d79a247701665"
STRICT_AUDIT_SHA256 = "1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88"
DIAGNOSTIC_SHA256 = "97c2d22d1da8d0b40ac7b974ab5e25ecca18a9cf8c4a2c445a361a60fc5025ec"
PRIVATE_ARTIFACT_NAMES = {"schedule.json", "neighbor-negatives.json", "record-order-augmentations.json",
                          "hardest-color-negatives.json"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _trainer(here: Path) -> Any:
    spec = importlib.util.spec_from_file_location(
        "bound_hardest_record_color_trainer", here / "train_hardest_record_color_v1.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load candidate policy contract")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    return trainer


def build_policy(here: Path = HERE) -> dict[str, Any]:
    trainer = _trainer(here)
    evidence = here / "remote-evidence"
    predecessor = here / "record-order-policy-v1.json"
    audit_path = evidence / "record-order-evaluation-v2/independent-development-validation.json"
    diagnostic_path = evidence / "alignment-identifiability-v1/RESULT.json"
    for path, expected in ((predecessor, PREDECESSOR_POLICY_SHA256),
                           (audit_path, STRICT_AUDIT_SHA256), (diagnostic_path, DIAGNOSTIC_SHA256)):
        if digest(path) != expected:
            raise ValueError("completed predecessor or diagnostic evidence differs")
    audit = json.loads(audit_path.read_bytes())
    diagnostic = json.loads(diagnostic_path.read_bytes())
    if (audit.get("protocol_valid") is not True
            or audit.get("scientific_acceptance_passed") is not False
            or audit.get("selected_adaptation_step") != 96
            or audit.get("raw_rows") != 3840
            or diagnostic.get("validation_passed") is not True
            or diagnostic.get("final_data_bytes_read") is not False):
        raise ValueError("predecessor/diagnostic admission differs")
    policy = json.loads(predecessor.read_bytes())
    inherited = dict(policy)
    plan_hash = digest(here / "dev-next-iteration-analysis-v13.md")
    policy.update({
        "schema_version": trainer.POLICY_SCHEMA,
        "candidate": "hardest-record-color-v1", "source_version": "hardest-record-color-src-v1",
        "scientific_change": trainer.SCIENTIFIC_CHANGE,
        "candidate_script_sha256": digest(here / "train_hardest_record_color_v1.py"),
        "objective_script_sha256": digest(here / "hardest_record_color_objective_v1.py"),
        "neighbor_margin_objective_script_sha256": digest(here / "neighbor_margin_objective_v1.py"),
        "objective": trainer.OBJECTIVE_POLICY, "augmentation": trainer.AUGMENTATION_POLICY,
        "training_data_policy": trainer.TRAINING_DATA_POLICY,
        "plan_sha256": plan_hash, "rationale_sha256": plan_hash,
    })
    # Private arrays stay on the original host. Their hashes come only from the
    # exact audited diagnostic or the pinned predecessor policy; remote admission
    # independently rehashes every referenced artifact before preparation.
    private_hashes = diagnostic["bindings"]["artifact_sha256"]
    for field, relative in trainer.EVIDENCE_POLICY_PATHS.items():
        path = evidence / relative
        if path.name not in PRIVATE_ARTIFACT_NAMES and path.is_file():
            value = digest(path)
        elif relative in private_hashes:
            value = private_hashes[relative]
        elif field in inherited:
            value = inherited[field]
        else:
            raise ValueError("missing audited evidence hash: " + field)
        policy[field] = value
    trainer._validate_policy_fields(policy)
    return policy


def main() -> None:
    policy = build_policy()
    destination = HERE / "hardest-record-color-policy-v1.json"
    with destination.open("x") as stream:
        json.dump(policy, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"policy_sha256": digest(destination), "plan_sha256": policy["plan_sha256"],
                      "candidate_script_sha256": policy["candidate_script_sha256"],
                      "objective_script_sha256": policy["objective_script_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
