"""Freeze the prospective record-order policy using local aggregate evidence only."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ATTENTION_AUDIT_SHA256 = "265f577b8abe9b749af3d4b6e2f50083d0993d012c0fbe9497685a4cb56b0aa4"


def _trainer(here: Path) -> Any:
    path = here / "train_record_order_v1.py"
    spec = importlib.util.spec_from_file_location("bound_record_order_trainer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load candidate policy contract")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    return trainer


def build_policy(here: Path = HERE) -> dict[str, Any]:
    trainer = _trainer(here)
    evidence = here / "remote-evidence"
    policy = json.loads((here / "attention-response-policy-v1.json").read_text())
    audit_path = evidence / "attention-response-evaluation-v1/independent-development-validation.json"
    if trainer.sha(audit_path) != ATTENTION_AUDIT_SHA256:
        raise ValueError("canonical attention rejection audit differs")
    audit = json.loads(audit_path.read_text())
    if (audit.get("protocol_valid") is not True
            or audit.get("scientific_acceptance_passed") is not False
            or audit.get("verdict") != "REJECTED.json"
            or audit.get("raw_rows") != 3840
            or audit.get("selected_adaptation_step") != 32):
        raise ValueError("attention predecessor is not the completed rejection")
    plan_hash = trainer.sha(here / "dev-next-iteration-analysis-v12.md")
    policy.update({
        "schema_version": trainer.POLICY_SCHEMA,
        "candidate": "record-order-v1", "source_version": "record-order-src-v1",
        "scientific_change": trainer.SCIENTIFIC_CHANGE,
        "candidate_script_sha256": trainer.sha(here / "train_record_order_v1.py"),
        "objective_script_sha256": trainer.sha(here / "record_order_objective_v1.py"),
        "neighbor_margin_objective_script_sha256": trainer.sha(here / "neighbor_margin_objective_v1.py"),
        "objective": trainer.OBJECTIVE_POLICY,
        "augmentation": trainer.AUGMENTATION_POLICY,
        "training_data_policy": trainer.TRAINING_DATA_POLICY,
        "plan_sha256": plan_hash, "rationale_sha256": plan_hash,
    })
    for field, relative in trainer.EVIDENCE_POLICY_PATHS.items():
        if relative == "neighbor-margin-v1/prepare/schedule.json":
            # Schedule bytes remain on the original host and are rehashed there.
            path = evidence / "neighbor-margin-v1/prepare/DONE.json"
            if trainer.sha(path) != policy["neighbor_margin_prepare_done_sha256"]:
                raise ValueError("completed preparation hash receipt differs")
            digest = json.loads(path.read_text())["schedule_sha256"]
            if digest != policy["lower_lr_schedule_sha256"]:
                raise ValueError("completed schedule hash receipt differs")
        else:
            digest = trainer.sha(evidence / relative)
        policy[field] = digest
    trainer._validate_policy_fields(policy)
    return policy


def main() -> None:
    policy = build_policy()
    output = HERE / "record-order-policy-v1.json"
    with output.open("x") as stream:
        json.dump(policy, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    trainer = _trainer(HERE)
    print(json.dumps({
        "policy_sha256": trainer.sha(output), "plan_sha256": policy["plan_sha256"],
        "candidate_script_sha256": policy["candidate_script_sha256"],
        "objective_script_sha256": policy["objective_script_sha256"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
