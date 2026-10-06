"""Freeze one policy from the approved plan and already validated metadata."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main() -> None:
    trainer_path = HERE / "train_attention_response_v1.py"
    spec = importlib.util.spec_from_file_location("bound_attention_trainer", trainer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load candidate policy contract")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    policy = json.loads((HERE / "neighbor-margin-policy-v1.json").read_text())
    plan_hash = trainer.sha(HERE / "dev-next-iteration-analysis-v11.md")
    policy.update({
        "schema_version": trainer.POLICY_SCHEMA, "candidate": "attention-response-v1",
        "source_version": "attention-response-src-v1",
        "scientific_change": "add fixed train-only native attention-response cosine loss; all other protocol fields unchanged",
        "candidate_script_sha256": trainer.sha(trainer_path),
        "objective_script_sha256": trainer.sha(HERE / "attention_response_objective_v1.py"),
        "neighbor_margin_objective_script_sha256": trainer.sha(HERE / "neighbor_margin_objective_v1.py"),
        "objective": trainer.OBJECTIVE_POLICY, "plan_sha256": plan_hash, "rationale_sha256": plan_hash,
    })
    for field, relative in trainer.EVIDENCE_POLICY_PATHS.items():
        if relative == "neighbor-margin-v1/prepare/schedule.json":
            # Its bytes stay private on the original host; prepare independently rehashes them.
            metadata = json.loads((HERE / "remote-evidence/neighbor-margin-v1/prepare/DONE.json").read_text())
            digest = metadata["schedule_sha256"]
            if digest != policy["lower_lr_schedule_sha256"]:
                raise ValueError("completed schedule hash receipt differs")
        else:
            digest = trainer.sha(HERE / "remote-evidence" / relative)
        policy[field] = digest
    trainer._validate_policy_fields(policy)
    output = HERE / "attention-response-policy-v1.json"
    with output.open("x") as stream:
        json.dump(policy, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"policy_sha256": trainer.sha(output), "plan_sha256": plan_hash,
                      "candidate_script_sha256": policy["candidate_script_sha256"],
                      "objective_script_sha256": policy["objective_script_sha256"]}))


if __name__ == "__main__":
    main()
