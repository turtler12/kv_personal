# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""CPU-only proof for adopting the completed V11 trajectory without retraining."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
HELPER_SHA256 = "49832ffc4f0581eeacfbcf3052b2d942995a1c66a8b853c5762903ede238dbd5"
V11_DONE_SHA256 = "4209b6e59013295d3bc395b86f12419ca2a63d88f39a606241b450de1f465ca5"
V10_DONE_SHA256 = "1de7039bb8107878c5544d639ef6d1c50e0f74038e078c20dc19f2f4aa496a71"
V10_STEP0_SHA256 = "3bdd0fd9b4381efb5ab9cbdd817f50f8c0861daac0490037bb16cf79c60f3fc1"
CPU_AUDIT_SHA256 = "aba3fb6fc5dd45838528dd284d44d348c05cf743ab9731925183a0de9be1ce93"
CPU_RESULT_SHA256 = "0814c4d4278ecfea5bffa2077a5a278856d0975ff24bdbde7681ad3afbb8f122"
FIRST_UPDATE_AUDIT_SHA256 = "e3377c4259b806f983115b15fb82360fae56ed380761ad1f7f30cc72364e9ab2"
FIRST_UPDATE_AGGREGATE_SHA256 = "3599d9d43eac00531d4f0ecccdbea75c45bdfce97c3fe9c8e6beb8b015e81882"
STEPS = tuple(range(0, 1025, 128))
FROZEN = ("selected", "x_mean", "x_scale", "y_mean", "y_scale", "weight", "bias")
RESIDUAL = ("down", "up")
POLICY = {
    "mode": "residual-only",
    "trainable_parameters": ["down", "up"],
    "frozen_parameters": ["weight", "bias"],
    "immutable_buffers_after_ridge": ["selected", "x_mean", "x_scale", "y_mean", "y_scale"],
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def require_adoption(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError("adoption policy must be an object")
    required = {
        "campaign": "campaign-v13",
        "parent_campaign": "campaign-v11",
        "protocol_amended": True,
        "no_training_rerun": True,
        "evaluation_outcomes_unseen_at_freeze": True,
        "step512_original_reproduction_requirement": "failed",
        "new_policy": "execution-lineage-without-cross-run-bit-identity",
        "scientific_evaluation_gates_unchanged": True,
    }
    for name, expected in required.items():
        if record.get(name) != expected:
            raise ValueError(f"adoption policy differs: {name}")
    return required


def require_first_update_evidence(audit: Any, aggregate: Any) -> dict[str, Any]:
    if not isinstance(audit, dict) or audit.get("validation_passed") is not True:
        raise ValueError("first-update independent audit did not pass")
    if audit.get("scientific_acceptance_or_promotion") is not False:
        raise ValueError("first-update audit must remain diagnostic-only")
    if audit.get("aggregate_sha256") != FIRST_UPDATE_AGGREGATE_SHA256:
        raise ValueError("first-update audit does not bind the expected aggregate")
    if not isinstance(aggregate, dict) or aggregate.get("diagnostic_completed") is not True:
        raise ValueError("first-update aggregate is incomplete")
    if aggregate.get("bindings", {}).get("diagnostic_script_sha256") != audit.get(
        "diagnostic_script_sha256"
    ):
        raise ValueError("first-update producer binding differs")
    within = audit.get("within_arm_exactness")
    if not isinstance(within, dict):
        raise ValueError("first-update audit lacks within-arm evidence")
    checks: dict[str, Any] = {}
    for arm in ("within_A", "within_B"):
        audit_arm = within.get(arm)
        aggregate_arm = aggregate.get("tensor_comparisons", {}).get(arm)
        metrics = aggregate.get("metric_comparisons", {}).get(arm)
        if not isinstance(audit_arm, dict) or not isinstance(aggregate_arm, dict):
            raise ValueError(f"missing within-arm comparison: {arm}")
        for field in ("down", "up"):
            if aggregate_arm["pre_update"][field].get("exact") is not True:
                raise ValueError(f"pre-update state differs: {arm}/{field}")
        for group in ("raw_gradient", "post_update"):
            if aggregate_arm[group]["up"].get("exact") is not False:
                raise ValueError(f"expected nonexact up tensor: {arm}/{group}")
            if audit_arm[group]["up"] is not False:
                raise ValueError(f"audit/aggregate mismatch: {arm}/{group}/up")
        if not isinstance(metrics, dict) or any(
            metrics[name].get("difference") != 0.0 for name in ("loss", "ce", "mse")
        ):
            raise ValueError(f"forward metrics are not exact within arm: {arm}")
        checks[arm] = {
            "pre_update_down_up_exact": True,
            "forward_loss_ce_mse_exact": True,
            "raw_up_gradient_nonexact": True,
            "post_update_up_nonexact": True,
        }
    return checks


def import_helper(path: Path) -> Any:
    if sha(path) != HELPER_SHA256:
        raise ValueError("immutable V11 proof helper differs")
    spec = importlib.util.spec_from_file_location("immutable_verify_residual_two_pass_v1", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import immutable V11 proof helper")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adoption-sha256", required=True)
    parser.add_argument("--first-update-audit-sha256", required=True)
    parser.add_argument("--lock-fd", type=int, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if root != ROOT or output != root / "campaign-v13/adoption-proof.json":
        raise ValueError("unexpected root/output")
    if output.exists() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("proof requires exclusive output and hidden CUDA")
    if any((root / "campaign-v13" / stage).exists() for stage in ("development", "final")):
        raise ValueError("adoption proof must precede all V13 evaluation")
    if os.fstat(args.lock_fd).st_ino != (root / "h100-campaign.lock").stat().st_ino:
        raise ValueError("inherited descriptor is not the shared campaign lock")
    import torch

    if torch.cuda.is_initialized():
        raise ValueError("CPU proof initialized CUDA")
    started = time.time()
    campaign = root / "campaign-v11"
    parent = root / "campaign-v10"
    adoption_path = root / "campaign-v13/adoption.json"
    if sha(adoption_path) != args.adoption_sha256:
        raise ValueError("adoption policy hash differs")
    adoption_required = require_adoption(read(adoption_path))

    supervisor_path = root / "campaign-v11-supervisor.json"
    supervisor = read(supervisor_path)
    if supervisor.get("status") != "failed":
        raise ValueError("V11 is not recorded failed")
    if [item.get("stage") for item in supervisor.get("completed", [])] != ["smoke", "train"]:
        raise ValueError("V11 completed-stage sequence differs")
    proof_receipt = supervisor.get("residual_two_pass_validation")
    if not isinstance(proof_receipt, dict) or proof_receipt.get("exit_code") != 1:
        raise ValueError("V11 exact reproduction proof did not remain failed")
    if (campaign / "development").exists() or (campaign / "final").exists():
        raise ValueError("V11 evaluation outcomes exist")

    done_path = campaign / "train/DONE.json"
    if sha(done_path) != V11_DONE_SHA256:
        raise ValueError("V11 training receipt differs")
    done = read(done_path)
    parent_done_path = parent / "train/DONE.json"
    if sha(parent_done_path) != V10_DONE_SHA256:
        raise ValueError("V10 training receipt differs")
    parent_done = read(parent_done_path)
    config = read(campaign / "config.json")
    parent_config = read(parent / "config.json")
    if config.get("steps") != 1024 or config.get("rank") != 64 or config.get("lr") != 7.5e-6:
        raise ValueError("V11 training protocol differs")
    if config.get("mapper_training_policy") != POLICY:
        raise ValueError("V11 mapper policy differs")
    if (
        parent_config.get("steps") != 512
        or parent_config.get("rank") != config.get("rank")
        or parent_config.get("lr") != config.get("lr")
        or parent_config.get("mapper_training_policy") != POLICY
        or parent_config.get("seed") != config.get("seed")
    ):
        raise ValueError("V10 parent protocol differs")

    helper_path = root / "src-v10/verify_residual_two_pass_v1.py"
    helper = import_helper(helper_path)
    expected_names = {f"step-{step:05d}.pt" for step in STEPS}
    if set(done.get("checkpoint_sha256", {})) != expected_names:
        raise ValueError("V11 checkpoint manifest differs")
    zero_payload = torch.load(
        campaign / "train/checkpoints/step-00000.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    reference = zero_payload["state_dict"]
    parent_zero = torch.load(
        parent / "train/checkpoints/step-00000.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if (
        sha(parent / "train/checkpoints/step-00000.pt") != V10_STEP0_SHA256
        or parent_done.get("checkpoint_sha256", {}).get("step-00000.pt") != V10_STEP0_SHA256
    ):
        raise ValueError("V10 step-0 checkpoint binding differs")
    helper.assert_all_state_equal(reference, parent_zero["state_dict"])
    del parent_zero

    checkpoint_hashes: dict[str, str] = {}
    checkpoint_reports: list[dict[str, Any]] = []
    for step in STEPS:
        path = campaign / "train/checkpoints" / f"step-{step:05d}.pt"
        actual = sha(path)
        if actual != done["checkpoint_sha256"][path.name]:
            raise ValueError(f"V11 checkpoint hash differs: {path.name}")
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (
            payload.get("step") != step
            or payload.get("rank") != 64
            or payload.get("config") != config
            or payload.get("source") != config["source"]
            or payload.get("target") != config["target"]
            or payload.get("alignment") != "overlap"
        ):
            raise ValueError(f"V11 checkpoint provenance differs: {path.name}")
        checkpoint_reports.append(helper.compare_checkpoint(reference, payload["state_dict"], step=step))
        checkpoint_hashes[path.name] = actual
        if step:
            del payload

    training_order = helper.verify_training_order(
        jsonl(campaign / "events.jsonl"),
        jsonl(parent / "events.jsonl"),
        read(campaign / "data/train.json"),
        int(config["seed"]),
    )
    policy_hashes: dict[str, str] = {}
    for stage in ("smoke", "train"):
        path = campaign / stage / "training-policy.json"
        stage_done = read(campaign / stage / "DONE.json")
        if stage_done.get("training_policy_sha256") != sha(path):
            raise ValueError(f"V11 {stage} policy receipt differs")
        policy = read(path)
        counts = helper.PARAMETER_COUNTS
        expected_policy = {
            "schema_version": "scale72-mapper-training-policy/v1",
            "stage": stage,
            "config_sha256": sha(campaign / "config.json"),
            **POLICY,
            "parameter_counts": counts,
            "total_parameters": sum(counts.values()),
            "trainable_parameter_count": counts["down"] + counts["up"],
            "frozen_parameter_count": counts["weight"] + counts["bias"],
            "optimizer_parameter_count": counts["down"] + counts["up"],
        }
        if policy != expected_policy:
            raise ValueError(f"V11 {stage} policy differs")
        policy_hashes[stage] = sha(path)

    cpu_audit_path = root / "src-v12/independent-reproducibility-diagnostic-v1-validation.json"
    cpu_result_path = root / "reproducibility-diagnostic-v1/result.json"
    if sha(cpu_audit_path) != CPU_AUDIT_SHA256 or sha(cpu_result_path) != CPU_RESULT_SHA256:
        raise ValueError("validated CPU reproducibility evidence differs")
    cpu_audit, cpu_result = read(cpu_audit_path), read(cpu_result_path)
    if (
        cpu_audit.get("validation_passed") is not True
        or cpu_audit.get("step0_all_state_exact") is not True
        or cpu_audit.get("all_frozen_fields_exact") is not True
        or cpu_audit.get("failed_exact_reproduction_proof_remains_failed") is not True
        or cpu_audit.get("result_sha256") != CPU_RESULT_SHA256
    ):
        raise ValueError("CPU reproducibility audit claims differ")
    unchanged = cpu_result.get("unchanged_inputs", {})
    if (
        unchanged.get("config_only_budget_and_source_provenance_change") is not True
        or unchanged.get("ridge_report_exact_after_config_sha_substitution") is not True
    ):
        raise ValueError("CPU diagnostic did not validate unchanged inputs/ridge")

    first_audit_path = root / "src-v12/independent-first-update-diagnostic-v1-validation.json"
    aggregate_path = root / "first-update-diagnostic-v1/aggregate.json"
    if args.first_update_audit_sha256 != FIRST_UPDATE_AUDIT_SHA256 or sha(
        first_audit_path
    ) != args.first_update_audit_sha256:
        raise ValueError("first-update independent audit hash differs")
    if sha(aggregate_path) != FIRST_UPDATE_AGGREGATE_SHA256:
        raise ValueError("first-update aggregate hash differs")
    first_update_checks = require_first_update_evidence(read(first_audit_path), read(aggregate_path))

    if torch.cuda.is_initialized():
        raise ValueError("CPU proof initialized CUDA")
    result = {
        "schema_version": "scale72-adopted-training-proof/v1",
        "validation_passed": True,
        "cpu_only": True,
        "campaign": "campaign-v13",
        "adopted_parent": "campaign-v11",
        "protocol_amended": True,
        "no_training_rerun": True,
        "evaluation_outcomes_unseen_at_freeze": True,
        "failed_cross_run_step512_exact_requirement_recorded": True,
        "numeric_tolerance_substituted_for_exactness": False,
        "step0_matches_v10_all_state": True,
        "frozen_state_bit_identical_all_v11_checkpoints": True,
        "all_floating_state_finite": True,
        "residual_changed_after_step0": True,
        "training_order": training_order,
        "first_update_evidence": first_update_checks,
        "checkpoint_steps": list(STEPS),
        "checkpoint_sha256": checkpoint_hashes,
        "checkpoints": checkpoint_reports,
        "training_policy_sha256": policy_hashes,
        "adoption_required_fields": adoption_required,
        "bindings": {
            "script_sha256": sha(Path(__file__)),
            "helper_sha256": sha(helper_path),
            "adoption_sha256": sha(adoption_path),
            "v11_config_sha256": sha(campaign / "config.json"),
            "v11_train_done_sha256": sha(done_path),
            "v10_config_sha256": sha(parent / "config.json"),
            "v10_train_done_sha256": sha(parent_done_path),
            "v10_step0_sha256": V10_STEP0_SHA256,
            "cpu_reproducibility_audit_sha256": sha(cpu_audit_path),
            "cpu_reproducibility_result_sha256": sha(cpu_result_path),
            "first_update_audit_sha256": sha(first_audit_path),
            "first_update_aggregate_sha256": sha(aggregate_path),
            "v11_supervisor_sha256": sha(supervisor_path),
        },
        "checkpoint_payloads_remain_in_place": True,
        "models_captures_or_evaluation_loaded": False,
        "quality_or_speed_claim": False,
        "started": started,
        "finished": time.time(),
    }
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"validation_passed": True, "sha256": sha(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
