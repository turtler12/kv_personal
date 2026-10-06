"""Hardest-record-color successor with byte-identical schedule and augmentations.

The three phases are separate processes. Prepare is CPU-only, smoke mutates only a
scratch runtime, and train reloads the selected parent checkpoint before applying
exactly 128 live-capture updates. This module does not evaluate development/final data.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence


SCHEMA = "scale72-hardest-record-color/v1"
NEGATIVE_AUDIT_SCHEMA = "scale72-hardest-record-color-negative-audit/v1"
POLICY_SCHEMA = "scale72-hardest-record-color-policy/v1"
PARENT_CHECKPOINT_SHA256 = "3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5"
NEIGHBOR_CHECKPOINT_SHA256 = "430e54a5990af6fefc442e055ff4df9edb6cd4f5a3e66e4151dda93fc2c58ec2"
NEIGHBOR_AUDIT_SHA256 = "790cb6fea51e93659af0c2a06940b5ab8692ca725f982f4804a876cd516c45e7"
HYBRID_AUDIT_SHA256 = "2700a4c730e037079c3405f6b99e354b7f12ff56d9f57b658fcfa63b95d2d185"
NEIGHBOR_OBJECTIVE_SHA256 = "e815c6b5019f15ca57060c47394d8a1ba81f3bfb2e57e8f78717f811d56b27a6"
SEED = 202610041
LENGTHS = (1024, 2048, 4096, 8192)
CASES_PER_LENGTH = 32
UPDATES = 128
CHECKPOINT_STEPS = (0, 32, 64, 96, 128)
PRODUCTION_MODULES = (
    "cross_family_scale72.py", "cross_family_scale.py",
    "cross_family_speed_experiments.py", "cross_family_multigpu.py",
)
PRODUCTION_PACKAGE = Path("research/router/research/real_kv_transfer")
TRAINING_POLICY = {
    "mode": "residual-only",
    "trainable_parameters": ["down", "up"],
    "frozen_parameters": ["weight", "bias"],
    "immutable_buffers_after_ridge": ["selected", "x_mean", "x_scale", "y_mean", "y_scale"],
}
OPTIMIZER_POLICY = {
    "name": "AdamW", "lr": 3.75e-6, "eps": 1e-6,
    "weight_decay": 0.001, "foreach": False,
}
SCIENTIFIC_CHANGE = "replace the preceding-record negative with the highest-logit distinct nongold active-record color; preserve the four-context training recipe"
AUGMENTATION_SEED = 202610052
CONTEXT_ORDER = ("original", "counterfactual", "permuted", "permuted_counterfactual")
AUGMENTATION_AUDIT_SCHEMA = "scale72-record-order-augmentation-audit/v1"
AUGMENTATION_POLICY = {
    "seed": AUGMENTATION_SEED, "records_per_context": 8,
    "permutations_per_base": 1, "identity_key": "original_identity",
    "seed_derivation": "int.from_bytes(sha256(f'record-order-v1:{seed}:{original_identity}'.encode('ascii')).digest(), 'big')",
    "generator": "random.Random; fresh range(8) shuffled per draw; first valid draw",
    "maximum_draws": 100000, "fixed_positions_allowed": 0,
    "original_directed_adjacent_pairs_allowed": 0,
    "permuted_content": "FACT spans only; all other bytes unchanged",
    "same_permutation_for_counterfactual": True,
    "context_order": list(CONTEXT_ORDER), "equal_context_weight": 0.25,
    "token_geometry_failure": "refuse; no resampling or repadding",
    "token_or_outcome_based_retries": False,
}
TRAINING_DATA_POLICY = {
    "identity_source": "campaign-v10/data/train.json", "unique_frozen_train_identities": 128,
    "unique_factual_identities": 256, "original_and_counterfactual_in_both_arrangements": True,
    "length_builder": "cross_family_speed_experiments.build_length_diagnostics",
    "counterfactual_builder": "cross_family_scale72._counterfactual_training_case",
    "schedule_byte_identical_to_neighbor": True,
    "schedule_and_augmentations_byte_identical_to_record_order": True,
    "development_or_final_text_used": False, "captures_persisted": False,
}
OBJECTIVE_POLICY = {
    "function": "hardest_record_color_objective_v1.train_update", "ce_questions_per_update": 32,
    "supervised_tokens_per_update": 64, "contexts_per_update": 4, "mse_weight": 0.05,
    "hardest_color_margin_weight": 0.1, "hardest_color_margin": 1.0,
    "negative_candidates": "all distinct nongold active-record colors",
    "negative_reduction": "maximum current first-answer logit; sorted-token-ID tie break",
    "eligible_questions_per_context": 8, "target_forwards_per_update": 32,
    "equal_context_weight": 0.25, "gradient_clip_norm": 1.0,
    "sequential_capture_backward": True, "optimizer_steps_per_update": 1,
}
EVIDENCE_POLICY_PATHS = {
    "neighbor_margin_audit_sha256": "neighbor-margin-evaluation-v1/independent-development-validation.json",
    "neighbor_margin_selection_sha256": "neighbor-margin-evaluation-v1/development/selection.json",
    "neighbor_margin_rows_sha256": "neighbor-margin-evaluation-v1/development/paired-rows.jsonl",
    "neighbor_margin_development_done_sha256": "neighbor-margin-evaluation-v1/development/DONE.json",
    "neighbor_margin_train_done_sha256": "neighbor-margin-v1/train/DONE.json",
    "neighbor_margin_prepare_done_sha256": "neighbor-margin-v1/prepare/DONE.json",
    "neighbor_margin_prepare_audit_sha256": "neighbor-margin-v1/prepare/independent-audit.json",
    "neighbor_margin_negatives_sha256": "neighbor-margin-v1/prepare/neighbor-negatives.json",
    "neighbor_margin_negative_audit_sha256": "neighbor-margin-v1/prepare/neighbor-negative-audit.json",
    "neighbor_margin_schedule_sha256": "neighbor-margin-v1/prepare/schedule.json",
    "neighbor_margin_supervisor_sha256": "neighbor-margin-evaluation-v1-development-supervisor.json",
    "neighbor_margin_exit_sha256": "neighbor-margin-evaluation-v1-development-exit.json",
    "neighbor_margin_training_supervisor_sha256": "neighbor-margin-v1-supervisor.json",
    "neighbor_margin_training_exit_sha256": "neighbor-margin-v1-train-exit.json",
    "hybrid_audit_sha256": "neighbor-kv-hybrid-v1/independent-validation.json",
    "hybrid_done_sha256": "neighbor-kv-hybrid-v1/DONE.json",
    "hybrid_rows_sha256": "neighbor-kv-hybrid-v1/rows.jsonl",
    "hybrid_provenance_sha256": "neighbor-kv-hybrid-v1/provenance.json",
    "hybrid_cpu_audit_sha256": "neighbor-kv-hybrid-v1/audits-v2/cpu-decode-audit.json",
    "hybrid_supervisor_sha256": "neighbor-kv-hybrid-v1-supervisor.json",
    "hybrid_exit_sha256": "neighbor-kv-hybrid-v1-exit.json",
    "hybrid_cpu_exit_sha256": "neighbor-kv-hybrid-v1-cpu-audit-v2-exit.json",
    "hybrid_source_manifest_sha256": "kv-hybrid-src-v1/deployment-manifest.json",
    "hybrid_cpu_source_manifest_sha256": "kv-hybrid-cpu-audit-src-v2/deployment-manifest.json",
}
ATTENTION_AUDIT_SHA256 = "265f577b8abe9b749af3d4b6e2f50083d0993d012c0fbe9497685a4cb56b0aa4"
ATTENTION_EVIDENCE_POLICY_PATHS = {
    "attention_audit_sha256": "attention-response-evaluation-v1/independent-development-validation.json",
    "attention_selection_sha256": "attention-response-evaluation-v1/development/selection.json",
    "attention_rows_sha256": "attention-response-evaluation-v1/development/paired-rows.jsonl",
    "attention_development_done_sha256": "attention-response-evaluation-v1/development/DONE.json",
    "attention_train_done_sha256": "attention-response-v1/train/DONE.json",
    "attention_prepare_done_sha256": "attention-response-v1/prepare/DONE.json",
    "attention_prepare_audit_sha256": "attention-response-v1/prepare/independent-audit.json",
    "attention_supervisor_sha256": "attention-response-evaluation-v1-development-supervisor.json",
    "attention_exit_sha256": "attention-response-evaluation-v1-development-exit.json",
    "attention_training_supervisor_sha256": "attention-response-v1-supervisor.json",
    "attention_training_exit_sha256": "attention-response-v1-train-exit.json",
    "attention_tokenizer_audit_sha256": "attention-response-evaluation-v1/audits-v1/development-tokenizer-audit.json",
    "attention_checkpoint_audit_sha256": "attention-response-evaluation-v1/audits-v1/checkpoint-hash-validation.json",
    "attention_completed_audits_sha256": "attention-response-evaluation-v1/audits-v1/completed-cpu-audits.json",
    "attention_decode_audit_sha256": "attention-response-evaluation-v1/audits-v1/generated-token-decode-audit.json",
    "attention_source_manifest_sha256": "attention-response-src-v1/deployment-manifest.json",
    "attention_evaluation_source_manifest_sha256": "attention-response-evaluation-src-v1/deployment-manifest.json",
    "attention_cpu_source_manifest_sha256": "completed-attention-response-audit-src-v1/deployment-manifest.json",
    "attention_cpu_wrapper_done_sha256": "completed-attention-response-cpu-audit-run-v1/DONE.json",
    "attention_cpu_tokenizer_exit_sha256": "completed-attention-response-cpu-audit-run-v1/tokenizer-checkpoints-exit.json",
    "attention_cpu_decode_exit_sha256": "completed-attention-response-cpu-audit-run-v1/decode-exit.json",
}
EVIDENCE_POLICY_PATHS.update(ATTENTION_EVIDENCE_POLICY_PATHS)
INHERITED_EVIDENCE_POLICY_PATHS = dict(EVIDENCE_POLICY_PATHS)
CURRENT_EVIDENCE_POLICY_PATHS = {
    "record_order_audit_sha256": "record-order-evaluation-v2/independent-development-validation.json",
    "record_order_train_done_sha256": "record-order-v1/train/DONE.json",
    "record_order_config_sha256": "record-order-v1/config.json",
    "record_order_schedule_sha256": "record-order-v1/prepare/schedule.json",
    "record_order_augmentations_sha256": "record-order-v1/prepare/record-order-augmentations.json",
    "record_order_augmentation_audit_sha256": "record-order-v1/prepare/record-order-augmentation-audit.json",
    "alignment_identifiability_result_sha256": "alignment-identifiability-v1/RESULT.json",
    "alignment_identifiability_done_sha256": "alignment-identifiability-v1/DONE.json",
}
CURRENT_EVIDENCE_PINS = {
    "record_order_audit_sha256": "1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88",
    "record_order_train_done_sha256": "c7565c88272ff4d7e42eb9cf6bc52ab3da3b16226ffd0e5b65764ed304d9466a",
    "record_order_config_sha256": "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5",
    "record_order_schedule_sha256": "6ff8a0d44ef26c7d5c3c03e7607948c5fee641d2bd1487bb02786af48baca4fb",
    "record_order_augmentations_sha256": "a9959ae7f7c1184fd45390baaff61b8157bfe27485369048671954cd0496dc9c",
    "record_order_augmentation_audit_sha256": "e49954852dc45d2242f9dae4fd0af61c3d7fd65fe9ff3803ec0d6d527db744f9",
    "alignment_identifiability_result_sha256": "97c2d22d1da8d0b40ac7b974ab5e25ecca18a9cf8c4a2c445a361a60fc5025ec",
    "alignment_identifiability_done_sha256": "b71f290c62260421e837e573f17201b12da4c773b660efc0ce0368c4afb694bf",
}
EVIDENCE_POLICY_PATHS.update(CURRENT_EVIDENCE_POLICY_PATHS)
REQUIRED_POLICY_KEYS = {
    "schema_version", "candidate", "scientific_change", "adaptive_candidate",
    "causal_length_claim", "parent_campaign", "parent_audit_sha256",
    "parent_selection_sha256", "parent_config_sha256", "parent_adoption_sha256",
    "parent_adoption_proof_sha256", "selected_step", "selected_checkpoint_sha256",
    "source_version", "candidate_script_sha256", "production_source_version",
    "production_source_sha256",
    "seed", "lengths", "cases_per_length", "updates", "checkpoint_steps",
    "training_policy", "optimizer", "objective", "training_data_policy",
    "parent_length_adaptation_audit_sha256",
    "parent_length_adaptation_selection_sha256",
    "parent_length_adaptation_rows_sha256",
    "parent_length_adaptation_train_done_sha256",
    "parent_length_adaptation_prepare_done_sha256",
    "parent_length_adaptation_schedule_sha256",
    "lower_lr_audit_sha256", "lower_lr_selection_sha256",
    "lower_lr_rows_sha256", "lower_lr_train_done_sha256",
    "lower_lr_prepare_done_sha256", "lower_lr_schedule_sha256",
    "objective_script_sha256", "plan_sha256", "rationale_sha256",
    "neighbor_margin_objective_script_sha256", "augmentation",
} | set(EVIDENCE_POLICY_PATHS)


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=str)
        stream.write("\n")


def append_event(path: Path, value: dict[str, Any]) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, default=str) + "\n")


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode()).hexdigest()


def _paths(root: Path) -> dict[str, Path]:
    campaign = root / "campaign-v13"
    return {
        "audit": root / "independent-development-validation-v13.json",
        "config": campaign / "config.json",
        "selection": campaign / "development/selection.json",
        "rejected": campaign / "development/REJECTED.json",
        "adoption": campaign / "adoption.json",
        "adoption_proof": campaign / "adoption-proof.json",
        "train": root / "campaign-v10/data/train.json",
        "parent_train": campaign / "data/train.json",
        "adaptation_audit": root / "length-adaptation-evaluation-v1/independent-development-validation.json",
        "adaptation_selection": root / "length-adaptation-evaluation-v1/development/selection.json",
        "adaptation_rows": root / "length-adaptation-evaluation-v1/development/paired-rows.jsonl",
        "adaptation_train_done": root / "length-adaptation-v1/train/DONE.json",
        "adaptation_prepare_done": root / "length-adaptation-v1/prepare/DONE.json",
        "adaptation_schedule": root / "length-adaptation-v1/prepare/schedule.json",
        "adaptation_supervisor": root / "length-adaptation-evaluation-v1-development-supervisor.json",
        "adaptation_exit": root / "length-adaptation-evaluation-v1-development-exit.json",
        "lower_lr_audit": root / "length-adaptation-evaluation-v3/independent-development-validation.json",
        "lower_lr_selection": root / "length-adaptation-evaluation-v3/development/selection.json",
        "lower_lr_rows": root / "length-adaptation-evaluation-v3/development/paired-rows.jsonl",
        "lower_lr_train_done": root / "length-adaptation-v2/train/DONE.json",
        "lower_lr_prepare_done": root / "length-adaptation-v2/prepare/DONE.json",
        "lower_lr_schedule": root / "length-adaptation-v2/prepare/schedule.json",
        "lower_lr_supervisor": root / "length-adaptation-evaluation-v3-development-supervisor.json",
        "lower_lr_exit": root / "length-adaptation-evaluation-v3-development-exit.json",
        "lower_lr_training_supervisor": root / "length-adaptation-v2-supervisor.json",
        "production_manifest": root / "src-v10/deployment-manifest.json",
    }


def validate_predecessor_evidence(root: Path, policy: dict[str, Any]) -> dict[str, str]:
    """Bind completed development diagnostics without consuming their text for training."""
    paths = {field: root / relative for field, relative in EVIDENCE_POLICY_PATHS.items()}
    digests = {field: sha(path) for field, path in paths.items()}
    for field, digest in digests.items():
        if policy.get(field) != digest:
            raise ValueError(f"completed predecessor evidence binding differs: {field}")
    neighbor = read(paths["neighbor_margin_audit_sha256"])
    selection = read(paths["neighbor_margin_selection_sha256"])
    done = read(paths["neighbor_margin_development_done_sha256"])
    train = read(paths["neighbor_margin_train_done_sha256"])
    prepared = read(paths["neighbor_margin_prepare_done_sha256"])
    preparation_audit = read(paths["neighbor_margin_prepare_audit_sha256"])
    supervisor = read(paths["neighbor_margin_supervisor_sha256"])
    exit_row = read(paths["neighbor_margin_exit_sha256"])
    training_supervisor = read(paths["neighbor_margin_training_supervisor_sha256"])
    training_exit = read(paths["neighbor_margin_training_exit_sha256"])
    training_stages = training_supervisor.get("completed", [])
    if (
        digests["neighbor_margin_audit_sha256"] != NEIGHBOR_AUDIT_SHA256
        or neighbor.get("campaign") != "neighbor-margin-evaluation-v1"
        or neighbor.get("protocol_valid") is not True
        or neighbor.get("scientific_acceptance_passed") is not False
        or neighbor.get("verdict") != "REJECTED.json"
        or neighbor.get("cases") != 256 or neighbor.get("raw_rows") != 3840
        or neighbor.get("selected_adaptation_step") != 64
        or neighbor.get("selected_checkpoint_sha256") != NEIGHBOR_CHECKPOINT_SHA256
        or selection.get("step") != 64
        or selection.get("checkpoint_sha256") != NEIGHBOR_CHECKPOINT_SHA256
        or train.get("checkpoint_sha256", {}).get("step-00064.pt") != NEIGHBOR_CHECKPOINT_SHA256
        or train.get("updates") != UPDATES
        or neighbor.get("selection_sha256") != digests["neighbor_margin_selection_sha256"]
        or neighbor.get("paired_rows_sha256") != digests["neighbor_margin_rows_sha256"]
        or neighbor.get("candidate_train_done_sha256") != digests["neighbor_margin_train_done_sha256"]
        or done.get("accepted") is not False or done.get("exit_code") != 2
        or supervisor.get("status") != "development_rejected"
        or supervisor.get("completed") != [exit_row]
        or exit_row.get("stage") != "development" or exit_row.get("exit_code") != 2
        or exit_row.get("done_sha256") != digests["neighbor_margin_development_done_sha256"]
        or training_supervisor.get("status") != "training_complete_evaluation_pending"
        or not isinstance(training_stages, list) or len(training_stages) != 2
        or [row.get("stage") for row in training_stages] != ["smoke", "train"]
        or any(row.get("exit_code") != 0 for row in training_stages)
        or training_stages[-1] != training_exit
        or training_exit.get("done_sha256") != digests["neighbor_margin_train_done_sha256"]
    ):
        raise ValueError("completed neighbor-margin rejection/terminal receipts differ")
    schedule_sha = digests["neighbor_margin_schedule_sha256"]
    if (
        schedule_sha != policy["lower_lr_schedule_sha256"]
        or schedule_sha != policy["parent_length_adaptation_schedule_sha256"]
        or prepared.get("schedule_sha256") != schedule_sha
        or preparation_audit.get("schedule_sha256") != schedule_sha
        or preparation_audit.get("validation_passed") is not True
        or preparation_audit.get("cpu_only") is not True
        or preparation_audit.get("prepare_done_sha256") != digests["neighbor_margin_prepare_done_sha256"]
        or prepared.get("neighbor_negatives_sha256") != digests["neighbor_margin_negatives_sha256"]
        or prepared.get("neighbor_negative_audit_sha256") != digests["neighbor_margin_negative_audit_sha256"]
        or preparation_audit.get("neighbor_negatives_sha256") != digests["neighbor_margin_negatives_sha256"]
        or preparation_audit.get("neighbor_negative_audit_sha256") != digests["neighbor_margin_negative_audit_sha256"]
    ):
        raise ValueError("neighbor-margin schedule/negative preparation lineage differs")
    hybrid = read(paths["hybrid_audit_sha256"])
    hybrid_done = read(paths["hybrid_done_sha256"])
    hybrid_supervisor = read(paths["hybrid_supervisor_sha256"])
    hybrid_exit = read(paths["hybrid_exit_sha256"])
    cpu = read(paths["hybrid_cpu_audit_sha256"])
    cpu_exit = read(paths["hybrid_cpu_exit_sha256"])
    artifact_fields = {
        "done": "hybrid_done_sha256", "rows": "hybrid_rows_sha256",
        "provenance": "hybrid_provenance_sha256", "cpu_audit": "hybrid_cpu_audit_sha256",
        "supervisor": "hybrid_supervisor_sha256", "exit": "hybrid_exit_sha256",
        "cpu_exit": "hybrid_cpu_exit_sha256", "source_manifest": "hybrid_source_manifest_sha256",
        "cpu_manifest": "hybrid_cpu_source_manifest_sha256", "reference_audit": "neighbor_margin_audit_sha256",
    }
    if (
        digests["hybrid_audit_sha256"] != HYBRID_AUDIT_SHA256
        or hybrid.get("campaign") != "neighbor-kv-hybrid-v1"
        or hybrid.get("protocol_valid") is not True or hybrid.get("diagnostic_only") is not True
        or hybrid.get("development_only") is not True or hybrid.get("training") is not False
        or hybrid.get("final_data_used") is not False or hybrid.get("quality_or_speed_claim") is not False
        or hybrid.get("cases") != 256 or hybrid.get("rows") != 2048
        or hybrid.get("unmixed_anchor_rows") != 1024
        or hybrid.get("checkpoint_sha256") != NEIGHBOR_CHECKPOINT_SHA256
        or any(hybrid.get("artifact_sha256", {}).get(name) != digests[field]
               for name, field in artifact_fields.items())
        or hybrid_done.get("status") != "complete" or hybrid_done.get("requests") != 2048
        or hybrid_done.get("rows_sha256") != digests["hybrid_rows_sha256"]
        or hybrid_done.get("final_data_used") is not False
        or hybrid_supervisor.get("status") != "complete"
        or hybrid_supervisor.get("completed") != hybrid_exit
        or hybrid_exit.get("exit_code") != 0
        or hybrid_exit.get("done_sha256") != digests["hybrid_done_sha256"]
        or cpu.get("status") != "passed" or cpu.get("cpu_only") is not True
        or cpu.get("cuda_initialized") is not False or cpu.get("failures") != []
        or cpu.get("final_data_used") is not False or cpu.get("rows_checked") != 2048
        or cpu.get("rows_sha256") != digests["hybrid_rows_sha256"]
        or cpu.get("diagnostic_done_sha256") != digests["hybrid_done_sha256"]
        or cpu.get("checkpoint_sha256") != NEIGHBOR_CHECKPOINT_SHA256
        or cpu_exit.get("exit_code") != 0
        or cpu_exit.get("audit_sha256") != digests["hybrid_cpu_audit_sha256"]
        or (root / "neighbor-margin-evaluation-v1/final").exists()
        or (root / "neighbor-kv-hybrid-v1/final").exists()
    ):
        raise ValueError("completed hybrid diagnostic/CPU audit lineage differs")
    _validate_attention_predecessor(root, paths, {
        field: digests[field] for field in INHERITED_EVIDENCE_POLICY_PATHS})
    _validate_current_predecessor(root, paths, digests)
    return digests


def _validate_current_predecessor(root: Path, paths: dict[str, Path], digests: dict[str, str]) -> None:
    if any(digests.get(field) != pin for field, pin in CURRENT_EVIDENCE_PINS.items()):
        raise ValueError("current record-order/geometry evidence pin differs")
    audit = read(paths["record_order_audit_sha256"])
    train = read(paths["record_order_train_done_sha256"])
    config = read(paths["record_order_config_sha256"])
    result = read(paths["alignment_identifiability_result_sha256"])
    done = read(paths["alignment_identifiability_done_sha256"])
    gates = audit.get("acceptance_gates", {})
    if (audit.get("campaign") != "record-order-evaluation-v2" or audit.get("protocol_valid") is not True
            or audit.get("scientific_acceptance_passed") is not False or audit.get("verdict") != "REJECTED.json"
            or not isinstance(gates, dict) or len(gates) != 79
            or any(type(value) is not bool for value in gates.values()) or all(gates.values())
            or audit.get("candidate_train_done_sha256") != digests["record_order_train_done_sha256"]
            or audit.get("completed_predecessor_evidence_sha256") != {
                field: digests[field] for field in INHERITED_EVIDENCE_POLICY_PATHS}
            or train.get("updates") != UPDATES
            or config.get("candidate") != "record-order-v1"
            or config.get("parent_checkpoint_sha256") != PARENT_CHECKPOINT_SHA256
            or config.get("neighbor_margin_schedule_sha256") != digests["record_order_schedule_sha256"]
            or any(value.get("record_order_augmentations_sha256") != digests["record_order_augmentations_sha256"]
                   or value.get("record_order_augmentation_audit_sha256") != digests["record_order_augmentation_audit_sha256"]
                   for value in (audit, train, config))
            or result.get("schema_version") != "scale72-alignment-identifiability/v1"
            or result.get("validation_passed") is not True or result.get("cpu_only") is not True
            or any(result.get(field) is not False for field in (
                "cuda_initialized", "model_parameters_loaded", "checkpoint_payloads_loaded",
                "final_data_bytes_read", "private_payloads_emitted", "training_outcomes_observed"))
            or result.get("bindings", {}).get("artifact_sha256", {}).get(
                "record-order-evaluation-v2/independent-development-validation.json") != digests["record_order_audit_sha256"]
            or done.get("status") != "complete" or done.get("validation_passed") is not True
            or done.get("result_sha256") != digests["alignment_identifiability_result_sha256"]
            or (root / "record-order-evaluation-v2/final").exists()
            or any(root.glob("record-order-evaluation-v2-final*"))):
        raise ValueError("current record-order/geometry lineage differs")


def _validate_attention_predecessor(root: Path, paths: dict[str, Path], digests: dict[str, str]) -> None:
    audit = read(paths["attention_audit_sha256"])
    selection = read(paths["attention_selection_sha256"])
    done = read(paths["attention_development_done_sha256"])
    train_done = read(paths["attention_train_done_sha256"])
    prepared = read(paths["attention_prepare_done_sha256"])
    preparation = read(paths["attention_prepare_audit_sha256"])
    supervisor = read(paths["attention_supervisor_sha256"])
    exit_row = read(paths["attention_exit_sha256"])
    training = read(paths["attention_training_supervisor_sha256"])
    training_exit = read(paths["attention_training_exit_sha256"])
    completed = read(paths["attention_completed_audits_sha256"])
    decoder = read(paths["attention_decode_audit_sha256"])
    gates = audit.get("acceptance_gates", {})
    if (digests["attention_audit_sha256"] != ATTENTION_AUDIT_SHA256
            or audit.get("campaign") != "attention-response-evaluation-v1"
            or audit.get("protocol_valid") is not True
            or audit.get("scientific_acceptance_passed") is not False
            or audit.get("verdict") != "REJECTED.json"
            or audit.get("cases") != 256 or audit.get("raw_rows") != 3840
            or len(gates) != 79 or any(type(value) is not bool for value in gates.values()) or all(gates.values())
            or audit.get("selected_adaptation_step") != 32 or selection.get("step") != 32
            or audit.get("selected_checkpoint_sha256") != selection.get("checkpoint_sha256")
            or selection.get("checkpoint_sha256") != train_done.get("checkpoint_sha256", {}).get("step-00032.pt")
            or audit.get("selection_sha256") != digests["attention_selection_sha256"]
            or audit.get("paired_rows_sha256") != digests["attention_rows_sha256"]
            or audit.get("candidate_train_done_sha256") != digests["attention_train_done_sha256"]
            or audit.get("completed_neighbor_hybrid_evidence_sha256") != {
                field: digest for field, digest in digests.items() if field not in ATTENTION_EVIDENCE_POLICY_PATHS}
            or done.get("accepted") is not False or done.get("exit_code") != 2
            or supervisor.get("status") != "development_rejected" or supervisor.get("completed") != [exit_row]
            or exit_row.get("stage") != "development" or exit_row.get("exit_code") != 2
            or exit_row.get("done_sha256") != digests["attention_development_done_sha256"]
            or training.get("status") != "training_complete_evaluation_pending"
            or [row.get("stage") for row in training.get("completed", [])] != ["smoke", "train"]
            or any(row.get("exit_code") != 0 for row in training.get("completed", []))
            or training.get("completed", [])[-1:] != [training_exit]
            or training_exit.get("done_sha256") != digests["attention_train_done_sha256"]
            or train_done.get("updates") != UPDATES
            or prepared.get("schedule_sha256") != digests["neighbor_margin_schedule_sha256"]
            or preparation.get("validation_passed") is not True or preparation.get("cpu_only") is not True
            or preparation.get("prepare_done_sha256") != digests["attention_prepare_done_sha256"]
            or (root / "attention-response-evaluation-v1/final").exists()
            or any(root.glob("attention-response-evaluation-v1-final*"))):
        raise ValueError("completed attention-response rejection/terminal lineage differs")
    for name, field in {
        "tokenizer_audit": "attention_tokenizer_audit_sha256",
        "checkpoint_audit": "attention_checkpoint_audit_sha256",
        "completed_audits": "attention_completed_audits_sha256",
        "decode_audit": "attention_decode_audit_sha256",
        "audit_source_manifest": "attention_cpu_source_manifest_sha256",
    }.items():
        if audit.get("completed_cpu_audit_sha256", {}).get(name) != digests[field]:
            raise ValueError("completed attention-response CPU audit binding differs")
    for name, field in {
        "development_done_sha256": "attention_development_done_sha256",
        "development_supervisor_sha256": "attention_supervisor_sha256",
        "development_exit_sha256": "attention_exit_sha256",
        "training_supervisor_sha256": "attention_training_supervisor_sha256",
        "training_source_manifest_sha256": "attention_source_manifest_sha256",
        "evaluation_source_manifest_sha256": "attention_evaluation_source_manifest_sha256",
        "preparation_audit_sha256": "attention_prepare_audit_sha256",
    }.items():
        if completed.get(name) != digests[field]:
            raise ValueError("completed attention-response preparation/source binding differs")
    for value in (completed, decoder):
        if (value.get("validation_passed") is not True or value.get("cpu_only") is not True
                or value.get("final_completed") is not False or value.get("final_data_bytes_read") is not False
                or value.get("final_supervisor_sha256") is not None):
            raise ValueError("completed attention-response CPU/final firewall differs")
    wrapper = read(paths["attention_cpu_wrapper_done_sha256"])
    if (wrapper.get("exit_code") != 0 or wrapper.get("tasks") != ["tokenizer-checkpoints", "decode"]
            or read(paths["attention_cpu_tokenizer_exit_sha256"]).get("exit_code") != 0
            or read(paths["attention_cpu_decode_exit_sha256"]).get("exit_code") != 0):
        raise ValueError("completed attention-response CPU terminal receipts differ")


def _validate_policy_fields(policy: dict[str, Any]) -> None:
    if set(policy) != REQUIRED_POLICY_KEYS:
        raise ValueError("record-order policy fields differ")
    expected = {
        "schema_version": POLICY_SCHEMA, "candidate": "hardest-record-color-v1",
        "scientific_change": SCIENTIFIC_CHANGE, "augmentation": AUGMENTATION_POLICY,
        "adaptive_candidate": True, "causal_length_claim": False,
        "parent_campaign": "campaign-v13", "selected_step": 1024,
        "selected_checkpoint_sha256": PARENT_CHECKPOINT_SHA256,
        "source_version": "hardest-record-color-src-v1", "production_source_version": "src-v10",
        "candidate_script_sha256": sha(Path(__file__)),
        "neighbor_margin_objective_script_sha256": NEIGHBOR_OBJECTIVE_SHA256,
        "lengths": list(LENGTHS), "cases_per_length": CASES_PER_LENGTH,
        "updates": UPDATES, "checkpoint_steps": list(CHECKPOINT_STEPS),
        "training_policy": TRAINING_POLICY, "optimizer": OPTIMIZER_POLICY,
        "objective": OBJECTIVE_POLICY,
        "training_data_policy": TRAINING_DATA_POLICY,
    }
    for name, value in expected.items():
        if policy.get(name) != value:
            raise ValueError(f"record-order policy differs: {name}")
    if type(policy.get("seed")) is not int or policy["seed"] != SEED:
        raise ValueError("record-order seed differs from the frozen schedule")


def validate_policy(root: Path, policy_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    policy = read(policy_path)
    _validate_policy_fields(policy)
    paths = _paths(root)
    for field, name in (
        ("parent_audit_sha256", "audit"), ("parent_selection_sha256", "selection"),
        ("parent_config_sha256", "config"), ("parent_adoption_sha256", "adoption"),
        ("parent_adoption_proof_sha256", "adoption_proof"),
    ):
        if policy[field] != sha(paths[name]):
            raise ValueError(f"parent binding differs: {field}")
    for field, name in (
        ("parent_length_adaptation_audit_sha256", "adaptation_audit"),
        ("parent_length_adaptation_selection_sha256", "adaptation_selection"),
        ("parent_length_adaptation_rows_sha256", "adaptation_rows"),
        ("parent_length_adaptation_train_done_sha256", "adaptation_train_done"),
        ("parent_length_adaptation_prepare_done_sha256", "adaptation_prepare_done"),
        ("parent_length_adaptation_schedule_sha256", "adaptation_schedule"),
    ):
        if policy[field] != sha(paths[name]):
            raise ValueError(f"rejected length-adaptation binding differs: {field}")
    for field, name in (
        ("lower_lr_audit_sha256", "lower_lr_audit"),
        ("lower_lr_selection_sha256", "lower_lr_selection"),
        ("lower_lr_rows_sha256", "lower_lr_rows"),
        ("lower_lr_train_done_sha256", "lower_lr_train_done"),
        ("lower_lr_prepare_done_sha256", "lower_lr_prepare_done"),
        ("lower_lr_schedule_sha256", "lower_lr_schedule"),
    ):
        if policy[field] != sha(paths[name]):
            raise ValueError(f"rejected lower-LR binding differs: {field}")
    audit, selection, rejected = read(paths["audit"]), read(paths["selection"]), read(paths["rejected"])
    adoption = read(paths["adoption"])
    adaptation_audit = read(paths["adaptation_audit"])
    adaptation_selection = read(paths["adaptation_selection"])
    adaptation_train_done = read(paths["adaptation_train_done"])
    adaptation_prepare_done = read(paths["adaptation_prepare_done"])
    adaptation_supervisor = read(paths["adaptation_supervisor"])
    lower_lr_audit = read(paths["lower_lr_audit"])
    lower_lr_selection = read(paths["lower_lr_selection"])
    lower_lr_train_done = read(paths["lower_lr_train_done"])
    lower_lr_prepare_done = read(paths["lower_lr_prepare_done"])
    lower_lr_supervisor = read(paths["lower_lr_supervisor"])
    lower_lr_training_supervisor = read(paths["lower_lr_training_supervisor"])
    if lower_lr_training_supervisor.get("production_manifest_sha256") != sha(
            paths["production_manifest"]):
        raise ValueError("lower-LR receipt does not bind immutable production manifest")
    if (audit.get("protocol_valid") is not True
            or audit.get("scientific_acceptance_passed") is not False
            or audit.get("verdict") != "REJECTED.json"
            or rejected.get("accepted") is not False
            or rejected.get("final_has_not_run") is not True
            or selection.get("step") != 1024
            or selection.get("checkpoint_sha256") != PARENT_CHECKPOINT_SHA256
            or audit.get("checkpoint_sha256") != PARENT_CHECKPOINT_SHA256
            or adoption.get("inherited_artifacts", {}).get("data/train.json") != sha(paths["train"])
            or sha(paths["parent_train"]) != sha(paths["train"])):
        raise ValueError("parent V13 rejection/selection differs")
    if (
        adaptation_audit.get("protocol_valid") is not True
        or adaptation_audit.get("scientific_acceptance_passed") is not False
        or adaptation_audit.get("verdict") != "REJECTED.json"
        or adaptation_audit.get("raw_rows") != 3840
        or adaptation_audit.get("selected_adaptation_step") != 64
        or adaptation_audit.get("paired_rows_sha256") != sha(paths["adaptation_rows"])
        or adaptation_audit.get("selection_sha256") != sha(paths["adaptation_selection"])
        or adaptation_audit.get("candidate_train_done_sha256")
        != sha(paths["adaptation_train_done"])
        or adaptation_selection.get("step") != 64
        or adaptation_train_done.get("updates") != 128
        or adaptation_prepare_done.get("schedule_sha256") != sha(paths["adaptation_schedule"])
        or adaptation_supervisor.get("status") != "development_rejected"
        or read(paths["adaptation_exit"]).get("exit_code") != 2
        or (root / "length-adaptation-evaluation-v1/final").exists()
    ):
        raise ValueError("completed length-adaptation rejection evidence differs")
    if (
        lower_lr_audit.get("protocol_valid") is not True
        or lower_lr_audit.get("scientific_acceptance_passed") is not False
        or lower_lr_audit.get("verdict") != "REJECTED.json"
        or lower_lr_audit.get("raw_rows") != 3840
        or lower_lr_audit.get("selected_adaptation_step") != 64
        or lower_lr_audit.get("paired_rows_sha256") != sha(paths["lower_lr_rows"])
        or lower_lr_audit.get("selection_sha256") != sha(paths["lower_lr_selection"])
        or lower_lr_audit.get("candidate_train_done_sha256")
        != sha(paths["lower_lr_train_done"])
        or lower_lr_selection.get("step") != 64
        or lower_lr_train_done.get("updates") != 128
        or lower_lr_prepare_done.get("schedule_sha256") != sha(paths["lower_lr_schedule"])
        or lower_lr_supervisor.get("status") != "development_rejected"
        or read(paths["lower_lr_exit"]).get("exit_code") != 2
        or (root / "length-adaptation-evaluation-v3/final").exists()
    ):
        raise ValueError("completed lower-LR rejection evidence differs")
    validate_predecessor_evidence(root, policy)
    objective_path = Path(__file__).with_name("hardest_record_color_objective_v1.py")
    plan_path = Path(__file__).with_name("dev-next-iteration-analysis-v13.md")
    if (policy["objective_script_sha256"] != sha(objective_path)
            or policy["neighbor_margin_objective_script_sha256"] != sha(
                Path(__file__).with_name("neighbor_margin_objective_v1.py"))
            or policy["plan_sha256"] != sha(plan_path)
            or policy["rationale_sha256"] != sha(Path(__file__).with_name(
                "dev-next-iteration-analysis-v13.md"))):
        raise ValueError("record-order objective/plan/rationale binding differs")
    source = root / "src-v10" / PRODUCTION_PACKAGE
    source_hashes = policy.get("production_source_sha256")
    if (not isinstance(source_hashes, dict) or set(source_hashes) != set(PRODUCTION_MODULES)
            or any(source_hashes[name] != sha(source / name) for name in PRODUCTION_MODULES)):
        raise ValueError("immutable production source binding differs")
    return policy, read(paths["config"])


def production(root: Path) -> tuple[Any, Any, Any]:
    source_root = (root / "src-v10/research").resolve()
    source = (root / "src-v10" / PRODUCTION_PACKAGE).resolve()
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    prefix = "router.research.real_kv_transfer"
    scale72 = importlib.import_module(f"{prefix}.cross_family_scale72")
    scale = importlib.import_module(f"{prefix}.cross_family_scale")
    speed = importlib.import_module(f"{prefix}.cross_family_speed_experiments")
    scale72_file = getattr(scale72, "__file__", None)
    if scale72_file is None or Path(scale72_file).resolve() != source / "cross_family_scale72.py":
        raise ValueError("imported production driver is not immutable src-v10")
    return scale72, scale, speed


def objective_module() -> Any:
    # CPU auditors may load this trainer by spec, without its directory on sys.path.
    directory = Path(__file__).resolve().parent
    for name in ("neighbor_margin_objective_v1", "hardest_record_color_objective_v1"):
        cached = sys.modules.get(name)
        if cached is not None and (Path(getattr(cached, "__file__", "")).resolve() != directory / f"{name}.py"
                or Path(getattr(getattr(cached, "__spec__", None), "origin", "") or "").resolve() != directory / f"{name}.py"):
            raise ValueError("cached objective/helper import origin differs")
    saved_path = list(sys.path)
    try:
        sys.path.insert(0, str(directory))
        module = importlib.import_module("hardest_record_color_objective_v1")
    finally:
        sys.path[:] = saved_path
    source = Path(getattr(module, "__file__", "")).resolve()
    if source != Path(__file__).with_name("hardest_record_color_objective_v1.py").resolve():
        raise ValueError("imported record-order objective is not the deployed source")
    helper = importlib.import_module("neighbor_margin_objective_v1")
    helper_path = Path(getattr(helper, "__file__", "")).resolve()
    if (helper_path != Path(__file__).with_name("neighbor_margin_objective_v1.py").resolve()
            or sha(helper_path) != NEIGHBOR_OBJECTIVE_SHA256):
        raise ValueError("imported neighbor-margin helper differs from immutable source")
    return module


def _negative_context_record(
    *, update: int, base_id: str, context_name: str, context: dict[str, Any],
    tokenizer: Any, eos: int, objective: Any, expand_questions: Any,
) -> dict[str, Any]:
    questions = expand_questions([context])
    pairs, audit = objective.hardest_color_candidates(context, questions, tokenizer, eos)
    ordered = []
    for index, (gold_token, negative_tokens) in sorted(pairs.items()):
        suffix_ids = tokenizer.encode(questions[index]["suffix"], add_special_tokens=False)
        ordered.append([
            update, base_id, context_name, index, gold_token, list(negative_tokens),
            hash_json(suffix_ids),
        ])
    return {
        "update": update,
        "base_id_sha256": hashlib.sha256(base_id.encode()).hexdigest(),
        "context": context_name,
        "eligible_count": audit["eligible_count"],
        "total_negatives": audit["total_negatives"],
        "min_negatives": audit["min_negatives"],
        "max_negatives": audit["max_negatives"],
        "ordered_candidates_sha256": hash_json(ordered),
    }


def _negative_audit(records: list[dict[str, Any]], file_sha: str) -> dict[str, Any]:
    product = [(row["update"], row["context"]) for row in records]
    if (product != [(update, context) for update in range(1, UPDATES + 1) for context in CONTEXT_ORDER]
            or any(type(row.get("eligible_count")) is not int or row["eligible_count"] != 8
                   or type(row.get("min_negatives")) is not int or not 1 <= row["min_negatives"] <= 7
                   or type(row.get("max_negatives")) is not int or row["max_negatives"] != row["min_negatives"]
                   or type(row.get("total_negatives")) is not int or row["total_negatives"] != 8 * row["min_negatives"]
                   for row in records)):
        raise ValueError("hardest-color negative context/count product differs")
    return {
        "schema_version": NEGATIVE_AUDIT_SCHEMA, "cpu_only": True,
        "total_contexts": len(records), "updates": UPDATES,
        "context_counts": dict(sorted(Counter(row["context"] for row in records).items())),
        "eligible_questions": sum(row["eligible_count"] for row in records),
        "total_negatives": sum(row["total_negatives"] for row in records),
        "min_negatives": min(row["min_negatives"] for row in records),
        "max_negatives": max(row["max_negatives"] for row in records),
        "min_eligible_per_context": 8, "max_eligible_per_context": 8,
        "contexts_without_eligible_questions": 0, "distinct_string_token_collisions": 0,
        "negative_records_sha256": hash_json(records), "hardest_color_negatives_sha256": file_sha,
        "development_or_final_text_used": False,
    }


def _base_cases(cases: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, Any]]:
    shortest: dict[str, dict[str, Any]] = {}
    for case in cases:
        base = str(case.get("base_id", case["id"]))
        current = shortest.get(base)
        if current is None or len(tokenizer.encode(case["prefix"], add_special_tokens=False)) < len(
                tokenizer.encode(current["prefix"], add_special_tokens=False)):
            shortest[base] = case
    if len(shortest) != UPDATES:
        raise ValueError(f"expected 128 frozen training identities, found {len(shortest)}")
    return [shortest[name] for name in sorted(shortest)]


def build_schedule(cases: list[dict[str, Any]], tokenizer: Any, seed: int,
                   build_length_diagnostics: Any, *, order_seed: int | None = None
                   ) -> list[dict[str, Any]]:
    bases = _base_cases(cases, tokenizer)
    assignment_rng = random.Random(seed)
    assignment_rng.shuffle(bases)
    assignments = [length for length in LENGTHS for _ in range(CASES_PER_LENGTH)]
    assignment_rng.shuffle(assignments)
    fixed_pairs = list(zip(bases, assignments, strict=True))
    random.Random(seed + 1 if order_seed is None else order_seed).shuffle(fixed_pairs)
    schedule = []
    for update, (base, length) in enumerate(fixed_pairs, start=1):
        derived = build_length_diagnostics(
            [base], tokenizer, lengths=(length,), count_per_length=1,
        )
        if len(derived) != 1:
            raise ValueError("length builder did not produce exactly one training case")
        case = derived[0]
        schedule.append({"update": update, "assigned_length": length, "base_id": str(
            base.get("base_id", base["id"])), "case": case})
    if Counter(item["assigned_length"] for item in schedule) != Counter({length: 32 for length in LENGTHS}):
        raise ValueError("length assignment is not balanced")
    if len({item["base_id"] for item in schedule}) != UPDATES:
        raise ValueError("schedule reuses a frozen training identity")
    return schedule


def _schedule_bindings(schedule: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    assignment = sorted(
        ([item["base_id"], item["assigned_length"]] for item in schedule),
        key=lambda item: item[0],
    )
    order = [[item["base_id"], item["assigned_length"]] for item in schedule]
    return {
        "assignment_seed": seed, "order_seed": seed + 1,
        "base_to_length_assignment_sha256": hash_json(assignment),
        "update_order_sha256": hash_json(order),
    }


def _require_predecessor_schedule(
    schedule: list[dict[str, Any]], predecessor_path: Path, expected_sha256: str,
) -> None:
    if sha(predecessor_path) != expected_sha256:
        raise ValueError("rejected predecessor schedule hash differs")
    if hash_json(schedule) != hash_json(read(predecessor_path)):
        raise ValueError("length-adaptation schedule differs from rejected predecessor")


def build_contexts(
    item: dict[str, Any], source_tokenizer: Any, tokenizer: Any, scale72: Any,
) -> list[dict[str, Any]]:
    """Rebuild four contexts from the frozen two-context schedule without mutating it."""
    objective = objective_module()
    original = copy.deepcopy(item["case"])
    scale72._refresh_length_case_metadata([original], source_tokenizer, tokenizer)
    swapped = scale72._counterfactual_training_case(original, source_tokenizer, tokenizer)
    if "counterfactual" in item and swapped != item["counterfactual"]:
        raise ValueError("frozen counterfactual schedule differs")
    permutation = objective.deterministic_permutation(original["original_identity"])
    permuted = objective.permute_case(original, permutation)
    scale72._refresh_length_case_metadata([permuted], source_tokenizer, tokenizer)
    permuted_swapped = scale72._counterfactual_training_case(
        permuted, source_tokenizer, tokenizer)
    contexts = [original, swapped, permuted, permuted_swapped]
    identity_pair = (original["original_identity"], original["wrong_identity"])
    if (len({context["source_tokens"] for context in contexts}) != 1
            or len({context["target_prefix_tokens"] for context in contexts}) != 1
            or original["source_tokens"] != item["case"]["source_tokens"]
            or original["target_prefix_tokens"] != item["case"]["target_prefix_tokens"]):
        raise ValueError("record-order source/target token geometry differs; no resampling permitted")
    def question_map(context: dict[str, Any]) -> dict[str, tuple[str, str, str]]:
        questions = scale72.expand_questions([context])
        if len(questions) != 8:
            raise ValueError("record-order context must expand to exactly eight questions")
        return {objective.FACT.findall(context["prefix"])[index][0]: (
            question["suffix"], question["answer"], question["wrong_answer"])
            for index, question in enumerate(questions)}
    for index, context in enumerate(contexts):
        expected_pair = identity_pair if index % 2 == 0 else identity_pair[::-1]
        if ((scale72.identity(context["prefix"]), scale72.identity(context["wrong_prefix"])) != expected_pair
                or (context["original_identity"], context["wrong_identity"]) != expected_pair):
            raise ValueError("record-order factual identity changed")
        for name, tok in (("source", source_tokenizer), ("target", tokenizer)):
            for prefix_key in ("prefix", "wrong_prefix"):
                prefix = context[prefix_key]
                ids = tok.encode(prefix, add_special_tokens=False)
                for question in scale72.expand_questions([context]):
                    suffix_ids = tok.encode(question["suffix"], add_special_tokens=False)
                    if tok.encode(prefix + question["suffix"], add_special_tokens=False) != ids + suffix_ids:
                        raise ValueError(f"record-order {name} prefix/suffix boundary differs")
    if question_map(original) != question_map(permuted) or question_map(swapped) != question_map(permuted_swapped):
        raise ValueError("record-order question/answer mapping changed")
    return contexts


def validate_context_supervision(context: dict[str, Any], tokenizer: Any, eos: int, scale72: Any, scale: Any) -> int:
    """Check the production packer's exact answer/EOS positions for both labels."""
    import torch
    questions = scale72.expand_questions([context])
    if len(questions) != 8:
        raise ValueError("record-order context requires eight questions")
    for question in questions:
        suffix = tokenizer.encode(question["suffix"], add_special_tokens=False)
        if not suffix:
            raise ValueError("record-order question suffix is empty")
        for answer_key in ("answer", "wrong_answer"):
            answer = tokenizer.encode(question[answer_key], add_special_tokens=False)
            if (len(answer) != 1 or tokenizer.encode(
                    question["suffix"] + question[answer_key], add_special_tokens=False) != suffix + answer):
                raise ValueError("record-order answer boundary or single-token label differs")
            batch = scale.pack_teacher_forcing(
                tokenizer, [{**question, "answer": question[answer_key]}], "cpu", eos)
            expected = {
                "input_ids": torch.tensor([suffix + answer]),
                "attention_mask": torch.ones((1, len(suffix) + 1), dtype=torch.long),
                "labels": torch.tensor([[-100] * (len(suffix) - 1) + answer + [eos]]),
            }
            if any(key not in batch or not torch.equal(batch[key], tensor)
                   for key, tensor in expected.items()):
                raise ValueError("record-order production packer answer/EOS geometry differs")
    return 16


def prepare_augmentation_record(item: dict[str, Any], contexts: list[dict[str, Any]],
                                permutation: tuple[int, ...], draws: int) -> dict[str, Any]:
    return {
        "update": item["update"], "base_id_sha256": hashlib.sha256(item["base_id"].encode()).hexdigest(),
        "original_identity": item["case"]["original_identity"],
        "wrong_identity": item["case"]["wrong_identity"],
        "assigned_length": item["assigned_length"], "permutation": list(permutation),
        "permutation_draws": draws, "permutation_sha256": hash_json(list(permutation)),
        "context_order": list(CONTEXT_ORDER),
        "source_tokens": [context["source_tokens"] for context in contexts],
        "target_tokens": [context["target_prefix_tokens"] for context in contexts],
        "context_prefix_sha256": [hashlib.sha256(context["prefix"].encode()).hexdigest() for context in contexts],
        "context_wrong_prefix_sha256": [hashlib.sha256(context["wrong_prefix"].encode()).hexdigest() for context in contexts],
        "questions_per_context": 8, "supervised_tokens_per_context": 16,
    }


def _augmentation_audit(records: list[dict[str, Any]], file_sha: str) -> dict[str, Any]:
    return {
        "schema_version": AUGMENTATION_AUDIT_SCHEMA, "cpu_only": True,
        "augmentation_seed": AUGMENTATION_SEED, "updates": len(records),
        "total_contexts": len(records) * 4, "questions": len(records) * 32,
        "supervised_tokens": len(records) * 64,
        "unique_base_ids": len({row["base_id_sha256"] for row in records}),
        "unique_factual_identities": len({row[key] for row in records for key in ("original_identity", "wrong_identity")}),
        "records_per_context": 8, "fixed_positions": 0, "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True, "qa_mapping_preserved": True,
        "source_target_token_geometry_preserved": True,
        "permutation_draws": {"min": min(row["permutation_draws"] for row in records),
                              "max": max(row["permutation_draws"] for row in records)},
        "augmentation_records_sha256": hash_json(records),
        "record_order_augmentations_sha256": file_sha,
        "development_or_final_text_used": False, "captures_persisted": False,
    }


def _config(policy: dict[str, Any], parent: dict[str, Any], policy_path: Path,
            schedule: list[dict[str, Any]], *, hardest_color_negatives_sha256: str,
            hardest_color_negative_audit_sha256: str, record_order_augmentations_sha256: str,
            record_order_augmentation_audit_sha256: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA, "candidate": policy["candidate"],
        "source": parent["source"], "target": parent["target"], "rank": parent["rank"],
        "ridge": parent["ridge"], "lr": OPTIMIZER_POLICY["lr"],
        "mse_weight": OBJECTIVE_POLICY["mse_weight"], "seed": policy["seed"],
        **_schedule_bindings(schedule, policy["seed"]),
        "updates": UPDATES, "checkpoint_steps": list(CHECKPOINT_STEPS),
        "mapper_training_policy": TRAINING_POLICY, "optimizer_policy": OPTIMIZER_POLICY,
        "objective_policy": OBJECTIVE_POLICY, "augmentation": AUGMENTATION_POLICY,
        "parent_campaign": "campaign-v13", "parent_checkpoint_sha256": PARENT_CHECKPOINT_SHA256,
        "policy_path": str(policy_path), "policy_sha256": sha(policy_path),
        "predecessor_schedule_sha256": policy["parent_length_adaptation_schedule_sha256"],
        "lower_lr_schedule_sha256": policy["lower_lr_schedule_sha256"],
        "neighbor_margin_schedule_sha256": policy["neighbor_margin_schedule_sha256"],
        "hardest_color_negatives_sha256": hardest_color_negatives_sha256,
        "hardest_color_negative_audit_sha256": hardest_color_negative_audit_sha256,
        "record_order_augmentations_sha256": record_order_augmentations_sha256,
        "record_order_augmentation_audit_sha256": record_order_augmentation_audit_sha256,
        "adaptive_candidate": True, "causal_length_claim": False,
        "development_or_final_evaluated": False,
    }


def _prepared_artifact_hashes(output: Path) -> dict[str, str]:
    return {name.replace("-", "_") + "_sha256": sha(output / "prepare" / (name + ".json"))
            for name in ("hardest-color-negatives", "hardest-color-negative-audit",
                         "record-order-augmentations", "record-order-augmentation-audit")}


def prepare(root: Path, output: Path, policy_path: Path) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("prepare must run with CUDA_VISIBLE_DEVICES empty")
    if output.exists():
        raise FileExistsError("record-order output already exists")
    policy, parent = validate_policy(root, policy_path)
    scale72, scale, speed = production(root)
    objective = objective_module()
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("prepare initialized CUDA")
    source_tokenizer = AutoTokenizer.from_pretrained(parent["source"], use_fast=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(parent["target"], use_fast=True, local_files_only=True)
    cases = read(_paths(root)["train"])
    scale72._validate_frozen_train_cases(cases, 128)
    identities: dict[str, tuple[str, str]] = {}
    for case in cases:
        pair = (scale72.identity(case["prefix"]), scale72.identity(case["wrong_prefix"]))
        if (pair != (case["original_identity"], case["wrong_identity"])
                or (case["base_id"] in identities and identities[case["base_id"]] != pair)):
            raise ValueError("frozen training identity binding differs")
        identities[case["base_id"]] = pair
    schedule = build_schedule(cases, tokenizer, policy["seed"], speed.build_length_diagnostics,
                              order_seed=policy["seed"] + 1)
    total_supervised = 0
    negative_contexts: list[dict[str, Any]] = []
    augmentations: list[dict[str, Any]] = []
    eos = tokenizer.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    if isinstance(eos, bool) or not isinstance(eos, int) or eos < 0:
        raise ValueError("target tokenizer EOS ID differs")
    for item in schedule:
        scale72._refresh_length_case_metadata([item["case"]], source_tokenizer, tokenizer)
        frozen_pair = identities[item["base_id"]]
        if (scale72.identity(item["case"]["prefix"]), scale72.identity(item["case"]["wrong_prefix"])) != frozen_pair:
            raise ValueError("expanded training identities differ from frozen base")
        contexts = build_contexts(item, source_tokenizer, tokenizer, scale72)
        item["counterfactual"] = contexts[1]
        item["actual_target_tokens"] = contexts[0]["target_prefix_tokens"]
        item["counterfactual_target_tokens"] = contexts[1]["target_prefix_tokens"]
        for context_name, context in zip(CONTEXT_ORDER, contexts, strict=True):
            total_supervised += validate_context_supervision(context, tokenizer, eos, scale72, scale)
            negative_contexts.append(_negative_context_record(
                update=item["update"], base_id=item["base_id"], context_name=context_name,
                context=context, tokenizer=tokenizer, eos=eos, objective=objective,
                expand_questions=scale72.expand_questions))
        permutation, draws = objective.deterministic_permutation_record(item["case"]["original_identity"])
        augmentations.append(prepare_augmentation_record(item, contexts, permutation, draws))
    if total_supervised != UPDATES * 64:
        raise ValueError("prepared supervision geometry differs")
    for path, field in (("adaptation_schedule", "parent_length_adaptation_schedule_sha256"),
                        ("lower_lr_schedule", "lower_lr_schedule_sha256")):
        _require_predecessor_schedule(schedule, _paths(root)[path], policy[field])
    for field in ("neighbor_margin_schedule_sha256", "record_order_schedule_sha256"):
        _require_predecessor_schedule(schedule, root / EVIDENCE_POLICY_PATHS[field], policy[field])
    predecessor_path = root / EVIDENCE_POLICY_PATHS["record_order_schedule_sha256"]
    augmentation_path = root / EVIDENCE_POLICY_PATHS["record_order_augmentations_sha256"]
    augmentation_audit_path = root / EVIDENCE_POLICY_PATHS["record_order_augmentation_audit_sha256"]
    if (sha(augmentation_path) != policy["record_order_augmentations_sha256"]
            or hash_json(augmentations) != hash_json(read(augmentation_path))
            or sha(augmentation_audit_path) != policy["record_order_augmentation_audit_sha256"]
            or _augmentation_audit(augmentations, sha(augmentation_path)) != read(augmentation_audit_path)):
        raise ValueError("record-order augmentation bytes/content differ from predecessor")
    output.mkdir(parents=True)
    (output / "prepare").mkdir()
    with (output / "prepare/schedule.json").open("xb") as stream:
        stream.write(predecessor_path.read_bytes())
    write_exclusive(output / "prepare/hardest-color-negatives.json", negative_contexts)
    negative_audit = _negative_audit(negative_contexts, sha(output / "prepare/hardest-color-negatives.json"))
    write_exclusive(output / "prepare/hardest-color-negative-audit.json", negative_audit)
    if read(augmentation_audit_path)["unique_factual_identities"] != 256:
        raise ValueError("augmentation changed the unique factual identity count")
    for previous, name in ((augmentation_path, "record-order-augmentations.json"),
                           (augmentation_audit_path, "record-order-augmentation-audit.json")):
        with (output / "prepare" / name).open("xb") as stream:
            stream.write(previous.read_bytes())
    artifacts = _prepared_artifact_hashes(output)
    config = _config(policy, parent, policy_path, schedule, **artifacts)
    write_exclusive(output / "config.json", config)
    summary = {
        "schema_version": SCHEMA, "phase": "prepare", "cpu_only": True,
        "cuda_initialized": torch.cuda.is_initialized(), "schedule_rows": len(schedule),
        "unique_base_ids": len({item["base_id"] for item in schedule}),
        "unique_factual_identities": 256, "contexts_per_update": 4,
        "assigned_length_counts": dict(sorted(Counter(str(item["assigned_length"]) for item in schedule).items())),
        "actual_target_token_ranges": {
            str(length): [min(item["actual_target_tokens"] for item in schedule if item["assigned_length"] == length),
                          max(item["actual_target_tokens"] for item in schedule if item["assigned_length"] == length)]
            for length in LENGTHS},
        "schedule_sha256": sha(output / "prepare/schedule.json"),
        "predecessor_schedule_sha256": policy["parent_length_adaptation_schedule_sha256"],
        "lower_lr_schedule_sha256": policy["lower_lr_schedule_sha256"],
        "neighbor_margin_schedule_sha256": policy["neighbor_margin_schedule_sha256"],
        **artifacts, **_schedule_bindings(schedule, policy["seed"]),
        "augmentation": AUGMENTATION_POLICY,
        "config_sha256": sha(output / "config.json"), "policy_sha256": sha(policy_path),
        "development_or_final_text_used": False, "captures_persisted": False,
        "questions_per_update": 32, "supervised_tokens_per_update": 64,
        "total_contexts": 512, "total_questions": 4096, "total_supervised_tokens": total_supervised,
    }
    if torch.cuda.is_initialized():
        raise RuntimeError("prepare initialized CUDA")
    write_exclusive(output / "prepare/DONE.json", summary)


def _load_bound(root: Path, output: Path, policy_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    policy, parent = validate_policy(root, policy_path)
    config = read(output / "config.json")
    schedule = read(output / "prepare/schedule.json")
    artifacts = _prepared_artifact_hashes(output)
    if config != _config(policy, parent, policy_path, schedule, **artifacts):
        raise ValueError("candidate config differs from frozen policy")
    done = read(output / "prepare/DONE.json")
    expected = {
        "schema_version": SCHEMA, "phase": "prepare", "cpu_only": True, "cuda_initialized": False,
        "schedule_sha256": sha(output / "prepare/schedule.json"),
        "schedule_rows": UPDATES, "unique_base_ids": UPDATES, "unique_factual_identities": 256,
        "contexts_per_update": 4, "total_contexts": 512, "total_questions": 4096,
        "config_sha256": sha(output / "config.json"), "policy_sha256": sha(policy_path),
        "development_or_final_text_used": False, "captures_persisted": False,
        "questions_per_update": 32, "supervised_tokens_per_update": 64,
        "total_supervised_tokens": UPDATES * 64, "augmentation": AUGMENTATION_POLICY,
        "predecessor_schedule_sha256": policy["parent_length_adaptation_schedule_sha256"],
        "lower_lr_schedule_sha256": policy["lower_lr_schedule_sha256"],
        "neighbor_margin_schedule_sha256": policy["neighbor_margin_schedule_sha256"],
        **artifacts, **_schedule_bindings(schedule, policy["seed"]),
    }
    if (any(done.get(key) != value or type(done.get(key)) is not type(value) for key, value in expected.items())
            or expected["schedule_sha256"] != policy["neighbor_margin_schedule_sha256"]
            or expected["schedule_sha256"] != policy["record_order_schedule_sha256"]
            or artifacts["record_order_augmentations_sha256"] != policy["record_order_augmentations_sha256"]
            or artifacts["record_order_augmentation_audit_sha256"] != policy["record_order_augmentation_audit_sha256"]):
        raise ValueError("prepare receipt differs")
    negatives = read(output / "prepare/hardest-color-negatives.json")
    if read(output / "prepare/hardest-color-negative-audit.json") != _negative_audit(
            negatives, artifacts["hardest_color_negatives_sha256"]):
        raise ValueError("hardest-color negative audit differs")
    records = read(output / "prepare/record-order-augmentations.json")
    if read(output / "prepare/record-order-augmentation-audit.json") != _augmentation_audit(
            records, artifacts["record_order_augmentations_sha256"]):
        raise ValueError("augmentation audit differs")
    objective = objective_module()
    if len(records) != UPDATES or len(schedule) != UPDATES:
        raise ValueError("augmentation schedule coverage differs")
    for item, record in zip(schedule, records, strict=True):
        permutation, draws = objective.deterministic_permutation_record(item["case"]["original_identity"])
        for key, value in {
            "update": item["update"], "base_id_sha256": hashlib.sha256(item["base_id"].encode()).hexdigest(),
            "original_identity": item["case"]["original_identity"], "wrong_identity": item["case"]["wrong_identity"],
            "assigned_length": item["assigned_length"], "permutation": list(permutation), "permutation_draws": draws,
            "permutation_sha256": hash_json(list(permutation)),
            "context_order": list(CONTEXT_ORDER), "questions_per_context": 8, "supervised_tokens_per_context": 16,
        }.items():
            if record.get(key) != value or type(record.get(key)) is not type(value):
                raise ValueError("augmentation record differs from frozen schedule and seed")
    return config, parent


def _checkpoint(root: Path, selection: dict[str, Any]) -> dict[str, Any]:
    import torch
    path = Path(selection["checkpoint"])
    if (sha(path) != PARENT_CHECKPOINT_SHA256
            or selection.get("checkpoint_sha256") != PARENT_CHECKPOINT_SHA256):
        raise ValueError("selected parent checkpoint payload differs")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _args(config: dict[str, Any]) -> argparse.Namespace:
    return argparse.Namespace(
        source=Path(config["source"]), target=Path(config["target"]), rank=int(config["rank"]),
    )


def _finite_metrics(metrics: dict[str, Any]) -> None:
    numbers = ("loss", "ce", "mse", "hinge", "mean_margin", "minimum_margin", "gradient_norm")
    expected = {"contexts": 4, "questions": 32, "supervised_tokens": 64,
                "eligible_questions": 32, "target_forwards": 32,
                "hardest_color_margin": 1.0, "hardest_color_margin_weight": 0.1,
                "mse_weight": 0.05, "equal_context_weight": 0.25}
    if (any(metrics.get(key) != value or type(metrics.get(key)) is not type(value)
            for key, value in expected.items())
            or type(metrics.get("min_negatives")) is not int or not 1 <= metrics["min_negatives"] <= 7
            or type(metrics.get("max_negatives")) is not int or metrics["max_negatives"] != metrics["min_negatives"]
            or type(metrics.get("total_negatives")) is not int or metrics["total_negatives"] != 32 * metrics["min_negatives"]
            or type(metrics.get("active_questions")) is not int or not 0 <= metrics["active_questions"] <= metrics["eligible_questions"]
            or any(type(metrics.get(name)) not in (int, float) or not math.isfinite(metrics[name]) for name in numbers)):
        raise ValueError("training update metrics differ")
    if (min(metrics["ce"], metrics["mse"], metrics["hinge"]) < 0 or metrics["gradient_norm"] <= 0
            or metrics["minimum_margin"] > metrics["mean_margin"]
            or ((metrics["active_questions"] == 0) != (metrics["hinge"] == 0.0))
            or not math.isclose(metrics["loss"], metrics["ce"] + 0.05 * metrics["mse"]
                                + 0.1 * metrics["hinge"], rel_tol=1e-6, abs_tol=1e-6)):
        raise ValueError("training update metrics differ")


def _runtime_contexts(runtime: Any, item: dict[str, Any], scale72: Any,
                      expected_record: dict[str, Any]) -> list[dict[str, Any]]:
    contexts = build_contexts(item, runtime.source_tokenizer, runtime.target_tokenizer, scale72)
    permutation, draws = objective_module().deterministic_permutation_record(item["case"]["original_identity"])
    if prepare_augmentation_record(item, contexts, permutation, draws) != expected_record:
        raise ValueError("live training contexts differ from independently audited preparation")
    return contexts


def _runtime_negative_records(runtime: Any, item: dict[str, Any], contexts: list[dict[str, Any]],
                              scale72: Any, expected: list[dict[str, Any]]) -> None:
    eos = runtime.target.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    objective = objective_module()
    actual = [_negative_context_record(
        update=item["update"], base_id=item["base_id"], context_name=name,
        context=context, tokenizer=runtime.target_tokenizer, eos=eos,
        objective=objective, expand_questions=scale72.expand_questions,
    ) for name, context in zip(CONTEXT_ORDER, contexts, strict=True)]
    if actual != expected:
        raise ValueError("live hardest-color candidates differ from audited preparation")


def _training_identity_hashes(item: dict[str, Any], contexts: list[dict[str, Any]]) -> dict[str, Any]:
    digest = lambda value: hashlib.sha256(value.encode()).hexdigest()  # noqa: E731
    return {"case_id_sha256": digest(item["case"]["id"]),
            "counterfactual_case_id_sha256": digest(item["counterfactual"]["id"]),
            "base_id_sha256": digest(item["base_id"]),
            "context_id_sha256": [digest(context["id"]) for context in contexts]}


def _cuda_peaks(torch: Any) -> dict[str, dict[str, int]]:
    return {
        str(index): {
            "allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
            "reserved_bytes": int(torch.cuda.max_memory_reserved(index)),
        }
        for index in range(4)
    }


def _configure_gpu_numerics(torch: Any, seed: int) -> dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
        raise ValueError("GPU phases require exactly CUDA devices 0,1,2,3")
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    record = {
        "torch_num_threads": torch.get_num_threads(), "torch_seed": seed,
        "python_random_seed": seed,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if record != {
            "torch_num_threads": 8, "torch_seed": seed, "python_random_seed": seed,
            "float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False,
            "cuda_visible_devices": "0,1,2,3"}:
        raise RuntimeError("GPU numerical policy differs")
    return record


def smoke(root: Path, output: Path, policy_path: Path) -> None:
    stage = output / "smoke"
    if stage.exists():
        raise FileExistsError("smoke output already exists")
    config, _ = _load_bound(root, output, policy_path)
    scale72, _, _ = production(root)
    objective = objective_module()
    import torch
    stage.mkdir()
    numerics = _configure_gpu_numerics(torch, int(config["seed"]))
    checkpoint = _checkpoint(root, read(_paths(root)["selection"]))
    runtime = scale72._load_runtime(_args(config), checkpoint)
    del checkpoint
    parameters = scale72._mapper_optimizer_parameters(runtime.mapper, "residual-only")
    optimizer = torch.optim.AdamW(parameters, **{
        key: OPTIMIZER_POLICY[key]
        for key in ("lr", "eps", "weight_decay", "foreach")
    })
    state = runtime.mapper.state_dict()
    frozen_names = ("weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale")
    frozen = {name: _tensor_hash(state[name]) for name in frozen_names}
    before = _state_report(runtime.mapper, frozen)
    item = next(item for item in read(output / "prepare/schedule.json")
                if item["assigned_length"] == 8192)
    for index in range(4):
        torch.cuda.reset_peak_memory_stats(index)
    records = read(output / "prepare/record-order-augmentations.json")
    contexts = _runtime_contexts(runtime, item, scale72, records[item["update"] - 1])
    negatives = read(output / "prepare/hardest-color-negatives.json")
    start = (item["update"] - 1) * 4
    _runtime_negative_records(runtime, item, contexts, scale72, negatives[start:start + 4])
    metrics = objective.train_update(runtime, contexts, optimizer, 0.05,
        capture_training_case=scale72._capture_training_case, margin_weight=0.1, margin=1.0)
    scale72._assert_mapper_training_gradients(runtime.mapper, "residual-only")
    _finite_metrics(metrics)
    after = _state_report(runtime.mapper, frozen)
    residual_changed = after["trainable_state_sha256"] != before["trainable_state_sha256"]
    if (not before["all_floating_state_finite"]
            or not before["frozen_state_bit_identical"]
            or not after["all_floating_state_finite"]
            or not after["frozen_state_bit_identical"]
            or not residual_changed):
        raise RuntimeError("8K smoke mapper finite/frozen/residual hard gate failed")
    peaks = _cuda_peaks(torch)
    if any(value["allocated_bytes"] <= 0 or value["reserved_bytes"] <= 0
           for value in peaks.values()):
        raise RuntimeError("8K smoke did not record CUDA memory on all four devices")
    result = {
        "schema_version": SCHEMA, "phase": "smoke", "hard_gate_passed": True,
        "scratch_runtime_only": True, "state_reused_by_train": False,
        **_training_identity_hashes(item, contexts),
        "assigned_length": 8192, "actual_target_tokens": contexts[0]["target_prefix_tokens"],
        "counterfactual_target_tokens": contexts[1]["target_prefix_tokens"],
        "context_source_tokens": [context["source_tokens"] for context in contexts],
        "context_target_tokens": [context["target_prefix_tokens"] for context in contexts],
        "metrics": metrics,
        "placement": scale72._runtime_placement(runtime), "cuda_peak_memory": peaks,
        "numerical_policy": numerics, "state_before": before, "state_after": after,
        "residual_state_changed": residual_changed,
        "parent_checkpoint_sha256": PARENT_CHECKPOINT_SHA256,
        "no_capture_files_written": True, "development_or_final_evaluated": False,
    }
    write_exclusive(stage / "result.json", result)
    write_exclusive(stage / "DONE.json", {
        "hard_gate_passed": True, "result_sha256": sha(stage / "result.json"),
        "fresh_checkpoint_load_required_for_train": True,
    })
    del contexts, runtime, optimizer
    gc.collect()
    torch.cuda.empty_cache()


def _tensor_hash(tensor: Any) -> str:
    raw = tensor.detach().cpu().contiguous().view(__import__("torch").uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _state_report(mapper: Any, frozen: dict[str, str]) -> dict[str, Any]:
    state = mapper.state_dict()
    current_frozen = {name: _tensor_hash(state[name]) for name in frozen}
    finite = all(bool(__import__("torch").isfinite(tensor).all().item())
                 for tensor in state.values() if tensor.is_floating_point())
    return {
        "all_floating_state_finite": finite,
        "frozen_state_bit_identical": current_frozen == frozen,
        "frozen_state_sha256": current_frozen,
        "trainable_state_sha256": {name: _tensor_hash(state[name]) for name in ("down", "up")},
    }


def _save_checkpoint(path: Path, mapper: Any, step: int, config: dict[str, Any]) -> None:
    import torch
    temporary = path.with_suffix(".partial")
    torch.save({
        "state_dict": {name: tensor.detach().cpu() for name, tensor in mapper.state_dict().items()},
        "step": step, "source": config["source"], "target": config["target"],
        "rank": config["rank"], "alignment": "overlap", "config": config,
    }, temporary)
    os.replace(temporary, path)


def train(root: Path, output: Path, policy_path: Path) -> None:
    stage = output / "train"
    if stage.exists():
        raise FileExistsError("train output already exists")
    smoke_done = read(output / "smoke/DONE.json")
    if (smoke_done.get("hard_gate_passed") is not True
            or smoke_done.get("result_sha256") != sha(output / "smoke/result.json")):
        raise ValueError("8K backward smoke hard gate did not pass")
    config, _ = _load_bound(root, output, policy_path)
    scale72, _, _ = production(root)
    objective = objective_module()
    import torch
    stage.mkdir()
    numerics = _configure_gpu_numerics(torch, int(config["seed"]))
    checkpoints = stage / "checkpoints"
    checkpoints.mkdir()
    checkpoint = _checkpoint(root, read(_paths(root)["selection"]))
    runtime = scale72._load_runtime(_args(config), checkpoint)
    del checkpoint
    placement = scale72._runtime_placement(runtime)
    write_exclusive(stage / "models.json", {
        "source": runtime.source.config.to_dict(), "target": runtime.target.config.to_dict(),
        "source_frozen": all(not item.requires_grad for item in runtime.source.parameters()),
        "target_frozen": all(not item.requires_grad for item in runtime.target.parameters()),
        "placement": placement, "numerical_policy": numerics,
    })
    parameters = scale72._mapper_optimizer_parameters(runtime.mapper, "residual-only")
    write_exclusive(stage / "training-policy.json", scale72._mapper_training_policy_record(
        runtime.mapper, "residual-only", stage="train", config_sha256=sha(output / "config.json")))
    optimizer = torch.optim.AdamW(parameters, **{
        key: OPTIMIZER_POLICY[key]
        for key in ("lr", "eps", "weight_decay", "foreach")
    })
    state = runtime.mapper.state_dict()
    frozen_names = ("weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale")
    frozen = {name: _tensor_hash(state[name]) for name in frozen_names}
    reports: list[dict[str, Any]] = []
    _save_checkpoint(checkpoints / "step-00000.pt", runtime.mapper, 0, config)
    reports.append({"step": 0, **_state_report(runtime.mapper, frozen)})
    schedule = read(output / "prepare/schedule.json")
    augmentation_records = read(output / "prepare/record-order-augmentations.json")
    negative_records = read(output / "prepare/hardest-color-negatives.json")
    events_path = stage / "events.jsonl"
    coverage = []
    for item in schedule:
        for index in range(4):
            torch.cuda.reset_peak_memory_stats(index)
        contexts = _runtime_contexts(runtime, item, scale72, augmentation_records[item["update"] - 1])
        start = (item["update"] - 1) * 4
        _runtime_negative_records(runtime, item, contexts, scale72, negative_records[start:start + 4])
        metrics = objective.train_update(runtime, contexts, optimizer, 0.05,
            capture_training_case=scale72._capture_training_case, margin_weight=0.1, margin=1.0)
        scale72._assert_mapper_training_gradients(runtime.mapper, "residual-only")
        _finite_metrics(metrics)
        step = int(item["update"])
        row = {
            "step": step, **_training_identity_hashes(item, contexts),
            "assigned_length": item["assigned_length"],
            "source_tokens": contexts[0]["source_tokens"], "target_tokens": contexts[0]["target_prefix_tokens"],
            "counterfactual_source_tokens": contexts[1]["source_tokens"],
            "counterfactual_target_tokens": contexts[1]["target_prefix_tokens"],
            "context_source_tokens": [context["source_tokens"] for context in contexts],
            "context_target_tokens": [context["target_prefix_tokens"] for context in contexts],
            "augmentation_record_sha256": hash_json(augmentation_records[item["update"] - 1]),
            "metrics": metrics, "cuda_peak_memory": _cuda_peaks(torch),
        }
        append_event(events_path, row)
        coverage.append({"step": step, "base_id_sha256": hashlib.sha256(item["base_id"].encode()).hexdigest(),
                         "assigned_length": item["assigned_length"], "contexts": 4, "questions": 32,
                         "supervised_tokens": 64})
        del contexts
        if step in CHECKPOINT_STEPS[1:]:
            report = {"step": step, **_state_report(runtime.mapper, frozen)}
            if not report["all_floating_state_finite"] or not report["frozen_state_bit_identical"]:
                raise RuntimeError("mapper state violated finite/frozen invariant")
            _save_checkpoint(checkpoints / f"step-{step:05d}.pt", runtime.mapper, step, config)
            reports.append(report)
    write_exclusive(stage / "coverage.json", coverage)
    write_exclusive(stage / "state-proof.json", {
        "schema_version": SCHEMA, "checkpoint_steps": list(CHECKPOINT_STEPS),
        "frozen_fields": list(frozen_names), "reports": reports,
        "all_floating_state_finite": all(row["all_floating_state_finite"] for row in reports),
        "frozen_state_bit_identical_all_checkpoints": all(
            row["frozen_state_bit_identical"] for row in reports),
        "cross_run_bit_identity_required": False,
    })
    checkpoint_hashes = {path.name: sha(path) for path in sorted(checkpoints.glob("*.pt"))}
    write_exclusive(stage / "DONE.json", {
        "schema_version": SCHEMA, "updates": UPDATES, "checkpoint_sha256": checkpoint_hashes,
        "events_sha256": sha(events_path), "coverage_sha256": sha(stage / "coverage.json"),
        "state_proof_sha256": sha(stage / "state-proof.json"),
        "models_sha256": sha(stage / "models.json"),
        "training_policy_sha256": sha(stage / "training-policy.json"),
        "smoke_done_sha256": sha(output / "smoke/DONE.json"),
        "fresh_parent_checkpoint_loaded_after_smoke": True,
        "contexts_per_update": 4, "questions_per_update": 32, "supervised_tokens_per_update": 64,
        "record_order_augmentations_sha256": config["record_order_augmentations_sha256"],
        "record_order_augmentation_audit_sha256": config["record_order_augmentation_audit_sha256"],
        "hardest_color_negatives_sha256": config["hardest_color_negatives_sha256"],
        "hardest_color_negative_audit_sha256": config["hardest_color_negative_audit_sha256"],
        "development_or_final_evaluated": False, "captures_persisted": False,
        "adaptive_candidate": True, "causal_length_claim": False,
    })
    gc.collect()
    torch.cuda.empty_cache()


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--root", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--policy", type=Path, required=True)
    value.add_argument("--stage", choices=("prepare", "smoke", "train"), required=True)
    return value


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    root, output, policy = args.root.resolve(), args.output.resolve(), args.policy.resolve()
    expected_output = root / "hardest-record-color-v1"
    expected_policy = root / "hardest-record-color-src-v1/policy.json"
    if output != expected_output or policy != expected_policy:
        raise ValueError("unexpected hardest-record-color output/policy path")
    {"prepare": prepare, "smoke": smoke, "train": train}[args.stage](root, output, policy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
