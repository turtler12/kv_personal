"""Independently validate the hardest-record-color development experiment.

This validator reads retrieved metadata and JSON/JSONL products only.  It never
loads a checkpoint or model.  A scientifically rejected development run may
still be protocol-valid evidence.
"""

from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_EVIDENCE = HERE / "remote-evidence"
PARENT = "campaign-v13"
CANDIDATE = "hardest-record-color-v1"
EVALUATION = "hardest-record-color-evaluation-v1"
TRAIN_DONE_SHA256 = 'aa1aac1c521f9eb0143d35d2b21115c95ce3c202b9dcd8faaa729408297b0c3c'
CHECKPOINT_SHA256 = {
    "step-00000.pt": "00c606e5e845bc4a0260da5638284516e1fcea3f8d97881db5019c84cf0f3db8",
    "step-00032.pt": "5bd31666f1cbcbb6ca0f635ed164ea1a0a27e95a08c29e866b543c1fbd12097c",
    "step-00064.pt": "2a1f949badf237775434b429f11fc62b1799dd7f5e3c5e77737ad8b89d1669d7",
    "step-00096.pt": "e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425",
    "step-00128.pt": "5495bc4eacd2028bc75fca568210846bc7c0490305d29308bdd2b123b582f266"
}

STEPS = (0, 32, 64, 96, 128)
LENGTHS = (1024, 2048, 4096, 8192)
EVALUATION_MANIFEST_SHA256 = '2b2f9ef460d4079dba3d3e00022e81bbab71ee4ba6c2f453e19c7e9c199ed06f'
TRAINING_MANIFEST_SHA256 = (
    "06565608728663d20a3c27aa3e07f6a679faa989eeee91b79dfa0d8e5b761184"
)
PRODUCTION_MANIFEST_SHA256 = (
    "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
)
EVALUATOR_SHA256 = '0922941fc74e9e4af4b0099189bdfe4f567e53ec9c50971bdefeacca8d4ad608'
PREDECESSOR_AUDIT_SHA256 = (
    "57c78ff73758d073280deb74dca7a30a157018ea0bcbfea50ca37b5df77db805"
)
TRAINER_SHA256 = "97e577a13588abad28771913c56467cf5e462b779a9961ec1e315d20d99aa1d0"
OBJECTIVE_SHA256 = "7cf537fddec68c75c2d48d9552636bbf7f5e886864a634de60abf9a4ec1f0def"
POLICY_SHA256 = "427e252b2e1d77527b44b1e056800de646cada4a5066ced80ae1cfb943542bb8"
CONFIG_SHA256 = "b9e3a6afe77b6700e1ba3627502c22f1368e0c53cf67ee748c14f2205efae2e3"
NEIGHBOR_AUDIT_SHA256 = (
    "790cb6fea51e93659af0c2a06940b5ab8692ca725f982f4804a876cd516c45e7"
)
HYBRID_AUDIT_SHA256 = "2700a4c730e037079c3405f6b99e354b7f12ff56d9f57b658fcfa63b95d2d185"
CPU_SOURCE_MANIFEST_SHA256 = '3c8838fb48ad7ac4060b31f51003bc8b67d4f3e175a88814053cc7786f561848'
CPU_SOURCE_SHA256: dict[str, str | None] = {
    "run_completed_hardest_record_color_audits_v1.py": "283c9e98348a5b91a04b3d068e692c93f84c858bf25b9b0cac44e8db3f8f5716",
    "run_completed_hardest_record_color_decode_audit_v1.py": "7b7592c70cf2538ed63ec208d15201cd0423c889554117a0710e8dbf4fc6b9a9",
}
ATTENTION_AUDIT_SHA256 = (
    "265f577b8abe9b749af3d4b6e2f50083d0993d012c0fbe9497685a4cb56b0aa4"
)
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
    "record_order_audit_sha256": "record-order-evaluation-v2/independent-development-validation.json",
    "record_order_train_done_sha256": "record-order-v1/train/DONE.json",
    "record_order_config_sha256": "record-order-v1/config.json",
    "record_order_schedule_sha256": "record-order-v1/prepare/schedule.json",
    "record_order_augmentations_sha256": "record-order-v1/prepare/record-order-augmentations.json",
    "record_order_augmentation_audit_sha256": "record-order-v1/prepare/record-order-augmentation-audit.json",
    "alignment_identifiability_result_sha256": "alignment-identifiability-v1/RESULT.json",
    "alignment_identifiability_done_sha256": "alignment-identifiability-v1/DONE.json",
}
OBJECTIVE_POLICY = {
    "function": "hardest_record_color_objective_v1.train_update",
    "ce_questions_per_update": 32,
    "supervised_tokens_per_update": 64,
    "contexts_per_update": 4,
    "mse_weight": 0.05,
    "hardest_color_margin_weight": 0.1,
    "hardest_color_margin": 1.0,
    "negative_candidates": "all distinct nongold active-record colors",
    "negative_reduction": "maximum current first-answer logit; sorted-token-ID tie break",
    "eligible_questions_per_context": 8,
    "target_forwards_per_update": 32,
    "equal_context_weight": 0.25,
    "gradient_clip_norm": 1.0,
    "sequential_capture_backward": True,
    "optimizer_steps_per_update": 1,
}
AUGMENTATION_POLICY = {
    "seed": 202610052,
    "records_per_context": 8,
    "permutations_per_base": 1,
    "identity_key": "original_identity",
    "seed_derivation": "int.from_bytes(sha256(f'record-order-v1:{seed}:{original_identity}'.encode('ascii')).digest(), 'big')",
    "generator": "random.Random; fresh range(8) shuffled per draw; first valid draw",
    "maximum_draws": 100000,
    "fixed_positions_allowed": 0,
    "original_directed_adjacent_pairs_allowed": 0,
    "permuted_content": "FACT spans only; all other bytes unchanged",
    "same_permutation_for_counterfactual": True,
    "context_order": [
        "original",
        "counterfactual",
        "permuted",
        "permuted_counterfactual",
    ],
    "equal_context_weight": 0.25,
    "token_geometry_failure": "refuse; no resampling or repadding",
    "token_or_outcome_based_retries": False,
}
TRAINING_DATA_POLICY = {
    "identity_source": "campaign-v10/data/train.json",
    "unique_frozen_train_identities": 128,
    "unique_factual_identities": 256,
    "original_and_counterfactual_in_both_arrangements": True,
    "length_builder": "cross_family_speed_experiments.build_length_diagnostics",
    "counterfactual_builder": "cross_family_scale72._counterfactual_training_case",
    "schedule_byte_identical_to_neighbor": True,
    "schedule_and_augmentations_byte_identical_to_record_order": True,
    "development_or_final_text_used": False,
    "captures_persisted": False,
}
EOS_CAVEAT = "The producer omits the terminal EOS ID from generated_ids. This audit verifies the recorded termination flag and exact forward/cache trace geometry; it cannot recover the omitted terminal ID from stored rows."
SELECTOR_PROVENANCE_CAVEAT = "The frozen selector producer omits per-row experiment_stage and checkpoint_sha256. All five raw-row/summary products are hash-bound to the terminal development supervisor and verified candidate checkpoints; this is product-level provenance. Optional row provenance fields are checked for contradictions when present."


def _load(name: str, filename: str) -> Any:
    path = HERE / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v13 = _load("length_adaptation_v13_validator", "validate_results_v13.py")
legacy = v13.legacy
contract = v13.contract


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


RECORD_ORDER_CONFIG_SHA256 = (
    "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5"
)


def _config_comparison(
    config: dict[str, Any],
    prior: dict[str, Any],
    prior_sha: str,
    policy_path: str,
    policy_sha: str,
    negative_sha: str,
    negative_audit_sha: str,
    objective: dict[str, Any],
) -> dict[str, Any]:
    if prior_sha != RECORD_ORDER_CONFIG_SHA256:
        raise ValueError("record-order comparison config hash differs")
    changed = {
        "schema_version": "scale72-hardest-record-color/v1",
        "candidate": "hardest-record-color-v1",
        "objective_policy": objective,
        "policy_path": policy_path,
        "policy_sha256": policy_sha,
    }
    added = {
        "hardest_color_negatives_sha256": negative_sha,
        "hardest_color_negative_audit_sha256": negative_audit_sha,
    }
    removed = {"neighbor_negatives_sha256", "neighbor_negative_audit_sha256"}
    expected = {k: v for k, v in prior.items() if k not in removed}
    expected.update(changed)
    expected.update(added)
    if (
        not (set(changed) | removed) <= set(prior)
        or set(added) & set(prior)
        or json.dumps(config, sort_keys=True, allow_nan=False)
        != json.dumps(expected, sort_keys=True, allow_nan=False)
    ):
        raise ValueError("record-order normalized full config comparison differs")
    return {
        "prior_config_sha256": prior_sha,
        "changed_keys": sorted(changed),
        "added_keys": sorted(added),
        "removed_keys": sorted(removed),
        "unchanged_config_sha256": hash_json(
            {k: v for k, v in prior.items() if k not in set(changed) | removed}
        ),
        "all_other_keys_and_values_identical": True,
    }


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and (not isinstance(value, bool))
        and math.isfinite(value)
    )


def _require_complete_gates(gates: Any, message: str) -> None:
    require(
        isinstance(gates, dict)
        and len(gates) == 79
        and all((type(passed) is bool for passed in gates.values())),
        message,
    )


def unresolved_pins() -> list[str]:
    pending = {
        "TRAIN_DONE_SHA256": TRAIN_DONE_SHA256,
        **CHECKPOINT_SHA256,
        "EVALUATION_MANIFEST_SHA256": EVALUATION_MANIFEST_SHA256,
        "EVALUATOR_SHA256": EVALUATOR_SHA256,
        "CONFIG_SHA256": CONFIG_SHA256,
        "CPU_SOURCE_MANIFEST_SHA256": CPU_SOURCE_MANIFEST_SHA256,
        **CPU_SOURCE_SHA256,
    }
    return sorted(
        (
            name
            for name, digest in pending.items()
            if not isinstance(digest, str)
            or re.fullmatch("[0-9a-f]{64}", digest) is None
        )
    )


def _require_resolved_pins() -> None:
    missing = unresolved_pins()
    require(
        not missing, "record-order validator pins unresolved: " + ", ".join(missing)
    )


def _validate_objective_metrics(metrics: dict[str, Any], label: str) -> None:
    expected = {
        "contexts": 4,
        "questions": 32,
        "supervised_tokens": 64,
        "hardest_color_margin": 1.0,
        "hardest_color_margin_weight": 0.1,
        "mse_weight": 0.05,
        "equal_context_weight": 0.25,
        "target_forwards": 32,
    }
    require(
        all(
            (
                _finite_number(metrics.get(field))
                for field in (
                    "loss",
                    "ce",
                    "mse",
                    "hinge",
                    "mean_margin",
                    "minimum_margin",
                    "gradient_norm",
                )
            )
        )
        and all(
            (
                metrics.get(field) == value and type(metrics.get(field)) is type(value)
                for field, value in expected.items()
            )
        )
        and (metrics["ce"] >= 0)
        and (metrics["mse"] >= 0)
        and (metrics["hinge"] >= 0)
        and (metrics["gradient_norm"] > 0)
        and (metrics["minimum_margin"] <= metrics["mean_margin"])
        and (type(metrics.get("eligible_questions")) is int)
        and (metrics["eligible_questions"] == 32)
        and all(
            type(metrics.get(k)) is int
            for k in ("total_negatives", "min_negatives", "max_negatives")
        )
        and 1 <= metrics["min_negatives"] == metrics["max_negatives"] <= 7
        and metrics["total_negatives"] == 32 * metrics["min_negatives"]
        and (type(metrics.get("active_questions")) is int)
        and (0 <= metrics["active_questions"] <= metrics["eligible_questions"])
        and ((metrics["active_questions"] == 0) == (metrics["hinge"] == 0.0))
        and math.isclose(
            metrics["loss"],
            metrics["ce"] + 0.05 * metrics["mse"] + 0.1 * metrics["hinge"],
            rel_tol=1e-06,
            abs_tol=1e-06,
        ),
        label,
    )


def _validate_negative_summary(
    negative: dict[str, Any], *, negatives_sha256: str
) -> None:
    fixed = {
        "schema_version": "scale72-hardest-record-color-negative-audit/v1",
        "cpu_only": True,
        "total_contexts": 512,
        "updates": 128,
        "context_counts": {name: 128 for name in AUGMENTATION_POLICY["context_order"]},
        "hardest_color_negatives_sha256": negatives_sha256,
        "eligible_questions": 4096,
        "min_eligible_per_context": 8,
        "max_eligible_per_context": 8,
        "contexts_without_eligible_questions": 0,
        "distinct_string_token_collisions": 0,
        "development_or_final_text_used": False,
    }
    require(
        set(negative)
        == set(fixed)
        | {
            "total_negatives",
            "min_negatives",
            "max_negatives",
            "negative_records_sha256",
        }
        and all(
            negative.get(k) == v and type(negative.get(k)) is type(v)
            for k, v in fixed.items()
        )
        and all(
            type(negative.get(k)) is int
            for k in ("total_negatives", "min_negatives", "max_negatives")
        )
        and 1 <= negative["min_negatives"] <= negative["max_negatives"] <= 7
        and 4096 * negative["min_negatives"]
        <= negative["total_negatives"]
        <= 4096 * negative["max_negatives"]
        and _is_sha256(negative.get("negative_records_sha256")),
        "hardest-color negative summary differs",
    )


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _private_preparation_hashes(paths: dict[str, Path]) -> dict[str, str]:
    """Bind private arrays through the independently audited in-place hash proof."""
    config, prepared, independent = (
        read(paths[name]) for name in ("config", "prepare", "prepare_audit")
    )
    fields = ("hardest_color_negatives_sha256", "record_order_augmentations_sha256")
    hashes = {name: prepared.get(name) for name in fields}
    require(
        all(
            (
                _is_sha256(digest)
                and config.get(name) == digest
                and (independent.get(name) == digest)
                for name, digest in hashes.items()
            )
        ),
        "private preparation array digest proof differs",
    )
    return hashes


def _validate_augmentation_preparation(paths: dict[str, Path]) -> None:
    config, prepared, independent = (
        read(paths[name]) for name in ("config", "prepare", "prepare_audit")
    )
    policy = read(paths["candidate_policy"])
    aggregate = read(paths["augmentation_audit"])
    private = _private_preparation_hashes(paths)
    expected = {
        "schema_version": "scale72-record-order-augmentation-audit/v1",
        "cpu_only": True,
        "augmentation_seed": 202610052,
        "updates": 128,
        "total_contexts": 512,
        "questions": 4096,
        "supervised_tokens": 8192,
        "unique_base_ids": 128,
        "unique_factual_identities": 256,
        "records_per_context": 8,
        "fixed_positions": 0,
        "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True,
        "qa_mapping_preserved": True,
        "source_target_token_geometry_preserved": True,
        "record_order_augmentations_sha256": private[
            "record_order_augmentations_sha256"
        ],
        "development_or_final_text_used": False,
        "captures_persisted": False,
    }
    draws = aggregate.get("permutation_draws", {})
    require(
        set(aggregate)
        == set(expected) | {"permutation_draws", "augmentation_records_sha256"}
        and all(
            (
                aggregate.get(key) == value and type(aggregate.get(key)) is type(value)
                for key, value in expected.items()
            )
        )
        and isinstance(draws, dict)
        and (set(draws) == {"min", "max"})
        and (type(draws.get("min")) is int)
        and (type(draws.get("max")) is int)
        and (1 <= draws["min"] <= draws["max"] <= 100000)
        and _is_sha256(aggregate.get("augmentation_records_sha256")),
        "record-order augmentation aggregate differs",
    )
    claims = {
        "augmentation_seed": 202610052,
        "permutations_checked": 128,
        "fixed_positions": 0,
        "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True,
        "qa_mapping_preserved": True,
        "source_target_token_geometry_preserved": True,
        "production_teacher_forcing_supervision_checked": True,
        "context_order": AUGMENTATION_POLICY["context_order"],
        "contexts_per_update": 4,
        "equal_context_weight": 0.25,
        "augmentation_policy_sha256": hash_json(AUGMENTATION_POLICY),
        "augmentation_records_sha256": aggregate["augmentation_records_sha256"],
    }
    require(
        all(
            (
                independent.get(key) == value
                and type(independent.get(key)) is type(value)
                for key, value in claims.items()
            )
        )
        and policy.get("augmentation")
        == config.get("augmentation")
        == prepared.get("augmentation")
        == AUGMENTATION_POLICY
        and (policy.get("training_data_policy") == TRAINING_DATA_POLICY)
        and all(
            (
                record.get("record_order_augmentation_audit_sha256")
                == sha(paths["augmentation_audit"])
                for record in (config, prepared, independent)
            )
        )
        and (prepared.get("contexts_per_update") == 4)
        and (prepared.get("total_contexts") == 512)
        and (prepared.get("total_questions") == 4096)
        and (prepared.get("unique_factual_identities") == 256),
        "record-order independent augmentation proof differs",
    )


def _validate_context_geometry(row: dict[str, Any], *, smoke: bool = False) -> None:
    ids = row.get("context_id_sha256")
    require(
        not ({"case_id", "counterfactual_case_id", "base_id", "context_ids"} & set(row))
        and all(
            _is_sha256(row.get(k))
            for k in (
                "case_id_sha256",
                "counterfactual_case_id_sha256",
                "base_id_sha256",
            )
        )
        and isinstance(ids, list)
        and len(ids) == 4
        and all(_is_sha256(v) for v in ids)
        and len(set(ids)) == 4
        and ids[0] == row["case_id_sha256"]
        and ids[1] == row["counterfactual_case_id_sha256"],
        "hardest-color hashed four-context IDs/order differ",
    )
    for field, original, swapped in (
        (
            "context_source_tokens",
            None if smoke else "source_tokens",
            None if smoke else "counterfactual_source_tokens",
        ),
        (
            "context_target_tokens",
            "actual_target_tokens" if smoke else "target_tokens",
            "counterfactual_target_tokens",
        ),
    ):
        values = row.get(field)
        require(
            isinstance(values, list)
            and len(values) == 4
            and all((type(value) is int and value > 0 for value in values))
            and (len(set(values)) == 1)
            and (original is None or row.get(original) == values[0])
            and (swapped is None or row.get(swapped) == values[1]),
            "record-order four-context token geometry differs",
        )
    if not smoke:
        require(
            _is_sha256(row.get("augmentation_record_sha256")),
            "training augmentation record digest missing",
        )


def _decoded_sequence_sha(
    rows: list[dict[str, Any]], *, step: int | None = None
) -> str:
    digest = hashlib.sha256()
    for row in rows:
        fields = ([step] if step is not None else []) + [
            row["case"],
            *([] if step is not None else [row["arm"], row["repeat"]]),
            row["generated_ids"],
            row["answer"],
            row["terminated"],
        ]
        digest.update(
            json.dumps(fields, separators=(",", ":"), ensure_ascii=False).encode()
        )
    return digest.hexdigest()


def _selection_scope(
    step: int, coverage: list[dict[str, Any]]
) -> tuple[bool, list[int], str]:
    lengths = sorted(
        {
            int(row["assigned_length"])
            for row in coverage
            if 0 < int(row["step"]) <= step
        }
    )
    received = step > 0
    if not received:
        return (
            False,
            [],
            "synthetic eight-record recall; selected step-0 checkpoint received no length-adaptation updates; no general-language claim",
        )
    label = ",".join((f"{length // 1024}K" for length in lengths))
    return (
        True,
        lengths,
        f"synthetic eight-record recall; selected checkpoint received {step} adaptation updates spanning {label}; no general-language claim",
    )


def _paths(evidence: Path) -> dict[str, Path]:
    candidate = evidence / CANDIDATE
    evaluation = evidence / EVALUATION
    parent = evidence / PARENT
    return {
        "evidence": evidence,
        "candidate": candidate,
        "evaluation": evaluation,
        "parent": parent,
        "config": candidate / "config.json",
        "prepare": candidate / "prepare/DONE.json",
        "prepare_audit": candidate / "prepare/independent-audit.json",
        "train": candidate / "train/DONE.json",
        "events": candidate / "train/events.jsonl",
        "coverage": candidate / "train/coverage.json",
        "proof": candidate / "train/state-proof.json",
        "models": candidate / "train/models.json",
        "policy": candidate / "train/training-policy.json",
        "smoke": candidate / "smoke/DONE.json",
        "smoke_result": candidate / "smoke/result.json",
        "parent_audit": evidence / "independent-development-validation-v13.json",
        "adoption": parent / "adoption.json",
        "adoption_proof": parent / "adoption-proof.json",
        "candidate_policy": HERE / "hardest-record-color-policy-v1.json",
        "predecessor_candidate": evidence / "length-adaptation-v2",
        "predecessor_evaluation": evidence / "length-adaptation-evaluation-v3",
        "predecessor_audit": evidence
        / "length-adaptation-evaluation-v3"
        / "independent-development-validation.json",
        "evaluator_predecessor_audit": evidence
        / "length-adaptation-evaluation-v1"
        / "independent-development-validation.json",
        "selection": evaluation / "development/selection.json",
        "cases": parent / "development/paired-cases.json",
        "rows": evaluation / "development/paired-rows.jsonl",
        "summary": evaluation / "development/paired-summary.json",
        "development_done": evaluation / "development/DONE.json",
        "provenance": evaluation / "provenance.json",
        "tokenizer_audit": evaluation / "audits-v1/development-tokenizer-audit.json",
        "checkpoint_audit": evaluation / "audits-v1/checkpoint-hash-validation.json",
        "completed_audits": evaluation / "audits-v1/completed-cpu-audits.json",
        "decode_audit": evaluation / "audits-v1/generated-token-decode-audit.json",
        "hardest_color_negative_audit": candidate
        / "prepare/hardest-color-negative-audit.json",
        "augmentation_audit": candidate
        / "prepare/record-order-augmentation-audit.json",
        "parent_tokenizer_audit": evidence
        / "campaign-v13-development-tokenizer-audit.json",
        "parent_prepare_tokenizer_audit": parent
        / "prepare/independent-tokenizer-audit.json",
        "development_supervisor": evidence
        / f"{EVALUATION}-development-supervisor.json",
        "development_exit": evidence / f"{EVALUATION}-development-exit.json",
    }


def _validate_predecessor(paths: dict[str, Path]) -> dict[str, str]:
    audit = read(paths["predecessor_audit"])
    predecessor_schedule = read(paths["predecessor_candidate"] / "prepare/DONE.json")[
        "schedule_sha256"
    ]
    inherited = audit.get("predecessor_rejection_sha256", {})
    require(
        sha(paths["predecessor_audit"]) == PREDECESSOR_AUDIT_SHA256
        and audit.get("schema_version")
        == "independent-scale72-length-adaptation-development-validation/v1"
        and (audit.get("campaign") == "length-adaptation-evaluation-v3")
        and (audit.get("protocol_valid") is True)
        and (audit.get("scientific_acceptance_passed") is False)
        and (audit.get("verdict") == "REJECTED.json")
        and (inherited.get("audit") == sha(paths["evaluator_predecessor_audit"]))
        and (inherited.get("schedule") == predecessor_schedule)
        and (
            audit.get("candidate_train_done_sha256")
            == sha(paths["predecessor_candidate"] / "train/DONE.json")
        )
        and (
            audit.get("selection_sha256")
            == sha(paths["predecessor_evaluation"] / "development/selection.json")
        )
        and (
            audit.get("paired_rows_sha256")
            == sha(paths["predecessor_evaluation"] / "development/paired-rows.jsonl")
        ),
        "validated predecessor rejection differs",
    )
    return {
        "audit": sha(paths["predecessor_audit"]),
        "schedule": predecessor_schedule,
        "config": sha(paths["predecessor_candidate"] / "config.json"),
    }


def _validate_parent_data(paths: dict[str, Path]) -> dict[str, str]:
    adoption = read(paths["adoption"])
    inherited = adoption.get("inherited_artifacts", {})
    hashes = read(paths["parent"] / "data/hashes.json")
    require(isinstance(hashes, dict), "parent data hash manifest is invalid")
    for name in ("train.json", "dev.json", "test.json", "warmup.json"):
        path = paths["parent"] / "data" / name
        require(
            path.is_file() and hashes.get(name) == sha(path),
            f"parent data hash differs: {name}",
        )
        require(
            inherited.get("data/" + name) == sha(path),
            f"adoption data hash differs: {name}",
        )
    require(
        isinstance(hashes.get("final.json"), str)
        and inherited.get("data/final.json") == hashes["final.json"],
        "parent final-data declaration differs",
    )
    excluded_path = HERE / "historical-excluded-identities.json"
    excluded = set(read(excluded_path))
    owners: dict[str, str] = {}
    for split in ("train", "dev", "test", "warmup"):
        for case in read(paths["parent"] / "data" / f"{split}.json"):
            for field in ("prefix", "wrong_prefix"):
                identity = legacy.identity_hash(case[field])
                require(
                    identity not in excluded,
                    "frozen identity appears in historical exclusions",
                )
                require(
                    identity not in owners or owners[identity] == split,
                    "frozen identity crosses data splits",
                )
                owners[identity] = split
    return {
        "excluded": sha(excluded_path),
        "data_hashes": sha(paths["parent"] / "data/hashes.json"),
    }


def _validate_completed_evidence(paths: dict[str, Path]) -> dict[str, str]:
    """Bind completed predecessor metadata without reading any frozen schedule."""
    evidence = paths["evidence"]
    policy = read(paths["candidate_policy"])
    schedule = _validate_predecessor(paths)["schedule"]
    historical_preparation = read(
        evidence / EVIDENCE_POLICY_PATHS["neighbor_margin_prepare_done_sha256"]
    )
    prior_config = read(evidence / "record-order-v1/config.json")
    private_history = {
        "neighbor_margin_schedule_sha256": schedule,
        "neighbor_margin_negatives_sha256": historical_preparation[
            "neighbor_negatives_sha256"
        ],
        "record_order_schedule_sha256": read(
            evidence / "record-order-v1/prepare/DONE.json"
        )["schedule_sha256"],
        "record_order_augmentations_sha256": prior_config[
            "record_order_augmentations_sha256"
        ],
    }
    digests = {
        field: private_history[field]
        if field in private_history
        else sha(evidence / relative)
        for field, relative in EVIDENCE_POLICY_PATHS.items()
    }
    neighbor = read(evidence / EVIDENCE_POLICY_PATHS["neighbor_margin_audit_sha256"])
    hybrid = read(evidence / EVIDENCE_POLICY_PATHS["hybrid_audit_sha256"])
    require(
        sha(paths["candidate_policy"]) == POLICY_SHA256
        and all((policy.get(field) == digest for field, digest in digests.items()))
        and (digests["neighbor_margin_audit_sha256"] == NEIGHBOR_AUDIT_SHA256)
        and (neighbor.get("protocol_valid") is True)
        and (neighbor.get("scientific_acceptance_passed") is False)
        and (neighbor.get("verdict") == "REJECTED.json")
        and (neighbor.get("raw_rows") == 3840)
        and (
            neighbor.get("predecessor_rejection_sha256", {}).get("schedule") == schedule
        )
        and (
            neighbor.get("selection_sha256")
            == digests["neighbor_margin_selection_sha256"]
        )
        and (
            neighbor.get("paired_rows_sha256") == digests["neighbor_margin_rows_sha256"]
        )
        and (
            neighbor.get("candidate_train_done_sha256")
            == digests["neighbor_margin_train_done_sha256"]
        )
        and (
            read(
                evidence / EVIDENCE_POLICY_PATHS["neighbor_margin_prepare_done_sha256"]
            ).get("schedule_sha256")
            == schedule
        )
        and (digests["hybrid_audit_sha256"] == HYBRID_AUDIT_SHA256)
        and (hybrid.get("protocol_valid") is True)
        and (hybrid.get("rows") == 2048)
        and (hybrid.get("final_data_used") is False)
        and (
            hybrid.get("checkpoint_sha256")
            == neighbor.get("selected_checkpoint_sha256")
        ),
        "completed neighbor/hybrid evidence differs",
    )
    for name, field in {
        "rows": "hybrid_rows_sha256",
        "done": "hybrid_done_sha256",
        "provenance": "hybrid_provenance_sha256",
        "supervisor": "hybrid_supervisor_sha256",
        "exit": "hybrid_exit_sha256",
        "cpu_audit": "hybrid_cpu_audit_sha256",
        "cpu_exit": "hybrid_cpu_exit_sha256",
        "source_manifest": "hybrid_source_manifest_sha256",
        "cpu_manifest": "hybrid_cpu_source_manifest_sha256",
        "reference_audit": "neighbor_margin_audit_sha256",
    }.items():
        require(
            hybrid.get("artifact_sha256", {}).get(name) == digests[field],
            "completed hybrid audit artifact binding differs",
        )
    attention = read(evidence / EVIDENCE_POLICY_PATHS["attention_audit_sha256"])
    attention_done = read(
        evidence / EVIDENCE_POLICY_PATHS["attention_development_done_sha256"]
    )
    attention_exit = read(evidence / EVIDENCE_POLICY_PATHS["attention_exit_sha256"])
    attention_supervisor = read(
        evidence / EVIDENCE_POLICY_PATHS["attention_supervisor_sha256"]
    )
    _require_complete_gates(
        attention.get("acceptance_gates"),
        "completed attention audit requires all 79 gates",
    )
    require(
        digests["attention_audit_sha256"] == ATTENTION_AUDIT_SHA256
        and attention.get("campaign") == "attention-response-evaluation-v1"
        and (attention.get("protocol_valid") is True)
        and (attention.get("scientific_acceptance_passed") is False)
        and (attention.get("verdict") == "REJECTED.json")
        and (not all(attention["acceptance_gates"].values()))
        and (attention.get("cases") == 256)
        and (attention.get("raw_rows") == 3840)
        and (attention.get("selection_sha256") == digests["attention_selection_sha256"])
        and (attention.get("paired_rows_sha256") == digests["attention_rows_sha256"])
        and (
            attention.get("candidate_train_done_sha256")
            == digests["attention_train_done_sha256"]
        )
        and (
            attention.get("completed_neighbor_hybrid_evidence_sha256")
            == {
                key: digest
                for key, digest in digests.items()
                if key.startswith(("neighbor_margin_", "hybrid_"))
            }
        )
        and (attention_done.get("accepted") is False)
        and (attention_done.get("exit_code") == 2)
        and (attention_exit.get("stage") == "development")
        and (attention_exit.get("exit_code") == 2)
        and (
            attention_exit.get("done_sha256")
            == digests["attention_development_done_sha256"]
        )
        and (attention_supervisor.get("status") == "development_rejected")
        and (attention_supervisor.get("completed") == [attention_exit]),
        "completed attention rejection lineage differs",
    )
    for name, field in {
        "tokenizer_audit": "attention_tokenizer_audit_sha256",
        "checkpoint_audit": "attention_checkpoint_audit_sha256",
        "completed_audits": "attention_completed_audits_sha256",
        "decode_audit": "attention_decode_audit_sha256",
        "audit_source_manifest": "attention_cpu_source_manifest_sha256",
    }.items():
        require(
            attention.get("completed_cpu_audit_sha256", {}).get(name) == digests[field],
            "completed attention CPU evidence binding differs",
        )
    _validate_record_order_alignment_history(paths, digests)
    return digests


def _training_receipt_hashes(paths: dict[str, Path]) -> dict[str, str]:
    evidence = paths["evidence"]
    policy = read(paths["candidate_policy"])
    expected_lineage = {
        field: digest
        for field, digest in policy.items()
        if field.startswith("lower_lr_")
    } | _validate_completed_evidence(paths)
    hashes = {}
    previous_finished = 0.0
    for prefix, phase, status, stages, field in (
        (
            "prepare-",
            "prepare",
            "complete",
            ("prepare",),
            "preparation_supervisor_sha256",
        ),
        (
            "audit-",
            "audit",
            "complete",
            ("independent_preparation",),
            "independent_preparation_supervisor_sha256",
        ),
        (
            "",
            "gpu",
            "training_complete_evaluation_pending",
            ("smoke", "train"),
            "training_supervisor_sha256",
        ),
    ):
        path = evidence / f"{prefix}{CANDIDATE}-supervisor.json"
        receipt = read(path)
        completed = receipt.get("completed", [])
        require(
            receipt.get("candidate") == CANDIDATE
            and receipt.get("source_version") == "hardest-record-color-src-v1"
            and (receipt.get("source_manifest_sha256") == TRAINING_MANIFEST_SHA256)
            and (
                receipt.get("production_manifest_sha256") == PRODUCTION_MANIFEST_SHA256
            )
            and (receipt.get("policy_sha256") == POLICY_SHA256)
            and (receipt.get("predecessor_rejection_sha256") == expected_lineage)
            and (receipt.get("development_or_final_evaluated") is False)
            and (receipt.get("status") == status)
            and (receipt.get("phase") == phase)
            and _finite_number(receipt.get("started"))
            and _finite_number(receipt.get("finished"))
            and (previous_finished <= receipt["started"] < receipt["finished"])
            and isinstance(completed, list)
            and ([row.get("stage") for row in completed] == list(stages)),
            "record-order training terminal receipt differs",
        )
        for row, stage in zip(completed, stages, strict=True):
            require(
                type(row.get("exit_code")) is int and row["exit_code"] == 0,
                "record-order training exit differs",
            )
            if stage == "independent_preparation":
                require(
                    row.get("audit_sha256") == sha(paths["prepare_audit"]),
                    "record-order preparation terminal audit differs",
                )
            else:
                exit_path = evidence / f"{CANDIDATE}-{stage}-exit.json"
                require(
                    read(exit_path) == row
                    and row.get("done_sha256")
                    == sha(paths["candidate"] / stage / "DONE.json"),
                    "record-order training terminal exit binding differs",
                )
                hashes[
                    f"training_{stage}_exit_sha256"
                    if stage != "train"
                    else "training_exit_sha256"
                ] = sha(exit_path)
        hashes[field] = sha(path)
        previous_finished = receipt["finished"]
    return hashes


def _expected_training_provenance(paths: dict[str, Path]) -> dict[str, Any]:
    return {
        "config_sha256": sha(paths["config"]),
        "train_done_sha256": sha(paths["train"]),
        "state_proof_sha256": sha(paths["proof"]),
        "smoke_done_sha256": sha(paths["smoke"]),
        "parent_audit_sha256": sha(paths["parent_audit"]),
        "parent_adoption_sha256": sha(paths["adoption"]),
        "public_model_manifest_sha256": sha(
            paths["evidence"] / "public-model-manifest.json"
        ),
        "staging_done_sha256": sha(paths["evidence"] / "staging-DONE.json"),
        "predecessor_rejection_sha256": sha(paths["evaluator_predecessor_audit"]),
        "predecessor_schedule_sha256": read(paths["candidate_policy"])[
            "lower_lr_schedule_sha256"
        ],
        "cpu_tensor_proof_threads": 8,
        "training_source_manifest_sha256": TRAINING_MANIFEST_SHA256,
        "trainer_sha256": TRAINER_SHA256,
        "hardest_record_color_objective_sha256": OBJECTIVE_SHA256,
        "record_order_augmentations_sha256": _private_preparation_hashes(paths)[
            "record_order_augmentations_sha256"
        ],
        "record_order_augmentation_audit_sha256": sha(paths["augmentation_audit"]),
        "augmentation_policy_sha256": hash_json(AUGMENTATION_POLICY),
        "hardest_color_negatives_sha256": _private_preparation_hashes(paths)[
            "hardest_color_negatives_sha256"
        ],
        "hardest_color_negative_audit_sha256": sha(
            paths["hardest_color_negative_audit"]
        ),
        "training_target_forwards_per_update": 32,
        "training_eligible_questions_per_update": 32,
        "record_order_config_comparison": _expected_config_comparison(paths),
        "training_contexts_per_update": 4,
        "training_questions_per_update": 32,
        "training_supervised_tokens_per_update": 64,
        "equal_context_weight": 0.25,
        "candidate_policy_sha256": POLICY_SHA256,
        "production_manifest_sha256": PRODUCTION_MANIFEST_SHA256,
        "independent_preparation_audit_sha256": sha(paths["prepare_audit"]),
        "completed_predecessor_evidence_sha256": _validate_completed_evidence(paths),
        **_training_receipt_hashes(paths),
    }


def _expected_config_comparison(paths: dict[str, Path]) -> dict[str, Any]:
    prior_path = paths["evidence"] / "record-order-v1/config.json"
    result = _config_comparison(
        read(paths["config"]),
        read(prior_path),
        sha(prior_path),
        "/home/ubuntu/cross-family-scale72-20261003/hardest-record-color-src-v1/policy.json",
        sha(paths["candidate_policy"]),
        _private_preparation_hashes(paths)["hardest_color_negatives_sha256"],
        sha(paths["hardest_color_negative_audit"]),
        OBJECTIVE_POLICY,
    )
    require(
        hash_json(read(paths["prepare_audit"]).get("record_order_config_comparison"))
        == hash_json(result),
        "independent normalized config proof differs",
    )
    return result


def _validate_record_order_alignment_history(
    paths: dict[str, Path], hashes: dict[str, str]
) -> None:
    evidence = paths["evidence"]
    prior = read(
        evidence / "record-order-evaluation-v2/independent-development-validation.json"
    )
    result = read(evidence / "alignment-identifiability-v1/RESULT.json")
    done = read(evidence / "alignment-identifiability-v1/DONE.json")
    _require_complete_gates(
        prior.get("acceptance_gates"), "record-order history requires all79 gates"
    )
    require(
        hashes["record_order_audit_sha256"]
        == "1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88"
        and hashes["record_order_config_sha256"]
        == "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5"
        and prior.get("protocol_valid") is True
        and prior.get("scientific_acceptance_passed") is False
        and prior.get("cases") == 256
        and prior.get("raw_rows") == 3840
        and prior.get("selected_adaptation_step") == 96
        and prior.get("candidate_train_done_sha256")
        == hashes["record_order_train_done_sha256"]
        and hashes["record_order_schedule_sha256"]
        == hashes["neighbor_margin_schedule_sha256"]
        and all(
            prior.get(k) == hashes[k]
            for k in (
                "record_order_augmentations_sha256",
                "record_order_augmentation_audit_sha256",
            )
        )
        and hashes["alignment_identifiability_result_sha256"]
        == "97c2d22d1da8d0b40ac7b974ab5e25ecca18a9cf8c4a2c445a361a60fc5025ec"
        and hashes["alignment_identifiability_done_sha256"]
        == "b71f290c62260421e837e573f17201b12da4c773b660efc0ce0368c4afb694bf"
        and done.get("result_sha256")
        == hashes["alignment_identifiability_result_sha256"]
        and all(
            record.get("validation_passed") is True and record.get("cpu_only") is True
            for record in (result, done)
        )
        and result.get("prefix_counts") == {"train": 512, "development": 64}
        and result.get("query_counts") == {"train": 4096, "development": 512}
        and all(
            result.get(k) is False
            for k in (
                "cuda_initialized",
                "model_parameters_loaded",
                "checkpoint_payloads_loaded",
                "final_data_bytes_read",
                "private_payloads_emitted",
            )
        ),
        "completed record-order/alignment history differs",
    )


def _validate_candidate_preparation(paths: dict[str, Path]) -> None:
    """Validate immutable schedule reuse and independent neighbor-negative preparation."""
    _validate_augmentation_preparation(paths)
    config, prepared = (read(paths["config"]), read(paths["prepare"]))
    preparation_audit = read(paths["prepare_audit"])
    policy, parent_audit = (
        read(paths["candidate_policy"]),
        read(paths["parent_audit"]),
    )
    predecessor_done = read(paths["predecessor_candidate"] / "prepare/DONE.json")
    predecessor_schedule_sha = predecessor_done["schedule_sha256"]
    objective_policy = OBJECTIVE_POLICY
    completed_evidence = _validate_completed_evidence(paths)
    require(
        sha(paths["config"]) == CONFIG_SHA256
        and sha(paths["candidate_policy"]) == POLICY_SHA256
        and (sha(HERE / "train_hardest_record_color_v1.py") == TRAINER_SHA256)
        and (sha(HERE / "hardest_record_color_objective_v1.py") == OBJECTIVE_SHA256),
        "frozen record-order source/config differs",
    )
    require(
        config.get("schema_version") == "scale72-hardest-record-color/v1"
        and config.get("candidate") == CANDIDATE
        and (config.get("parent_campaign") == PARENT)
        and (config.get("policy_sha256") == sha(paths["candidate_policy"]))
        and (config.get("checkpoint_steps") == list(STEPS))
        and (config.get("lr") == 3.75e-06)
        and (
            config.get("optimizer_policy")
            == {
                "name": "AdamW",
                "lr": 3.75e-06,
                "eps": 1e-06,
                "weight_decay": 0.001,
                "foreach": False,
            }
        )
        and (config.get("objective_policy") == objective_policy)
        and (config.get("adaptive_candidate") is True)
        and (config.get("causal_length_claim") is False),
        "record-order preparation config differs",
    )
    predecessor_artifacts = {
        "lower_lr_audit_sha256": paths["predecessor_audit"],
        "lower_lr_selection_sha256": paths["predecessor_evaluation"]
        / "development/selection.json",
        "lower_lr_rows_sha256": paths["predecessor_evaluation"]
        / "development/paired-rows.jsonl",
        "lower_lr_train_done_sha256": paths["predecessor_candidate"]
        / "train/DONE.json",
        "lower_lr_prepare_done_sha256": paths["predecessor_candidate"]
        / "prepare/DONE.json",
    }
    require(
        policy.get("schema_version") == "scale72-hardest-record-color-policy/v1"
        and policy.get("candidate") == CANDIDATE
        and (policy.get("parent_audit_sha256") == sha(paths["parent_audit"]))
        and (policy.get("parent_adoption_sha256") == sha(paths["adoption"]))
        and (policy.get("parent_adoption_proof_sha256") == sha(paths["adoption_proof"]))
        and (
            policy.get("parent_selection_sha256")
            == sha(paths["parent"] / "development/selection.json")
        )
        and (policy.get("parent_config_sha256") == sha(paths["parent"] / "config.json"))
        and (policy.get("objective") == objective_policy)
        and (
            policy.get("objective_script_sha256")
            == sha(HERE / "hardest_record_color_objective_v1.py")
        )
        and (
            policy.get("candidate_script_sha256")
            == sha(HERE / "train_hardest_record_color_v1.py")
        )
        and (
            policy.get("plan_sha256")
            == sha(HERE / "dev-next-iteration-analysis-v13.md")
        )
        and (
            policy.get("rationale_sha256")
            == sha(HERE / "dev-next-iteration-analysis-v13.md")
        )
        and all(
            (
                policy.get(name) == sha(path)
                for name, path in predecessor_artifacts.items()
            )
        )
        and (
            policy.get("parent_length_adaptation_audit_sha256")
            == sha(paths["evaluator_predecessor_audit"])
        )
        and (
            policy.get("parent_length_adaptation_schedule_sha256")
            == predecessor_schedule_sha
        )
        and (policy.get("lower_lr_schedule_sha256") == predecessor_schedule_sha)
        and (parent_audit.get("protocol_valid") is True)
        and (parent_audit.get("scientific_acceptance_passed") is False),
        "record-order policy/lineage differs",
    )
    _expected_config_comparison(paths)
    require(
        config.get("lower_lr_schedule_sha256") == predecessor_schedule_sha
        and prepared.get("lower_lr_schedule_sha256") == predecessor_schedule_sha
        and config.get("neighbor_margin_schedule_sha256") == predecessor_schedule_sha
        and prepared.get("neighbor_margin_schedule_sha256") == predecessor_schedule_sha
        and prepared.get("schedule_sha256") == predecessor_schedule_sha,
        "hardest-color predecessor schedule differs",
    )
    negatives_sha = _private_preparation_hashes(paths)["hardest_color_negatives_sha256"]
    negative_audit = paths["hardest_color_negative_audit"]
    require(
        prepared.get("schema_version") == "scale72-hardest-record-color/v1"
        and prepared.get("cpu_only") is True
        and (prepared.get("cuda_initialized") is False)
        and (prepared.get("config_sha256") == sha(paths["config"]))
        and (prepared.get("policy_sha256") == sha(paths["candidate_policy"]))
        and (prepared.get("schedule_rows") == prepared.get("unique_base_ids") == 128)
        and (
            prepared.get("assigned_length_counts")
            == {str(length): 32 for length in LENGTHS}
        )
        and (prepared.get("hardest_color_negatives_sha256") == negatives_sha)
        and (
            prepared.get("hardest_color_negative_audit_sha256") == sha(negative_audit)
        ),
        "record-order preparation receipt differs",
    )
    negative = read(negative_audit)
    _validate_negative_summary(negative, negatives_sha256=negatives_sha)
    require(
        preparation_audit.get("schema_version")
        == "scale72-hardest-record-color-preparation-audit/v1"
        and preparation_audit.get("validation_passed") is True
        and (preparation_audit.get("cpu_only") is True)
        and (preparation_audit.get("cuda_initialized") is False)
        and (preparation_audit.get("source_version") == "hardest-record-color-src-v1")
        and (
            preparation_audit.get("script_sha256")
            == sha(HERE / "audit_hardest_record_color_preparation_v1.py")
        )
        and (preparation_audit.get("trainer_sha256") == TRAINER_SHA256)
        and (preparation_audit.get("objective_sha256") == OBJECTIVE_SHA256)
        and (preparation_audit.get("policy_sha256") == POLICY_SHA256)
        and (
            preparation_audit.get("completed_predecessor_evidence_sha256")
            == completed_evidence
        )
        and (
            preparation_audit.get("production_source_sha256")
            == policy["production_source_sha256"]
        )
        and (
            preparation_audit.get("production_manifest_sha256")
            == PRODUCTION_MANIFEST_SHA256
        )
        and (preparation_audit.get("plan_sha256") == policy["plan_sha256"])
        and (preparation_audit.get("rationale_sha256") == policy["rationale_sha256"])
        and (
            preparation_audit.get("predecessor_rejection_sha256")
            == {field: sha(path) for field, path in predecessor_artifacts.items()}
        )
        and (
            preparation_audit.get("predecessor_schedule_sha256")
            == predecessor_schedule_sha
        )
        and (preparation_audit.get("unique_factual_identities") == 256)
        and (preparation_audit.get("total_questions") == 4096)
        and (preparation_audit.get("candidate") == CANDIDATE)
        and (preparation_audit.get("prepare_done_sha256") == sha(paths["prepare"]))
        and (preparation_audit.get("config_sha256") == sha(paths["config"]))
        and (preparation_audit.get("schedule_sha256") == predecessor_schedule_sha)
        and (preparation_audit.get("hardest_color_negatives_sha256") == negatives_sha)
        and (
            preparation_audit.get("hardest_color_negative_audit_sha256")
            == sha(negative_audit)
        )
        and (
            preparation_audit.get("negative_records_sha256")
            == negative.get("negative_records_sha256")
        )
        and (preparation_audit.get("total_contexts") == 512)
        and (
            preparation_audit.get("eligible_questions")
            == negative.get("eligible_questions")
        )
        and (
            preparation_audit.get("minimum_eligible_per_context")
            == negative.get("min_eligible_per_context")
        )
        and (
            preparation_audit.get("maximum_eligible_per_context")
            == negative.get("max_eligible_per_context")
        )
        and (preparation_audit.get("contexts_without_eligible_questions") == 0)
        and (preparation_audit.get("distinct_string_token_collisions") == 0)
        and all(
            preparation_audit.get(k) == negative.get(k)
            for k in ("total_negatives", "min_negatives", "max_negatives")
        ),
        "record-order independent preparation audit differs",
    )


def _validate_training(paths: dict[str, Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_candidate_preparation(paths)
    _training_receipt_hashes(paths)
    config, prepared, done = (
        read(paths["config"]),
        read(paths["prepare"]),
        read(paths["train"]),
    )
    preparation_audit, coverage = (
        read(paths["prepare_audit"]),
        read(paths["coverage"]),
    )
    proof = read(paths["proof"])
    parent_audit, policy = (
        read(paths["parent_audit"]),
        read(paths["candidate_policy"]),
    )
    require(
        config.get("schema_version") == "scale72-hardest-record-color/v1"
        and config.get("candidate") == CANDIDATE
        and (config.get("parent_campaign") == PARENT)
        and (config.get("adaptive_candidate") is True)
        and (config.get("causal_length_claim") is False)
        and (config.get("checkpoint_steps") == list(STEPS))
        and (config.get("lr") == 3.75e-06)
        and (config.get("development_or_final_evaluated") is False),
        "length-adaptation config differs",
    )
    require(
        config.get("policy_sha256") == sha(paths["candidate_policy"])
        and policy.get("schema_version") == "scale72-hardest-record-color-policy/v1"
        and (policy.get("candidate") == CANDIDATE)
        and (policy.get("parent_campaign") == PARENT)
        and (
            policy.get("selected_checkpoint_sha256")
            == config.get("parent_checkpoint_sha256")
        )
        and (policy.get("checkpoint_steps") == list(STEPS)),
        "candidate policy binding differs",
    )
    require(
        parent_audit.get("protocol_valid") is True
        and parent_audit.get("scientific_acceptance_passed") is False
        and (parent_audit.get("verdict") == "REJECTED.json")
        and (policy.get("parent_audit_sha256") == sha(paths["parent_audit"])),
        "rejected parent audit binding differs",
    )
    require(
        policy.get("parent_adoption_sha256") == sha(paths["adoption"])
        and policy.get("parent_adoption_proof_sha256") == sha(paths["adoption_proof"])
        and (
            policy.get("parent_selection_sha256")
            == sha(paths["parent"] / "development/selection.json")
        )
        and (
            policy.get("parent_config_sha256") == sha(paths["parent"] / "config.json")
        ),
        "parent lineage binding differs",
    )
    require(
        preparation_audit.get("schema_version")
        == "scale72-hardest-record-color-preparation-audit/v1"
        and preparation_audit.get("candidate") == CANDIDATE
        and (preparation_audit.get("validation_passed") is True)
        and (preparation_audit.get("cpu_only") is True)
        and (preparation_audit.get("cuda_initialized") is False)
        and (preparation_audit.get("schedule_rows") == 128)
        and (preparation_audit.get("unique_base_ids") == 128)
        and (
            preparation_audit.get("length_counts")
            == {str(length): 32 for length in LENGTHS}
        )
        and (preparation_audit.get("prepare_done_sha256") == sha(paths["prepare"]))
        and (preparation_audit.get("config_sha256") == sha(paths["config"]))
        and (preparation_audit.get("questions_per_update") == 32)
        and (preparation_audit.get("supervised_tokens_per_update") == 64)
        and (preparation_audit.get("total_supervised_tokens") == 8192)
        and (preparation_audit.get("development_or_final_text_used") is False)
        and (preparation_audit.get("captures_or_tensors_written") is False),
        "independent candidate preparation audit differs",
    )
    require(
        prepared.get("cpu_only") is True
        and prepared.get("cuda_initialized") is False
        and (prepared.get("schedule_rows") == 128)
        and (prepared.get("unique_base_ids") == 128)
        and (
            prepared.get("assigned_length_counts")
            == {str(length): 32 for length in LENGTHS}
        )
        and (prepared.get("questions_per_update") == 32)
        and (prepared.get("supervised_tokens_per_update") == 64)
        and (prepared.get("total_supervised_tokens") == 8192)
        and (prepared.get("config_sha256") == sha(paths["config"]))
        and (
            prepared.get("schedule_sha256") == preparation_audit.get("schedule_sha256")
        )
        and (
            prepared.get("base_to_length_assignment_sha256")
            == preparation_audit.get("base_to_length_assignment_sha256")
        )
        and (
            prepared.get("update_order_sha256")
            == preparation_audit.get("update_order_sha256")
        )
        and (prepared.get("development_or_final_text_used") is False)
        and (prepared.get("captures_persisted") is False),
        "candidate preparation evidence differs",
    )
    require(
        len(coverage) == 128
        and [row.get("step") for row in coverage] == list(range(1, 129))
        and (len({row.get("base_id_sha256") for row in coverage}) == 128)
        and (
            Counter((row.get("assigned_length") for row in coverage))
            == Counter({length: 32 for length in LENGTHS})
        )
        and all(
            (
                row.get("contexts") == 4
                and row.get("questions") == 32
                and (row.get("supervised_tokens") == 64)
                for row in coverage
            )
        ),
        "candidate training coverage differs",
    )
    events = jsonl(paths["events"])
    require(
        len(events) == 128
        and [row.get("step") for row in events] == list(range(1, 129))
        and all(
            (
                _is_sha256(row.get("case_id_sha256"))
                and row["case_id_sha256"]
                and (row.get("base_id_sha256") == coverage[index].get("base_id_sha256"))
                and (
                    row.get("assigned_length") == coverage[index].get("assigned_length")
                )
                for index, row in enumerate(events)
            )
        ),
        "record-order training event order differs",
    )
    require(
        sum((row.get("metrics", {}).get("eligible_questions", 0) for row in events))
        == read(paths["hardest_color_negative_audit"])["eligible_questions"],
        "training neighbor-pair coverage differs",
    )
    require(
        sum(row.get("metrics", {}).get("total_negatives", 0) for row in events)
        == read(paths["hardest_color_negative_audit"])["total_negatives"],
        "training candidate counts differ",
    )
    require(
        all(
            "base_id" not in row and _is_sha256(row.get("base_id_sha256"))
            for row in coverage
        ),
        "coverage ID privacy differs",
    )
    for row in events:
        _validate_context_geometry(row)
        _validate_objective_metrics(
            row.get("metrics", {}), "record-order event metrics differ"
        )
    expected_checkpoints = {f"step-{step:05d}.pt" for step in STEPS}
    hashes = done.get("checkpoint_sha256")
    require(
        sha(paths["train"]) == TRAIN_DONE_SHA256
        and hashes == CHECKPOINT_SHA256
        and all(
            done.get(k) == config.get(k)
            for k in (
                "hardest_color_negatives_sha256",
                "hardest_color_negative_audit_sha256",
            )
        )
        and done.get("schema_version") == "scale72-hardest-record-color/v1"
        and done.get("updates") == 128
        and (done.get("contexts_per_update") == 4)
        and (done.get("questions_per_update") == 32)
        and (done.get("supervised_tokens_per_update") == 64)
        and (
            done.get("record_order_augmentations_sha256")
            == config["record_order_augmentations_sha256"]
        )
        and (
            done.get("record_order_augmentation_audit_sha256")
            == sha(paths["augmentation_audit"])
        )
        and isinstance(hashes, dict)
        and (set(hashes) == expected_checkpoints)
        and (done.get("events_sha256") == sha(paths["events"]))
        and (done.get("coverage_sha256") == sha(paths["coverage"]))
        and (done.get("state_proof_sha256") == sha(paths["proof"]))
        and (done.get("models_sha256") == sha(paths["models"]))
        and (done.get("training_policy_sha256") == sha(paths["policy"]))
        and (done.get("smoke_done_sha256") == sha(paths["smoke"]))
        and (done.get("fresh_parent_checkpoint_loaded_after_smoke") is True)
        and (done.get("development_or_final_evaluated") is False)
        and (done.get("captures_persisted") is False),
        "candidate training DONE differs",
    )
    reports = proof.get("reports")
    require(
        proof.get("schema_version") == "scale72-hardest-record-color/v1"
        and proof.get("checkpoint_steps") == list(STEPS)
        and (proof.get("all_floating_state_finite") is True)
        and (proof.get("frozen_state_bit_identical_all_checkpoints") is True)
        and (proof.get("cross_run_bit_identity_required") is False)
        and isinstance(reports, list)
        and ([row.get("step") for row in reports] == list(STEPS))
        and all(
            (
                row.get("all_floating_state_finite") is True
                and row.get("frozen_state_bit_identical") is True
                for row in reports
            )
        ),
        "candidate state proof differs",
    )
    smoke, smoke_result = (read(paths["smoke"]), read(paths["smoke_result"]))
    placement = smoke_result.get("placement", {})
    device_map = placement.get("hf_device_map", {})
    expected_layers = [1] * 27 + [2] * 27 + [3] * 26
    metrics = smoke_result.get("metrics", {})
    require(
        smoke.get("hard_gate_passed") is True
        and smoke.get("result_sha256") == sha(paths["smoke_result"])
        and (smoke_result.get("hard_gate_passed") is True)
        and (smoke_result.get("state_reused_by_train") is False)
        and (
            smoke_result.get("state_before", {}).get("all_floating_state_finite")
            is True
        )
        and (
            smoke_result.get("state_after", {}).get("all_floating_state_finite") is True
        )
        and (
            smoke_result.get("state_after", {}).get("frozen_state_bit_identical")
            is True
        )
        and (smoke_result.get("residual_state_changed") is True)
        and (
            [device_map.get(f"model.layers.{index}") for index in range(80)]
            == expected_layers
        )
        and (device_map.get("model.embed_tokens") == 1)
        and (device_map.get("model.norm") == device_map.get("lm_head") == 3),
        "candidate smoke hard gate differs",
    )
    _validate_objective_metrics(metrics, "candidate smoke objective metrics differ")
    _validate_context_geometry(smoke_result, smoke=True)
    return (config, done)


def _validate_sources(paths: dict[str, Path]) -> None:
    _require_resolved_pins()
    evaluation_manifest = (
        paths["evidence"]
        / "hardest-record-color-evaluation-src-v1/deployment-manifest.json"
    )
    if not evaluation_manifest.is_file():
        evaluation_manifest = (
            HERE / "deployment-manifest-hardest-record-color-evaluation-v1.json"
        )
    training_manifest = (
        paths["evidence"] / "hardest-record-color-src-v1/deployment-manifest.json"
    )
    require(
        sha(evaluation_manifest) == EVALUATION_MANIFEST_SHA256
        and sha(training_manifest) == TRAINING_MANIFEST_SHA256
        and (sha(HERE / "deployment-manifest-v10.json") == PRODUCTION_MANIFEST_SHA256)
        and (sha(HERE / "evaluate_hardest_record_color_v1.py") == EVALUATOR_SHA256),
        "frozen record-order deployment manifests differ",
    )
    evaluation_files = read(evaluation_manifest).get("files", {})
    require(
        read(evaluation_manifest).get("version")
        == "hardest-record-color-evaluation-src-v1"
        and set(evaluation_files)
        == {
            "evaluate_hardest_record_color_v1.py",
            "supervise_hardest_record_color_evaluation_v1.py",
        }
        and all(
            (
                sha(HERE / name) == expected
                for name, expected in evaluation_files.items()
            )
        ),
        "frozen record-order evaluation sources differ",
    )
    training_files = read(training_manifest).get("files", {})
    require(
        read(training_manifest).get("version") == "hardest-record-color-src-v1"
        and training_files.get("train_hardest_record_color_v1.py") == TRAINER_SHA256
        and (
            training_files.get("hardest_record_color_objective_v1.py")
            == OBJECTIVE_SHA256
        )
        and (training_files.get("policy.json") == POLICY_SHA256),
        "frozen record-order training sources differ",
    )


def _validate_selection(
    paths: dict[str, Path], train_done: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, str]]:
    selection = read(paths["selection"])
    candidates = selection.get("candidates")
    require(
        selection.get("rule")
        == "highest development exact-answer accuracy, then lower first-token NLL, then earliest step"
        and isinstance(candidates, list)
        and (len(candidates) == len(STEPS)),
        "selection rule or candidate count differs",
    )
    artifacts: dict[str, str] = {}
    valid: list[dict[str, Any]] = []
    parent_rows = jsonl(paths["parent"] / "development/selection-step-00000.jsonl")
    frozen = {
        row["case"]: tuple(
            (
                row[field]
                for field in (
                    "bucket",
                    "gold",
                    "counterfactual_gold",
                    "source_tokens",
                    "target_prefix_tokens",
                    "suffix_tokens",
                )
            )
        )
        for row in parent_rows
    }
    require(
        len(parent_rows) == len(frozen) == 512, "frozen short-context selection differs"
    )
    for expected_step, candidate in zip(STEPS, candidates, strict=True):
        require(
            candidate.get("step") == expected_step, "selection candidate order differs"
        )
        stem = f"selection-step-{expected_step:05d}"
        rows_path = paths["evaluation"] / "development" / f"{stem}.jsonl"
        summary_path = paths["evaluation"] / "development" / f"{stem}.summary.json"
        rows, summary = (jsonl(rows_path), read(summary_path))
        require(
            len(rows) == 512 and all((row.get("arm") == "mapped" for row in rows)),
            f"selection raw rows differ: {stem}",
        )
        correct: list[bool] = []
        nll: list[float] = []
        ids: set[str] = set()
        for row in rows:
            expected_correct = bool(row.get("terminated")) and contract.normalized(
                row.get("answer", "")
            ) == contract.normalized(row.get("gold", ""))
            require(
                row.get("correct") is expected_correct,
                f"selection correctness differs: {stem}",
            )
            require(
                _finite_number(row.get("gold_first_token_nll"))
                and float(row["gold_first_token_nll"]) >= 0,
                f"selection NLL differs: {stem}",
            )
            case_id = row.get("case")
            if not isinstance(case_id, str) or case_id in ids:
                raise ValueError(f"selection row IDs differ: {stem}")
            require(
                case_id in frozen
                and tuple(
                    (
                        row.get(field)
                        for field in (
                            "bucket",
                            "gold",
                            "counterfactual_gold",
                            "source_tokens",
                            "target_prefix_tokens",
                            "suffix_tokens",
                        )
                    )
                )
                == frozen[case_id],
                f"selection frozen question geometry differs: {stem}",
            )
            ids.add(case_id)
            correct.append(expected_correct)
            nll.append(float(row["gold_first_token_nll"]))
        require(ids == set(frozen), f"selection frozen question IDs differ: {stem}")
        accuracy, mean_nll = (sum(correct) / 512, sum(nll) / 512)
        expected_hash = train_done["checkpoint_sha256"][f"step-{expected_step:05d}.pt"]
        require(
            candidate.get("checkpoint_sha256") == expected_hash
            and str(candidate.get("checkpoint", "")).endswith(
                f"step-{expected_step:05d}.pt"
            )
            and (
                candidate.get("validation_errors")
                == summary.get("validation_errors")
                == []
            ),
            f"selection checkpoint/validation differs: {stem}",
        )
        require(
            math.isclose(
                float(candidate.get("accuracy", math.nan)), accuracy, abs_tol=1e-12
            )
            and math.isclose(
                float(candidate.get("mean_gold_first_token_nll", math.nan)),
                mean_nll,
                abs_tol=1e-12,
            ),
            f"selection metrics differ: {stem}",
        )
        arm = summary.get("arms", {}).get("mapped", {})
        require(
            arm.get("count") == 512
            and arm.get("correct") == sum(correct)
            and math.isclose(
                float(arm.get("accuracy", math.nan)), accuracy, abs_tol=1e-12
            )
            and math.isclose(
                float(arm.get("mean_gold_first_token_nll", math.nan)),
                mean_nll,
                abs_tol=1e-12,
            ),
            f"selection summary differs: {stem}",
        )
        require(
            summary.get("by_arm", {}).get("mapped") == arm,
            f"selection by-arm summary differs: {stem}",
        )
        artifacts[rows_path.name], artifacts[summary_path.name] = (
            sha(rows_path),
            sha(summary_path),
        )
        valid.append(candidate)
    expected = max(
        valid,
        key=lambda item: (
            float(item["accuracy"]),
            -float(item["mean_gold_first_token_nll"]),
            -int(item["step"]),
        ),
    )
    for field in (
        "step",
        "checkpoint",
        "checkpoint_sha256",
        "accuracy",
        "mean_gold_first_token_nll",
    ):
        require(
            selection.get(field) == expected.get(field),
            "selected checkpoint violates tie-break rule",
        )
    return (selection, artifacts)


def _validate_cpu_attempts(
    paths: dict[str, Path], products: dict[str, dict[str, Any]]
) -> dict[str, str]:
    source_version = "completed-hardest-record-color-audit-src-v1"
    manifest_path = paths["evidence"] / source_version / "deployment-manifest.json"
    source_files = {
        name: sha(HERE / name)
        for name in (
            "run_completed_hardest_record_color_audits_v1.py",
            "run_completed_hardest_record_color_decode_audit_v1.py",
        )
    }
    manifest = read(manifest_path)
    require(
        manifest.get("version") == source_version
        and manifest.get("files") == source_files
        and (source_files == CPU_SOURCE_SHA256)
        and (sha(manifest_path) == CPU_SOURCE_MANIFEST_SHA256),
        "completed CPU audit source manifest differs",
    )
    source_binding = {
        "source_version": source_version,
        "source_manifest_sha256": sha(manifest_path),
        "audit_source_sha256": source_files,
    }
    audit_dir = paths["evaluation"] / "audits-v1"
    reservations = {}
    for name, schema in (
        ("completed-cpu-audits", "scale72-hardest-record-color-cpu-audit-attempt/v1"),
        (
            "generated-token-decode-audit",
            "scale72-hardest-record-color-decode-audit-attempt/v1",
        ),
    ):
        reservation = audit_dir / f"{name}-RESERVED.json"
        attempt = read(reservation)
        require(
            not (audit_dir / f"{name}-FAILED.json").exists()
            and attempt.get("schema_version") == schema
            and (attempt.get("status") == "reserved")
            and (attempt.get("campaign") == EVALUATION)
            and (attempt.get("cpu_only") is True)
            and (type(attempt.get("pid")) is int)
            and (attempt["pid"] > 0)
            and (type(attempt.get("lock_inode")) is int)
            and (attempt["lock_inode"] > 0)
            and _finite_number(attempt.get("started"))
            and (
                attempt.get("development_supervisor_sha256")
                == sha(paths["development_supervisor"])
            )
            and all(
                (attempt.get(field) == value for field, value in source_binding.items())
            ),
            "completed CPU audit reservation differs",
        )
        reservations[name] = sha(reservation)
    for name, product in products.items():
        reservation = (
            "generated-token-decode-audit"
            if name == "decode_audit"
            else "completed-cpu-audits"
        )
        require(
            all(
                (product.get(field) == value for field, value in source_binding.items())
            )
            and product.get("attempt_reservation_sha256") == reservations[reservation],
            "completed CPU audit source/attempt binding differs",
        )
    final_paths = [paths["evaluation"] / "final"] + [
        paths["evidence"] / f"{EVALUATION}-final{suffix}"
        for suffix in (
            "-supervisor.json",
            "-exit.json",
            "-FAILED.json",
            ".log",
            "-supervisor.log",
            "-launch.json",
            "-launch-reserved.json",
            "-launch-FAILED.json",
        )
    ]
    require(
        not any((path.exists() for path in final_paths)),
        "development audit refuses final artifacts",
    )
    return {"audit_source_manifest": sha(manifest_path), **reservations}


def _validate_terminal_selection_products(
    paths: dict[str, Path], artifacts: dict[str, str], accepted: bool
) -> None:
    expected = {
        str(step): {
            "rows": artifacts[f"selection-step-{step:05d}.jsonl"],
            "summary": artifacts[f"selection-step-{step:05d}.summary.json"],
        }
        for step in STEPS
    }
    field = "development_acceptance" if accepted else "development_rejection"
    terminal = read(paths["development_supervisor"]).get(field, {})
    require(
        terminal.get("selection_products_sha256") == expected,
        "terminal supervisor selection products differ",
    )


def _validate_teacher_forcing_audit(tokenizer: dict[str, Any]) -> None:
    manifest_path = HERE / "deployment-manifest-v10.json"
    require(
        sha(manifest_path) == PRODUCTION_MANIFEST_SHA256
        and tokenizer.get("wrong_answer_suffix_boundary_checked") is True
        and (tokenizer.get("production_teacher_forcing_supervision_checked") is True)
        and (
            type(tokenizer.get("production_teacher_forcing_answer_eos_pairs_checked"))
            is int
        )
        and (tokenizer["production_teacher_forcing_answer_eos_pairs_checked"] == 512)
        and (
            tokenizer.get("production_teacher_forcing_packer_sha256")
            == read(manifest_path)["files"][
                "research/router/research/real_kv_transfer/cross_family_training.py"
            ]
        ),
        "tokenizer production teacher-forcing audit differs",
    )


def _validate_selector_decode_provenance(
    products: dict[str, Any], artifacts: dict[str, str]
) -> None:
    expected = {
        str(step): {
            "rows": artifacts[f"selection-step-{step:05d}.jsonl"],
            "summary": artifacts[f"selection-step-{step:05d}.summary.json"],
        }
        for step in STEPS
    }
    require(
        products.get("terminal_selection_products_sha256") == expected
        and products.get("selector_provenance_caveat") == SELECTOR_PROVENANCE_CAVEAT,
        "selector decode terminal provenance differs",
    )


def _expected_augmentation_validation(paths: dict[str, Path]) -> dict[str, Any]:
    """Expected original-host proof; private schedule and arrays are never opened here."""
    private = _private_preparation_hashes(paths)
    aggregate = read(paths["augmentation_audit"])
    negative = read(paths["hardest_color_negative_audit"])
    prepared = read(paths["prepare"])
    return {
        "schema_version": "scale72-hardest-record-color-preparation-rehash/v1",
        "record_order_config_comparison": _expected_config_comparison(paths),
        "prior_schedule_and_augmentation_byte_identity": True,
        "hashed_smoke_identities_checked": True,
        "smoke_identity_sha256": hash_json(
            {
                k: read(paths["smoke_result"])[k]
                for k in (
                    "base_id_sha256",
                    "case_id_sha256",
                    "counterfactual_case_id_sha256",
                    "context_id_sha256",
                )
            }
        ),
        "hashed_training_identities_checked": True,
        "training_identity_rows": 128,
        "training_identities_sha256": hash_json(
            [
                {
                    k: row[k]
                    for k in (
                        "step",
                        "base_id_sha256",
                        "case_id_sha256",
                        "counterfactual_case_id_sha256",
                        "context_id_sha256",
                    )
                }
                for row in jsonl(paths["events"])
            ]
        ),
        "private_training_ids_emitted": False,
        "eligible_questions": 4096,
        "total_negatives": negative["total_negatives"],
        "min_negatives": negative["min_negatives"],
        "max_negatives": negative["max_negatives"],
        "validation_passed": True,
        "cpu_only": True,
        "private_arrays_rehashed_on_original_host": True,
        "private_arrays_transferred": False,
        "private_arrays_emitted": False,
        "final_data_bytes_read": False,
        **private,
        "record_order_augmentation_audit_sha256": sha(paths["augmentation_audit"]),
        "hardest_color_negative_audit_sha256": sha(
            paths["hardest_color_negative_audit"]
        ),
        "schedule_sha256": prepared["schedule_sha256"],
        "augmentation_policy_sha256": hash_json(AUGMENTATION_POLICY),
        "config_sha256": sha(paths["config"]),
        "prepare_done_sha256": sha(paths["prepare"]),
        "preparation_audit_sha256": sha(paths["prepare_audit"]),
        "updates": 128,
        "total_contexts": 512,
        "questions": 4096,
        "supervised_tokens": 8192,
        "unique_base_ids": 128,
        "unique_factual_identities": 256,
        "context_order": AUGMENTATION_POLICY["context_order"],
        "permutations_checked": 128,
        "fixed_positions": 0,
        "preserved_directed_adjacencies": 0,
        "augmentation_records_sha256": aggregate["augmentation_records_sha256"],
        "negative_records_sha256": negative["negative_records_sha256"],
    }


def _validate_augmentation_rehash(
    paths: dict[str, Path], products: list[dict[str, Any]]
) -> None:
    expected = _expected_augmentation_validation(paths)
    require(len(products) == 4, "four completed CPU augmentation proofs are required")
    for product in products:
        proof = product.get("record_order_augmentation_validation")
        require(
            isinstance(proof, dict)
            and set(proof) == set(expected)
            and hash_json(proof) == hash_json(expected)
            and all(
                (
                    proof.get(key) == value and type(proof.get(key)) is type(value)
                    for key, value in expected.items()
                )
            ),
            "completed CPU private-array augmentation proof differs",
        )


def _validate_cpu_audits(
    paths: dict[str, Path],
    selection: dict[str, Any],
    train_done: dict[str, Any],
    verdict_path: Path,
) -> dict[str, str]:
    tokenizer = read(paths["tokenizer_audit"])
    checkpoint = read(paths["checkpoint_audit"])
    completed = read(paths["completed_audits"])
    decode = read(paths["decode_audit"])
    _validate_augmentation_rehash(paths, [tokenizer, checkpoint, completed, decode])
    attempts = _validate_cpu_attempts(
        paths,
        {
            "tokenizer_audit": tokenizer,
            "checkpoint_audit": checkpoint,
            "completed_audits": completed,
            "decode_audit": decode,
        },
    )
    _validate_teacher_forcing_audit(tokenizer)
    prepare_audit = read(paths["prepare_audit"])
    development_receipt = read(paths["development_supervisor"])
    evaluation_manifest_sha = development_receipt.get(
        "evaluation_source_manifest_sha256"
    )
    require(
        evaluation_manifest_sha == EVALUATION_MANIFEST_SHA256,
        "development receipt evaluation manifest hash differs",
    )
    expected_geometry = {
        "schema_version": "scale72-hardest-record-color-token-geometry-policy/v1",
        "source_version": "completed-hardest-record-color-audit-src-v1",
        "predecessor_tokenizer_audit_sha256": sha(paths["parent_tokenizer_audit"]),
        "stale_metadata_case_count": 256,
        "frozen_paired_case_bytes_changed": False,
        "actual_source_geometry_recomputed": True,
        "actual_paired_raw_geometry_bound": True,
    }
    parent_audit = read(paths["parent_audit"])
    parent_artifacts = parent_audit.get("artifact_sha256", {})
    stale_ids = [case["id"] for case in read(paths["cases"])]
    require(
        tokenizer.get("schema_version")
        == "scale72-hardest-record-color-development-tokenizer-audit/v1"
        and tokenizer.get("campaign") == EVALUATION
        and (tokenizer.get("validation_passed") is True)
        and (tokenizer.get("cpu_only") is True)
        and (tokenizer.get("case_count") == tokenizer.get("questions_checked") == 256)
        and (tokenizer.get("cases_sha256") == sha(paths["cases"]))
        and (
            tokenizer.get("parent_paired_cases_sha256")
            == sha(paths["parent"] / "development/paired-cases.json")
        )
        and (
            tokenizer.get("parent_independent_audit_sha256")
            == sha(paths["parent_audit"])
        )
        and (tokenizer.get("config_sha256") == sha(paths["config"]))
        and (tokenizer.get("stale_case_source_metadata_count") == 256)
        and (
            tokenizer.get("stale_case_source_metadata_ids_sha256")
            == hash_json(stale_ids)
        )
        and (
            tokenizer.get("parent_post_timing_tokenizer_audit_sha256")
            == sha(paths["parent_tokenizer_audit"])
        )
        and (
            parent_artifacts.get("tokenizer_audit")
            == parent_artifacts.get("post_timing_tokenizer_audit")
            == sha(paths["parent_tokenizer_audit"])
        )
        and (tokenizer.get("paired_rows_sha256") == sha(paths["rows"]))
        and (tokenizer.get("paired_rows_checked") == 3840)
        and (tokenizer.get("source_context_rows_checked") == 2304)
        and (tokenizer.get("zero_source_rows_checked") == 1536)
        and (tokenizer.get("actual_raw_source_target_suffix_geometry_verified") is True)
        and (tokenizer.get("arm_specific_cache_geometry_verified") is True)
        and (tokenizer.get("inherited_token_geometry_policy") == expected_geometry)
        and (
            tokenizer.get("hardest_record_color_training_preparation") == prepare_audit
        ),
        "development tokenizer audit differs",
    )
    public = read(paths["evidence"] / "public-model-manifest.json")
    target_files = {row["file"]: row["sha256"] for row in public["target"]["files"]}
    token_models = tokenizer.get("models", {})
    for role in ("source", "target"):
        published = {row["file"]: row["sha256"] for row in public[role]["files"]}
        recorded = token_models.get(role, {})
        files = recorded.get("files_sha256", {})
        require(
            recorded.get("path") == public[role]["path"]
            and {"config.json", "tokenizer.json", "tokenizer_config.json"} <= set(files)
            and all((published.get(name) == digest for name, digest in files.items())),
            f"tokenizer audit public-model binding differs: {role}",
        )
    adoption = read(paths["adoption"])
    expected_frozen_data = {
        "data/dev.json": sha(paths["parent"] / "data/dev.json"),
        "data/warmup.json": sha(paths["parent"] / "data/warmup.json"),
        "data/final.json": adoption.get("inherited_artifacts", {}).get(
            "data/final.json"
        ),
    }
    excluded_path = HERE / "historical-excluded-identities.json"
    require(
        tokenizer.get("supervised_eos_generation_config_sha256")
        == target_files.get("generation_config.json")
        and type(tokenizer.get("supervised_eos_id")) is int
        and (tokenizer.get("answer_and_eos_supervision_checked") is True)
        and (tokenizer.get("final_data_bytes_read") is False)
        and (tokenizer.get("frozen_evaluation_data_sha256") == expected_frozen_data)
        and (tokenizer.get("excluded_identities_sha256") == sha(excluded_path))
        and (tokenizer.get("historical_exclusions") == len(read(excluded_path)))
        and (tokenizer.get("adoption_sha256") == sha(paths["adoption"]))
        and (
            tokenizer.get("preparation_token_audit_sha256")
            == sha(paths["parent_prepare_tokenizer_audit"])
        )
        and (
            tokenizer.get("public_model_manifest_sha256")
            == sha(paths["evidence"] / "public-model-manifest.json")
        )
        and (
            tokenizer.get("staging_done_sha256")
            == sha(paths["evidence"] / "staging-DONE.json")
        )
        and (tokenizer.get("dataset_text_or_token_arrays_emitted") is False),
        "tokenizer EOS/final-data audit differs",
    )
    expected_provenance = _expected_training_provenance(paths)
    expected_completed_training = development_receipt.get("verified_training")
    require(
        isinstance(expected_completed_training, dict),
        "development receipt lacks verified training",
    )
    evaluator_validation = checkpoint.get("evaluator_training_validation", {})
    expected_supervisor = {
        "evaluation_source_manifest_sha256": evaluation_manifest_sha,
        "training_source_manifest_sha256": TRAINING_MANIFEST_SHA256,
        "production_source_manifest_sha256": PRODUCTION_MANIFEST_SHA256,
        "evaluator_sha256": EVALUATOR_SHA256,
        "verified_training_sha256": hash_json(expected_completed_training),
        "development_supervisor_sha256": sha(paths["development_supervisor"]),
        "training_preparation_sha256": hash_json(prepare_audit),
    }
    checkpoint_rows = checkpoint.get("checkpoints")
    require(
        checkpoint.get("schema_version")
        == "scale72-hardest-record-color-checkpoint-hash-validation/v1"
        and checkpoint.get("campaign") == EVALUATION
        and (checkpoint.get("validation_passed") is True)
        and (checkpoint.get("cpu_only") is True)
        and (checkpoint.get("checkpoint_payloads_rehashed_on_original_host") is True)
        and (checkpoint.get("checkpoint_payloads_transferred") is False)
        and (checkpoint.get("train_done_sha256") == sha(paths["train"]))
        and isinstance(checkpoint_rows, list)
        and (len(checkpoint_rows) == 5)
        and (
            {row.get("file"): row.get("sha256") for row in checkpoint_rows}
            == train_done["checkpoint_sha256"]
        )
        and all(
            (
                type(row.get("bytes")) is int and row["bytes"] > 0
                for row in checkpoint_rows
            )
        )
        and (checkpoint.get("selection", {}).get("step") == selection["step"])
        and (
            checkpoint.get("selection", {}).get("sha256")
            == selection["checkpoint_sha256"]
        )
        and (evaluator_validation.get("candidate") == CANDIDATE)
        and (
            evaluator_validation.get("finite_frozen_checkpoint_state_verified") is True
        )
        and (evaluator_validation.get("config_sha256") == sha(paths["config"]))
        and (
            evaluator_validation.get("checkpoint_sha256")
            == train_done["checkpoint_sha256"]
        )
        and (evaluator_validation.get("returned_provenance") == expected_provenance)
        and (evaluator_validation.get("training_preparation") == prepare_audit)
        and (
            evaluator_validation.get("completed_training")
            == expected_completed_training
        )
        and (
            evaluator_validation.get("evaluation_source_manifest_sha256")
            == evaluation_manifest_sha
        )
        and (
            evaluator_validation.get("training_source_manifest_sha256")
            == TRAINING_MANIFEST_SHA256
        )
        and (
            evaluator_validation.get("production_source_manifest_sha256")
            == PRODUCTION_MANIFEST_SHA256
        )
        and (evaluator_validation.get("evaluator_sha256") == EVALUATOR_SHA256),
        "original-host checkpoint hash audit differs",
    )
    require(
        checkpoint.get("completed_supervisor_validation") == expected_supervisor,
        "checkpoint audit completed-supervisor binding differs",
    )
    require(
        completed.get("schema_version")
        == "scale72-hardest-record-color-completed-cpu-audits/v1"
        and completed.get("campaign") == EVALUATION
        and (completed.get("validation_passed") is True)
        and (completed.get("cpu_only") is True)
        and (completed.get("final_completed") is False)
        and ("final_supervisor_sha256" in completed)
        and (completed.get("final_supervisor_sha256") is None)
        and (completed.get("final_data_bytes_read") is False)
        and (completed.get("development_done_sha256") == sha(paths["development_done"]))
        and (completed.get("selection_sha256") == sha(paths["selection"]))
        and (completed.get("provenance_sha256") == sha(paths["provenance"]))
        and (
            completed.get("development_supervisor_sha256")
            == sha(paths["development_supervisor"])
        )
        and (completed.get("development_exit_sha256") == sha(paths["development_exit"]))
        and (
            completed.get("supervisor_status_at_start")
            in {
                "development_rejected",
                "development_complete_independent_audit_pending",
            }
        )
        and (completed.get("tokenizer_audit_sha256") == sha(paths["tokenizer_audit"]))
        and (
            completed.get("checkpoint_hash_audit_sha256")
            == sha(paths["checkpoint_audit"])
        )
        and (completed.get("train_done_sha256") == sha(paths["train"]))
        and (completed.get("config_sha256") == sha(paths["config"]))
        and (completed.get("preparation_audit_sha256") == sha(paths["prepare_audit"]))
        and (
            completed.get("hardest_color_negatives_sha256")
            == _private_preparation_hashes(paths)["hardest_color_negatives_sha256"]
        )
        and (
            completed.get("hardest_color_negative_audit_sha256")
            == sha(paths["hardest_color_negative_audit"])
        )
        and (
            completed.get("record_order_augmentations_sha256")
            == _private_preparation_hashes(paths)["record_order_augmentations_sha256"]
        )
        and (
            completed.get("record_order_augmentation_audit_sha256")
            == sha(paths["augmentation_audit"])
        )
        and (
            completed.get("augmentation_policy_sha256")
            == hash_json(AUGMENTATION_POLICY)
        )
        and (
            completed.get("objective_policy_sha256")
            == hash_json(read(paths["config"])["objective_policy"])
        )
        and (completed.get("finite_frozen_checkpoint_state_verified") is True)
        and (
            completed.get("evaluation_source_manifest_sha256")
            == evaluation_manifest_sha
        )
        and (
            completed.get("training_source_manifest_sha256") == TRAINING_MANIFEST_SHA256
        )
        and (
            completed.get("production_source_manifest_sha256")
            == PRODUCTION_MANIFEST_SHA256
        )
        and (completed.get("evaluator_sha256") == EVALUATOR_SHA256)
        and (
            completed.get("evaluator_training_validation_sha256")
            == hash_json(evaluator_validation)
        )
        and (completed.get("evaluator_training_provenance") == expected_provenance)
        and (
            completed.get("hardest_record_color_training_preparation") == prepare_audit
        )
        and (completed.get("completed_supervisor_validation") == expected_supervisor)
        and (
            completed.get("source_version")
            == "completed-hardest-record-color-audit-src-v1"
        )
        and (completed.get("legacy_root_level_audit_outputs_absent") is True)
        and (completed.get("inherited_token_geometry_policy") == expected_geometry)
        and (completed.get("checkpoint_or_tensor_payloads_transferred") is False)
        and (completed.get("frozen_dataset_contents_transferred") is False),
        "completed CPU-audit receipt differs",
    )
    products = decode.get("selection_products", {})
    dev = decode.get("stages", {}).get("development", {})
    expected_products = {
        name: sha(paths["evaluation"] / "development" / name)
        for step in STEPS
        for name in (
            f"selection-step-{step:05d}.jsonl",
            f"selection-step-{step:05d}.summary.json",
        )
    }
    _validate_selector_decode_provenance(products, expected_products)
    selection_sequence = hashlib.sha256()
    for step in STEPS:
        for row in jsonl(
            paths["evaluation"] / "development" / f"selection-step-{step:05d}.jsonl"
        ):
            fields = [
                step,
                row["case"],
                row["generated_ids"],
                row["answer"],
                row["terminated"],
            ]
            selection_sequence.update(
                json.dumps(fields, separators=(",", ":"), ensure_ascii=False).encode()
            )
    terminal_ids = decode.get("terminal_eos_ids")
    decode_geometry = {
        "schema_version": "scale72-hardest-record-color-token-geometry-policy/v1",
        "source_version": "completed-hardest-record-color-audit-src-v1",
        "frozen_evaluation_outputs_changed": False,
    }
    require(
        decode.get("schema_version")
        == "scale72-hardest-record-color-generated-token-decode-audit/v1"
        and decode.get("campaign") == EVALUATION
        and (decode.get("validation_passed") is True)
        and (decode.get("cpu_only") is True)
        and (decode.get("final_completed") is False)
        and ("final_supervisor_sha256" in decode)
        and (decode.get("final_supervisor_sha256") is None)
        and (decode.get("final_data_bytes_read") is False)
        and (decode.get("checkpoint_sha256") == selection["checkpoint_sha256"])
        and (decode.get("eos_caveat") == EOS_CAVEAT)
        and isinstance(terminal_ids, list)
        and (len(terminal_ids) > 0)
        and all((type(item) is int and item >= 0 for item in terminal_ids))
        and (tokenizer.get("supervised_eos_id") in terminal_ids)
        and (
            decode.get("tokenizer", {}).get("public_model_manifest_sha256")
            == sha(paths["evidence"] / "public-model-manifest.json")
        )
        and (
            decode.get("tokenizer", {})
            .get("target_files_sha256", {})
            .get("generation_config.json")
            == target_files.get("generation_config.json")
        )
        and (products.get("checkpoints") == 5)
        and (products.get("rows_per_checkpoint") == 512)
        and (products.get("total_rows") == 2560)
        and (products.get("artifact_sha256") == expected_products)
        and (
            products.get("decoded_row_sequence_sha256")
            == selection_sequence.hexdigest()
        )
        and (products.get("all_answers_redecoded_exactly") is True)
        and (products.get("all_correctness_recomputed") is True)
        and (products.get("no_terminal_eos_ids_retained") is True)
        and (products.get("termination_trace_geometry_valid") is True)
        and (dev.get("rows") == 3840)
        and (dev.get("cases") == 256)
        and (dev.get("rows_per_case") == 15)
        and (dev.get("rows_sha256") == sha(paths["rows"]))
        and (dev.get("cases_sha256") == sha(paths["cases"]))
        and (
            dev.get("decoded_row_sequence_sha256")
            == _decoded_sequence_sha(jsonl(paths["rows"]))
        )
        and (dev.get("all_answers_redecoded_exactly") is True)
        and (dev.get("all_correctness_recomputed") is True)
        and (dev.get("no_terminal_eos_ids_retained") is True)
        and (dev.get("termination_trace_geometry_valid") is True)
        and (decode.get("hardest_record_color_training_preparation") == prepare_audit)
        and (decode.get("inherited_token_geometry_policy") == decode_geometry)
        and (
            decode.get("script_sha256")
            == sha(HERE / "run_completed_hardest_record_color_decode_audit_v1.py")
        )
        and (
            completed.get("script_sha256")
            == sha(HERE / "run_completed_hardest_record_color_audits_v1.py")
        ),
        "generated-token decode audit differs",
    )
    artifacts = decode.get("artifact_sha256", {})
    require(
        artifacts.get("config") == sha(paths["config"])
        and artifacts.get("train_done") == sha(paths["train"])
        and (artifacts.get("selection") == sha(paths["selection"]))
        and (artifacts.get("development_verdict") == sha(verdict_path))
        and (artifacts.get("selected_checkpoint") == selection["checkpoint_sha256"])
        and (artifacts.get("development_rows") == sha(paths["rows"]))
        and (artifacts.get("development_cases") == sha(paths["cases"]))
        and (artifacts.get("development_done") == sha(paths["development_done"]))
        and (
            artifacts.get("development_supervisor")
            == sha(paths["development_supervisor"])
        )
        and (artifacts.get("development_exit") == sha(paths["development_exit"]))
        and (artifacts.get("completed_cpu_audits") == sha(paths["completed_audits"]))
        and (
            artifacts.get("development_tokenizer_audit")
            == sha(paths["tokenizer_audit"])
        )
        and (artifacts.get("checkpoint_hash_audit") == sha(paths["checkpoint_audit"]))
        and (
            artifacts.get("hardest_color_negatives")
            == _private_preparation_hashes(paths)["hardest_color_negatives_sha256"]
        )
        and (
            artifacts.get("hardest_color_negative_audit")
            == sha(paths["hardest_color_negative_audit"])
        )
        and (
            artifacts.get("record_order_augmentations")
            == _private_preparation_hashes(paths)["record_order_augmentations_sha256"]
        )
        and (
            artifacts.get("record_order_augmentation_audit")
            == sha(paths["augmentation_audit"])
        ),
        "decode audit artifact binding differs",
    )
    return {
        name: sha(paths[name])
        for name in (
            "tokenizer_audit",
            "checkpoint_audit",
            "completed_audits",
            "decode_audit",
        )
    } | attempts


def _validate_evaluation_provenance(
    paths: dict[str, Path],
    selection: dict[str, Any],
    train_done: dict[str, Any],
    accepted: bool,
) -> None:
    provenance = read(paths["provenance"])
    placement = provenance.get("placement", {})
    mapping = placement.get("hf_device_map", {})
    expected_layers = [1] * 27 + [2] * 27 + [3] * 26
    measurement = provenance.get("measurement_policy", {})
    numerical = provenance.get("numerical_policy", {})
    require(
        provenance.get("schema_version") == "scale72-length-adaptation-evaluation/v1"
        and provenance.get("selected_checkpoint_sha256")
        == selection["checkpoint_sha256"]
        and (
            provenance.get("parent_paired_cases_sha256")
            == sha(paths["parent"] / "development/paired-cases.json")
        )
        and (provenance.get("development_or_final_data_used_for_training") is False)
        and (
            [mapping.get(f"model.layers.{index}") for index in range(80)]
            == expected_layers
        )
        and (mapping.get("model.embed_tokens") == 1)
        and (mapping.get("model.norm") == mapping.get("lm_head") == 3)
        and (placement.get("source_input_device") == "cuda:0")
        and (placement.get("mapper_devices") == ["cuda:0"])
        and (
            measurement
            == {
                "fresh_source_prefill": True,
                "cold_metadata": True,
                "native_receiver_h100s": 3,
                "transfer_total_h100s": 4,
                "latency_endpoint": "first-logit",
            }
        )
        and (numerical.get("torch_num_threads") == 8)
        and (numerical.get("float32_matmul_precision") == "highest")
        and (numerical.get("cuda_matmul_allow_tf32") is False)
        and (numerical.get("cuda_visible_devices") == "0,1,2,3"),
        "evaluation placement/measurement provenance differs",
    )
    public = read(paths["evidence"] / "public-model-manifest.json")
    staging = read(paths["evidence"] / "staging-DONE.json")
    config = read(paths["config"])
    require(
        staging.get("models") == public
        and public.get("source", {}).get("path") == config.get("source")
        and (public.get("target", {}).get("path") == config.get("target"))
        and (numerical.get("seed") == config.get("seed")),
        "public model staging binding differs",
    )
    receipt, exit_row = (
        read(paths["development_supervisor"]),
        read(paths["development_exit"]),
    )
    expected_status = (
        "development_complete_independent_audit_pending"
        if accepted
        else "development_rejected"
    )
    completed = receipt.get("completed")
    verified = receipt.get("verified_training", {})
    expected_provenance = _expected_training_provenance(paths)
    require(
        all(
            (
                provenance.get(field) == expected
                for field, expected in expected_provenance.items()
            )
        ),
        "evaluation training provenance differs",
    )
    require(
        receipt.get("campaign") == EVALUATION
        and receipt.get("source_version") == "hardest-record-color-evaluation-src-v1"
        and (receipt.get("training_campaign") == CANDIDATE)
        and (receipt.get("phase") == "development")
        and (receipt.get("status") == expected_status)
        and (
            receipt.get("evaluation_source_manifest_sha256")
            == EVALUATION_MANIFEST_SHA256
        )
        and (receipt.get("training_source_manifest_sha256") == TRAINING_MANIFEST_SHA256)
        and (
            receipt.get("production_source_manifest_sha256")
            == PRODUCTION_MANIFEST_SHA256
        )
        and (receipt.get("evaluator_sha256") == EVALUATOR_SHA256)
        and isinstance(completed, list)
        and (len(completed) == 1)
        and (completed[0] == exit_row)
        and (exit_row.get("stage") == "development")
        and (type(exit_row.get("exit_code")) is int)
        and (exit_row.get("exit_code") == (0 if accepted else 2))
        and (exit_row.get("done_sha256") == sha(paths["development_done"]))
        and (verified.get("candidate") == CANDIDATE)
        and (verified.get("config_sha256") == sha(paths["config"]))
        and (verified.get("train_done_sha256") == sha(paths["train"]))
        and (verified.get("prepare_done_sha256") == sha(paths["prepare"]))
        and (verified.get("preparation_audit_sha256") == sha(paths["prepare_audit"]))
        and (verified.get("smoke_done_sha256") == sha(paths["smoke"]))
        and (verified.get("checkpoint_sha256") == train_done["checkpoint_sha256"])
        and all(
            (
                verified.get(field) == expected_provenance[provenance_field]
                for field, provenance_field in {
                    "prepare_supervisor_sha256": "preparation_supervisor_sha256",
                    "independent_preparation_supervisor_sha256": "independent_preparation_supervisor_sha256",
                    "training_supervisor_sha256": "training_supervisor_sha256",
                    "prepare_exit_sha256": "training_prepare_exit_sha256",
                    "smoke_exit_sha256": "training_smoke_exit_sha256",
                    "train_exit_sha256": "training_exit_sha256",
                }.items()
            )
        )
        and (verified.get("evaluator_training_provenance") == expected_provenance),
        "development supervisor/exit provenance differs",
    )


def audit(evidence: Path) -> dict[str, Any]:
    _require_resolved_pins()
    paths = _paths(evidence)
    _validate_sources(paths)
    frozen = _validate_parent_data(paths)
    config, train_done = _validate_training(paths)
    selection, selection_artifacts = _validate_selection(paths, train_done)
    require(
        sha(paths["cases"])
        == read(paths["parent_audit"]).get("artifact_sha256", {}).get("paired_cases"),
        "paired cases differ from frozen parent audit",
    )
    cases = (
        jsonl(paths["cases"])
        if paths["cases"].suffix == ".jsonl"
        else read(paths["cases"])
    )
    require(
        len(cases) == 256
        and Counter((case.get("bucket") for case in cases))
        == Counter({length: 64 for length in LENGTHS}),
        "development cases differ",
    )
    legacy._require_shared_bases(
        cases, expected_bases=8, cases_per_base_per_bucket=8, label="development"
    )
    contract.CHECKPOINT = selection["checkpoint_sha256"]
    rows = jsonl(paths["rows"])
    indexed = contract.check_rows(rows, cases, stage="development", controls=True)
    require(len(rows) == 3840, "development raw-row count differs")
    metrics = legacy._metrics(rows, cases, indexed, bootstrap=False)
    summary = read(paths["summary"])
    legacy._require_summary(summary, metrics, rows, cases, indexed, label="development")
    gates = legacy._acceptance_gates(
        metrics,
        rows,
        cases,
        indexed,
        development_policy=bool(config.get("development_control_policy", True)),
    )
    _require_complete_gates(
        gates, "development requires all 79 boolean acceptance gates"
    )
    accepted = bool(gates) and all(gates.values())
    accepted_path = paths["evaluation"] / "development/ACCEPTED.json"
    rejected_path = paths["evaluation"] / "development/REJECTED.json"
    require(
        accepted_path.is_file() != rejected_path.is_file(),
        "development requires exactly one verdict",
    )
    verdict_path = accepted_path if accepted_path.is_file() else rejected_path
    verdict = read(verdict_path)
    stored_gates = verdict.get("acceptance_gates", {})
    _require_complete_gates(
        stored_gates, "development verdict requires all 79 boolean acceptance gates"
    )
    require(
        verdict.get("accepted") is accepted
        and verdict.get("selection") == selection
        and (verdict.get("paired_gates") == summary.get("gates"))
        and (verdict.get("acceptance_gates") == gates)
        and (
            verdict.get("failed_gates")
            == sorted((name for name, passed in gates.items() if not passed))
        )
        and (verdict.get("final_has_not_run") is True)
        and (verdict.get("checkpoint_quality_and_timing_identical") is True)
        and (verdict.get("adaptive_candidate") is True)
        and (verdict.get("causal_length_claim") is False),
        "development verdict differs from recomputed gates",
    )
    done = read(paths["development_done"])
    require(
        done.get("schema_version") == "scale72-length-adaptation-evaluation/v1"
        and type(done.get("exit_code")) is int
        and (done.get("exit_code") == (0 if accepted else 2))
        and (done.get("accepted") is accepted)
        and (done.get("raw_rows") == 3840)
        and (done.get("acceptance_gates_nonempty") is True)
        and (done.get("selection_sha256") == sha(paths["selection"]))
        and (done.get("paired_cases_sha256") == sha(paths["cases"]))
        and (done.get("paired_rows_sha256") == sha(paths["rows"]))
        and (done.get("paired_summary_sha256") == sha(paths["summary"]))
        and (done.get("verdict") == verdict_path.name)
        and (done.get("verdict_sha256") == sha(verdict_path)),
        "development DONE differs",
    )
    _validate_evaluation_provenance(paths, selection, train_done, accepted)
    _validate_terminal_selection_products(paths, selection_artifacts, accepted)
    predecessor = _validate_predecessor(paths)
    cpu_audits = _validate_cpu_audits(paths, selection, train_done, verdict_path)
    selected_step = int(selection["step"])
    selected_received_adaptation, selected_lengths, scope = _selection_scope(
        selected_step, read(paths["coverage"])
    )
    return {
        "schema_version": "independent-scale72-length-adaptation-development-validation/v1",
        "campaign": EVALUATION,
        "protocol_valid": True,
        "scientific_acceptance_passed": accepted,
        "driver_accepted": verdict["accepted"],
        "verdict": verdict_path.name,
        "adaptive_candidate": True,
        "causal_length_claim": False,
        "checkpoint_quality_and_timing_identical": True,
        "selected_adaptation_step": selected_step,
        "selected_checkpoint_received_adaptation": selected_received_adaptation,
        "selected_adaptation_lengths": selected_lengths,
        "selection_sha256": sha(paths["selection"]),
        "paired_cases_sha256": sha(paths["cases"]),
        "paired_rows_sha256": sha(paths["rows"]),
        "paired_summary_sha256": sha(paths["summary"]),
        "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "verdict_sha256": sha(verdict_path),
        "provenance_sha256": sha(paths["provenance"]),
        "candidate_train_done_sha256": sha(paths["train"]),
        "selection_artifact_sha256": selection_artifacts,
        "completed_cpu_audit_sha256": cpu_audits,
        "predecessor_rejection_sha256": predecessor,
        "completed_predecessor_evidence_sha256": _validate_completed_evidence(paths),
        "frozen_data_sha256": frozen,
        "record_order_augmentations_sha256": _private_preparation_hashes(paths)[
            "record_order_augmentations_sha256"
        ],
        "record_order_augmentation_audit_sha256": sha(paths["augmentation_audit"]),
        "augmentation_policy_sha256": hash_json(AUGMENTATION_POLICY),
        "augmentation_scope": "four contexts per update double training context exposure; no causal attribution solely to order diversity",
        "cases": len(cases),
        "raw_rows": len(rows),
        "metrics": metrics,
        "acceptance_gates": gates,
        "scope": scope,
        "terminal_eos_id_observation_limitation": EOS_CAVEAT,
        "selector_provenance_observation_limitation": SELECTOR_PROVENANCE_CAVEAT,
        "validator_sha256": sha(Path(__file__)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.evidence_root.resolve())
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "protocol_valid",
                    "scientific_acceptance_passed",
                    "verdict",
                    "raw_rows",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
