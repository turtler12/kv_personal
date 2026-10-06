"""Local-only expanded-facts validator draft; unresolved pins refuse all evidence reads.

Scientific checks preserve the completed hardest-color contract. Private training
arrays and checkpoint/model payloads are never opened by this local validator.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DEFAULT_EVIDENCE = HERE / "remote-evidence"
PARENT = "campaign-v13"
CANDIDATE = "expanded-facts-v1"
EVALUATION = "expanded-facts-evaluation-v1"
STEPS = (0, 128, 256, 384, 512)
LENGTHS = (1024, 2048, 4096, 8192)
TRAIN_SCHEMA = "scale72-expanded-facts/v1"
REMOTE_ROOT = "/home/ubuntu/cross-family-scale72-20261003"
TRAIN_DONE_SHA256: str | None = None
CONFIG_SHA256: str | None = None
CHECKPOINT_SHA256: dict[str, str | None] = {f"step-{step:05d}.pt": None for step in STEPS}
EVALUATION_MANIFEST_SHA256: str | None = None
EVALUATOR_SHA256: str | None = None
EVALUATION_SUPERVISOR_SHA256: str | None = None
CPU_SOURCE_MANIFEST_SHA256: str | None = None
CPU_SOURCE_SHA256: dict[str, str | None] = {
    "run_completed_expanded_facts_audits_v1.py": None,
    "run_completed_expanded_facts_decode_audit_v1.py": None,
}
TRAINING_MANIFEST_SHA256 = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
PRODUCTION_MANIFEST_SHA256 = "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
TRAINER_SHA256 = "68e960ad8b5b2772d8b161fc5d2373c7846142f22bf4f352ea1145a3fd70de35"
PREPARER_SHA256 = "526936d386d01ef6175d7aa78d07c9fb34d55e08208dc56070e7703f8ad32c7d"
PREPARATION_AUDITOR_SHA256 = "f17508eeb65d3d6c99a9c55afcae1e5c8a0e16758dc08ff8bd227d8fdea79b2c"
OBJECTIVE_SHA256 = "7cf537fddec68c75c2d48d9552636bbf7f5e886864a634de60abf9a4ec1f0def"
POLICY_SHA256 = "88a831a77866a538a1b5e6a242cf7ad0016e8c0984e44669773478a23a99ff03"
HARDEST_AUDIT_SHA256 = "47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da"
PARENT_CHECKPOINT_SHA256 = "3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5"
COUNTS = {"schedule_rows":512,"unique_base_ids":512,"unique_factual_identities":1024,
          "retained_bases":128,"added_bases":384,"contexts_per_update":4,"questions_per_update":32,
          "supervised_tokens_per_update":64,"total_contexts":2048,"total_questions":16384,
          "total_supervised_tokens":32768,"assigned_length_counts":{str(n):128 for n in LENGTHS}}
ARTIFACT_FIELDS = ("schedule_sha256", "additions_sha256", "record_order_augmentations_sha256",
                   "record_order_augmentation_audit_sha256", "hardest_color_negatives_sha256",
                   "hardest_color_negative_audit_sha256")
PHASES = ("registry", "prepare", "audit", "smoke", "train")
TRAINING_PROOF_PATHS = (
    "training-identity-registry-v1/DONE.json", "training-identity-registry-v1/RESERVED.json",
    f"{CANDIDATE}/prepare/DONE.json", f"{CANDIDATE}/prepare/RESERVED.json",
    f"{CANDIDATE}/prepare/independent-audit.json", f"{CANDIDATE}/prepare/audit-RESERVED.json",
    f"{CANDIDATE}/smoke/DONE.json", f"{CANDIDATE}-supervisor.json",
    *(f"{CANDIDATE}-{stage}-exit.json" for stage in PHASES),
)
RESULT_PATHS = (
    f"{EVALUATION}/development/DONE.json", f"{EVALUATION}/provenance.json",
    f"{EVALUATION}/development/selection.json", f"{EVALUATION}/development/paired-rows.jsonl",
    f"{EVALUATION}/development/paired-summary.json", f"{EVALUATION}-development-supervisor.json",
    f"{EVALUATION}-development-exit.json",
    *(f"{EVALUATION}/development/selection-step-{step:05d}{suffix}" for step in STEPS
      for suffix in (".jsonl", ".summary.json")),
    *(f"{EVALUATION}/audits-v1/{name}.json" for name in ("development-tokenizer-audit",
      "checkpoint-hash-validation", "completed-cpu-audits", "generated-token-decode-audit",
      "completed-cpu-audits-RESERVED", "generated-token-decode-audit-RESERVED")),
)
ARTIFACT_PINS: dict[str,str | None] = {name: None for name in (*TRAINING_PROOF_PATHS, *RESULT_PATHS)}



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


EOS_CAVEAT = "The producer omits the terminal EOS ID from generated_ids. This audit verifies the recorded termination flag and exact forward/cache trace geometry; it cannot recover the omitted terminal ID from stored rows."


SELECTOR_PROVENANCE_CAVEAT = "The frozen selector producer omits per-row experiment_stage and checkpoint_sha256. All five raw-row/summary products are hash-bound to the terminal development supervisor and verified candidate checkpoints; this is product-level provenance. Optional row provenance fields are checked for contradictions when present."


def _load(name: str, filename: str) -> Any:
    path = HERE / filename
    spec = importlib.util.spec_from_file_location("expanded_private_" + name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v13 = _load("v13_validator", "validate_results_v13.py")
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


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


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
        "candidate_policy": HERE / "expanded-facts-policy-v1.json",
        "registry_done": evidence / "training-identity-registry-v1/DONE.json",
        "registry_reservation": evidence / "training-identity-registry-v1/RESERVED.json",
        "prepare_reservation": candidate / "prepare/RESERVED.json",
        "audit_reservation": candidate / "prepare/audit-RESERVED.json",
        "immediate_audit": evidence / "hardest-record-color-evaluation-v1/independent-development-validation.json",
        "immediate_provenance": evidence / "hardest-record-color-evaluation-v1/provenance.json",
        "immediate_config": evidence / "hardest-record-color-v1/config.json",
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


def exact(actual: Any, expected: Any, message: str) -> None:
    require(json.dumps(actual, sort_keys=True, allow_nan=False) ==
            json.dumps(expected, sort_keys=True, allow_nan=False), message)


def unresolved_pins() -> list[str]:
    fields = {"config": CONFIG_SHA256, "train_done": TRAIN_DONE_SHA256,
              "evaluation_manifest": EVALUATION_MANIFEST_SHA256, "evaluator": EVALUATOR_SHA256,
              "evaluation_supervisor": EVALUATION_SUPERVISOR_SHA256, "cpu_manifest": CPU_SOURCE_MANIFEST_SHA256,
              **CHECKPOINT_SHA256, **CPU_SOURCE_SHA256, **ARTIFACT_PINS}
    missing = [key for key, value in fields.items() if not _is_sha256(value)]
    if set(CHECKPOINT_SHA256) != {f"step-{step:05d}.pt" for step in STEPS}:
        missing.append("checkpoint_inventory")
    if set(ARTIFACT_PINS) != set(TRAINING_PROOF_PATHS) | set(RESULT_PATHS):
        missing.append("artifact_pin_inventory")
    if set(CPU_SOURCE_SHA256) != {"run_completed_expanded_facts_audits_v1.py", "run_completed_expanded_facts_decode_audit_v1.py"}:
        missing.append("cpu_source_inventory")
    return sorted(missing)


def _require_resolved_pins() -> None:
    missing = unresolved_pins()
    require(not missing, "expanded-facts completion pins unresolved: " + ", ".join(missing))


def _validate_sources(paths: dict[str, Path]) -> None:
    _require_resolved_pins()
    require(sha(paths["config"]) == CONFIG_SHA256 and sha(paths["train"]) == TRAIN_DONE_SHA256,
            "current training terminal pins differ")
    for relative, expected in ARTIFACT_PINS.items():
        require(sha(paths["evidence"] / relative) == expected, "terminal artifact pin differs: " + relative)
    for campaign in (PARENT, CANDIDATE, EVALUATION, "hardest-record-color-evaluation-v1", "early-layer-paired-v1"):
        require(not (paths["evidence"] / campaign / "final").exists()
                and not list(paths["evidence"].glob(f"{campaign}-final-*")), "final artifact exists")
    source_manifests = (
        ("expanded-facts-src-v1", TRAINING_MANIFEST_SHA256, None),
        ("expanded-facts-evaluation-src-v1", EVALUATION_MANIFEST_SHA256,
         {"evaluate_expanded_facts_v1.py": EVALUATOR_SHA256,
          "supervise_expanded_facts_evaluation_v1.py": EVALUATION_SUPERVISOR_SHA256}),
        ("completed-expanded-facts-audit-src-v1", CPU_SOURCE_MANIFEST_SHA256, CPU_SOURCE_SHA256),
    )
    policy = read(paths["candidate_policy"])
    require(sha(paths["candidate_policy"]) == POLICY_SHA256, "expanded policy differs")
    training_files = {**policy["source_files_sha256"], "policy.json": POLICY_SHA256}
    require(len(training_files) == 9 and training_files.get("train_expanded_facts_v1.py") == TRAINER_SHA256
            and training_files.get("prepare_expanded_facts_v1.py") == PREPARER_SHA256
            and training_files.get("audit_expanded_facts_preparation_v1.py") == PREPARATION_AUDITOR_SHA256,
            "expanded training component inventory differs")
    for version, digest, files in source_manifests:
        manifest_path = paths["evidence"] / version / "deployment-manifest.json"
        require(sha(manifest_path) == digest, "source manifest differs")
        manifest = read(manifest_path)
        require(manifest.get("version") == version, "source version differs")
        exact(manifest.get("files"), training_files if files is None else files, "source file inventory differs")
        for name, expected in manifest["files"].items():
            local = HERE / name
            if name == "policy.json":
                local = paths["candidate_policy"]
            elif name == "independent-early-layer-validation.json":
                local = paths["evidence"] / "early-layer-paired-v1/independent-validation.json"
            require(sha(local) == expected, "local source changed: " + name)
    require(sha(HERE / "deployment-manifest-v10.json") == PRODUCTION_MANIFEST_SHA256,
            "production manifest differs")


def _private_preparation_hashes(paths: dict[str, Path]) -> dict[str, str]:
    config, prepared, independent = (read(paths[key]) for key in ("config", "prepare", "prepare_audit"))
    fields = (*ARTIFACT_FIELDS, "registry_sha256", "registry_done_sha256")
    hashes = {key: prepared.get(key) for key in fields}
    require(all(_is_sha256(value) and config.get(key) == value and independent.get(key) == value
                for key, value in hashes.items()), "private preparation digest proof differs")
    return hashes


def _validate_completed_evidence(paths: dict[str, Path]) -> dict[str, str]:
    policy = read(paths["candidate_policy"])
    evidence = policy.get("input_sha256")
    require(sha(paths["candidate_policy"]) == POLICY_SHA256 and isinstance(evidence, dict)
            and len(evidence) == 19 and all(_is_sha256(value) for value in evidence.values()),
            "frozen preparation input map differs")
    require(sha(paths["immediate_audit"]) == HARDEST_AUDIT_SHA256 == evidence.get(
        "hardest-record-color-evaluation-v1/independent-development-validation.json"), "immediate predecessor audit differs")
    prior = read(paths["immediate_audit"])
    require(prior.get("protocol_valid") is True and prior.get("scientific_acceptance_passed") is False
            and prior.get("verdict") == "REJECTED.json"
            and prior.get("provenance_sha256") == sha(paths["immediate_provenance"]), "prior canonical provenance differs")
    exact(read(paths["prepare_audit"]).get("predecessor_input_sha256"), evidence, "independent input lineage differs")
    return evidence


def _validate_predecessor(paths: dict[str, Path]) -> dict[str, Any]:
    _validate_completed_evidence(paths)
    return {"audit": sha(paths["immediate_audit"]), "provenance": sha(paths["immediate_provenance"]),
            "retained_schedule": read(paths["config"])["retained_schedule_sha256"],
            "retained_augmentations": read(paths["config"])["retained_augmentations_sha256"],
            "retained_negatives": read(paths["config"])["retained_negatives_sha256"]}


def _validate_parent_data(paths: dict[str, Path]) -> dict[str, str]:
    require(sha(paths["immediate_audit"]) == HARDEST_AUDIT_SHA256, "validated predecessor pin differs")
    prior = read(paths["immediate_audit"])
    require(prior.get("provenance_sha256") == sha(paths["immediate_provenance"]), "prior provenance changed")
    provenance = read(paths["immediate_provenance"])
    require(provenance.get("parent_audit_sha256") == sha(paths["parent_audit"])
            and provenance.get("parent_adoption_sha256") == sha(paths["adoption"]), "parent metadata lineage differs")
    inherited = read(paths["adoption"])["inherited_artifacts"]
    for name in ("data/dev.json", "data/warmup.json"):
        require(inherited.get(name) == sha(paths["parent"] / name), "frozen development file differs")
    require(_is_sha256(inherited.get("data/final.json")), "metadata-only final hash declaration missing")
    frozen = prior["frozen_data_sha256"]
    require(frozen.get("excluded") == sha(HERE / "historical-excluded-identities.json")
            and frozen.get("data_hashes") == sha(paths["parent"] / "data/hashes.json"), "frozen data hash metadata differs")
    return frozen


def _validate_registry_disclosure(paths: dict[str, Path]) -> None:
    registry, preparation = read(paths["registry_done"]), read(paths["prepare_audit"])
    expected = {"status": "complete", "validation_passed": True, "cpu_only": True, "cuda_initialized": False,
                "registry_identities": 1428, "current_identities": 424, "historical_identities": 1004,
                "historical_current_overlap": 0, "reservation_sha256": sha(paths["registry_reservation"])}
    exact({key: registry.get(key) for key in expected}, expected, "registry completion differs")
    policy = read(paths["candidate_policy"])
    require(registry.get("script_sha256") == policy["source_files_sha256"]["build_training_identity_registry_v1.py"],
            "registry source differs")
    disclosure = {"final_identities_covered_by_test_superset": True, "held_out_text_materialized_by_json_parser": True,
                  "held_out_text_fields_inspected": False, "held_out_identities_used_only_for_exclusion": True,
                  "held_out_based_ranking": False, "training_on_held_out_examples": False,
                  "final_data_bytes_read": False, "final_file_bytes_read": 0,
                  "model_inference_performed": False, "model_outcomes_accessed": False, "private_payloads_exported": False}
    for proof, ledger_name in ((registry, "input_artifacts"), (preparation, "registry_input_artifacts")):
        exact({key: proof.get(key) for key in disclosure}, disclosure, "held-out byte access disclosure differs")
        ledger = proof.get(ledger_name, {})
        for split, field in (("dev", "held_out_development_file_bytes_read_for_exclusion"),
                             ("test", "held_out_test_file_bytes_read_for_exclusion")):
            row = ledger.get(f"campaign-v10/data/{split}.json", {})
            require(_is_sha256(row.get("sha256")) and type(row.get("file_bytes")) is int and row["file_bytes"] > 0
                    and type(row.get("read_passes")) is int and row["read_passes"] > 0
                    and type(row.get("bytes_read")) is int and row["bytes_read"] == row["file_bytes"] * row["read_passes"]
                    and type(proof.get(field)) is int and proof[field] == row["bytes_read"], "held-out byte ledger differs")
    require(registry.get("final_file_rehashed") is False and registry.get("registry_must_remain_on_original_host") is True
            and registry.get("prefixes_answers_tokens_or_raw_ids_emitted") is False, "registry privacy differs")


def _validate_candidate_preparation(paths: dict[str, Path]) -> None:
    config, prepared, independent = (read(paths[key]) for key in ("config", "prepare", "prepare_audit"))
    private = _private_preparation_hashes(paths)
    policy = read(paths["candidate_policy"])
    evidence = _validate_completed_evidence(paths)
    _validate_registry_disclosure(paths)
    common = {**COUNTS, **private, "config_sha256": sha(paths["config"]), "policy_sha256": POLICY_SHA256,
              "source_manifest_sha256": TRAINING_MANIFEST_SHA256, "validation_passed": True,
              "cpu_only": True, "cuda_initialized": False, "retained_prefix_unchanged": True,
              "final_data_bytes_read": False, "private_payloads_exported": False, "model_parameters_loaded": False,
              "assignment_seed": 202610062, "order_seed": 202610063}
    for row in (prepared, independent):
        exact({key: row.get(key) for key in common}, common, "expanded preparation proof differs")
        for field in ("base_to_length_assignment_sha256", "update_order_sha256"):
            require(_is_sha256(config.get(field)) and row.get(field) == config[field], "preparation order digest differs")
    expected_prepared = {"schema_version": TRAIN_SCHEMA, "phase": "prepare", "status": "complete",
        "preparer_sha256": PREPARER_SHA256, "reservation_sha256": sha(paths["prepare_reservation"]),
        "generation": policy["generation"], "held_out_example_files_read_by_preparer": False, "captures_persisted": False}
    exact({key: prepared.get(key) for key in expected_prepared}, expected_prepared, "preparation terminal metadata differs")
    expected_independent = {"schema_version": "scale72-expanded-facts-preparation-audit/v1", "candidate": CANDIDATE,
        "prepare_done_sha256": sha(paths["prepare"]), "auditor_sha256": PREPARATION_AUDITOR_SHA256,
        "reservation_sha256": sha(paths["audit_reservation"]), "registry_projection_independently_reconstructed": True,
        "additions_independently_regenerated": True, "schedule_independently_reconstructed": True,
        "all_context_boundaries_checked": True, "production_answer_eos_packing_checked": True,
        "nongold_candidate_sets_independently_reconstructed": True, "distinct_string_token_collisions": 0,
        "checkpoint_payloads_loaded": False, "normalized_config_comparison_passed": True}
    exact({key: independent.get(key) for key in expected_independent}, expected_independent, "independent preparation claims differ")
    prior = read(paths["immediate_config"])
    require(sha(paths["immediate_config"]) == evidence["hardest-record-color-v1/config.json"], "retained config differs")
    expected_config = {**prior, "schema_version": TRAIN_SCHEMA, "candidate": CANDIDATE, "updates": 512,
        "checkpoint_steps": list(STEPS), "policy_path": f"{REMOTE_ROOT}/expanded-facts-src-v1/policy.json",
        "policy_sha256": POLICY_SHA256, "generation_seed": 202610061, "assignment_seed": 202610062, "order_seed": 202610063,
        **private, **{key: COUNTS[key] for key in ("retained_bases", "added_bases", "unique_base_ids", "unique_factual_identities", "assigned_length_counts")},
        "base_to_length_assignment_sha256": independent["base_to_length_assignment_sha256"],
        "update_order_sha256": independent["update_order_sha256"],
        "predecessor_config_sha256": evidence["hardest-record-color-v1/config.json"],
        "predecessor_train_done_sha256": evidence["hardest-record-color-v1/train/DONE.json"],
        "retained_schedule_sha256": evidence["hardest-record-color-v1/prepare/schedule.json"],
        "retained_augmentations_sha256": evidence["hardest-record-color-v1/prepare/record-order-augmentations.json"],
        "retained_negatives_sha256": evidence["hardest-record-color-v1/prepare/hardest-color-negatives.json"]}
    exact(config, expected_config, "expanded config differs beyond prospective delta")
    exact({key: config.get(key) for key in policy["training"]}, policy["training"], "frozen training recipe differs")
    exact(config.get("objective_policy"), OBJECTIVE_POLICY, "objective differs")
    exact(config.get("augmentation"), AUGMENTATION_POLICY, "augmentation differs")
    require(private["registry_done_sha256"] == sha(paths["registry_done"])
            and private["registry_sha256"] == read(paths["registry_done"])["registry_sha256"], "registry hash binding differs")
    _validate_aggregate_audits(paths, private, independent)


def _validate_aggregate_audits(paths: dict[str, Path], private: dict[str, str], independent: dict[str, Any]) -> None:
    augmentation, negatives = read(paths["augmentation_audit"]), read(paths["hardest_color_negative_audit"])
    require(sha(paths["augmentation_audit"]) == private["record_order_augmentation_audit_sha256"]
            and sha(paths["hardest_color_negative_audit"]) == private["hardest_color_negative_audit_sha256"], "aggregate audit bytes differ")
    expected = {"schema_version": "scale72-record-order-augmentation-audit/v1", "cpu_only": True,
        "augmentation_seed": 202610052, "updates": 512, "total_contexts": 2048, "questions": 16384,
        "supervised_tokens": 32768, "unique_base_ids": 512, "unique_factual_identities": 1024,
        "records_per_context": 8, "fixed_positions": 0, "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True, "qa_mapping_preserved": True, "source_target_token_geometry_preserved": True,
        "record_order_augmentations_sha256": private["record_order_augmentations_sha256"],
        "development_or_final_text_used": False, "captures_persisted": False}
    exact({key: augmentation.get(key) for key in expected}, expected, "augmentation aggregate differs")
    draws = augmentation.get("permutation_draws", {})
    require(set(augmentation) == set(expected) | {"permutation_draws", "augmentation_records_sha256"}
            and set(draws) == {"min", "max"} and all(type(draws[key]) is int for key in draws)
            and 1 <= draws["min"] <= draws["max"] <= 100000
            and _is_sha256(augmentation.get("augmentation_records_sha256")), "augmentation draws/digest differs")
    expected_negative = {"schema_version": "scale72-hardest-record-color-negative-audit/v1", "cpu_only": True,
        "total_contexts": 2048, "updates": 512, "context_counts": {name: 512 for name in AUGMENTATION_POLICY["context_order"]},
        "eligible_questions": 16384, "min_eligible_per_context": 8, "max_eligible_per_context": 8,
        "contexts_without_eligible_questions": 0, "distinct_string_token_collisions": 0,
        "hardest_color_negatives_sha256": private["hardest_color_negatives_sha256"], "development_or_final_text_used": False}
    exact({key: negatives.get(key) for key in expected_negative}, expected_negative, "negative aggregate differs")
    require(set(negatives) == set(expected_negative) | {"total_negatives", "min_negatives", "max_negatives", "negative_records_sha256"}
            and all(type(negatives.get(key)) is int for key in ("total_negatives", "min_negatives", "max_negatives"))
            and 1 <= negatives["min_negatives"] <= negatives["max_negatives"] <= 7
            and 16384 * negatives["min_negatives"] <= negatives["total_negatives"] <= 16384 * negatives["max_negatives"]
            and _is_sha256(negatives.get("negative_records_sha256")), "negative counts/digest differ")
    for source, target in (("eligible_questions", "eligible_questions"), ("total_negatives", "total_negatives"),
                           ("min_negatives", "minimum_negatives"), ("max_negatives", "maximum_negatives")):
        exact(independent.get(target), negatives[source], "independent candidate counts differ")


def _training_receipt_hashes(paths: dict[str, Path]) -> dict[str, str]:
    evidence = paths["evidence"]
    supervisor_path = evidence / f"{CANDIDATE}-supervisor.json"
    receipt = read(supervisor_path)
    expected = {"candidate": CANDIDATE, "source_version": "expanded-facts-src-v1",
        "source_manifest_sha256": TRAINING_MANIFEST_SHA256, "policy_sha256": POLICY_SHA256,
        "status": "training_complete_evaluation_pending", "stage": "complete", "development_or_final_evaluated": False}
    exact({key: receipt.get(key) for key in expected}, expected, "training supervisor differs")
    require(_finite_number(receipt.get("started")) and _finite_number(receipt.get("finished"))
            and receipt["finished"] >= receipt["started"] and receipt.get("has_failure", False) is False,
            "training supervisor completion time differs")
    completed = receipt.get("completed")
    require(isinstance(completed, list), "five training stages missing")
    exact([row.get("stage") for row in completed], list(PHASES), "five training stages differ")
    terminals = {"registry": paths["registry_done"], "prepare": paths["prepare"], "audit": paths["prepare_audit"],
                 "smoke": paths["smoke"], "train": paths["train"]}
    last = receipt["started"]
    hashes = {}
    for stage, row in zip(PHASES, completed, strict=True):
        exit_path = evidence / f"{CANDIDATE}-{stage}-exit.json"
        exact(read(exit_path), row, "training supervisor/exit mismatch")
        require(type(row.get("exit_code")) is int and row["exit_code"] == 0
                and type(row.get("worker_pid")) is int and row["worker_pid"] > 0
                and row.get("terminal_sha256") == sha(terminals[stage])
                and _finite_number(row.get("started")) and _finite_number(row.get("finished"))
                and last <= row["started"] <= row["finished"] <= receipt["finished"], "training terminal linkage differs")
        last = row["finished"]
        if stage in PHASES[:3]:
            exact(row.get("admission"), {"cpu_only": True}, "training CPU admission differs")
        else:
            admission = row.get("admission", {})
            require(set(admission) == {"time", "gpus", "compute_processes"}
                    and _finite_number(admission["time"]) and receipt["started"] <= admission["time"] <= row["started"],
                    "training GPU admission timing differs")
            devices = {int(row[0]): row for row in admission["gpus"]}
            require(len(devices) == len(admission["gpus"]) and set(range(4)) <= devices.keys(), "selected GPU indices differ")
            uuids = {devices[index][1] for index in range(4)}
            require(len(uuids) == 4 and all(int(devices[index][2]) >= 74000 for index in range(4))
                    and isinstance(admission["compute_processes"], str)
                    and not any(len(fields := line.split(", ")) >= 2 and fields[1] in uuids
                                for line in admission["compute_processes"].strip().splitlines()), "selected GPUs not idle")
        hashes[f"training_{stage}_exit_sha256"] = sha(exit_path)
    exact(receipt.get("preparation"), {"prepare_done_sha256": sha(paths["prepare"]),
          "independent_audit_sha256": sha(paths["prepare_audit"]), "config_sha256": sha(paths["config"])},
          "supervisor preparation map differs")
    failures = [evidence / f"{CANDIDATE}-FAILED.json", evidence / "training-identity-registry-v1/FAILED.json",
                paths["candidate"] / "prepare/FAILED.json", paths["candidate"] / "prepare/audit-FAILED.json",
                paths["candidate"] / "smoke/FAILED.json", paths["candidate"] / "train/FAILED.json"]
    failures += [evidence / f"{CANDIDATE}-{stage}-FAILED.json" for stage in PHASES]
    require(not any(path.exists() for path in failures), "conflicting training failure exists")
    return {"training_supervisor_sha256": sha(supervisor_path), **hashes}


def _validate_context_geometry(row: dict[str, Any], *, smoke: bool = False) -> None:
    ids = row.get("context_id_sha256")
    require(not ({"case_id", "counterfactual_case_id", "base_id", "context_ids"} & set(row))
            and all(_is_sha256(row.get(key)) for key in ("case_id_sha256", "counterfactual_case_id_sha256", "base_id_sha256"))
            and isinstance(ids, list) and len(ids) == 4 and len(set(ids)) == 4 and all(_is_sha256(value) for value in ids)
            and ids[0] == row["case_id_sha256"] and ids[1] == row["counterfactual_case_id_sha256"], "hashed context identities differ")
    for field, original, swapped in (("context_source_tokens", "source_tokens", "counterfactual_source_tokens"),
                                     ("context_target_tokens", "target_tokens", "counterfactual_target_tokens")):
        values = row.get(field)
        require(isinstance(values, list) and len(values) == 4 and all(type(value) is int and value > 0 for value in values)
                and len(set(values)) == 1 and row.get(original) == values[0] and row.get(swapped) == values[1],
                "four-context token geometry differs")
    require(_is_sha256(row.get("augmentation_record_sha256")), "augmentation row digest missing")
    peaks = row.get("cuda_peak_memory", {})
    require(set(peaks) == {"0", "1", "2", "3"} and all(type(device.get(key)) is int and device[key] > 0
        for device in peaks.values() for key in ("allocated_bytes", "reserved_bytes")), "four-device peak memory differs")
    if smoke:
        require(type(row.get("selected_update")) is int and 1 <= row["selected_update"] <= 512
                and row.get("selection_rule") == "largest_8k_max_target_tokens_then_earliest_update", "smoke selection declaration differs")


def _identity_projection(row: dict[str, Any], *, step: bool) -> dict[str, Any]:
    fields = (["step"] if step else []) + ["base_id_sha256", "case_id_sha256", "counterfactual_case_id_sha256", "context_id_sha256"]
    return {key: row[key] for key in fields}


def _validate_training(paths: dict[str, Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_candidate_preparation(paths)
    _training_receipt_hashes(paths)
    config, done, proof = read(paths["config"]), read(paths["train"]), read(paths["proof"])
    coverage, events = read(paths["coverage"]), jsonl(paths["events"])
    require(len(coverage) == len(events) == 512, "training record count differs")
    for rows in (coverage, events):
        exact([row.get("step") for row in rows], list(range(1, 513)), "training update product differs")
        require(len({row.get("base_id_sha256") for row in rows}) == 512
                and all(_is_sha256(row.get("base_id_sha256")) for row in rows), "training base identity count differs")
        exact(dict(Counter(str(row.get("assigned_length")) for row in rows)), COUNTS["assigned_length_counts"], "training length balance differs")
    for event, covered in zip(events, coverage, strict=True):
        exact(covered, {"step": event["step"], "base_id_sha256": event["base_id_sha256"],
              "assigned_length": event["assigned_length"], "contexts": 4, "questions": 32, "supervised_tokens": 64},
              "coverage/event metadata differs")
        _validate_context_geometry(event)
        _validate_objective_metrics(event.get("metrics", {}), "expanded objective metrics differ")
    negative = read(paths["hardest_color_negative_audit"])
    require(sum(row["metrics"]["eligible_questions"] for row in events) == negative["eligible_questions"] == 16384
            and sum(row["metrics"]["total_negatives"] for row in events) == negative["total_negatives"], "negative exposure count differs")
    expected_done = {"schema_version": TRAIN_SCHEMA, "updates": 512, "contexts_per_update": 4,
        "questions_per_update": 32, "supervised_tokens_per_update": 64, "unique_training_bases": 512,
        "total_contexts": 2048, "total_questions": 16384, "total_supervised_tokens": 32768,
        "development_or_final_evaluated": False, "captures_persisted": False, "adaptive_candidate": True,
        "causal_diversity_claim": False, "fresh_parent_checkpoint_loaded_after_smoke": True,
        "config_sha256": sha(paths["config"]), "policy_sha256": POLICY_SHA256,
        "preparation_audit_sha256": sha(paths["prepare_audit"]), "checkpoint_sha256": CHECKPOINT_SHA256,
        **{key: config[key] for key in ARTIFACT_FIELDS if key != "additions_sha256"},
        **{field: sha(paths[key]) for field, key in (("events_sha256", "events"), ("coverage_sha256", "coverage"),
            ("state_proof_sha256", "proof"), ("models_sha256", "models"), ("training_policy_sha256", "policy"), ("smoke_done_sha256", "smoke"))}}
    exact({key: done.get(key) for key in expected_done}, expected_done, "expanded training DONE differs")
    require(sha(paths["train"]) == TRAIN_DONE_SHA256 and sha(paths["config"]) == CONFIG_SHA256, "training/config pin differs")
    frozen_fields = ["weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale"]
    expected_proof = {"schema_version": TRAIN_SCHEMA, "checkpoint_steps": list(STEPS), "frozen_fields": frozen_fields,
        "all_floating_state_finite": True, "frozen_state_bit_identical_all_checkpoints": True, "cross_run_bit_identity_required": False}
    exact({key: proof.get(key) for key in expected_proof}, expected_proof, "state proof metadata differs")
    reports = proof.get("reports")
    require(isinstance(reports, list), "state reports absent")
    exact([row.get("step") for row in reports], list(STEPS), "state checkpoint cadence differs")
    for report in reports:
        require(report.get("all_floating_state_finite") is True and report.get("frozen_state_bit_identical") is True,
                "state report flags differ")
        for key, names in (("frozen_state_sha256", frozen_fields), ("trainable_state_sha256", ["down", "up"])):
            mapping = report.get(key, {})
            require(set(mapping) == set(names) and all(_is_sha256(value) for value in mapping.values()), "state hash inventory differs")
        exact(report["frozen_state_sha256"], reports[0]["frozen_state_sha256"], "frozen state changed")
        if report["step"]:
            require(report["trainable_state_sha256"] != reports[0]["trainable_state_sha256"], "residual did not update")
    smoke, smoke_done = read(paths["smoke_result"]), read(paths["smoke"])
    _validate_context_geometry(smoke, smoke=True)
    _validate_objective_metrics(smoke.get("metrics", {}), "smoke objective metrics differ")
    winner = max((row for row in events if row["assigned_length"] == 8192), key=lambda row: max(row["context_target_tokens"]))
    require(smoke["selected_update"] == winner["step"], "largest-context smoke differs")
    for field in ("base_id_sha256", "case_id_sha256", "counterfactual_case_id_sha256", "context_id_sha256",
                  "assigned_length", "context_source_tokens", "context_target_tokens", "augmentation_record_sha256"):
        exact(smoke.get(field), winner[field], "smoke metadata does not match selected update")
    exact(smoke_done, {"hard_gate_passed": True, "result_sha256": sha(paths["smoke_result"]),
                      "fresh_checkpoint_load_required_for_train": True}, "smoke DONE differs")
    expected_smoke = {"schema_version": TRAIN_SCHEMA, "phase": "smoke", "hard_gate_passed": True,
        "scratch_runtime_only": True, "state_reused_by_train": False, "residual_state_changed": True,
        "parent_checkpoint_sha256": PARENT_CHECKPOINT_SHA256, "config_sha256": sha(paths["config"]),
        "policy_sha256": POLICY_SHA256, "preparation_audit_sha256": sha(paths["prepare_audit"]),
        "no_capture_files_written": True, "development_or_final_evaluated": False}
    exact({key: smoke.get(key) for key in expected_smoke}, expected_smoke, "smoke proof differs")
    require(smoke.get("state_before", {}).get("all_floating_state_finite") is True
            and smoke.get("state_after", {}).get("all_floating_state_finite") is True
            and smoke.get("state_after", {}).get("frozen_state_bit_identical") is True, "smoke state flags differ")
    for key in ("frozen_state_sha256", "trainable_state_sha256"):
        exact(smoke["state_before"].get(key), reports[0][key], "smoke did not start at step-zero state")
    models, training_policy = read(paths["models"]), read(paths["policy"])
    require(models.get("source_frozen") is True and models.get("target_frozen") is True, "model freeze flags differ")
    expected_policy = {"schema_version": "scale72-mapper-training-policy/v1", "stage": "train",
        "config_sha256": sha(paths["config"]), **config["mapper_training_policy"]}
    exact({key: training_policy.get(key) for key in expected_policy}, expected_policy, "mapper policy differs")
    for record in (models, smoke):
        placement = record.get("placement", {})
        mapping = placement.get("hf_device_map", {})
        require([mapping.get(f"model.layers.{index}") for index in range(80)] == [1] * 27 + [2] * 27 + [3] * 26
                and mapping.get("model.embed_tokens") == 1 and mapping.get("model.norm") == mapping.get("lm_head") == 3
                and placement.get("source_input_device") == "cuda:0" and placement.get("mapper_devices") == ["cuda:0"],
                "training placement differs")
        expected_numerics = {"torch_num_threads": 8, "torch_seed": config["seed"], "python_random_seed": config["seed"],
            "float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False, "cuda_visible_devices": "0,1,2,3"}
        exact(record.get("numerical_policy"), expected_numerics, "training numerical policy differs")
    return config, done


def _expected_training_provenance(paths: dict[str, Path]) -> dict[str, Any]:
    config, independent = read(paths["config"]), read(paths["prepare_audit"])
    input_hashes = _validate_completed_evidence(paths)
    prior = read(paths["immediate_provenance"])
    lineage = {key: prior[key] for key in ("parent_audit_sha256", "parent_adoption_sha256", "public_model_manifest_sha256",
        "staging_done_sha256", "predecessor_rejection_sha256", "predecessor_schedule_sha256")}
    for key, path in (("parent_audit_sha256", paths["parent_audit"]), ("parent_adoption_sha256", paths["adoption"]),
                      ("public_model_manifest_sha256", paths["evidence"] / "public-model-manifest.json"),
                      ("staging_done_sha256", paths["evidence"] / "staging-DONE.json")):
        require(lineage[key] == sha(path), "inherited evaluation lineage changed")
    smoke = read(paths["smoke_result"])
    return {"config_sha256": sha(paths["config"]), "train_done_sha256": sha(paths["train"]),
        "state_proof_sha256": sha(paths["proof"]), "smoke_done_sha256": sha(paths["smoke"]),
        "immediate_predecessor_rejection_sha256": sha(paths["immediate_audit"]),
        "immediate_predecessor_provenance_sha256": sha(paths["immediate_provenance"]),
        "cpu_tensor_proof_threads": 8, **lineage, "training_source_manifest_sha256": TRAINING_MANIFEST_SHA256,
        "trainer_sha256": TRAINER_SHA256, "preparer_sha256": PREPARER_SHA256,
        "preparation_auditor_sha256": PREPARATION_AUDITOR_SHA256, "hardest_record_color_objective_sha256": OBJECTIVE_SHA256,
        "immutable_hardest_source_manifest_sha256": input_hashes["hardest-record-color-src-v1/deployment-manifest.json"],
        "candidate_policy_sha256": POLICY_SHA256, "production_manifest_sha256": PRODUCTION_MANIFEST_SHA256,
        "independent_preparation_audit_sha256": sha(paths["prepare_audit"]), "expanded_training_input_sha256": input_hashes,
        "preparation_artifact_sha256": {key: config[key] for key in ARTIFACT_FIELDS},
        **{key: config[key] for key in ("registry_sha256", "registry_done_sha256", "retained_schedule_sha256",
            "retained_augmentations_sha256", "retained_negatives_sha256", "record_order_augmentations_sha256",
            "record_order_augmentation_audit_sha256", "hardest_color_negatives_sha256", "hardest_color_negative_audit_sha256")},
        "augmentation_policy_sha256": hash_json(AUGMENTATION_POLICY),
        "normalized_config_comparison_passed": independent["normalized_config_comparison_passed"],
        **_training_receipt_hashes(paths), "smoke_selected_update": smoke["selected_update"],
        "smoke_selection_rule": smoke["selection_rule"], "training_updates": 512, "training_unique_bases": 512,
        "training_factual_identities": 1024, "training_total_contexts": 2048, "training_total_questions": 16384,
        "training_total_supervised_tokens": 32768, "training_contexts_per_update": 4, "training_questions_per_update": 32,
        "training_supervised_tokens_per_update": 64, "training_target_forwards_per_update": 32,
        "training_eligible_questions_per_update": 32, "equal_context_weight": 0.25}


def _expected_augmentation_validation(paths: dict[str, Path]) -> dict[str, Any]:
    config, independent, registry = read(paths["config"]), read(paths["prepare_audit"]), read(paths["registry_done"])
    augmentation, negative = read(paths["augmentation_audit"]), read(paths["hardest_color_negative_audit"])
    events, smoke = jsonl(paths["events"]), read(paths["smoke_result"])
    return {"schema_version": "scale72-expanded-facts-preparation-rehash/v1", "validation_passed": True, "cpu_only": True,
        "config_sha256": sha(paths["config"]), "policy_sha256": POLICY_SHA256,
        "training_source_manifest_sha256": TRAINING_MANIFEST_SHA256, "prepare_done_sha256": sha(paths["prepare"]),
        "preparation_audit_sha256": sha(paths["prepare_audit"]), **_private_preparation_hashes(paths),
        **{key: config[key] for key in ("retained_schedule_sha256", "retained_augmentations_sha256", "retained_negatives_sha256")},
        "retained_schedule_rows": 128, "retained_augmentation_rows": 128, "retained_negative_rows": 512,
        "retained_prefix_unchanged": True, **COUNTS, "context_order": AUGMENTATION_POLICY["context_order"],
        "augmentation_policy_sha256": hash_json(AUGMENTATION_POLICY), "objective_policy_sha256": hash_json(OBJECTIVE_POLICY),
        "augmentation_records_sha256": augmentation["augmentation_records_sha256"], "negative_records_sha256": negative["negative_records_sha256"],
        **{key: negative[key] for key in ("eligible_questions", "total_negatives", "min_negatives", "max_negatives")},
        "permutations_checked": 512, "fixed_positions": 0, "preserved_directed_adjacencies": 0,
        "normalized_config_comparison_passed": True, "hashed_training_identities_checked": True, "training_identity_rows": 512,
        "training_identities_sha256": hash_json([_identity_projection(row, step=True) for row in events]),
        "hashed_smoke_identities_checked": True, "smoke_identity_sha256": hash_json(_identity_projection(smoke, step=False)),
        "smoke_selected_update": smoke["selected_update"], "smoke_selection_rule": smoke["selection_rule"],
        "private_training_ids_emitted": False, "registry_identities": 1428, "registry_projection_previously_audited": True,
        "final_identities_covered_by_test_superset": True,
        "registry_development_bytes_read_for_exclusion": registry["held_out_development_file_bytes_read_for_exclusion"],
        "registry_test_bytes_read_for_exclusion": registry["held_out_test_file_bytes_read_for_exclusion"],
        "preparation_audit_development_bytes_read_for_exclusion": independent["held_out_development_file_bytes_read_for_exclusion"],
        "preparation_audit_test_bytes_read_for_exclusion": independent["held_out_test_file_bytes_read_for_exclusion"],
        "held_out_text_materialized_by_json_parser": True, "held_out_text_fields_inspected_for_exclusion": False,
        "held_out_identities_used_only_for_exclusion": True, "postrun_registry_projection_rerun": False,
        "postrun_preparation_audit_rerun": False, "private_arrays_rehashed_on_original_host": True,
        "private_arrays_transferred": False, "private_arrays_emitted": False, "final_data_bytes_read": False}


def _validate_augmentation_rehash(paths: dict[str, Path], products: list[dict[str, Any]]) -> None:
    expected = _expected_augmentation_validation(paths)
    require(len(products) == 4, "four completed CPU proofs required")
    for product in products:
        exact(product.get("expanded_training_preparation_validation"), expected, "expanded preparation rehash differs")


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
    source_version = "completed-expanded-facts-audit-src-v1"
    manifest_path = paths["evidence"] / source_version / "deployment-manifest.json"
    source_files = {
        name: sha(HERE / name)
        for name in (
            "run_completed_expanded_facts_audits_v1.py",
            "run_completed_expanded_facts_decode_audit_v1.py",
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
        ("completed-cpu-audits", "scale72-expanded-facts-cpu-audit-attempt/v1"),
        (
            "generated-token-decode-audit",
            "scale72-expanded-facts-decode-audit-attempt/v1",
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
        "schema_version": "scale72-expanded-facts-token-geometry-policy/v1",
        "source_version": "completed-expanded-facts-audit-src-v1",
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
        == "scale72-expanded-facts-development-tokenizer-audit/v1"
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
            tokenizer.get("expanded_facts_training_preparation") == prepare_audit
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
        == "scale72-expanded-facts-checkpoint-hash-validation/v1"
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
        == "scale72-expanded-facts-completed-cpu-audits/v1"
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
            completed.get("expanded_facts_training_preparation") == prepare_audit
        )
        and (completed.get("completed_supervisor_validation") == expected_supervisor)
        and (
            completed.get("source_version")
            == "completed-expanded-facts-audit-src-v1"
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
        "schema_version": "scale72-expanded-facts-token-geometry-policy/v1",
        "source_version": "completed-expanded-facts-audit-src-v1",
        "frozen_evaluation_outputs_changed": False,
    }
    require(
        decode.get("schema_version")
        == "scale72-expanded-facts-generated-token-decode-audit/v1"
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
        and (decode.get("expanded_facts_training_preparation") == prepare_audit)
        and (decode.get("inherited_token_geometry_policy") == decode_geometry)
        and (
            decode.get("script_sha256")
            == sha(HERE / "run_completed_expanded_facts_decode_audit_v1.py")
        )
        and (
            completed.get("script_sha256")
            == sha(HERE / "run_completed_expanded_facts_audits_v1.py")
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
        and receipt.get("source_version") == "expanded-facts-evaluation-src-v1"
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
        and (verified.get("preparation_audit_sha256") == sha(paths["prepare_audit"]))
        and (verified.get("checkpoint_sha256") == train_done["checkpoint_sha256"])
        and verified.get("training_supervisor_sha256") == expected_provenance["training_supervisor_sha256"]
        and verified.get("training_stage_receipts_sha256") == {
            stage: expected_provenance[f"training_{stage}_exit_sha256"] for stage in PHASES}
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
        "augmentation_scope": "unchanged four-context recipe; 128 retained plus 384 added bases and fourfold updates; diversity, compute and checkpoint cadence are confounded",
        "causal_diversity_claim": False,
        "matched_compute_control": False,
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
