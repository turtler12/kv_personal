"""Independently validate the attention-response development experiment.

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
from collections import Counter
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_EVIDENCE = HERE / "remote-evidence"
PARENT = "campaign-v13"
CANDIDATE = "attention-response-v1"
EVALUATION = "attention-response-evaluation-v1"
STEPS = (0, 32, 64, 96, 128)
LENGTHS = (1024, 2048, 4096, 8192)
EVALUATION_MANIFEST_SHA256 = (
    "c578e0bce786551ffcbbda65a7367c4802402b8345806a10dd9cbf4ac6d6137f"
)
TRAINING_MANIFEST_SHA256 = (
    "59e1fb519f746b2e9493b3434fda293a1b10250f124377d024a6495d17ab6702"
)
PRODUCTION_MANIFEST_SHA256 = (
    "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
)
EVALUATOR_SHA256 = "e693e41a2c67ee932f6edba345550167dd531fadb3f54497bb3134315078f4af"
PREDECESSOR_AUDIT_SHA256 = (
    "57c78ff73758d073280deb74dca7a30a157018ea0bcbfea50ca37b5df77db805"
)
TRAINER_SHA256 = "78bb5c84f1023f0cb7d539b8d4899fbfc8d8c1ec73cf7b474dd27e123e2b8c72"
OBJECTIVE_SHA256 = "827d56f5af480240347b3211c66ea62f475098798398bd02cf1556544389c937"
POLICY_SHA256 = "a5ddd0b9e9ccc15b65e060b278cefb48872859dbe5b55d7bc08c66f45b005b07"
CONFIG_SHA256 = "e5ee536c596628c7d2f77cb8351bf68d9d7dd33ba45af5db1335266e974bd425"
NEIGHBOR_AUDIT_SHA256 = (
    "790cb6fea51e93659af0c2a06940b5ab8692ca725f982f4804a876cd516c45e7"
)
HYBRID_AUDIT_SHA256 = "2700a4c730e037079c3405f6b99e354b7f12ff56d9f57b658fcfa63b95d2d185"
CPU_SOURCE_MANIFEST_SHA256 = (
    "f036813b1487376b19a90762fb42036b0a268d87339bd50830b3afef9482a238"
)
CPU_SOURCE_SHA256 = {
    "run_completed_attention_response_audits_v1.py": "82fa17fd7d564ccf35c77c53e55a2c6803168c6ffc374e5fa470a3eccf4c54b4",
    "run_completed_attention_response_decode_audit_v1.py": "60dd6d7eff4b292a0a99ff495a89f79ef03656311439c410246e569142a51299",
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
OBJECTIVE_POLICY = {
    "attention_response_compare_precision": "float32",
    "attention_response_epsilon": 1e-08,
    "attention_response_layers": list(range(80)),
    "attention_response_metric": "cosine",
    "attention_response_positions": ["answer", "eos"],
    "attention_response_teacher_precision": "bf16",
    "attention_response_weight": 0.05,
    "ce_questions_per_update": 16,
    "equal_context_weight": 0.5,
    "function": "attention_response_objective_v1.train_update",
    "gradient_clip_norm": 1.0,
    "mse_weight": 0.05,
    "neighbor_margin": 1.0,
    "neighbor_margin_weight": 0.1,
    "supervised_tokens_per_update": 32,
}
EOS_CAVEAT = (
    "The producer omits the terminal EOS ID from generated_ids. This audit verifies "
    "the recorded termination flag and exact forward/cache trace geometry; it cannot "
    "recover the omitted terminal ID from stored rows."
)
SELECTOR_PROVENANCE_CAVEAT = (
    "The frozen selector producer omits per-row experiment_stage and checkpoint_sha256. "
    "All five raw-row/summary products are hash-bound to the terminal development "
    "supervisor and verified candidate checkpoints; this is product-level provenance. "
    "Optional row provenance fields are checked for contradictions when present."
)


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
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
    ).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _require_complete_gates(gates: Any, message: str) -> None:
    require(
        isinstance(gates, dict)
        and len(gates) == 79
        and all(type(passed) is bool for passed in gates.values()),
        message,
    )


def _validate_objective_metrics(metrics: dict[str, Any], label: str) -> None:
    require(
        all(
            _finite_number(metrics.get(field))
            for field in (
                "loss",
                "ce",
                "mse",
                "hinge",
                "mean_margin",
                "minimum_margin",
                "gradient_norm",
                "attention_response",
            )
        )
        and metrics.get("questions") == 16
        and metrics.get("supervised_tokens") == 32
        and metrics["ce"] >= 0.0
        and metrics["mse"] >= 0.0
        and metrics["hinge"] >= 0.0
        and metrics["gradient_norm"] > 0.0
        and metrics["minimum_margin"] <= metrics["mean_margin"]
        and type(metrics.get("eligible_pairs")) is int
        and metrics["eligible_pairs"] >= 2
        and type(metrics.get("active_pairs")) is int
        and 0 <= metrics["active_pairs"] <= metrics["eligible_pairs"]
        and ((metrics["active_pairs"] == 0) == (metrics["hinge"] == 0.0))
        and metrics.get("neighbor_margin") == 1.0
        and metrics.get("neighbor_margin_weight") == 0.1
        and metrics.get("mse_weight") == 0.05
        and metrics.get("equal_context_weight") == 0.5
        and -1e-6 <= metrics["attention_response"] <= 2.0 + 1e-6
        and all(
            metrics.get(field) == expected
            and type(metrics.get(field)) is type(expected)
            for field, expected in {
                "attention_weight": 0.05,
                "attention_cosine_eps": 1e-8,
                "attention_layers": 80,
                "attention_supervised_positions": 32,
                "teacher_prefix_forwards": 2,
                "teacher_suffix_forwards": 16,
                "teacher_layer_position_vectors": 2560,
                "teacher_attention_finite": True,
                "teacher_attention_detached": True,
                "native_cache_retained": False,
            }.items()
        )
        and math.isclose(
            metrics["loss"],
            metrics["ce"]
            + 0.05 * metrics["mse"]
            + 0.1 * metrics["hinge"]
            + 0.05 * metrics["attention_response"],
            rel_tol=1e-6,
            abs_tol=1e-6,
        ),
        label,
    )


def _validate_negative_summary(
    negative: dict[str, Any], *, negatives_sha256: str
) -> None:
    require(
        negative.get("schema_version") == "scale72-neighbor-margin-negative-audit/v1"
        and negative.get("cpu_only") is True
        and negative.get("total_contexts") == 256
        and negative.get("updates") == 128
        and negative.get("context_counts") == {"counterfactual": 128, "original": 128}
        and negative.get("neighbor_negatives_sha256") == negatives_sha256
        and type(negative.get("eligible_pairs")) is int
        and negative["eligible_pairs"] >= 512
        and type(negative.get("min_eligible_per_context")) is int
        and negative["min_eligible_per_context"] > 0
        and type(negative.get("max_eligible_per_context")) is int
        and negative["max_eligible_per_context"] >= negative["min_eligible_per_context"]
        and negative.get("contexts_without_eligible_pairs") == 0
        and negative.get("distinct_string_token_collisions") == 0
        and negative.get("development_or_final_text_used") is False,
        "attention-response negative summary differs",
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
            (
                "synthetic eight-record recall; selected step-0 checkpoint received no "
                "length-adaptation updates; no general-language claim"
            ),
        )
    label = ",".join(f"{length // 1024}K" for length in lengths)
    return (
        True,
        lengths,
        (
            f"synthetic eight-record recall; selected checkpoint received {step} adaptation "
            f"updates spanning {label}; no general-language claim"
        ),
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
        "candidate_policy": HERE / "attention-response-policy-v1.json",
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
        "neighbor_negatives": evidence
        / "neighbor-margin-v1/prepare/neighbor-negatives.json",
        "neighbor_negative_audit": evidence
        / "neighbor-margin-v1/prepare/neighbor-negative-audit.json",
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
    # The pinned lower-LR rejection binds both the inherited evaluator lineage
    # and the shared schedule without transferring frozen schedule contents.
    inherited = audit.get("predecessor_rejection_sha256", {})
    require(
        sha(paths["predecessor_audit"]) == PREDECESSOR_AUDIT_SHA256
        and audit.get("schema_version")
        == "independent-scale72-length-adaptation-development-validation/v1"
        and audit.get("campaign") == "length-adaptation-evaluation-v3"
        and audit.get("protocol_valid") is True
        and audit.get("scientific_acceptance_passed") is False
        and audit.get("verdict") == "REJECTED.json"
        and inherited.get("audit") == sha(paths["evaluator_predecessor_audit"])
        and inherited.get("schedule") == predecessor_schedule
        and audit.get("candidate_train_done_sha256")
        == sha(paths["predecessor_candidate"] / "train/DONE.json")
        and audit.get("selection_sha256")
        == sha(paths["predecessor_evaluation"] / "development/selection.json")
        and audit.get("paired_rows_sha256")
        == sha(paths["predecessor_evaluation"] / "development/paired-rows.jsonl"),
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
    digests = {
        field: schedule
        if field == "neighbor_margin_schedule_sha256"
        else sha(evidence / relative)
        for field, relative in EVIDENCE_POLICY_PATHS.items()
    }
    neighbor = read(evidence / EVIDENCE_POLICY_PATHS["neighbor_margin_audit_sha256"])
    hybrid = read(evidence / EVIDENCE_POLICY_PATHS["hybrid_audit_sha256"])
    require(
        sha(paths["candidate_policy"]) == POLICY_SHA256
        and all(policy.get(field) == digest for field, digest in digests.items())
        and digests["neighbor_margin_audit_sha256"] == NEIGHBOR_AUDIT_SHA256
        and neighbor.get("protocol_valid") is True
        and neighbor.get("scientific_acceptance_passed") is False
        and neighbor.get("verdict") == "REJECTED.json"
        and neighbor.get("raw_rows") == 3840
        and neighbor.get("predecessor_rejection_sha256", {}).get("schedule") == schedule
        and neighbor.get("selection_sha256")
        == digests["neighbor_margin_selection_sha256"]
        and neighbor.get("paired_rows_sha256") == digests["neighbor_margin_rows_sha256"]
        and neighbor.get("candidate_train_done_sha256")
        == digests["neighbor_margin_train_done_sha256"]
        and read(
            evidence / EVIDENCE_POLICY_PATHS["neighbor_margin_prepare_done_sha256"]
        ).get("schedule_sha256")
        == schedule
        and digests["hybrid_audit_sha256"] == HYBRID_AUDIT_SHA256
        and hybrid.get("protocol_valid") is True
        and hybrid.get("rows") == 2048
        and hybrid.get("final_data_used") is False
        and hybrid.get("checkpoint_sha256")
        == neighbor.get("selected_checkpoint_sha256"),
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
            and receipt.get("source_version") == "attention-response-src-v1"
            and receipt.get("source_manifest_sha256") == TRAINING_MANIFEST_SHA256
            and receipt.get("production_manifest_sha256") == PRODUCTION_MANIFEST_SHA256
            and receipt.get("policy_sha256") == POLICY_SHA256
            and receipt.get("predecessor_rejection_sha256") == expected_lineage
            and receipt.get("development_or_final_evaluated") is False
            and receipt.get("status") == status
            and receipt.get("phase") == phase
            and _finite_number(receipt.get("started"))
            and _finite_number(receipt.get("finished"))
            and previous_finished <= receipt["started"] < receipt["finished"]
            and isinstance(completed, list)
            and [row.get("stage") for row in completed] == list(stages),
            "attention-response training terminal receipt differs",
        )
        for row, stage in zip(completed, stages, strict=True):
            require(
                type(row.get("exit_code")) is int and row["exit_code"] == 0,
                "attention-response training exit differs",
            )
            if stage == "independent_preparation":
                require(
                    row.get("audit_sha256") == sha(paths["prepare_audit"]),
                    "attention-response preparation terminal audit differs",
                )
            else:
                exit_path = evidence / f"{CANDIDATE}-{stage}-exit.json"
                require(
                    read(exit_path) == row
                    and row.get("done_sha256")
                    == sha(paths["candidate"] / stage / "DONE.json"),
                    "attention-response training terminal exit binding differs",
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
        "attention_objective_sha256": OBJECTIVE_SHA256,
        "candidate_policy_sha256": POLICY_SHA256,
        "production_manifest_sha256": PRODUCTION_MANIFEST_SHA256,
        "independent_preparation_audit_sha256": sha(paths["prepare_audit"]),
        "completed_neighbor_hybrid_evidence_sha256": _validate_completed_evidence(
            paths
        ),
        **_training_receipt_hashes(paths),
    }


def _validate_candidate_preparation(paths: dict[str, Path]) -> None:
    """Validate immutable schedule reuse and independent neighbor-negative preparation."""
    config, prepared = read(paths["config"]), read(paths["prepare"])
    preparation_audit = read(paths["prepare_audit"])
    policy, parent_audit = read(paths["candidate_policy"]), read(paths["parent_audit"])
    predecessor_done = read(paths["predecessor_candidate"] / "prepare/DONE.json")
    predecessor_schedule_sha = predecessor_done["schedule_sha256"]
    objective_policy = OBJECTIVE_POLICY
    completed_evidence = _validate_completed_evidence(paths)
    require(
        sha(paths["config"]) == CONFIG_SHA256
        and sha(paths["candidate_policy"]) == POLICY_SHA256
        and sha(HERE / "train_attention_response_v1.py") == TRAINER_SHA256
        and sha(HERE / "attention_response_objective_v1.py") == OBJECTIVE_SHA256,
        "frozen attention-response source/config differs",
    )
    require(
        config.get("schema_version") == "scale72-attention-response/v1"
        and config.get("candidate") == CANDIDATE
        and config.get("parent_campaign") == PARENT
        and config.get("policy_sha256") == sha(paths["candidate_policy"])
        and config.get("checkpoint_steps") == list(STEPS)
        and config.get("lr") == 3.75e-6
        and config.get("optimizer_policy")
        == {
            "name": "AdamW",
            "lr": 3.75e-6,
            "eps": 1e-6,
            "weight_decay": 0.001,
            "foreach": False,
        }
        and config.get("objective_policy") == objective_policy
        and config.get("adaptive_candidate") is True
        and config.get("causal_length_claim") is False,
        "attention-response preparation config differs",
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
        policy.get("schema_version") == "scale72-attention-response-policy/v1"
        and policy.get("candidate") == CANDIDATE
        and policy.get("parent_audit_sha256") == sha(paths["parent_audit"])
        and policy.get("parent_adoption_sha256") == sha(paths["adoption"])
        and policy.get("parent_adoption_proof_sha256") == sha(paths["adoption_proof"])
        and policy.get("parent_selection_sha256")
        == sha(paths["parent"] / "development/selection.json")
        and policy.get("parent_config_sha256") == sha(paths["parent"] / "config.json")
        and policy.get("objective") == objective_policy
        and policy.get("objective_script_sha256")
        == sha(HERE / "attention_response_objective_v1.py")
        and policy.get("candidate_script_sha256")
        == sha(HERE / "train_attention_response_v1.py")
        and policy.get("plan_sha256")
        == sha(HERE / "dev-next-iteration-analysis-v11.md")
        and policy.get("rationale_sha256")
        == sha(HERE / "dev-next-iteration-analysis-v11.md")
        and all(
            policy.get(name) == sha(path)
            for name, path in predecessor_artifacts.items()
        )
        and policy.get("parent_length_adaptation_audit_sha256")
        == sha(paths["evaluator_predecessor_audit"])
        and policy.get("parent_length_adaptation_schedule_sha256")
        == predecessor_schedule_sha
        and policy.get("lower_lr_schedule_sha256") == predecessor_schedule_sha
        and parent_audit.get("protocol_valid") is True
        and parent_audit.get("scientific_acceptance_passed") is False,
        "attention-response policy/lineage differs",
    )
    predecessor_config = read(paths["predecessor_candidate"] / "config.json")
    predecessor_normalized = {
        key: value
        for key, value in predecessor_config.items()
        if key
        not in {
            "schema_version",
            "candidate",
            "objective_policy",
            "policy_path",
            "policy_sha256",
            "predecessor_schedule_sha256",
        }
    }
    candidate_normalized = {
        key: value
        for key, value in config.items()
        if key
        not in {
            "schema_version",
            "candidate",
            "objective_policy",
            "policy_path",
            "policy_sha256",
            "predecessor_schedule_sha256",
            "lower_lr_schedule_sha256",
            "neighbor_negatives_sha256",
            "neighbor_negative_audit_sha256",
            "neighbor_margin_schedule_sha256",
        }
    }
    require(
        candidate_normalized == predecessor_normalized
        and config.get("lower_lr_schedule_sha256") == predecessor_schedule_sha
        and prepared.get("lower_lr_schedule_sha256") == predecessor_schedule_sha
        and config.get("neighbor_margin_schedule_sha256") == predecessor_schedule_sha
        and prepared.get("neighbor_margin_schedule_sha256") == predecessor_schedule_sha
        and prepared.get("schedule_sha256") == predecessor_schedule_sha,
        "attention-response predecessor config/schedule differs",
    )
    negatives = paths["neighbor_negatives"]
    negative_audit = paths["neighbor_negative_audit"]
    require(
        prepared.get("schema_version") == "scale72-attention-response/v1"
        and prepared.get("cpu_only") is True
        and prepared.get("cuda_initialized") is False
        and prepared.get("config_sha256") == sha(paths["config"])
        and prepared.get("policy_sha256") == sha(paths["candidate_policy"])
        and prepared.get("schedule_rows") == prepared.get("unique_base_ids") == 128
        and prepared.get("assigned_length_counts")
        == {str(length): 32 for length in LENGTHS}
        and prepared.get("neighbor_negatives_sha256") == sha(negatives)
        and prepared.get("neighbor_negative_audit_sha256") == sha(negative_audit),
        "attention-response preparation receipt differs",
    )
    negative = read(negative_audit)
    _validate_negative_summary(negative, negatives_sha256=sha(negatives))
    require(
        preparation_audit.get("schema_version")
        == "scale72-attention-response-preparation-audit/v1"
        and preparation_audit.get("validation_passed") is True
        and preparation_audit.get("cpu_only") is True
        and preparation_audit.get("cuda_initialized") is False
        and preparation_audit.get("source_version") == "attention-response-src-v1"
        and preparation_audit.get("script_sha256")
        == sha(HERE / "audit_attention_response_preparation_v1.py")
        and preparation_audit.get("trainer_sha256") == TRAINER_SHA256
        and preparation_audit.get("objective_sha256") == OBJECTIVE_SHA256
        and preparation_audit.get("policy_sha256") == POLICY_SHA256
        and preparation_audit.get("completed_neighbor_hybrid_evidence_sha256")
        == completed_evidence
        and preparation_audit.get("production_source_sha256")
        == policy["production_source_sha256"]
        and preparation_audit.get("production_manifest_sha256")
        == PRODUCTION_MANIFEST_SHA256
        and preparation_audit.get("plan_sha256") == policy["plan_sha256"]
        and preparation_audit.get("rationale_sha256") == policy["rationale_sha256"]
        and preparation_audit.get("predecessor_rejection_sha256")
        == {field: sha(path) for field, path in predecessor_artifacts.items()}
        and preparation_audit.get("predecessor_schedule_sha256")
        == predecessor_schedule_sha
        and preparation_audit.get("unique_factual_identities") == 256
        and preparation_audit.get("total_questions") == 2048
        and preparation_audit.get("candidate") == CANDIDATE
        and preparation_audit.get("prepare_done_sha256") == sha(paths["prepare"])
        and preparation_audit.get("config_sha256") == sha(paths["config"])
        and preparation_audit.get("schedule_sha256") == predecessor_schedule_sha
        and preparation_audit.get("neighbor_negatives_sha256") == sha(negatives)
        and preparation_audit.get("neighbor_negative_audit_sha256")
        == sha(negative_audit)
        and preparation_audit.get("negative_records_sha256")
        == negative.get("negative_records_sha256")
        and preparation_audit.get("total_contexts") == 256
        and preparation_audit.get("eligible_pairs") == negative.get("eligible_pairs")
        and preparation_audit.get("skipped_first") == 256
        and preparation_audit.get("skipped_same_color")
        == negative.get("skipped_same_color")
        and preparation_audit.get("minimum_eligible_per_context")
        == negative.get("min_eligible_per_context")
        and preparation_audit.get("maximum_eligible_per_context")
        == negative.get("max_eligible_per_context")
        and preparation_audit.get("contexts_without_eligible_pairs") == 0
        and preparation_audit.get("distinct_string_token_collisions") == 0,
        "attention-response independent preparation audit differs",
    )


def _validate_training(paths: dict[str, Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_candidate_preparation(paths)
    _training_receipt_hashes(paths)
    config, prepared, done = (
        read(paths["config"]),
        read(paths["prepare"]),
        read(paths["train"]),
    )
    preparation_audit, coverage = read(paths["prepare_audit"]), read(paths["coverage"])
    proof = read(paths["proof"])
    parent_audit, policy = read(paths["parent_audit"]), read(paths["candidate_policy"])
    require(
        config.get("schema_version") == "scale72-attention-response/v1"
        and config.get("candidate") == CANDIDATE
        and config.get("parent_campaign") == PARENT
        and config.get("adaptive_candidate") is True
        and config.get("causal_length_claim") is False
        and config.get("checkpoint_steps") == list(STEPS)
        and config.get("lr") == 3.75e-6
        and config.get("development_or_final_evaluated") is False,
        "length-adaptation config differs",
    )
    require(
        config.get("policy_sha256") == sha(paths["candidate_policy"])
        and policy.get("schema_version") == "scale72-attention-response-policy/v1"
        and policy.get("candidate") == CANDIDATE
        and policy.get("parent_campaign") == PARENT
        and policy.get("selected_checkpoint_sha256")
        == config.get("parent_checkpoint_sha256")
        and policy.get("checkpoint_steps") == list(STEPS),
        "candidate policy binding differs",
    )
    require(
        parent_audit.get("protocol_valid") is True
        and parent_audit.get("scientific_acceptance_passed") is False
        and parent_audit.get("verdict") == "REJECTED.json"
        and policy.get("parent_audit_sha256") == sha(paths["parent_audit"]),
        "rejected parent audit binding differs",
    )
    require(
        policy.get("parent_adoption_sha256") == sha(paths["adoption"])
        and policy.get("parent_adoption_proof_sha256") == sha(paths["adoption_proof"])
        and policy.get("parent_selection_sha256")
        == sha(paths["parent"] / "development/selection.json")
        and policy.get("parent_config_sha256") == sha(paths["parent"] / "config.json"),
        "parent lineage binding differs",
    )
    require(
        preparation_audit.get("schema_version")
        == "scale72-attention-response-preparation-audit/v1"
        and preparation_audit.get("candidate") == CANDIDATE
        and preparation_audit.get("validation_passed") is True
        and preparation_audit.get("cpu_only") is True
        and preparation_audit.get("cuda_initialized") is False
        and preparation_audit.get("schedule_rows") == 128
        and preparation_audit.get("unique_base_ids") == 128
        and preparation_audit.get("length_counts")
        == {str(length): 32 for length in LENGTHS}
        and preparation_audit.get("prepare_done_sha256") == sha(paths["prepare"])
        and preparation_audit.get("config_sha256") == sha(paths["config"])
        and preparation_audit.get("questions_per_update") == 16
        and preparation_audit.get("supervised_tokens_per_update") == 32
        and preparation_audit.get("total_supervised_tokens") == 4096
        and preparation_audit.get("development_or_final_text_used") is False
        and preparation_audit.get("captures_or_tensors_written") is False,
        "independent candidate preparation audit differs",
    )
    require(
        prepared.get("cpu_only") is True
        and prepared.get("cuda_initialized") is False
        and prepared.get("schedule_rows") == 128
        and prepared.get("unique_base_ids") == 128
        and prepared.get("assigned_length_counts")
        == {str(length): 32 for length in LENGTHS}
        and prepared.get("questions_per_update") == 16
        and prepared.get("supervised_tokens_per_update") == 32
        and prepared.get("total_supervised_tokens") == 4096
        and prepared.get("config_sha256") == sha(paths["config"])
        and prepared.get("schedule_sha256") == preparation_audit.get("schedule_sha256")
        and prepared.get("base_to_length_assignment_sha256")
        == preparation_audit.get("base_to_length_assignment_sha256")
        and prepared.get("update_order_sha256")
        == preparation_audit.get("update_order_sha256")
        and prepared.get("development_or_final_text_used") is False
        and prepared.get("captures_persisted") is False,
        "candidate preparation evidence differs",
    )
    require(
        len(coverage) == 128
        and [row.get("step") for row in coverage] == list(range(1, 129))
        and len({row.get("base_id") for row in coverage}) == 128
        and Counter(row.get("assigned_length") for row in coverage)
        == Counter({length: 32 for length in LENGTHS})
        and all(
            row.get("questions") == 16 and row.get("supervised_tokens") == 32
            for row in coverage
        ),
        "candidate training coverage differs",
    )
    events = jsonl(paths["events"])
    require(
        len(events) == 128
        and [row.get("step") for row in events] == list(range(1, 129))
        and all(
            isinstance(row.get("case_id"), str)
            and row["case_id"]
            and row.get("base_id") == coverage[index].get("base_id")
            and row.get("assigned_length") == coverage[index].get("assigned_length")
            for index, row in enumerate(events)
        ),
        "attention-response training event order differs",
    )
    for row in events:
        _validate_objective_metrics(
            row.get("metrics", {}), "attention-response event metrics differ"
        )
    expected_checkpoints = {f"step-{step:05d}.pt" for step in STEPS}
    hashes = done.get("checkpoint_sha256")
    require(
        done.get("schema_version") == "scale72-attention-response/v1"
        and done.get("updates") == 128
        and isinstance(hashes, dict)
        and set(hashes) == expected_checkpoints
        and done.get("events_sha256") == sha(paths["events"])
        and done.get("coverage_sha256") == sha(paths["coverage"])
        and done.get("state_proof_sha256") == sha(paths["proof"])
        and done.get("models_sha256") == sha(paths["models"])
        and done.get("training_policy_sha256") == sha(paths["policy"])
        and done.get("smoke_done_sha256") == sha(paths["smoke"])
        and done.get("fresh_parent_checkpoint_loaded_after_smoke") is True
        and done.get("development_or_final_evaluated") is False
        and done.get("captures_persisted") is False,
        "candidate training DONE differs",
    )
    reports = proof.get("reports")
    require(
        proof.get("schema_version") == "scale72-attention-response/v1"
        and proof.get("checkpoint_steps") == list(STEPS)
        and proof.get("all_floating_state_finite") is True
        and proof.get("frozen_state_bit_identical_all_checkpoints") is True
        and proof.get("cross_run_bit_identity_required") is False
        and isinstance(reports, list)
        and [row.get("step") for row in reports] == list(STEPS)
        and all(
            row.get("all_floating_state_finite") is True
            and row.get("frozen_state_bit_identical") is True
            for row in reports
        ),
        "candidate state proof differs",
    )
    smoke, smoke_result = read(paths["smoke"]), read(paths["smoke_result"])
    placement = smoke_result.get("placement", {})
    device_map = placement.get("hf_device_map", {})
    expected_layers = [1] * 27 + [2] * 27 + [3] * 26
    metrics = smoke_result.get("metrics", {})
    require(
        smoke.get("hard_gate_passed") is True
        and smoke.get("result_sha256") == sha(paths["smoke_result"])
        and smoke_result.get("hard_gate_passed") is True
        and smoke_result.get("state_reused_by_train") is False
        and smoke_result.get("state_before", {}).get("all_floating_state_finite")
        is True
        and smoke_result.get("state_after", {}).get("all_floating_state_finite") is True
        and smoke_result.get("state_after", {}).get("frozen_state_bit_identical")
        is True
        and smoke_result.get("residual_state_changed") is True
        and [device_map.get(f"model.layers.{index}") for index in range(80)]
        == expected_layers
        and device_map.get("model.embed_tokens") == 1
        and device_map.get("model.norm") == device_map.get("lm_head") == 3,
        "candidate smoke hard gate differs",
    )
    _validate_objective_metrics(metrics, "candidate smoke objective metrics differ")
    return config, done


def _validate_sources(paths: dict[str, Path]) -> None:
    evaluation_manifest = (
        paths["evidence"]
        / "attention-response-evaluation-src-v1/deployment-manifest.json"
    )
    if not evaluation_manifest.is_file():
        evaluation_manifest = (
            HERE / "deployment-manifest-attention-response-evaluation-v1.json"
        )
    training_manifest = (
        paths["evidence"] / "attention-response-src-v1/deployment-manifest.json"
    )
    require(
        sha(evaluation_manifest) == EVALUATION_MANIFEST_SHA256
        and sha(training_manifest) == TRAINING_MANIFEST_SHA256
        and sha(HERE / "deployment-manifest-v10.json") == PRODUCTION_MANIFEST_SHA256
        and sha(HERE / "evaluate_attention_response_v1.py") == EVALUATOR_SHA256,
        "frozen attention-response deployment manifests differ",
    )
    evaluation_files = read(evaluation_manifest).get("files", {})
    require(
        read(evaluation_manifest).get("version")
        == "attention-response-evaluation-src-v1"
        and set(evaluation_files)
        == {
            "evaluate_attention_response_v1.py",
            "supervise_attention_response_evaluation_v1.py",
        }
        and all(
            sha(HERE / name) == expected for name, expected in evaluation_files.items()
        ),
        "frozen attention-response evaluation sources differ",
    )
    training_files = read(training_manifest).get("files", {})
    require(
        read(training_manifest).get("version") == "attention-response-src-v1"
        and training_files.get("train_attention_response_v1.py") == TRAINER_SHA256
        and training_files.get("attention_response_objective_v1.py") == OBJECTIVE_SHA256
        and training_files.get("policy.json") == POLICY_SHA256,
        "frozen attention-response training sources differ",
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
        and len(candidates) == len(STEPS),
        "selection rule or candidate count differs",
    )
    artifacts: dict[str, str] = {}
    valid: list[dict[str, Any]] = []
    parent_rows = jsonl(paths["parent"] / "development/selection-step-00000.jsonl")
    frozen = {
        row["case"]: tuple(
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
        rows, summary = jsonl(rows_path), read(summary_path)
        require(
            len(rows) == 512 and all(row.get("arm") == "mapped" for row in rows),
            f"selection raw rows differ: {stem}",
        )
        correct: list[bool] = []
        nll: list[float] = []
        ids: set[str] = set()
        for row in rows:
            expected_correct = bool(row.get("terminated")) and (
                contract.normalized(row.get("answer", ""))
                == contract.normalized(row.get("gold", ""))
            )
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
                == frozen[case_id],
                f"selection frozen question geometry differs: {stem}",
            )
            ids.add(case_id)
            correct.append(expected_correct)
            nll.append(float(row["gold_first_token_nll"]))
        require(ids == set(frozen), f"selection frozen question IDs differ: {stem}")
        accuracy, mean_nll = sum(correct) / 512, sum(nll) / 512
        expected_hash = train_done["checkpoint_sha256"][f"step-{expected_step:05d}.pt"]
        require(
            candidate.get("checkpoint_sha256") == expected_hash
            and str(candidate.get("checkpoint", "")).endswith(
                f"step-{expected_step:05d}.pt"
            )
            and candidate.get("validation_errors")
            == summary.get("validation_errors")
            == [],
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
    return selection, artifacts


def _validate_cpu_attempts(
    paths: dict[str, Path], products: dict[str, dict[str, Any]]
) -> dict[str, str]:
    source_version = "completed-attention-response-audit-src-v1"
    manifest_path = paths["evidence"] / source_version / "deployment-manifest.json"
    source_files = {
        name: sha(HERE / name)
        for name in (
            "run_completed_attention_response_audits_v1.py",
            "run_completed_attention_response_decode_audit_v1.py",
        )
    }
    manifest = read(manifest_path)
    require(
        manifest.get("version") == source_version
        and manifest.get("files") == source_files
        and source_files == CPU_SOURCE_SHA256
        and sha(manifest_path) == CPU_SOURCE_MANIFEST_SHA256,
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
        ("completed-cpu-audits", "scale72-attention-response-cpu-audit-attempt/v1"),
        (
            "generated-token-decode-audit",
            "scale72-attention-response-decode-audit-attempt/v1",
        ),
    ):
        reservation = audit_dir / f"{name}-RESERVED.json"
        attempt = read(reservation)
        require(
            not (audit_dir / f"{name}-FAILED.json").exists()
            and attempt.get("schema_version") == schema
            and attempt.get("status") == "reserved"
            and attempt.get("campaign") == EVALUATION
            and attempt.get("cpu_only") is True
            and type(attempt.get("pid")) is int
            and attempt["pid"] > 0
            and type(attempt.get("lock_inode")) is int
            and attempt["lock_inode"] > 0
            and _finite_number(attempt.get("started"))
            and attempt.get("development_supervisor_sha256")
            == sha(paths["development_supervisor"])
            and all(
                attempt.get(field) == value for field, value in source_binding.items()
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
            all(product.get(field) == value for field, value in source_binding.items())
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
        not any(path.exists() for path in final_paths),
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
        and tokenizer.get("production_teacher_forcing_supervision_checked") is True
        and type(tokenizer.get("production_teacher_forcing_answer_eos_pairs_checked"))
        is int
        and tokenizer["production_teacher_forcing_answer_eos_pairs_checked"] == 512
        and tokenizer.get("production_teacher_forcing_packer_sha256")
        == read(manifest_path)["files"][
            "research/router/research/real_kv_transfer/cross_family_training.py"
        ],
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
        "schema_version": "scale72-attention-response-token-geometry-policy/v1",
        "source_version": "completed-attention-response-audit-src-v1",
        "original_v1_failed_condition": "case_source_token_count",
        "stale_metadata_case_count": 256,
        "frozen_paired_case_bytes_changed": False,
        "actual_source_geometry_recomputed": True,
        "actual_paired_raw_geometry_bound": True,
    }
    parent_audit = read(paths["parent_audit"])
    parent_artifacts = parent_audit.get("artifact_sha256", {})
    # The original-host auditor hashes stale IDs in frozen case order.
    stale_ids = [case["id"] for case in read(paths["cases"])]
    require(
        tokenizer.get("schema_version")
        == "scale72-attention-response-development-tokenizer-audit/v1"
        and tokenizer.get("campaign") == EVALUATION
        and tokenizer.get("validation_passed") is True
        and tokenizer.get("cpu_only") is True
        and tokenizer.get("case_count") == tokenizer.get("questions_checked") == 256
        and tokenizer.get("cases_sha256") == sha(paths["cases"])
        and tokenizer.get("parent_paired_cases_sha256")
        == sha(paths["parent"] / "development/paired-cases.json")
        and tokenizer.get("parent_independent_audit_sha256")
        == sha(paths["parent_audit"])
        and tokenizer.get("config_sha256") == sha(paths["config"])
        and tokenizer.get("stale_case_source_metadata_count") == 256
        and tokenizer.get("stale_case_source_metadata_ids_sha256")
        == hash_json(stale_ids)
        and tokenizer.get("parent_post_timing_tokenizer_audit_sha256")
        == sha(paths["parent_tokenizer_audit"])
        and parent_artifacts.get("tokenizer_audit")
        == parent_artifacts.get("post_timing_tokenizer_audit")
        == sha(paths["parent_tokenizer_audit"])
        and tokenizer.get("paired_rows_sha256") == sha(paths["rows"])
        and tokenizer.get("paired_rows_checked") == 3840
        and tokenizer.get("source_context_rows_checked") == 2304
        and tokenizer.get("zero_source_rows_checked") == 1536
        and tokenizer.get("actual_raw_source_target_suffix_geometry_verified") is True
        and tokenizer.get("arm_specific_cache_geometry_verified") is True
        and tokenizer.get("inherited_token_geometry_policy") == expected_geometry
        and tokenizer.get("attention_response_training_preparation") == prepare_audit,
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
            and all(published.get(name) == digest for name, digest in files.items()),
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
        and tokenizer.get("answer_and_eos_supervision_checked") is True
        and tokenizer.get("final_data_bytes_read") is False
        and tokenizer.get("frozen_evaluation_data_sha256") == expected_frozen_data
        and tokenizer.get("excluded_identities_sha256") == sha(excluded_path)
        and tokenizer.get("historical_exclusions") == len(read(excluded_path))
        and tokenizer.get("adoption_sha256") == sha(paths["adoption"])
        and tokenizer.get("preparation_token_audit_sha256")
        == sha(paths["parent_prepare_tokenizer_audit"])
        and tokenizer.get("public_model_manifest_sha256")
        == sha(paths["evidence"] / "public-model-manifest.json")
        and tokenizer.get("staging_done_sha256")
        == sha(paths["evidence"] / "staging-DONE.json")
        and tokenizer.get("dataset_text_or_token_arrays_emitted") is False,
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
        == "scale72-attention-response-checkpoint-hash-validation/v1"
        and checkpoint.get("campaign") == EVALUATION
        and checkpoint.get("validation_passed") is True
        and checkpoint.get("cpu_only") is True
        and checkpoint.get("checkpoint_payloads_rehashed_on_original_host") is True
        and checkpoint.get("checkpoint_payloads_transferred") is False
        and checkpoint.get("train_done_sha256") == sha(paths["train"])
        and isinstance(checkpoint_rows, list)
        and len(checkpoint_rows) == 5
        and {row.get("file"): row.get("sha256") for row in checkpoint_rows}
        == train_done["checkpoint_sha256"]
        and all(
            type(row.get("bytes")) is int and row["bytes"] > 0
            for row in checkpoint_rows
        )
        and checkpoint.get("selection", {}).get("step") == selection["step"]
        and checkpoint.get("selection", {}).get("sha256")
        == selection["checkpoint_sha256"]
        and evaluator_validation.get("candidate") == CANDIDATE
        and evaluator_validation.get("finite_frozen_checkpoint_state_verified") is True
        and evaluator_validation.get("config_sha256") == sha(paths["config"])
        and evaluator_validation.get("checkpoint_sha256")
        == train_done["checkpoint_sha256"]
        and evaluator_validation.get("returned_provenance") == expected_provenance
        and evaluator_validation.get("training_preparation") == prepare_audit
        and evaluator_validation.get("completed_training")
        == expected_completed_training
        and evaluator_validation.get("evaluation_source_manifest_sha256")
        == evaluation_manifest_sha
        and evaluator_validation.get("training_source_manifest_sha256")
        == TRAINING_MANIFEST_SHA256
        and evaluator_validation.get("production_source_manifest_sha256")
        == PRODUCTION_MANIFEST_SHA256
        and evaluator_validation.get("evaluator_sha256") == EVALUATOR_SHA256,
        "original-host checkpoint hash audit differs",
    )
    require(
        checkpoint.get("completed_supervisor_validation") == expected_supervisor,
        "checkpoint audit completed-supervisor binding differs",
    )
    require(
        completed.get("schema_version")
        == "scale72-attention-response-completed-cpu-audits/v1"
        and completed.get("campaign") == EVALUATION
        and completed.get("validation_passed") is True
        and completed.get("cpu_only") is True
        and completed.get("final_completed") is False
        and "final_supervisor_sha256" in completed
        and completed.get("final_supervisor_sha256") is None
        and completed.get("final_data_bytes_read") is False
        and completed.get("development_done_sha256") == sha(paths["development_done"])
        and completed.get("selection_sha256") == sha(paths["selection"])
        and completed.get("provenance_sha256") == sha(paths["provenance"])
        and completed.get("development_supervisor_sha256")
        == sha(paths["development_supervisor"])
        and completed.get("development_exit_sha256") == sha(paths["development_exit"])
        and completed.get("supervisor_status_at_start")
        in {"development_rejected", "development_complete_independent_audit_pending"}
        and completed.get("tokenizer_audit_sha256") == sha(paths["tokenizer_audit"])
        and completed.get("checkpoint_hash_audit_sha256")
        == sha(paths["checkpoint_audit"])
        and completed.get("train_done_sha256") == sha(paths["train"])
        and completed.get("config_sha256") == sha(paths["config"])
        and completed.get("preparation_audit_sha256") == sha(paths["prepare_audit"])
        and completed.get("neighbor_negatives_sha256")
        == sha(paths["neighbor_negatives"])
        and completed.get("neighbor_negative_audit_sha256")
        == sha(paths["neighbor_negative_audit"])
        and completed.get("objective_policy_sha256")
        == hash_json(read(paths["config"])["objective_policy"])
        and completed.get("finite_frozen_checkpoint_state_verified") is True
        and completed.get("evaluation_source_manifest_sha256")
        == evaluation_manifest_sha
        and completed.get("training_source_manifest_sha256") == TRAINING_MANIFEST_SHA256
        and completed.get("production_source_manifest_sha256")
        == PRODUCTION_MANIFEST_SHA256
        and completed.get("evaluator_sha256") == EVALUATOR_SHA256
        and completed.get("evaluator_training_validation_sha256")
        == hash_json(evaluator_validation)
        and completed.get("evaluator_training_provenance") == expected_provenance
        and completed.get("attention_response_training_preparation") == prepare_audit
        and completed.get("completed_supervisor_validation") == expected_supervisor
        and completed.get("source_version")
        == "completed-attention-response-audit-src-v1"
        and completed.get("legacy_root_level_audit_outputs_absent") is True
        and completed.get("inherited_token_geometry_policy") == expected_geometry
        and completed.get("checkpoint_or_tensor_payloads_transferred") is False
        and completed.get("frozen_dataset_contents_transferred") is False,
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
        "schema_version": "scale72-attention-response-token-geometry-policy/v1",
        "source_version": "completed-attention-response-audit-src-v1",
        "frozen_evaluation_outputs_changed": False,
    }
    require(
        decode.get("schema_version")
        == "scale72-attention-response-generated-token-decode-audit/v1"
        and decode.get("campaign") == EVALUATION
        and decode.get("validation_passed") is True
        and decode.get("cpu_only") is True
        and decode.get("final_completed") is False
        and "final_supervisor_sha256" in decode
        and decode.get("final_supervisor_sha256") is None
        and decode.get("final_data_bytes_read") is False
        and decode.get("checkpoint_sha256") == selection["checkpoint_sha256"]
        and decode.get("eos_caveat") == EOS_CAVEAT
        and isinstance(terminal_ids, list)
        and len(terminal_ids) > 0
        and all(type(item) is int and item >= 0 for item in terminal_ids)
        and tokenizer.get("supervised_eos_id") in terminal_ids
        and decode.get("tokenizer", {}).get("public_model_manifest_sha256")
        == sha(paths["evidence"] / "public-model-manifest.json")
        and decode.get("tokenizer", {})
        .get("target_files_sha256", {})
        .get("generation_config.json")
        == target_files.get("generation_config.json")
        and products.get("checkpoints") == 5
        and products.get("rows_per_checkpoint") == 512
        and products.get("total_rows") == 2560
        and products.get("artifact_sha256") == expected_products
        and products.get("decoded_row_sequence_sha256")
        == selection_sequence.hexdigest()
        and products.get("all_answers_redecoded_exactly") is True
        and products.get("all_correctness_recomputed") is True
        and products.get("no_terminal_eos_ids_retained") is True
        and products.get("termination_trace_geometry_valid") is True
        and dev.get("rows") == 3840
        and dev.get("cases") == 256
        and dev.get("rows_per_case") == 15
        and dev.get("rows_sha256") == sha(paths["rows"])
        and dev.get("cases_sha256") == sha(paths["cases"])
        and dev.get("decoded_row_sequence_sha256")
        == _decoded_sequence_sha(jsonl(paths["rows"]))
        and dev.get("all_answers_redecoded_exactly") is True
        and dev.get("all_correctness_recomputed") is True
        and dev.get("no_terminal_eos_ids_retained") is True
        and dev.get("termination_trace_geometry_valid") is True
        and decode.get("attention_response_training_preparation") == prepare_audit
        and decode.get("inherited_token_geometry_policy") == decode_geometry
        and decode.get("script_sha256")
        == sha(HERE / "run_completed_attention_response_decode_audit_v1.py")
        and completed.get("script_sha256")
        == sha(HERE / "run_completed_attention_response_audits_v1.py"),
        "generated-token decode audit differs",
    )
    artifacts = decode.get("artifact_sha256", {})
    require(
        artifacts.get("config") == sha(paths["config"])
        and artifacts.get("train_done") == sha(paths["train"])
        and artifacts.get("selection") == sha(paths["selection"])
        and artifacts.get("development_verdict") == sha(verdict_path)
        and artifacts.get("selected_checkpoint") == selection["checkpoint_sha256"]
        and artifacts.get("development_rows") == sha(paths["rows"])
        and artifacts.get("development_cases") == sha(paths["cases"])
        and artifacts.get("development_done") == sha(paths["development_done"])
        and artifacts.get("development_supervisor")
        == sha(paths["development_supervisor"])
        and artifacts.get("development_exit") == sha(paths["development_exit"])
        and artifacts.get("completed_cpu_audits") == sha(paths["completed_audits"])
        and artifacts.get("development_tokenizer_audit")
        == sha(paths["tokenizer_audit"])
        and artifacts.get("checkpoint_hash_audit") == sha(paths["checkpoint_audit"])
        and artifacts.get("neighbor_negatives") == sha(paths["neighbor_negatives"])
        and artifacts.get("neighbor_negative_audit")
        == sha(paths["neighbor_negative_audit"]),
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
        and provenance.get("parent_paired_cases_sha256")
        == sha(paths["parent"] / "development/paired-cases.json")
        and provenance.get("development_or_final_data_used_for_training") is False
        and [mapping.get(f"model.layers.{index}") for index in range(80)]
        == expected_layers
        and mapping.get("model.embed_tokens") == 1
        and mapping.get("model.norm") == mapping.get("lm_head") == 3
        and placement.get("source_input_device") == "cuda:0"
        and placement.get("mapper_devices") == ["cuda:0"]
        and measurement
        == {
            "fresh_source_prefill": True,
            "cold_metadata": True,
            "native_receiver_h100s": 3,
            "transfer_total_h100s": 4,
            "latency_endpoint": "first-logit",
        }
        and numerical.get("torch_num_threads") == 8
        and numerical.get("float32_matmul_precision") == "highest"
        and numerical.get("cuda_matmul_allow_tf32") is False
        and numerical.get("cuda_visible_devices") == "0,1,2,3",
        "evaluation placement/measurement provenance differs",
    )
    public = read(paths["evidence"] / "public-model-manifest.json")
    staging = read(paths["evidence"] / "staging-DONE.json")
    config = read(paths["config"])
    require(
        staging.get("models") == public
        and public.get("source", {}).get("path") == config.get("source")
        and public.get("target", {}).get("path") == config.get("target")
        and numerical.get("seed") == config.get("seed"),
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
            provenance.get(field) == expected
            for field, expected in expected_provenance.items()
        ),
        "evaluation training provenance differs",
    )
    require(
        receipt.get("campaign") == EVALUATION
        and receipt.get("source_version") == "attention-response-evaluation-src-v1"
        and receipt.get("training_campaign") == CANDIDATE
        and receipt.get("phase") == "development"
        and receipt.get("status") == expected_status
        and receipt.get("evaluation_source_manifest_sha256")
        == EVALUATION_MANIFEST_SHA256
        and receipt.get("training_source_manifest_sha256") == TRAINING_MANIFEST_SHA256
        and receipt.get("production_source_manifest_sha256")
        == PRODUCTION_MANIFEST_SHA256
        and receipt.get("evaluator_sha256") == EVALUATOR_SHA256
        and isinstance(completed, list)
        and len(completed) == 1
        and completed[0] == exit_row
        and exit_row.get("stage") == "development"
        and type(exit_row.get("exit_code")) is int
        and exit_row.get("exit_code") == (0 if accepted else 2)
        and exit_row.get("done_sha256") == sha(paths["development_done"])
        and verified.get("candidate") == CANDIDATE
        and verified.get("config_sha256") == sha(paths["config"])
        and verified.get("train_done_sha256") == sha(paths["train"])
        and verified.get("prepare_done_sha256") == sha(paths["prepare"])
        and verified.get("preparation_audit_sha256") == sha(paths["prepare_audit"])
        and verified.get("smoke_done_sha256") == sha(paths["smoke"])
        and verified.get("checkpoint_sha256") == train_done["checkpoint_sha256"]
        and all(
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
        and verified.get("evaluator_training_provenance") == expected_provenance,
        "development supervisor/exit provenance differs",
    )


def audit(evidence: Path) -> dict[str, Any]:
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
        and Counter(case.get("bucket") for case in cases)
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
        and verdict.get("paired_gates") == summary.get("gates")
        and verdict.get("acceptance_gates") == gates
        and verdict.get("failed_gates")
        == sorted(name for name, passed in gates.items() if not passed)
        and verdict.get("final_has_not_run") is True
        and verdict.get("checkpoint_quality_and_timing_identical") is True
        and verdict.get("adaptive_candidate") is True
        and verdict.get("causal_length_claim") is False,
        "development verdict differs from recomputed gates",
    )
    done = read(paths["development_done"])
    require(
        done.get("schema_version") == "scale72-length-adaptation-evaluation/v1"
        and type(done.get("exit_code")) is int
        and done.get("exit_code") == (0 if accepted else 2)
        and done.get("accepted") is accepted
        and done.get("raw_rows") == 3840
        and done.get("acceptance_gates_nonempty") is True
        and done.get("selection_sha256") == sha(paths["selection"])
        and done.get("paired_cases_sha256") == sha(paths["cases"])
        and done.get("paired_rows_sha256") == sha(paths["rows"])
        and done.get("paired_summary_sha256") == sha(paths["summary"])
        and done.get("verdict") == verdict_path.name
        and done.get("verdict_sha256") == sha(verdict_path),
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
        "completed_neighbor_hybrid_evidence_sha256": _validate_completed_evidence(
            paths
        ),
        "frozen_data_sha256": frozen,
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
