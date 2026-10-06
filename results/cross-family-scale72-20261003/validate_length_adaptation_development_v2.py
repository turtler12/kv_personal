"""Independently validate the length-adaptation development experiment.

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
CANDIDATE = "length-adaptation-v1"
EVALUATION = "length-adaptation-evaluation-v1"
STEPS = (0, 32, 64, 96, 128)
LENGTHS = (1024, 2048, 4096, 8192)
EVALUATION_MANIFEST_SHA256 = "af4169b96faba65fc112aec1c69b85608d5736fc72b0cb616e8a64d1e75a4fb0"
TRAINING_MANIFEST_SHA256 = "14dfb3a61bbe3dddb2035f82005aacaa122181ac4def3756f094eb69cf6ffe23"
PRODUCTION_MANIFEST_SHA256 = "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
EVALUATOR_SHA256 = "26e85d5f820302b26682c61a32c0a8c916550496eb1670366df22b4ed38e3598"
EOS_CAVEAT = (
    "The producer omits the terminal EOS ID from generated_ids. This audit verifies "
    "the recorded termination flag and exact forward/cache trace geometry; it cannot "
    "recover the omitted terminal ID from stored rows."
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
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _decoded_sequence_sha(rows: list[dict[str, Any]], *, step: int | None = None) -> str:
    digest = hashlib.sha256()
    for row in rows:
        fields = ([step] if step is not None else []) + [
            row["case"], *([] if step is not None else [row["arm"], row["repeat"]]),
            row["generated_ids"], row["answer"], row["terminated"],
        ]
        digest.update(json.dumps(fields, separators=(",", ":"), ensure_ascii=False).encode())
    return digest.hexdigest()


def _selection_scope(step: int, coverage: list[dict[str, Any]]) -> tuple[bool, list[int], str]:
    lengths = sorted({int(row["assigned_length"]) for row in coverage
                      if 0 < int(row["step"]) <= step})
    received = step > 0
    if not received:
        return False, [], (
            "synthetic eight-record recall; selected step-0 checkpoint received no "
            "length-adaptation updates; no general-language claim"
        )
    label = ",".join(f"{length // 1024}K" for length in lengths)
    return True, lengths, (
        f"synthetic eight-record recall; selected checkpoint received {step} adaptation "
        f"updates spanning {label}; no general-language claim"
    )


def _paths(evidence: Path) -> dict[str, Path]:
    candidate = evidence / CANDIDATE
    evaluation = evidence / EVALUATION
    parent = evidence / PARENT
    return {
        "evidence": evidence, "candidate": candidate, "evaluation": evaluation,
        "parent": parent, "config": candidate / "config.json",
        "prepare": candidate / "prepare/DONE.json",
        "prepare_audit": candidate / "prepare/independent-audit.json",
        "train": candidate / "train/DONE.json",
        "coverage": candidate / "train/coverage.json",
        "proof": candidate / "train/state-proof.json",
        "models": candidate / "train/models.json",
        "policy": candidate / "train/training-policy.json",
        "smoke": candidate / "smoke/DONE.json",
        "smoke_result": candidate / "smoke/result.json",
        "parent_audit": evidence / "independent-development-validation-v13.json",
        "adoption": parent / "adoption.json",
        "adoption_proof": parent / "adoption-proof.json",
        "candidate_policy": HERE / "length-adaptation-policy-v1.json",
        "selection": evaluation / "development/selection.json",
        "cases": evaluation / "development/paired-cases.json",
        "rows": evaluation / "development/paired-rows.jsonl",
        "summary": evaluation / "development/paired-summary.json",
        "development_done": evaluation / "development/DONE.json",
        "provenance": evaluation / "provenance.json",
        "tokenizer_audit": evaluation / "audits-v2/development-tokenizer-audit.json",
        "checkpoint_audit": evaluation / "audits-v2/checkpoint-hash-validation.json",
        "completed_audits": evaluation / "audits-v2/completed-cpu-audits.json",
        "decode_audit": evaluation / "audits-v2/generated-token-decode-audit.json",
        "parent_tokenizer_audit": evidence / "campaign-v13-development-tokenizer-audit.json",
        "parent_prepare_tokenizer_audit": parent / "prepare/independent-tokenizer-audit.json",
        "v1_failure_manifest": evidence
        / "completed-length-adaptation-cpu-audit-v1-failure-transfer-manifest.json",
        "v1_failure_diagnostic": evidence
        / "length-adaptation-tokenizer-audit-failure-diagnostic.json",
        "development_supervisor": evidence / f"{EVALUATION}-development-supervisor.json",
        "development_exit": evidence / f"{EVALUATION}-development-exit.json",
    }


def _validate_v1_failure(paths: dict[str, Path]) -> dict[str, str]:
    """Bind the failed V1 audit and prove the V2 repair did not replace evidence."""
    manifest = read(paths["v1_failure_manifest"])
    diagnostic = read(paths["v1_failure_diagnostic"])
    run = paths["evidence"] / "completed-length-adaptation-cpu-audit-run-v1"
    expected_failure_files = {
        "completed-length-adaptation-cpu-audit-run-v1/launch.json",
        "completed-length-adaptation-cpu-audit-run-v1/runner.log",
        "completed-length-adaptation-cpu-audit-run-v1/runner.py",
        "completed-length-adaptation-cpu-audit-run-v1/tokenizer-checkpoints-exit.json",
        "completed-length-adaptation-cpu-audit-run-v1/tokenizer-checkpoints-launch.json",
        "completed-length-adaptation-cpu-audit-run-v1/tokenizer-checkpoints.log",
    }
    require(set(manifest.get("files", {})) == expected_failure_files,
            "V1 failure artifact inventory differs")
    for relative, metadata in manifest["files"].items():
        artifact = paths["evidence"] / relative
        require(artifact.is_file()
                and metadata == {"sha256": sha(artifact), "bytes": artifact.stat().st_size},
                f"V1 failure artifact differs: {relative}")
    expected_absent = {
        "checkpoint-hash-validation-v1.json": False,
        "completed-cpu-audits.json": False,
        "development-tokenizer-audit.json": False,
        "generated-token-decode-audit-v1.json": False,
    }
    require(manifest.get("audit_products_present") == expected_absent,
            "V1 failure output inventory differs")
    require(all(not (paths["evaluation"] / name).exists() for name in expected_absent),
            "unexpected V1 CPU audit product exists")
    launch = read(run / "tokenizer-checkpoints-launch.json")
    exit_row = read(run / "tokenizer-checkpoints-exit.json")
    log = (run / "tokenizer-checkpoints.log").read_text()
    remote_root = "/home/ubuntu/cross-family-scale72-20261003"
    require(launch.get("command") == [
        f"{remote_root}/runtime-v2/bin/python", "-u",
        f"{remote_root}/completed-length-adaptation-audit-src-v1/"
        "run_completed_length_adaptation_audits_v1.py",
    ] and exit_row.get("exit_code") == 1
        and exit_row.get("pid") == launch.get("pid")
        and 'ValueError("paired token geometry differs")' in log
        and "completed-length-adaptation-audit-src-v1/"
            "run_completed_length_adaptation_audits_v1.py" in log,
        "V1 failure receipt differs")
    examples = diagnostic.get("examples")
    require(diagnostic.get("cpu_only") is True
            and diagnostic.get("cases") == 256
            and diagnostic.get("case_sha256") == sha(paths["cases"])
            and diagnostic.get("raw_rows_sha256") == sha(paths["rows"])
            and diagnostic.get("failed_condition_counts") == {"case_source_token_count": 256}
            and isinstance(examples, list) and len(examples) == 4
            and {row.get("bucket") for row in examples} == set(LENGTHS)
            and all(row.get("case_source_tokens") == 159
                    and row.get("actual_source_tokens") == row.get("raw_source_tokens")
                    and row.get("failed") == ["case_source_token_count"] for row in examples),
            "V1 failure diagnostic differs")
    return {
        "failure_transfer_manifest": sha(paths["v1_failure_manifest"]),
        "failure_diagnostic": sha(paths["v1_failure_diagnostic"]),
    }


def _validate_parent_data(paths: dict[str, Path]) -> dict[str, str]:
    adoption = read(paths["adoption"])
    inherited = adoption.get("inherited_artifacts", {})
    hashes = read(paths["parent"] / "data/hashes.json")
    require(isinstance(hashes, dict), "parent data hash manifest is invalid")
    for name in ("train.json", "dev.json", "test.json", "warmup.json"):
        path = paths["parent"] / "data" / name
        require(path.is_file() and hashes.get(name) == sha(path), f"parent data hash differs: {name}")
        require(inherited.get("data/" + name) == sha(path), f"adoption data hash differs: {name}")
    require(isinstance(hashes.get("final.json"), str)
            and inherited.get("data/final.json") == hashes["final.json"],
            "parent final-data declaration differs")

    excluded_path = HERE / "historical-excluded-identities.json"
    excluded = set(read(excluded_path))
    owners: dict[str, str] = {}
    for split in ("train", "dev", "test", "warmup"):
        for case in read(paths["parent"] / "data" / f"{split}.json"):
            for field in ("prefix", "wrong_prefix"):
                identity = legacy.identity_hash(case[field])
                require(identity not in excluded, "frozen identity appears in historical exclusions")
                require(identity not in owners or owners[identity] == split,
                        "frozen identity crosses data splits")
                owners[identity] = split
    return {"excluded": sha(excluded_path), "data_hashes": sha(paths["parent"] / "data/hashes.json")}


def _validate_candidate_preparation(paths: dict[str, Path]) -> None:
    """Validate the retrieved real preparation schema without reading its schedule."""
    config, prepared = read(paths["config"]), read(paths["prepare"])
    preparation_audit = read(paths["prepare_audit"])
    policy, parent_audit = read(paths["candidate_policy"]), read(paths["parent_audit"])
    require(config.get("schema_version") == "scale72-length-adaptation/v1"
            and config.get("candidate") == CANDIDATE
            and config.get("parent_campaign") == PARENT
            and config.get("policy_sha256") == sha(paths["candidate_policy"])
            and config.get("checkpoint_steps") == list(STEPS)
            and config.get("adaptive_candidate") is True
            and config.get("causal_length_claim") is False,
            "length-adaptation preparation config differs")
    require(policy.get("schema_version") == "scale72-length-adaptation-policy/v1"
            and policy.get("parent_audit_sha256") == sha(paths["parent_audit"])
            and policy.get("parent_adoption_sha256") == sha(paths["adoption"])
            and policy.get("parent_adoption_proof_sha256") == sha(paths["adoption_proof"])
            and policy.get("parent_selection_sha256")
            == sha(paths["parent"] / "development/selection.json")
            and policy.get("parent_config_sha256") == sha(paths["parent"] / "config.json")
            and parent_audit.get("protocol_valid") is True
            and parent_audit.get("scientific_acceptance_passed") is False,
            "length-adaptation parent policy differs")
    require(prepared.get("schema_version") == "scale72-length-adaptation/v1"
            and prepared.get("cpu_only") is True and prepared.get("cuda_initialized") is False
            and prepared.get("config_sha256") == sha(paths["config"])
            and prepared.get("policy_sha256") == sha(paths["candidate_policy"])
            and prepared.get("schedule_rows") == prepared.get("unique_base_ids") == 128
            and prepared.get("assigned_length_counts") == {str(length): 32 for length in LENGTHS}
            and preparation_audit.get("schema_version")
            == "scale72-length-adaptation-preparation-audit/v1"
            and preparation_audit.get("validation_passed") is True
            and preparation_audit.get("prepare_done_sha256") == sha(paths["prepare"])
            and preparation_audit.get("schedule_sha256") == prepared.get("schedule_sha256")
            and preparation_audit.get("base_to_length_assignment_sha256")
            == prepared.get("base_to_length_assignment_sha256")
            and preparation_audit.get("update_order_sha256") == prepared.get("update_order_sha256"),
            "length-adaptation independent preparation evidence differs")


def _validate_training(paths: dict[str, Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_candidate_preparation(paths)
    config, prepared, done = read(paths["config"]), read(paths["prepare"]), read(paths["train"])
    preparation_audit, coverage = read(paths["prepare_audit"]), read(paths["coverage"])
    proof = read(paths["proof"])
    parent_audit, policy = read(paths["parent_audit"]), read(paths["candidate_policy"])
    require(config.get("schema_version") == "scale72-length-adaptation/v1"
            and config.get("candidate") == CANDIDATE
            and config.get("parent_campaign") == PARENT
            and config.get("adaptive_candidate") is True
            and config.get("causal_length_claim") is False
            and config.get("checkpoint_steps") == list(STEPS)
            and config.get("development_or_final_evaluated") is False,
            "length-adaptation config differs")
    require(config.get("policy_sha256") == sha(paths["candidate_policy"])
            and policy.get("schema_version") == "scale72-length-adaptation-policy/v1"
            and policy.get("candidate") == CANDIDATE
            and policy.get("parent_campaign") == PARENT
            and policy.get("selected_checkpoint_sha256") == config.get("parent_checkpoint_sha256")
            and policy.get("checkpoint_steps") == list(STEPS),
            "candidate policy binding differs")
    require(parent_audit.get("protocol_valid") is True
            and parent_audit.get("scientific_acceptance_passed") is False
            and parent_audit.get("verdict") == "REJECTED.json"
            and policy.get("parent_audit_sha256") == sha(paths["parent_audit"]),
            "rejected parent audit binding differs")
    require(policy.get("parent_adoption_sha256") == sha(paths["adoption"])
            and policy.get("parent_adoption_proof_sha256") == sha(paths["adoption_proof"])
            and policy.get("parent_selection_sha256")
            == sha(paths["parent"] / "development/selection.json")
            and policy.get("parent_config_sha256") == sha(paths["parent"] / "config.json"),
            "parent lineage binding differs")
    require(preparation_audit.get("schema_version")
            == "scale72-length-adaptation-preparation-audit/v1"
            and preparation_audit.get("candidate") == CANDIDATE
            and preparation_audit.get("validation_passed") is True
            and preparation_audit.get("cpu_only") is True
            and preparation_audit.get("cuda_initialized") is False
            and preparation_audit.get("schedule_rows") == 128
            and preparation_audit.get("unique_base_ids") == 128
            and preparation_audit.get("length_counts") == {str(length): 32 for length in LENGTHS}
            and preparation_audit.get("prepare_done_sha256") == sha(paths["prepare"])
            and preparation_audit.get("config_sha256") == sha(paths["config"])
            and preparation_audit.get("questions_per_update") == 16
            and preparation_audit.get("supervised_tokens_per_update") == 32
            and preparation_audit.get("total_supervised_tokens") == 4096
            and preparation_audit.get("development_or_final_text_used") is False
            and preparation_audit.get("captures_or_tensors_written") is False,
            "independent candidate preparation audit differs")
    require(prepared.get("cpu_only") is True and prepared.get("cuda_initialized") is False
            and prepared.get("schedule_rows") == 128 and prepared.get("unique_base_ids") == 128
            and prepared.get("assigned_length_counts") == {str(length): 32 for length in LENGTHS}
            and prepared.get("questions_per_update") == 16
            and prepared.get("supervised_tokens_per_update") == 32
            and prepared.get("total_supervised_tokens") == 4096
            and prepared.get("config_sha256") == sha(paths["config"])
            and prepared.get("schedule_sha256") == preparation_audit.get("schedule_sha256")
            and prepared.get("base_to_length_assignment_sha256")
            == preparation_audit.get("base_to_length_assignment_sha256")
            and prepared.get("update_order_sha256") == preparation_audit.get("update_order_sha256")
            and prepared.get("development_or_final_text_used") is False
            and prepared.get("captures_persisted") is False,
            "candidate preparation evidence differs")
    require(len(coverage) == 128 and [row.get("step") for row in coverage] == list(range(1, 129))
            and len({row.get("base_id") for row in coverage}) == 128
            and Counter(row.get("assigned_length") for row in coverage)
            == Counter({length: 32 for length in LENGTHS})
            and all(row.get("questions") == 16 and row.get("supervised_tokens") == 32
                    for row in coverage),
            "candidate training coverage differs")
    expected_checkpoints = {f"step-{step:05d}.pt" for step in STEPS}
    hashes = done.get("checkpoint_sha256")
    require(done.get("schema_version") == "scale72-length-adaptation/v1"
            and done.get("updates") == 128
            and isinstance(hashes, dict) and set(hashes) == expected_checkpoints
            and isinstance(done.get("events_sha256"), str) and len(done["events_sha256"]) == 64
            and done.get("coverage_sha256") == sha(paths["coverage"])
            and done.get("state_proof_sha256") == sha(paths["proof"])
            and done.get("models_sha256") == sha(paths["models"])
            and done.get("training_policy_sha256") == sha(paths["policy"])
            and done.get("smoke_done_sha256") == sha(paths["smoke"])
            and done.get("fresh_parent_checkpoint_loaded_after_smoke") is True
            and done.get("development_or_final_evaluated") is False
            and done.get("captures_persisted") is False,
            "candidate training DONE differs")
    reports = proof.get("reports")
    require(proof.get("schema_version") == "scale72-length-adaptation/v1"
            and proof.get("checkpoint_steps") == list(STEPS)
            and proof.get("all_floating_state_finite") is True
            and proof.get("frozen_state_bit_identical_all_checkpoints") is True
            and proof.get("cross_run_bit_identity_required") is False
            and isinstance(reports, list) and [row.get("step") for row in reports] == list(STEPS)
            and all(row.get("all_floating_state_finite") is True
                    and row.get("frozen_state_bit_identical") is True for row in reports),
            "candidate state proof differs")
    smoke, smoke_result = read(paths["smoke"]), read(paths["smoke_result"])
    placement = smoke_result.get("placement", {})
    device_map = placement.get("hf_device_map", {})
    expected_layers = [1] * 27 + [2] * 27 + [3] * 26
    metrics = smoke_result.get("metrics", {})
    require(smoke.get("hard_gate_passed") is True
            and smoke.get("result_sha256") == sha(paths["smoke_result"])
            and smoke_result.get("hard_gate_passed") is True
            and smoke_result.get("state_reused_by_train") is False
            and smoke_result.get("state_before", {}).get("all_floating_state_finite") is True
            and smoke_result.get("state_after", {}).get("all_floating_state_finite") is True
            and smoke_result.get("state_after", {}).get("frozen_state_bit_identical") is True
            and smoke_result.get("residual_state_changed") is True
            and [device_map.get(f"model.layers.{index}") for index in range(80)]
            == expected_layers
            and device_map.get("model.embed_tokens") == 1
            and device_map.get("model.norm") == device_map.get("lm_head") == 3
            and all(_finite_number(metrics.get(field))
                    for field in ("loss", "ce", "mse", "gradient_norm"))
            and metrics.get("questions") == 16 and metrics.get("supervised_tokens") == 32,
            "candidate smoke hard gate differs")
    return config, done


def _validate_selection(paths: dict[str, Path], train_done: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    selection = read(paths["selection"])
    candidates = selection.get("candidates")
    require(selection.get("rule")
            == "highest development exact-answer accuracy, then lower first-token NLL, then earliest step"
            and isinstance(candidates, list) and len(candidates) == len(STEPS),
            "selection rule or candidate count differs")
    artifacts: dict[str, str] = {}
    valid: list[dict[str, Any]] = []
    parent_rows = jsonl(paths["parent"] / "development/selection-step-00000.jsonl")
    frozen = {
        row["case"]: tuple(row[field] for field in (
            "bucket", "gold", "counterfactual_gold", "source_tokens",
            "target_prefix_tokens", "suffix_tokens"))
        for row in parent_rows
    }
    require(len(parent_rows) == len(frozen) == 512, "frozen short-context selection differs")
    for expected_step, candidate in zip(STEPS, candidates, strict=True):
        require(candidate.get("step") == expected_step, "selection candidate order differs")
        stem = f"selection-step-{expected_step:05d}"
        rows_path = paths["evaluation"] / "development" / f"{stem}.jsonl"
        summary_path = paths["evaluation"] / "development" / f"{stem}.summary.json"
        rows, summary = jsonl(rows_path), read(summary_path)
        require(len(rows) == 512 and all(row.get("arm") == "mapped" for row in rows),
                f"selection raw rows differ: {stem}")
        correct: list[bool] = []
        nll: list[float] = []
        ids: set[str] = set()
        for row in rows:
            expected_correct = bool(row.get("terminated")) and (
                contract.normalized(row.get("answer", "")) == contract.normalized(row.get("gold", "")))
            require(row.get("correct") is expected_correct, f"selection correctness differs: {stem}")
            require(_finite_number(row.get("gold_first_token_nll"))
                    and float(row["gold_first_token_nll"]) >= 0,
                    f"selection NLL differs: {stem}")
            case_id = row.get("case")
            if not isinstance(case_id, str) or case_id in ids:
                raise ValueError(f"selection row IDs differ: {stem}")
            require(case_id in frozen and tuple(row.get(field) for field in (
                "bucket", "gold", "counterfactual_gold", "source_tokens",
                "target_prefix_tokens", "suffix_tokens")) == frozen[case_id],
                f"selection frozen question geometry differs: {stem}")
            ids.add(case_id)
            correct.append(expected_correct)
            nll.append(float(row["gold_first_token_nll"]))
        require(ids == set(frozen), f"selection frozen question IDs differ: {stem}")
        accuracy, mean_nll = sum(correct) / 512, sum(nll) / 512
        expected_hash = train_done["checkpoint_sha256"][f"step-{expected_step:05d}.pt"]
        require(candidate.get("checkpoint_sha256") == expected_hash
                and str(candidate.get("checkpoint", "")).endswith(f"step-{expected_step:05d}.pt")
                and candidate.get("validation_errors") == summary.get("validation_errors") == [],
                f"selection checkpoint/validation differs: {stem}")
        require(math.isclose(float(candidate.get("accuracy", math.nan)), accuracy, abs_tol=1e-12)
                and math.isclose(float(candidate.get("mean_gold_first_token_nll", math.nan)),
                                 mean_nll, abs_tol=1e-12),
                f"selection metrics differ: {stem}")
        arm = summary.get("arms", {}).get("mapped", {})
        require(arm.get("count") == 512 and arm.get("correct") == sum(correct)
                and math.isclose(float(arm.get("accuracy", math.nan)), accuracy, abs_tol=1e-12)
                and math.isclose(float(arm.get("mean_gold_first_token_nll", math.nan)),
                                 mean_nll, abs_tol=1e-12),
                f"selection summary differs: {stem}")
        require(summary.get("by_arm", {}).get("mapped") == arm,
                f"selection by-arm summary differs: {stem}")
        artifacts[rows_path.name], artifacts[summary_path.name] = sha(rows_path), sha(summary_path)
        valid.append(candidate)
    expected = max(valid, key=lambda item: (
        float(item["accuracy"]), -float(item["mean_gold_first_token_nll"]), -int(item["step"])))
    for field in ("step", "checkpoint", "checkpoint_sha256", "accuracy", "mean_gold_first_token_nll"):
        require(selection.get(field) == expected.get(field), "selected checkpoint violates tie-break rule")
    return selection, artifacts


def _validate_cpu_audits(paths: dict[str, Path], selection: dict[str, Any],
                         train_done: dict[str, Any], verdict_path: Path) -> dict[str, str]:
    require(all(paths[name].is_file() for name in (
        "tokenizer_audit", "checkpoint_audit", "completed_audits", "decode_audit")),
        "completed original-host CPU audit is missing")
    tokenizer = read(paths["tokenizer_audit"])
    checkpoint = read(paths["checkpoint_audit"])
    completed = read(paths["completed_audits"])
    decode = read(paths["decode_audit"])
    parent_tokenizer = read(paths["parent_tokenizer_audit"])
    parent_strict = read(paths["parent_audit"])
    stale_ids = parent_tokenizer.get("stale_case_source_metadata_ids")
    parent_artifacts = parent_strict.get("artifact_sha256", {})
    repair = {
        "schema_version": "scale72-length-adaptation-token-audit-repair/v2",
        "predecessor_source_version": "completed-length-adaptation-audit-src-v1",
        "failed_v1_condition": "case_source_token_count",
        "failed_v1_condition_count": 256,
        "frozen_paired_case_bytes_changed": False,
        "actual_source_geometry_recomputed": True,
        "actual_paired_raw_geometry_bound": True,
    }
    require(tokenizer.get("schema_version")
            == "scale72-length-adaptation-development-tokenizer-audit/v2"
            and tokenizer.get("campaign") == EVALUATION
            and tokenizer.get("validation_passed") is True and tokenizer.get("cpu_only") is True
            and tokenizer.get("case_count") == tokenizer.get("questions_checked") == 256
            and tokenizer.get("cases_sha256") == sha(paths["cases"])
            and tokenizer.get("parent_paired_cases_sha256")
            == sha(paths["parent"] / "development/paired-cases.json")
            and tokenizer.get("parent_independent_audit_sha256") == sha(paths["parent_audit"])
            and tokenizer.get("config_sha256") == sha(paths["config"])
            and isinstance(stale_ids, list) and len(stale_ids) == 256
            and tokenizer.get("stale_case_source_metadata_count") == 256
            and tokenizer.get("stale_case_source_metadata_ids_sha256") == hash_json(stale_ids)
            and tokenizer.get("parent_post_timing_tokenizer_audit_sha256")
            == sha(paths["parent_tokenizer_audit"])
            and parent_artifacts.get("tokenizer_audit")
            == parent_artifacts.get("post_timing_tokenizer_audit")
            == sha(paths["parent_tokenizer_audit"])
            and tokenizer.get("source_metadata_policy") == (
                "Actual source tokens and hashes are recomputed; known stale serialized "
                "source_tokens are retained as immutable V13 evidence and matched to its "
                "successful CPU audit."
            )
            and tokenizer.get("paired_rows_sha256") == sha(paths["rows"])
            and tokenizer.get("paired_rows_checked") == 3840
            and tokenizer.get("source_context_rows_checked") == 2304
            and tokenizer.get("zero_source_rows_checked") == 1536
            and tokenizer.get("actual_raw_source_target_suffix_geometry_verified") is True
            and tokenizer.get("arm_specific_cache_geometry_verified") is True
            and tokenizer.get("audit_repair") == repair,
            "development tokenizer audit differs")
    public = read(paths["evidence"] / "public-model-manifest.json")
    target_files = {row["file"]: row["sha256"] for row in public["target"]["files"]}
    token_models = tokenizer.get("models", {})
    for role in ("source", "target"):
        published = {row["file"]: row["sha256"] for row in public[role]["files"]}
        recorded = token_models.get(role, {})
        files = recorded.get("files_sha256", {})
        require(recorded.get("path") == public[role]["path"]
                and {"config.json", "tokenizer.json", "tokenizer_config.json"} <= set(files)
                and all(published.get(name) == digest for name, digest in files.items()),
                f"tokenizer audit public-model binding differs: {role}")
    adoption = read(paths["adoption"])
    expected_frozen_data = {
        "data/dev.json": sha(paths["parent"] / "data/dev.json"),
        "data/warmup.json": sha(paths["parent"] / "data/warmup.json"),
        "data/final.json": adoption.get("inherited_artifacts", {}).get("data/final.json"),
    }
    excluded_path = HERE / "historical-excluded-identities.json"
    require(tokenizer.get("supervised_eos_generation_config_sha256")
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
            "tokenizer EOS/final-data audit differs")
    checkpoint_rows = checkpoint.get("checkpoints")
    evaluator_validation = checkpoint.get("evaluator_training_validation", {})
    development_receipt = read(paths["development_supervisor"])
    expected_supervisor_validation = {
        "evaluation_source_manifest_sha256": EVALUATION_MANIFEST_SHA256,
        "training_source_manifest_sha256": TRAINING_MANIFEST_SHA256,
        "production_source_manifest_sha256": PRODUCTION_MANIFEST_SHA256,
        "evaluator_sha256": EVALUATOR_SHA256,
        "verified_training_sha256": hash_json(development_receipt.get("verified_training")),
        "development_supervisor_sha256": sha(paths["development_supervisor"]),
    }
    evaluator_provenance = evaluator_validation.get("returned_provenance")
    expected_provenance = {
        "config_sha256": sha(paths["config"]), "train_done_sha256": sha(paths["train"]),
        "state_proof_sha256": sha(paths["proof"]), "smoke_done_sha256": sha(paths["smoke"]),
        "parent_audit_sha256": sha(paths["parent_audit"]),
        "parent_adoption_sha256": sha(paths["adoption"]),
        "public_model_manifest_sha256": sha(paths["evidence"] / "public-model-manifest.json"),
        "staging_done_sha256": sha(paths["evidence"] / "staging-DONE.json"),
        "cpu_tensor_proof_threads": 8,
    }
    require(checkpoint.get("schema_version")
            == "scale72-length-adaptation-checkpoint-hash-validation/v2"
            and checkpoint.get("campaign") == EVALUATION
            and checkpoint.get("validation_passed") is True and checkpoint.get("cpu_only") is True
            and checkpoint.get("checkpoint_payloads_rehashed_on_original_host") is True
            and checkpoint.get("train_done_sha256") == sha(paths["train"])
            and isinstance(checkpoint_rows, list) and len(checkpoint_rows) == 5
            and {row.get("file"): row.get("sha256") for row in checkpoint_rows}
            == train_done["checkpoint_sha256"]
            and all(type(row.get("bytes")) is int and row["bytes"] > 0 for row in checkpoint_rows)
            and checkpoint.get("selection", {}).get("step") == selection["step"]
            and checkpoint.get("selection", {}).get("sha256") == selection["checkpoint_sha256"]
            and evaluator_validation.get("candidate") == CANDIDATE
            and evaluator_validation.get("finite_frozen_checkpoint_state_verified") is True
            and evaluator_validation.get("config_sha256") == sha(paths["config"])
            and evaluator_validation.get("checkpoint_sha256") == train_done["checkpoint_sha256"]
            and evaluator_provenance == expected_provenance
            and evaluator_validation.get("evaluation_source_manifest_sha256")
            == EVALUATION_MANIFEST_SHA256
            and evaluator_validation.get("training_source_manifest_sha256")
            == TRAINING_MANIFEST_SHA256
            and evaluator_validation.get("production_source_manifest_sha256")
            == PRODUCTION_MANIFEST_SHA256
            and evaluator_validation.get("evaluator_sha256") == EVALUATOR_SHA256,
            "original-host checkpoint hash audit differs")
    require(checkpoint.get("completed_supervisor_validation")
            == expected_supervisor_validation,
            "checkpoint audit completed-supervisor binding differs")
    require(completed.get("schema_version")
            == "scale72-length-adaptation-completed-cpu-audits/v2"
            and completed.get("campaign") == EVALUATION
            and completed.get("validation_passed") is True and completed.get("cpu_only") is True
            and completed.get("development_done_sha256") == sha(paths["development_done"])
            and completed.get("selection_sha256") == sha(paths["selection"])
            and completed.get("provenance_sha256") == sha(paths["provenance"])
            and completed.get("development_supervisor_sha256")
            == sha(paths["development_supervisor"])
            and completed.get("development_exit_sha256") == sha(paths["development_exit"])
            and completed.get("supervisor_status_at_start") in {
                "development_rejected", "development_complete_independent_audit_pending"}
            and completed.get("tokenizer_audit_sha256") == sha(paths["tokenizer_audit"])
            and completed.get("checkpoint_hash_audit_sha256") == sha(paths["checkpoint_audit"])
            and completed.get("train_done_sha256") == sha(paths["train"])
            and completed.get("config_sha256") == sha(paths["config"])
            and completed.get("preparation_audit_sha256") == sha(paths["prepare_audit"])
            and completed.get("finite_frozen_checkpoint_state_verified") is True
            and completed.get("evaluation_source_manifest_sha256")
            == evaluator_validation.get("evaluation_source_manifest_sha256")
            and completed.get("training_source_manifest_sha256")
            == evaluator_validation.get("training_source_manifest_sha256")
            and completed.get("production_source_manifest_sha256")
            == evaluator_validation.get("production_source_manifest_sha256")
            and completed.get("evaluator_sha256") == evaluator_validation.get("evaluator_sha256")
            and completed.get("evaluator_training_validation_sha256")
            == hash_json(evaluator_validation)
            and completed.get("evaluator_training_provenance") == expected_provenance
            and completed.get("checkpoint_or_tensor_payloads_transferred") is False
            and completed.get("frozen_dataset_contents_transferred") is False,
            "completed CPU-audit receipt differs")
    require(completed.get("source_version") == "completed-length-adaptation-audit-src-v2"
            and completed.get("predecessor_v1_outputs_absent") is True
            and completed.get("audit_repair") == repair,
            "completed CPU-audit repair provenance differs")
    require(completed.get("completed_supervisor_validation")
            == expected_supervisor_validation,
            "CPU audit completed-supervisor binding differs")
    products = decode.get("selection_products", {})
    dev = decode.get("stages", {}).get("development", {})
    expected_products = {
        name: sha(paths["evaluation"] / "development" / name)
        for step in STEPS for name in (
            f"selection-step-{step:05d}.jsonl", f"selection-step-{step:05d}.summary.json")
    }
    selection_sequence = hashlib.sha256()
    for step in STEPS:
        rows = jsonl(paths["evaluation"] / "development" / f"selection-step-{step:05d}.jsonl")
        for row in rows:
            fields = [step, row["case"], row["generated_ids"], row["answer"], row["terminated"]]
            selection_sequence.update(json.dumps(
                fields, separators=(",", ":"), ensure_ascii=False).encode())
    terminal_ids = decode.get("terminal_eos_ids")
    decode_repair = {
        "schema_version": "scale72-length-adaptation-token-audit-repair/v2",
        "predecessor_source_version": "completed-length-adaptation-audit-src-v1",
        "frozen_evaluation_outputs_changed": False,
    }
    require(decode.get("schema_version")
            == "scale72-length-adaptation-generated-token-decode-audit/v2"
            and decode.get("campaign") == EVALUATION
            and decode.get("validation_passed") is True and decode.get("cpu_only") is True
            and decode.get("checkpoint_sha256") == selection["checkpoint_sha256"]
            and decode.get("eos_caveat") == EOS_CAVEAT
            and isinstance(terminal_ids, list) and len(terminal_ids) > 0
            and all(type(item) is int and item >= 0 for item in terminal_ids)
            and tokenizer.get("supervised_eos_id") in terminal_ids
            and decode.get("tokenizer", {}).get("public_model_manifest_sha256")
            == sha(paths["evidence"] / "public-model-manifest.json")
            and decode.get("tokenizer", {}).get("target_files_sha256", {}).get(
                "generation_config.json") == target_files.get("generation_config.json")
            and all(target_files.get(name) == digest for name, digest in
                    decode.get("tokenizer", {}).get("target_files_sha256", {}).items())
            and products.get("checkpoints") == 5 and products.get("rows_per_checkpoint") == 512
            and products.get("total_rows") == 2560
            and products.get("artifact_sha256") == expected_products
            and products.get("decoded_row_sequence_sha256") == selection_sequence.hexdigest()
            and products.get("all_answers_redecoded_exactly") is True
            and products.get("all_correctness_recomputed") is True
            and products.get("no_terminal_eos_ids_retained") is True
            and products.get("termination_trace_geometry_valid") is True
            and dev.get("rows") == 3840 and dev.get("cases") == 256
            and dev.get("rows_per_case") == 15
            and dev.get("rows_sha256") == sha(paths["rows"])
            and dev.get("cases_sha256") == sha(paths["cases"])
            and dev.get("decoded_row_sequence_sha256")
            == _decoded_sequence_sha(jsonl(paths["rows"]))
            and dev.get("all_answers_redecoded_exactly") is True
            and dev.get("all_correctness_recomputed") is True
            and dev.get("no_terminal_eos_ids_retained") is True
            and dev.get("termination_trace_geometry_valid") is True,
            "generated-token decode audit differs")
    require(decode.get("audit_repair") == decode_repair,
            "generated-token decode repair provenance differs")
    require(decode.get("script_sha256")
            == sha(HERE / "run_completed_length_adaptation_decode_audit_v2.py")
            and completed.get("script_sha256")
            == sha(HERE / "run_completed_length_adaptation_audits_v2.py"),
            "completed CPU audit source differs")
    artifacts = decode.get("artifact_sha256", {})
    require(artifacts.get("config") == sha(paths["config"])
            and artifacts.get("train_done") == sha(paths["train"])
            and artifacts.get("selection") == sha(paths["selection"])
            and artifacts.get("development_verdict") == sha(verdict_path)
            and artifacts.get("selected_checkpoint") == selection["checkpoint_sha256"]
            and artifacts.get("development_rows") == sha(paths["rows"])
            and artifacts.get("development_cases") == sha(paths["cases"]),
            "decode audit artifact binding differs")
    return {name: sha(paths[name]) for name in (
        "tokenizer_audit", "checkpoint_audit", "completed_audits", "decode_audit")}


def _validate_evaluation_provenance(paths: dict[str, Path], selection: dict[str, Any],
                                    train_done: dict[str, Any], accepted: bool) -> None:
    provenance = read(paths["provenance"])
    placement = provenance.get("placement", {})
    mapping = placement.get("hf_device_map", {})
    expected_layers = [1] * 27 + [2] * 27 + [3] * 26
    measurement = provenance.get("measurement_policy", {})
    numerical = provenance.get("numerical_policy", {})
    require(provenance.get("schema_version") == "scale72-length-adaptation-evaluation/v1"
            and provenance.get("selected_checkpoint_sha256") == selection["checkpoint_sha256"]
            and provenance.get("parent_paired_cases_sha256")
            == sha(paths["parent"] / "development/paired-cases.json")
            and provenance.get("development_or_final_data_used_for_training") is False
            and [mapping.get(f"model.layers.{index}") for index in range(80)] == expected_layers
            and mapping.get("model.embed_tokens") == 1
            and mapping.get("model.norm") == mapping.get("lm_head") == 3
            and placement.get("source_input_device") == "cuda:0"
            and placement.get("mapper_devices") == ["cuda:0"]
            and measurement == {
                "fresh_source_prefill": True, "cold_metadata": True,
                "native_receiver_h100s": 3, "transfer_total_h100s": 4,
                "latency_endpoint": "first-logit",
            }
            and numerical.get("torch_num_threads") == 8
            and numerical.get("float32_matmul_precision") == "highest"
            and numerical.get("cuda_matmul_allow_tf32") is False
            and numerical.get("cuda_visible_devices") == "0,1,2,3",
            "evaluation placement/measurement provenance differs")
    public = read(paths["evidence"] / "public-model-manifest.json")
    staging = read(paths["evidence"] / "staging-DONE.json")
    config = read(paths["config"])
    require(staging.get("models") == public
            and public.get("source", {}).get("path") == config.get("source")
            and public.get("target", {}).get("path") == config.get("target"),
            "public model staging binding differs")
    receipt, exit_row = read(paths["development_supervisor"]), read(paths["development_exit"])
    expected_status = ("development_complete_independent_audit_pending"
                       if accepted else "development_rejected")
    completed = receipt.get("completed")
    verified = receipt.get("verified_training", {})
    require(receipt.get("campaign") == EVALUATION
            and receipt.get("source_version") == "length-adaptation-evaluation-src-v1"
            and receipt.get("training_campaign") == CANDIDATE
            and receipt.get("phase") == "development"
            and receipt.get("status") == expected_status
            and receipt.get("evaluation_source_manifest_sha256") == EVALUATION_MANIFEST_SHA256
            and receipt.get("training_source_manifest_sha256") == TRAINING_MANIFEST_SHA256
            and receipt.get("production_source_manifest_sha256") == PRODUCTION_MANIFEST_SHA256
            and receipt.get("evaluator_sha256") == EVALUATOR_SHA256
            and isinstance(completed, list) and len(completed) == 1
            and completed[0] == exit_row
            and exit_row.get("stage") == "development"
            and exit_row.get("exit_code") == (0 if accepted else 2)
            and exit_row.get("done_sha256") == sha(paths["development_done"])
            and verified.get("candidate") == CANDIDATE
            and verified.get("config_sha256") == sha(paths["config"])
            and verified.get("train_done_sha256") == sha(paths["train"])
            and verified.get("prepare_done_sha256") == sha(paths["prepare"])
            and verified.get("preparation_audit_sha256") == sha(paths["prepare_audit"])
            and verified.get("smoke_done_sha256") == sha(paths["smoke"])
            and verified.get("checkpoint_sha256") == train_done["checkpoint_sha256"],
            "development supervisor/exit provenance differs")


def audit(evidence: Path) -> dict[str, Any]:
    paths = _paths(evidence)
    frozen = _validate_parent_data(paths)
    config, train_done = _validate_training(paths)
    selection, selection_artifacts = _validate_selection(paths, train_done)
    require(paths["cases"].read_bytes()
            == (paths["parent"] / "development/paired-cases.json").read_bytes(),
            "paired cases differ from frozen parent bytes")
    cases = jsonl(paths["cases"]) if paths["cases"].suffix == ".jsonl" else read(paths["cases"])
    require(len(cases) == 256 and Counter(case.get("bucket") for case in cases)
            == Counter({length: 64 for length in LENGTHS}),
            "development cases differ")
    legacy._require_shared_bases(cases, expected_bases=8,
                                 cases_per_base_per_bucket=8, label="development")
    contract.CHECKPOINT = selection["checkpoint_sha256"]
    rows = jsonl(paths["rows"])
    indexed = contract.check_rows(rows, cases, stage="development", controls=True)
    require(len(rows) == 3840, "development raw-row count differs")
    metrics = legacy._metrics(rows, cases, indexed, bootstrap=False)
    summary = read(paths["summary"])
    legacy._require_summary(summary, metrics, rows, cases, indexed, label="development")
    gates = legacy._acceptance_gates(
        metrics, rows, cases, indexed,
        development_policy=bool(config.get("development_control_policy", True)),
    )
    accepted = bool(gates) and all(gates.values())
    accepted_path = paths["evaluation"] / "development/ACCEPTED.json"
    rejected_path = paths["evaluation"] / "development/REJECTED.json"
    require(accepted_path.is_file() != rejected_path.is_file(),
            "development requires exactly one verdict")
    verdict_path = accepted_path if accepted_path.is_file() else rejected_path
    verdict = read(verdict_path)
    require(verdict.get("accepted") is accepted
            and verdict.get("selection") == selection
            and verdict.get("paired_gates") == summary.get("gates")
            and verdict.get("acceptance_gates") == gates
            and verdict.get("failed_gates") == sorted(name for name, passed in gates.items() if not passed)
            and verdict.get("final_has_not_run") is True
            and verdict.get("checkpoint_quality_and_timing_identical") is True
            and verdict.get("adaptive_candidate") is True
            and verdict.get("causal_length_claim") is False,
            "development verdict differs from recomputed gates")
    done = read(paths["development_done"])
    require(done.get("schema_version") == "scale72-length-adaptation-evaluation/v1"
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
            "development DONE differs")
    _validate_evaluation_provenance(paths, selection, train_done, accepted)
    v1_failure = _validate_v1_failure(paths)
    cpu_audits = _validate_cpu_audits(paths, selection, train_done, verdict_path)
    selected_step = int(selection["step"])
    selected_received_adaptation, selected_lengths, scope = _selection_scope(
        selected_step, read(paths["coverage"]))
    return {
        "schema_version": "independent-scale72-length-adaptation-development-validation/v1",
        "campaign": EVALUATION, "protocol_valid": True,
        "scientific_acceptance_passed": accepted,
        "driver_accepted": verdict["accepted"], "verdict": verdict_path.name,
        "adaptive_candidate": True, "causal_length_claim": False,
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
        "cpu_audit_repair": {
            "schema_version": "scale72-length-adaptation-token-audit-repair/v2",
            **v1_failure,
        },
        "frozen_data_sha256": frozen,
        "cases": len(cases), "raw_rows": len(rows), "metrics": metrics,
        "acceptance_gates": gates,
        "scope": scope,
        "terminal_eos_id_observation_limitation": EOS_CAVEAT,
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
    print(json.dumps({key: result[key] for key in (
        "protocol_valid", "scientific_acceptance_passed", "verdict", "raw_rows")}, sort_keys=True))


if __name__ == "__main__":
    main()
