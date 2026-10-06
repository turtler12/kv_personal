from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("validate_lower_lr_adaptation_development_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("length_adaptation_validator_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def selection_fixture(tmp_path: Path) -> tuple[Any, dict[str, Path], dict[str, Any]]:
    value = module()
    paths = value._paths(tmp_path)
    checkpoint_hashes = {}
    candidates = []
    parent_rows = [{
        "case": f"question-{row_index:03d}", "bucket": 128,
        "gold": "yes", "counterfactual_gold": "no", "source_tokens": 150,
        "target_prefix_tokens": 128, "suffix_tokens": 15,
    } for row_index in range(512)]
    parent_path = paths["parent"] / "development/selection-step-00000.jsonl"
    parent_path.parent.mkdir(parents=True, exist_ok=True)
    parent_path.write_text("".join(json.dumps(row) + "\n" for row in parent_rows))
    for index, step in enumerate(value.STEPS):
        stem = f"selection-step-{step:05d}"
        rows = []
        correct_count = 300 + index
        for row_index in range(512):
            correct = row_index < correct_count
            rows.append({
                **parent_rows[row_index], "arm": "mapped",
                "answer": "yes" if correct else "no",
                "terminated": True, "correct": correct,
                "gold_first_token_nll": float(5 - index),
            })
        rows_path = paths["evaluation"] / "development" / f"{stem}.jsonl"
        rows_path.parent.mkdir(parents=True, exist_ok=True)
        rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        arm = {
            "count": 512, "correct": correct_count, "accuracy": correct_count / 512,
            "mean_gold_first_token_nll": float(5 - index),
        }
        summary = {"validation_errors": [], "arms": {"mapped": arm}, "by_arm": {"mapped": arm}}
        write(paths["evaluation"] / "development" / f"{stem}.summary.json", summary)
        digest = f"{index + 1:064x}"
        checkpoint_hashes[f"step-{step:05d}.pt"] = digest
        candidates.append({
            "step": step, "checkpoint": f"/remote/step-{step:05d}.pt",
            "checkpoint_sha256": digest, "accuracy": correct_count / 512,
            "mean_gold_first_token_nll": float(5 - index), "validation_errors": [],
        })
    winner = candidates[-1]
    selection = {
        "rule": "highest development exact-answer accuracy, then lower first-token NLL, then earliest step",
        **winner, "candidates": candidates,
    }
    write(paths["selection"], selection)
    return value, paths, {"checkpoint_sha256": checkpoint_hashes}


def test_selection_recomputes_all_2560_rows(tmp_path: Path) -> None:
    value, paths, train_done = selection_fixture(tmp_path)
    selection, products = value._validate_selection(paths, train_done)
    assert selection["step"] == 128
    assert len(products) == 10


def test_selection_rejects_recorded_correctness_tamper(tmp_path: Path) -> None:
    value, paths, train_done = selection_fixture(tmp_path)
    target = paths["evaluation"] / "development/selection-step-00064.jsonl"
    rows = value.jsonl(target)
    rows[7]["correct"] = not rows[7]["correct"]
    target.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="selection correctness differs"):
        value._validate_selection(paths, train_done)


def test_existing_v13_strict_row_contract_rejects_eos_tamper() -> None:
    value = module()
    root = value.DEFAULT_EVIDENCE / value.PARENT
    cases = value.read(root / "development/paired-cases.json")
    rows = value.jsonl(root / "development/paired-rows.jsonl")
    selection = value.read(root / "development/selection.json")
    value.contract.CHECKPOINT = selection["checkpoint_sha256"]
    assert len(value.contract.check_rows(rows, cases, stage="development", controls=True)) == 3840
    tampered = copy.deepcopy(rows)
    tampered[0]["terminated"] = not tampered[0]["terminated"]
    with pytest.raises((AssertionError, ValueError)):
        value.contract.check_rows(tampered, cases, stage="development", controls=True)


def test_real_preparation_metadata_uses_frozen_policy_lineage() -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    value._validate_candidate_preparation(paths)
    config = value.read(paths["config"])
    assert "parent_audit_sha256" not in config
    assert config["policy_sha256"] == value.sha(paths["candidate_policy"])


def test_real_selection_rows_use_case_ids_and_frozen_geometry() -> None:
    value = module()
    row = value.jsonl(
        value.DEFAULT_EVIDENCE / value.PARENT
        / "development/selection-step-00000.jsonl"
    )[0]
    assert "case" in row and "id" not in row
    assert all(field in row for field in (
        "bucket", "gold", "counterfactual_gold", "source_tokens",
        "target_prefix_tokens", "suffix_tokens", "terminated",
    ))


def test_selected_checkpoint_scope_distinguishes_step_zero_and_adapted() -> None:
    value = module()
    coverage = [
        {"step": 1, "assigned_length": 1024},
        {"step": 2, "assigned_length": 8192},
        {"step": 3, "assigned_length": 2048},
    ]
    received, lengths, scope = value._selection_scope(0, coverage)
    assert received is False and lengths == [] and "no length-adaptation updates" in scope
    received, lengths, scope = value._selection_scope(2, coverage)
    assert received is True and lengths == [1024, 8192]
    assert "2 adaptation updates" in scope and "1K,8K" in scope


def cpu_audit_fixture(tmp_path: Path) -> tuple[Any, dict[str, Path], dict[str, Any], Path]:
    value = module()
    paths = value._paths(tmp_path)
    for key in (
        "config", "train", "selection", "cases", "rows", "development_done", "provenance",
        "proof", "smoke", "adoption",
    ):
        path = paths[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n" if path.suffix == ".json" else "{}\n")
    verdict = paths["evaluation"] / "development/REJECTED.json"
    write(verdict, {"accepted": False})
    selected = "a" * 64
    train_done = {"checkpoint_sha256": {
        f"step-{step:05d}.pt": f"{index + 1:064x}"
        for index, step in enumerate(value.STEPS)
    }}
    write(paths["train"], train_done)
    selection = {"step": 64, "checkpoint_sha256": selected}
    write(paths["selection"], selection)
    write(paths["parent"] / "development/paired-cases.json", {})
    write(paths["parent"] / "data/dev.json", {})
    write(paths["parent"] / "data/warmup.json", {})
    write(paths["adoption"], {"inherited_artifacts": {"data/final.json": "f" * 64}})
    stale_ids = [f"case-{index:03d}" for index in range(256)]
    write(paths["parent_tokenizer_audit"], {
        "stale_case_source_metadata_ids": stale_ids,
    })
    parent_tokenizer_sha = value.sha(paths["parent_tokenizer_audit"])
    write(paths["parent_audit"], {"artifact_sha256": {
        "tokenizer_audit": parent_tokenizer_sha,
        "post_timing_tokenizer_audit": parent_tokenizer_sha,
    }})
    generation_sha = "e" * 64
    tokenizer_files = [
        {"file": "config.json", "sha256": "b" * 64},
        {"file": "tokenizer.json", "sha256": "c" * 64},
        {"file": "tokenizer_config.json", "sha256": "d" * 64},
    ]
    write(paths["evidence"] / "public-model-manifest.json", {
        "source": {"path": "/source", "files": tokenizer_files},
        "target": {"path": "/target", "files": tokenizer_files + [
            {"file": "generation_config.json", "sha256": generation_sha}]},
    })
    write(paths["evidence"] / "staging-DONE.json", {})
    write(paths["prepare_audit"], {})
    write(paths["parent_prepare_tokenizer_audit"], {"parent": "frozen-v13"})
    for step in value.STEPS:
        stem = f"selection-step-{step:05d}"
        (paths["evaluation"] / "development" / f"{stem}.jsonl").write_text(json.dumps({
            "case": None, "generated_ids": None, "answer": None, "terminated": None,
        }) + "\n")
        write(paths["evaluation"] / "development" / f"{stem}.summary.json", {})
    paths["rows"].write_text(json.dumps({
        "case": None, "arm": None, "repeat": None,
        "generated_ids": None, "answer": None, "terminated": None,
    }) + "\n")
    write(paths["tokenizer_audit"], {
        "schema_version": "scale72-length-adaptation-development-tokenizer-audit/v2",
        "campaign": value.EVALUATION, "validation_passed": True, "cpu_only": True,
        "case_count": 256, "questions_checked": 256,
        "cases_sha256": value.sha(paths["cases"]),
        "parent_paired_cases_sha256": value.sha(paths["parent"] / "development/paired-cases.json"),
        "parent_independent_audit_sha256": value.sha(paths["parent_audit"]),
        "config_sha256": value.sha(paths["config"]),
        "stale_case_source_metadata_count": 256,
        "stale_case_source_metadata_ids_sha256": value.hash_json(stale_ids),
        "parent_post_timing_tokenizer_audit_sha256": parent_tokenizer_sha,
        "source_metadata_policy": (
            "Actual source tokens and hashes are recomputed; known stale serialized "
            "source_tokens are retained as immutable V13 evidence and matched to its "
            "successful CPU audit."
        ),
        "paired_rows_sha256": value.sha(paths["rows"]),
        "paired_rows_checked": 3840,
        "source_context_rows_checked": 2304,
        "zero_source_rows_checked": 1536,
        "actual_raw_source_target_suffix_geometry_verified": True,
        "arm_specific_cache_geometry_verified": True,
        "audit_repair": {
            "schema_version": "scale72-length-adaptation-token-audit-repair/v2",
            "predecessor_source_version": "completed-length-adaptation-audit-src-v1",
            "failed_v1_condition": "case_source_token_count",
            "failed_v1_condition_count": 256,
            "frozen_paired_case_bytes_changed": False,
            "actual_source_geometry_recomputed": True,
            "actual_paired_raw_geometry_bound": True,
        },
        "supervised_eos_id": 151645,
        "supervised_eos_generation_config_sha256": generation_sha,
        "answer_and_eos_supervision_checked": True, "final_data_bytes_read": False,
        "frozen_evaluation_data_sha256": {
            "data/dev.json": value.sha(paths["parent"] / "data/dev.json"),
            "data/warmup.json": value.sha(paths["parent"] / "data/warmup.json"),
            "data/final.json": "f" * 64,
        },
        "excluded_identities_sha256": value.sha(
            value.HERE / "historical-excluded-identities.json"),
        "historical_exclusions": len(value.read(
            value.HERE / "historical-excluded-identities.json")),
        "adoption_sha256": value.sha(paths["adoption"]),
        "preparation_token_audit_sha256": value.sha(paths["parent_prepare_tokenizer_audit"]),
        "public_model_manifest_sha256": value.sha(
            paths["evidence"] / "public-model-manifest.json"),
        "staging_done_sha256": value.sha(paths["evidence"] / "staging-DONE.json"),
        "dataset_text_or_token_arrays_emitted": False,
        "models": {
            "source": {"path": "/source", "files_sha256": {
                row["file"]: row["sha256"] for row in tokenizer_files}},
            "target": {"path": "/target", "files_sha256": {
                **{row["file"]: row["sha256"] for row in tokenizer_files},
                "generation_config.json": generation_sha}},
        },
    })
    evaluator_validation = {
        "candidate": value.CANDIDATE, "finite_frozen_checkpoint_state_verified": True,
        "config_sha256": value.sha(paths["config"]),
        "checkpoint_sha256": train_done["checkpoint_sha256"],
        "evaluation_source_manifest_sha256": value.EVALUATION_MANIFEST_SHA256,
        "training_source_manifest_sha256": value.TRAINING_MANIFEST_SHA256,
        "production_source_manifest_sha256": value.PRODUCTION_MANIFEST_SHA256,
        "evaluator_sha256": value.EVALUATOR_SHA256,
        "returned_provenance": {
            "config_sha256": value.sha(paths["config"]),
            "train_done_sha256": value.sha(paths["train"]),
            "state_proof_sha256": value.sha(paths["proof"]),
            "smoke_done_sha256": value.sha(paths["smoke"]),
            "parent_audit_sha256": value.sha(paths["parent_audit"]),
            "parent_adoption_sha256": value.sha(paths["adoption"]),
            "public_model_manifest_sha256": value.sha(
                paths["evidence"] / "public-model-manifest.json"),
            "staging_done_sha256": value.sha(paths["evidence"] / "staging-DONE.json"),
            "cpu_tensor_proof_threads": 8,
        },
    }
    write(paths["development_supervisor"], {"verified_training": {"candidate": value.CANDIDATE}})
    write(paths["development_exit"], {})
    supervisor_validation = {
        "evaluation_source_manifest_sha256": value.EVALUATION_MANIFEST_SHA256,
        "training_source_manifest_sha256": value.TRAINING_MANIFEST_SHA256,
        "production_source_manifest_sha256": value.PRODUCTION_MANIFEST_SHA256,
        "evaluator_sha256": value.EVALUATOR_SHA256,
        "verified_training_sha256": value.hash_json({"candidate": value.CANDIDATE}),
        "development_supervisor_sha256": value.sha(paths["development_supervisor"]),
    }
    write(paths["checkpoint_audit"], {
        "schema_version": "scale72-length-adaptation-checkpoint-hash-validation/v2",
        "campaign": value.EVALUATION, "validation_passed": True, "cpu_only": True,
        "checkpoint_payloads_rehashed_on_original_host": True,
        "train_done_sha256": value.sha(paths["train"]),
        "checkpoints": [{"file": name, "sha256": digest, "bytes": 1}
                        for name, digest in train_done["checkpoint_sha256"].items()],
        "selection": {"step": 64, "sha256": selected},
        "evaluator_training_validation": evaluator_validation,
        "completed_supervisor_validation": supervisor_validation,
    })
    write(paths["completed_audits"], {
        "schema_version": "scale72-length-adaptation-completed-cpu-audits/v2",
        "campaign": value.EVALUATION, "validation_passed": True, "cpu_only": True,
        "development_done_sha256": value.sha(paths["development_done"]),
        "selection_sha256": value.sha(paths["selection"]),
        "provenance_sha256": value.sha(paths["provenance"]),
        "development_supervisor_sha256": value.sha(paths["development_supervisor"]),
        "development_exit_sha256": value.sha(paths["development_exit"]),
        "supervisor_status_at_start": "development_rejected",
        "tokenizer_audit_sha256": value.sha(paths["tokenizer_audit"]),
        "checkpoint_hash_audit_sha256": value.sha(paths["checkpoint_audit"]),
        "train_done_sha256": value.sha(paths["train"]),
        "config_sha256": value.sha(paths["config"]),
        "preparation_audit_sha256": value.sha(paths["prepare_audit"]),
        "finite_frozen_checkpoint_state_verified": True,
        "evaluation_source_manifest_sha256": value.EVALUATION_MANIFEST_SHA256,
        "training_source_manifest_sha256": value.TRAINING_MANIFEST_SHA256,
        "production_source_manifest_sha256": value.PRODUCTION_MANIFEST_SHA256,
        "evaluator_sha256": value.EVALUATOR_SHA256,
        "evaluator_training_validation_sha256": value.hash_json(evaluator_validation),
        "evaluator_training_provenance": evaluator_validation["returned_provenance"],
        "checkpoint_or_tensor_payloads_transferred": False,
        "frozen_dataset_contents_transferred": False,
        "source_version": "completed-length-adaptation-audit-src-v2",
        "predecessor_v1_outputs_absent": True,
        "audit_repair": value.read(paths["tokenizer_audit"])["audit_repair"],
        "script_sha256": value.sha(
            value.HERE / "run_completed_length_adaptation_audits_v2.py"),
        "completed_supervisor_validation": supervisor_validation,
    })
    products = {
        name: value.sha(paths["evaluation"] / "development" / name)
        for step in value.STEPS for name in (
            f"selection-step-{step:05d}.jsonl", f"selection-step-{step:05d}.summary.json")
    }
    selection_sequence = __import__("hashlib").sha256()
    for step in value.STEPS:
        selection_sequence.update(json.dumps(
            [step, None, None, None, None], separators=(",", ":")).encode())
    paired_sequence = value._decoded_sequence_sha([{
        "case": None, "arm": None, "repeat": None,
        "generated_ids": None, "answer": None, "terminated": None,
    }])
    write(paths["decode_audit"], {
        "schema_version": "scale72-length-adaptation-generated-token-decode-audit/v2",
        "campaign": value.EVALUATION, "validation_passed": True, "cpu_only": True,
        "checkpoint_sha256": selected, "eos_caveat": value.EOS_CAVEAT,
        "terminal_eos_ids": [151645],
        "audit_repair": {
            "schema_version": "scale72-length-adaptation-token-audit-repair/v2",
            "predecessor_source_version": "completed-length-adaptation-audit-src-v1",
            "frozen_evaluation_outputs_changed": False,
        },
        "tokenizer": {
            "public_model_manifest_sha256": value.sha(
                paths["evidence"] / "public-model-manifest.json"),
            "target_files_sha256": {"generation_config.json": generation_sha},
        },
        "selection_products": {
            "checkpoints": 5, "rows_per_checkpoint": 512, "total_rows": 2560,
            "artifact_sha256": products, "all_answers_redecoded_exactly": True,
            "all_correctness_recomputed": True, "no_terminal_eos_ids_retained": True,
            "termination_trace_geometry_valid": True,
            "decoded_row_sequence_sha256": selection_sequence.hexdigest(),
        },
        "stages": {"development": {
            "rows": 3840, "cases": 256, "rows_per_case": 15,
            "rows_sha256": value.sha(paths["rows"]), "cases_sha256": value.sha(paths["cases"]),
            "all_answers_redecoded_exactly": True, "all_correctness_recomputed": True,
            "no_terminal_eos_ids_retained": True, "termination_trace_geometry_valid": True,
            "decoded_row_sequence_sha256": paired_sequence,
        }},
        "artifact_sha256": {
            "config": value.sha(paths["config"]), "train_done": value.sha(paths["train"]),
            "selection": value.sha(paths["selection"]),
            "development_verdict": value.sha(verdict), "selected_checkpoint": selected,
            "development_rows": value.sha(paths["rows"]),
            "development_cases": value.sha(paths["cases"]),
        },
        "script_sha256": value.sha(
            value.HERE / "run_completed_length_adaptation_decode_audit_v2.py"),
    })
    return value, paths, train_done, verdict


def test_cpu_audits_bind_all_completed_products(tmp_path: Path) -> None:
    value, paths, train_done, verdict = cpu_audit_fixture(tmp_path)
    result = value._validate_cpu_audits(
        paths, {"step": 64, "checkpoint_sha256": "a" * 64}, train_done, verdict)
    assert set(result) == {"tokenizer_audit", "checkpoint_audit", "completed_audits", "decode_audit"}


def test_cpu_audits_reject_checkpoint_hash_tamper(tmp_path: Path) -> None:
    value, paths, train_done, verdict = cpu_audit_fixture(tmp_path)
    audit = value.read(paths["checkpoint_audit"])
    audit["checkpoints"][2]["sha256"] = "0" * 64
    write(paths["checkpoint_audit"], audit)
    receipt = value.read(paths["completed_audits"])
    receipt["checkpoint_hash_audit_sha256"] = value.sha(paths["checkpoint_audit"])
    write(paths["completed_audits"], receipt)
    with pytest.raises(ValueError, match="checkpoint hash audit differs"):
        value._validate_cpu_audits(
            paths, {"step": 64, "checkpoint_sha256": "a" * 64}, train_done, verdict)


def test_cpu_audits_reject_frozen_source_manifest_tamper(tmp_path: Path) -> None:
    value, paths, train_done, verdict = cpu_audit_fixture(tmp_path)
    audit = value.read(paths["checkpoint_audit"])
    audit["evaluator_training_validation"]["evaluation_source_manifest_sha256"] = "0" * 64
    write(paths["checkpoint_audit"], audit)
    with pytest.raises(ValueError, match="checkpoint hash audit differs"):
        value._validate_cpu_audits(
            paths, {"step": 64, "checkpoint_sha256": "a" * 64}, train_done, verdict)


def test_cpu_audits_reject_raw_geometry_count_tamper(tmp_path: Path) -> None:
    value, paths, train_done, verdict = cpu_audit_fixture(tmp_path)
    audit = value.read(paths["tokenizer_audit"])
    audit["source_context_rows_checked"] = 2303
    write(paths["tokenizer_audit"], audit)
    with pytest.raises(ValueError, match="tokenizer audit differs"):
        value._validate_cpu_audits(
            paths, {"step": 64, "checkpoint_sha256": "a" * 64}, train_done, verdict)


def test_cpu_audits_require_parent_preparation_tokenizer_audit(tmp_path: Path) -> None:
    value, paths, train_done, verdict = cpu_audit_fixture(tmp_path)
    audit = value.read(paths["tokenizer_audit"])
    audit["preparation_token_audit_sha256"] = value.sha(paths["prepare_audit"])
    write(paths["tokenizer_audit"], audit)
    with pytest.raises(ValueError, match="EOS/final-data audit differs"):
        value._validate_cpu_audits(
            paths, {"step": 64, "checkpoint_sha256": "a" * 64}, train_done, verdict)


def test_cpu_audits_reject_repair_provenance_tamper(tmp_path: Path) -> None:
    value, paths, train_done, verdict = cpu_audit_fixture(tmp_path)
    audit = value.read(paths["decode_audit"])
    audit["audit_repair"]["frozen_evaluation_outputs_changed"] = True
    write(paths["decode_audit"], audit)
    with pytest.raises(ValueError, match="decode repair provenance differs"):
        value._validate_cpu_audits(
            paths, {"step": 64, "checkpoint_sha256": "a" * 64}, train_done, verdict)


def v1_failure_fixture(tmp_path: Path) -> tuple[Any, dict[str, Path]]:
    value = module()
    paths = value._paths(tmp_path)
    write(paths["cases"], {})
    paths["rows"].parent.mkdir(parents=True, exist_ok=True)
    paths["rows"].write_text("{}\n")
    run = paths["evidence"] / "completed-length-adaptation-cpu-audit-run-v1"
    remote_root = "/home/ubuntu/cross-family-scale72-20261003"
    launch = {
        "command": [
            f"{remote_root}/runtime-v2/bin/python", "-u",
            f"{remote_root}/completed-length-adaptation-audit-src-v1/"
            "run_completed_length_adaptation_audits_v1.py",
        ],
        "pid": 42,
    }
    write(run / "tokenizer-checkpoints-launch.json", launch)
    write(run / "tokenizer-checkpoints-exit.json", {"exit_code": 1, "pid": 42})
    (run / "tokenizer-checkpoints.log").write_text(
        "completed-length-adaptation-audit-src-v1/"
        "run_completed_length_adaptation_audits_v1.py\n"
        'raise ValueError("paired token geometry differs")\n'
    )
    write(run / "launch.json", {})
    (run / "runner.log").write_text("")
    (run / "runner.py").write_text("# preserved runner\n")
    files = {}
    for artifact in run.iterdir():
        relative = str(artifact.relative_to(paths["evidence"]))
        files[relative] = {"sha256": value.sha(artifact), "bytes": artifact.stat().st_size}
    write(paths["v1_failure_manifest"], {
        "files": files,
        "audit_products_present": {
            "checkpoint-hash-validation-v1.json": False,
            "completed-cpu-audits.json": False,
            "development-tokenizer-audit.json": False,
            "generated-token-decode-audit-v1.json": False,
        },
    })
    write(paths["v1_failure_diagnostic"], {
        "cpu_only": True, "cases": 256,
        "case_sha256": value.sha(paths["cases"]),
        "raw_rows_sha256": value.sha(paths["rows"]),
        "failed_condition_counts": {"case_source_token_count": 256},
        "examples": [{
            "bucket": length, "case_source_tokens": 159,
            "actual_source_tokens": length + 31,
            "raw_source_tokens": length + 31,
            "failed": ["case_source_token_count"],
        } for length in value.LENGTHS],
    })
    return value, paths


def test_v1_failure_evidence_is_strictly_bound(tmp_path: Path) -> None:
    value, paths = v1_failure_fixture(tmp_path)
    result = value._validate_v1_failure(paths)
    assert result["failure_transfer_manifest"] == value.sha(paths["v1_failure_manifest"])


def test_v1_failure_rejects_diagnostic_count_tamper(tmp_path: Path) -> None:
    value, paths = v1_failure_fixture(tmp_path)
    diagnostic = value.read(paths["v1_failure_diagnostic"])
    diagnostic["failed_condition_counts"]["case_source_token_count"] = 255
    write(paths["v1_failure_diagnostic"], diagnostic)
    with pytest.raises(ValueError, match="failure diagnostic differs"):
        value._validate_v1_failure(paths)


def test_v1_failure_rejects_unexpected_v1_product(tmp_path: Path) -> None:
    value, paths = v1_failure_fixture(tmp_path)
    write(paths["evaluation"] / "completed-cpu-audits.json", {})
    with pytest.raises(ValueError, match="unexpected V1 CPU audit product"):
        value._validate_v1_failure(paths)


def provenance_fixture(tmp_path: Path) -> tuple[Any, dict[str, Path], dict[str, Any], dict[str, Any]]:
    value = module()
    paths = value._paths(tmp_path)
    config = {"source": "/source", "target": "/target"}
    selection = {"checkpoint_sha256": "a" * 64}
    train_done = {"checkpoint_sha256": {"step-00000.pt": "b" * 64}}
    for key, payload in (
        ("config", config), ("selection", selection), ("train", train_done),
        ("prepare", {}), ("prepare_audit", {}), ("smoke", {}), ("development_done", {}),
    ):
        write(paths[key], payload)
    write(paths["parent"] / "development/paired-cases.json", {})
    public = {"source": {"path": "/source"}, "target": {"path": "/target"}}
    write(paths["evidence"] / "public-model-manifest.json", public)
    write(paths["evidence"] / "staging-DONE.json", {"models": public})
    mapping = {f"model.layers.{index}": ([1] * 27 + [2] * 27 + [3] * 26)[index]
               for index in range(80)}
    mapping.update({"model.embed_tokens": 1, "model.norm": 3, "lm_head": 3})
    write(paths["provenance"], {
        "schema_version": "scale72-length-adaptation-evaluation/v1",
        "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "parent_paired_cases_sha256": value.sha(
            paths["parent"] / "development/paired-cases.json"),
        "development_or_final_data_used_for_training": False,
        "placement": {"hf_device_map": mapping, "source_input_device": "cuda:0",
                      "mapper_devices": ["cuda:0"]},
        "measurement_policy": {
            "fresh_source_prefill": True, "cold_metadata": True,
            "native_receiver_h100s": 3, "transfer_total_h100s": 4,
            "latency_endpoint": "first-logit",
        },
        "numerical_policy": {
            "torch_num_threads": 8, "float32_matmul_precision": "highest",
            "cuda_matmul_allow_tf32": False, "cuda_visible_devices": "0,1,2,3",
        },
    })
    verified = {
        "candidate": value.CANDIDATE, "config_sha256": value.sha(paths["config"]),
        "train_done_sha256": value.sha(paths["train"]),
        "prepare_done_sha256": value.sha(paths["prepare"]),
        "preparation_audit_sha256": value.sha(paths["prepare_audit"]),
        "smoke_done_sha256": value.sha(paths["smoke"]),
        "checkpoint_sha256": train_done["checkpoint_sha256"],
    }
    exit_row = {"stage": "development", "exit_code": 2,
                "done_sha256": value.sha(paths["development_done"])}
    write(paths["development_exit"], exit_row)
    write(paths["development_supervisor"], {
        "campaign": value.EVALUATION, "source_version": "length-adaptation-evaluation-src-v1",
        "training_campaign": value.CANDIDATE, "phase": "development",
        "status": "development_rejected", "completed": [exit_row],
        "evaluation_source_manifest_sha256": value.EVALUATION_MANIFEST_SHA256,
        "training_source_manifest_sha256": value.TRAINING_MANIFEST_SHA256,
        "production_source_manifest_sha256": value.PRODUCTION_MANIFEST_SHA256,
        "evaluator_sha256": value.EVALUATOR_SHA256, "verified_training": verified,
    })
    return value, paths, selection, train_done


def test_evaluation_provenance_rejects_placement_tamper(tmp_path: Path) -> None:
    value, paths, selection, train_done = provenance_fixture(tmp_path)
    value._validate_evaluation_provenance(paths, selection, train_done, False)
    provenance = value.read(paths["provenance"])
    provenance["placement"]["hf_device_map"]["model.layers.0"] = 2
    write(paths["provenance"], provenance)
    with pytest.raises(ValueError, match="placement/measurement"):
        value._validate_evaluation_provenance(paths, selection, train_done, False)


def test_evaluation_provenance_rejects_exit_receipt_tamper(tmp_path: Path) -> None:
    value, paths, selection, train_done = provenance_fixture(tmp_path)
    exit_row = value.read(paths["development_exit"])
    exit_row["exit_code"] = 0
    write(paths["development_exit"], exit_row)
    receipt = value.read(paths["development_supervisor"])
    receipt["completed"] = [exit_row]
    write(paths["development_supervisor"], receipt)
    with pytest.raises(ValueError, match="supervisor/exit"):
        value._validate_evaluation_provenance(paths, selection, train_done, False)
