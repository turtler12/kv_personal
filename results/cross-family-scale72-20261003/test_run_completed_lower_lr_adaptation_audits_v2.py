from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


completed = load("run_completed_lower_lr_adaptation_audits_v2")
decode = load("run_completed_lower_lr_adaptation_decode_audit_v2")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


class FakeTokenizer:
    def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return {1: "blue", 2: "red"}.get(ids[0], "unknown") if ids else ""


def terminal_fixture(tmp_path: Path, *, status: str, exit_code: int) -> None:
    evaluation = tmp_path / completed.EVALUATION
    done = evaluation / "development/DONE.json"
    write(done, {"exit_code": exit_code})
    entry = {
        "stage": "development", "exit_code": exit_code,
        "done_sha256": completed.digest(done),
    }
    write(tmp_path / f"{completed.EVALUATION}-development-exit.json", entry)
    write(tmp_path / f"{completed.EVALUATION}-development-supervisor.json", {
        "status": status, "completed": [entry],
    })


def rows_fixture(tmp_path: Path) -> tuple[Path, Path]:
    cases_path, rows_path = tmp_path / "cases.json", tmp_path / "rows.jsonl"
    cases = [
        {"id": f"case-{index}", "answer": "blue", "wrong_answer": "red"}
        for index in range(256)
    ]
    write(cases_path, cases)
    rows = []
    for case_index, case in enumerate(cases):
        for repeat in range(3):
            for order_index, arm in enumerate(decode.rotated_order(repeat, case_index)):
                rows.append({
                    "case": case["id"], "arm": arm, "repeat": repeat,
                    "order_index": order_index,
                    "measurement": "outer_boundary_cold_source_first_logit",
                    "experiment_stage": "development", "checkpoint_sha256": "a" * 64,
                    "gold": "blue", "counterfactual_gold": "red",
                    "generated_ids": [1], "generated_tokens": [1], "terminated": True,
                    "target_forward_lengths": [100, 10, 1] if arm == "split_native" else [10, 1],
                    "source_tokens": 0 if arm == "native" else 105,
                    "target_prefix_tokens": 100, "suffix_tokens": 10,
                    "target_input_tokens": 110 if arm == "native" else 10,
                    "prefix_cache_tokens": 0 if arm == "native" else 100,
                    "first_result_cache_tokens": 110, "final_cache_tokens": 111,
                    "answer": "blue", "correct": True, "counterfactual_correct": False,
                })
        for control_index, arm in enumerate(decode.CONTROL_ARMS):
            if arm in completed.SOURCE_CONTEXT_ARMS:
                source_tokens, target_input, prefix_cache, first_cache = 105, 10, 100, 110
            elif arm == "wrong_native":
                source_tokens, target_input, prefix_cache, first_cache = 0, 110, 0, 110
            elif arm == "split_native":
                source_tokens, target_input, prefix_cache, first_cache = 0, 10, 100, 110
            else:
                source_tokens, target_input, prefix_cache, first_cache = 0, 20, 0, 20
            rows.append({
                "case": case["id"], "arm": arm, "repeat": 0,
                "order_index": len(decode.TIMING_ARMS) + control_index,
                "measurement": "quality_control_instrumented",
                "experiment_stage": "development", "checkpoint_sha256": "a" * 64,
                "gold": "blue", "counterfactual_gold": "red",
                "generated_ids": [1], "generated_tokens": [1], "terminated": True,
                "target_forward_lengths": [100, 10, 1] if arm == "split_native" else [10, 1],
                "source_tokens": source_tokens, "target_prefix_tokens": 100,
                "suffix_tokens": 10, "target_input_tokens": target_input,
                "prefix_cache_tokens": prefix_cache,
                "first_result_cache_tokens": first_cache, "final_cache_tokens": first_cache + 1,
                "answer": "blue", "correct": True, "counterfactual_correct": False,
            })
    rows_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    return rows_path, cases_path


def test_terminal_development_is_admitted_without_final(tmp_path: Path) -> None:
    terminal_fixture(
        tmp_path, status="development_complete_independent_audit_pending", exit_code=0
    )
    result = completed.terminal_evaluation(tmp_path)
    assert result["status"] == "development_complete_independent_audit_pending"
    assert result["final_completed"] is False


def test_nonterminal_development_is_rejected(tmp_path: Path) -> None:
    write(tmp_path / f"{completed.EVALUATION}-development-supervisor.json", {
        "status": "running", "completed": [],
    })
    with pytest.raises(ValueError, match="not terminal"):
        completed.terminal_evaluation(tmp_path)


def test_decode_all_paired_rows_and_eos_trace(tmp_path: Path) -> None:
    rows, cases = rows_fixture(tmp_path)
    result = decode.audit_rows(
        FakeTokenizer(), rows_path=rows, cases_path=cases,
        expected_stage="development", checkpoint_sha256="a" * 64,
        terminal_ids={99},
    )
    assert result["rows"] == 3840 and result["cases"] == 256
    assert result["correct_rows"] == 3840
    assert result["all_answers_redecoded_exactly"] is True


def test_raw_rows_bind_actual_source_target_suffix_geometry(tmp_path: Path) -> None:
    rows, _ = rows_fixture(tmp_path)
    source = {f"case-{index}": 105 for index in range(256)}
    target = {f"case-{index}": 100 for index in range(256)}
    suffix = {f"case-{index}": 10 for index in range(256)}
    result = completed.verify_paired_raw_geometry(rows, source, target, suffix)
    assert result["paired_rows_checked"] == 3840
    assert result["source_context_rows_checked"] == 2304
    rows_data = decode.jsonl(rows)
    next(row for row in rows_data if row["arm"] == "sparse")["source_tokens"] = 159
    rows.write_text("".join(json.dumps(row) + "\n" for row in rows_data))
    with pytest.raises(ValueError, match="raw-row source geometry"):
        completed.verify_paired_raw_geometry(rows, source, target, suffix)


@pytest.mark.parametrize("mutation", ["answer", "correctness", "ids", "trace", "order"])
def test_decode_rejects_mutated_paired_row(tmp_path: Path, mutation: str) -> None:
    rows_path, cases = rows_fixture(tmp_path)
    rows = decode.jsonl(rows_path)
    if mutation == "answer":
        rows[0]["answer"] = "red"
    elif mutation == "correctness":
        rows[0]["correct"] = False
    elif mutation == "ids":
        rows[0]["generated_ids"] = rows[0]["generated_tokens"] = [99]
    elif mutation == "order":
        rows[0]["order_index"] = 2
    else:
        rows[0]["final_cache_tokens"] = 99
    rows_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    with pytest.raises(ValueError):
        decode.audit_rows(
            FakeTokenizer(), rows_path=rows_path, cases_path=cases,
            expected_stage="development", checkpoint_sha256="a" * 64,
            terminal_ids={99},
        )


def test_all_five_selection_products_are_decoded_and_bound(tmp_path: Path) -> None:
    development = tmp_path / "development"
    development.mkdir()
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint_hashes = {}
    candidates = []
    for step in decode.STEPS:
        checkpoint = checkpoint_dir / f"step-{step:05d}.pt"
        checkpoint.write_bytes(f"checkpoint-{step}".encode())
        checkpoint_hashes[checkpoint.name] = decode.digest(checkpoint)
        candidates.append({
            "step": step, "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_hashes[checkpoint.name],
        })
        stem = f"selection-step-{step:05d}"
        rows = [{
            "case": f"selection-{index}", "arm": "mapped",
            "generated_ids": [1], "generated_tokens": [1], "terminated": True,
            "target_forward_lengths": [10, 1],
            "first_result_cache_tokens": 10, "final_cache_tokens": 11,
            "answer": "blue", "gold": "blue", "counterfactual_gold": "red",
            "correct": True, "counterfactual_correct": False,
        } for index in range(512)]
        (development / f"{stem}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
        )
        write(development / f"{stem}.summary.json", {"rows": 512})
    result = decode.audit_selection_products(
        FakeTokenizer(), development=development, selection={"candidates": candidates},
        terminal_ids={99}, checkpoint_dir=checkpoint_dir,
        checkpoint_sha256=checkpoint_hashes,
    )
    assert result["checkpoints"] == 5 and result["total_rows"] == 2560
    assert len(result["artifact_sha256"]) == 10


def test_selection_rejects_candidate_checkpoint_tamper(tmp_path: Path) -> None:
    development = tmp_path / "development"
    development.mkdir()
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    hashes, candidates = {}, []
    for step in decode.STEPS:
        checkpoint = checkpoint_dir / f"step-{step:05d}.pt"
        checkpoint.write_bytes(str(step).encode())
        hashes[checkpoint.name] = decode.digest(checkpoint)
        candidates.append({"step": step, "checkpoint": str(checkpoint),
                           "checkpoint_sha256": hashes[checkpoint.name]})
        stem = f"selection-step-{step:05d}"
        rows = [{
            "case": f"selection-{index}", "arm": "mapped",
            "generated_ids": [1], "generated_tokens": [1], "terminated": True,
            "target_forward_lengths": [10, 1], "first_result_cache_tokens": 10,
            "final_cache_tokens": 11, "answer": "blue", "gold": "blue",
            "counterfactual_gold": "red", "correct": True,
            "counterfactual_correct": False,
        } for index in range(512)]
        (development / f"{stem}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        write(development / f"{stem}.summary.json", {"rows": 512})
    candidates[2]["checkpoint_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="candidate checkpoint"):
        decode.audit_selection_products(
            FakeTokenizer(), development=development, selection={"candidates": candidates},
            terminal_ids={99}, checkpoint_dir=checkpoint_dir, checkpoint_sha256=hashes,
        )


def test_audit_outputs_are_exclusive(tmp_path: Path) -> None:
    path = tmp_path / "audit.json"
    completed.write(path, {"first": True})
    with pytest.raises(FileExistsError):
        completed.write(path, {"second": True})


def test_generation_eos_uses_first_pinned_id() -> None:
    assert completed.first_generation_eos({"eos_token_id": [151645, 151643]}) == 151645
    with pytest.raises(ValueError, match="generation-config EOS"):
        completed.first_generation_eos({"eos_token_id": []})


def test_paired_ancestry_rejects_parent_or_audit_tamper(tmp_path: Path) -> None:
    cases, parent = tmp_path / "cases.json", tmp_path / "parent.json"
    audit = tmp_path / "audit.json"
    payload = [{"id": "frozen"}]
    write(cases, payload)
    write(parent, payload)
    write(audit, {"artifact_sha256": {"paired_cases": completed.digest(cases)}})
    result = completed.verify_paired_ancestry(cases, parent, audit)
    assert result["cases_sha256"] == completed.digest(cases)
    write(parent, [{"id": "tampered"}])
    with pytest.raises(ValueError, match="frozen V13"):
        completed.verify_paired_ancestry(cases, parent, audit)


def test_source_manifest_rehash_rejects_tamper(tmp_path: Path) -> None:
    source = tmp_path / "source-v1"
    source.mkdir()
    (source / "driver.py").write_text("frozen\n")
    write(source / "deployment-manifest.json", {
        "version": source.name,
        "files": {"driver.py": completed.digest(source / "driver.py")},
    })
    completed.verify_manifest(source, {"driver.py"})
    (source / "driver.py").write_text("tampered\n")
    with pytest.raises(ValueError, match="source file differs"):
        completed.verify_manifest(source, {"driver.py"})


def test_known_stale_source_metadata_matches_parent_cpu_audit(tmp_path: Path) -> None:
    cases = tmp_path / "paired-cases.json"
    audit = tmp_path / "parent-tokenizer-audit.json"
    strict = tmp_path / "parent-independent-audit.json"
    write(cases, [{"id": "a"}, {"id": "b"}])
    stale = ["a", "b"]
    write(audit, {
        "validation_passed": True, "cpu_only": True, "case_count": 2,
        "cases_sha256": completed.digest(cases),
        "stale_case_source_metadata_ids": stale,
    })
    write(strict, {"artifact_sha256": {
        "tokenizer_audit": completed.digest(audit),
        "post_timing_tokenizer_audit": completed.digest(audit),
    }})
    result = completed.verify_stale_source_metadata_precedent(
        cases, ["a", "b"], [10, 20], [100, 200], audit, strict
    )
    assert result["stale_case_source_metadata_count"] == 2
    assert result["stale_case_source_metadata_ids_sha256"] == completed.hash_json(stale)
    parent = completed.read(audit)
    parent["stale_case_source_metadata_ids"] = ["a"]
    write(audit, parent)
    with pytest.raises(ValueError, match="successful V13 CPU audit"):
        completed.verify_stale_source_metadata_precedent(
            cases, ["a", "b"], [10, 20], [100, 200], audit, strict
        )


def test_stale_source_precedent_rejects_self_consistent_unbound_audit(tmp_path: Path) -> None:
    cases = tmp_path / "paired-cases.json"
    audit = tmp_path / "parent-tokenizer-audit.json"
    strict = tmp_path / "parent-independent-audit.json"
    write(cases, [{"id": "a"}])
    write(audit, {
        "validation_passed": True, "cpu_only": True, "case_count": 1,
        "cases_sha256": completed.digest(cases),
        "stale_case_source_metadata_ids": ["a"],
    })
    write(strict, {"artifact_sha256": {
        "tokenizer_audit": "f" * 64, "post_timing_tokenizer_audit": "f" * 64,
    }})
    with pytest.raises(ValueError, match="successful V13 CPU audit"):
        completed.verify_stale_source_metadata_precedent(
            cases, ["a"], [10], [100], audit, strict
        )


def test_completed_supervisor_must_match_current_source_and_training_proof() -> None:
    provenance = {"train_done_sha256": "e" * 64, "state_proof_sha256": "f" * 64}
    current = {
        "evaluation_source_manifest_sha256": "a" * 64,
        "training_source_manifest_sha256": "b" * 64,
        "production_source_manifest_sha256": "c" * 64,
        "evaluator_sha256": "d" * 64,
        "candidate": completed.TRAIN,
        "config_sha256": "1" * 64,
        "checkpoint_sha256": {"step-00000.pt": "2" * 64},
        "returned_provenance": provenance,
        "failed_v2_admission": {
            "source_manifest_sha256": "4" * 64,
            "launch_sha256": "5" * 64,
            "supervisor_log_sha256": "6" * 64,
            "failed_before_gpu_admission": True,
            "output_and_gpu_worker_artifacts_absent": True,
        },
    }
    recorded = {
        "candidate": completed.TRAIN,
        "config_sha256": current["config_sha256"],
        "checkpoint_sha256": current["checkpoint_sha256"],
        "evaluator_training_provenance": provenance,
        "train_done_sha256": provenance["train_done_sha256"],
    }
    admission = {
        "development_receipt_sha256": "3" * 64,
        "development_receipt": {
            **{name: current[name] for name in (
                "evaluation_source_manifest_sha256", "training_source_manifest_sha256",
                "production_source_manifest_sha256", "evaluator_sha256",
            )},
            "verified_training": recorded,
            "failed_v2_admission": dict(current["failed_v2_admission"]),
        },
    }
    result = completed.bind_completed_supervisor_validation(admission, current)
    assert result["verified_training_sha256"] == completed.hash_json(recorded)
    assert result["failed_v2_admission"] == current["failed_v2_admission"]
    admission["development_receipt"]["failed_v2_admission"]["launch_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="failed-v2 admission binding"):
        completed.bind_completed_supervisor_validation(admission, current)
    admission["development_receipt"]["failed_v2_admission"] = dict(current["failed_v2_admission"])
    admission["development_receipt"]["evaluator_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source/evaluator provenance"):
        completed.bind_completed_supervisor_validation(admission, current)
    admission["development_receipt"]["evaluator_sha256"] = current["evaluator_sha256"]
    admission["development_receipt"]["verified_training"][
        "evaluator_training_provenance"
    ] = {"train_done_sha256": "9" * 64}
    with pytest.raises(ValueError, match="verified-training evidence"):
        completed.bind_completed_supervisor_validation(admission, current)


def test_lower_lr_policy_binds_canonical_rejected_predecessor(tmp_path: Path) -> None:
    paths = {
        "audit": tmp_path / "length-adaptation-evaluation-v1/independent-development-validation.json",
        "selection": tmp_path / "length-adaptation-evaluation-v1/development/selection.json",
        "rows": tmp_path / "length-adaptation-evaluation-v1/development/paired-rows.jsonl",
        "train_done": tmp_path / "length-adaptation-v1/train/DONE.json",
        "prepare_done": tmp_path / "length-adaptation-v1/prepare/DONE.json",
        "schedule": tmp_path / "length-adaptation-v1/prepare/schedule.json",
    }
    for name, path in paths.items():
        if name != "audit":
            write(path, {"name": name})
    write(paths["audit"], {
        "protocol_valid": True, "scientific_acceptance_passed": False,
        "verdict": "REJECTED.json", "raw_rows": 3840,
        "selected_adaptation_step": 64,
        "selection_sha256": completed.digest(paths["selection"]),
        "paired_rows_sha256": completed.digest(paths["rows"]),
        "candidate_train_done_sha256": completed.digest(paths["train_done"]),
    })
    write(tmp_path / "length-adaptation-evaluation-v1-development-supervisor.json", {
        "status": "development_rejected",
    })
    write(tmp_path / "length-adaptation-evaluation-v1-development-exit.json", {
        "exit_code": 2,
    })
    field_names = {
        "audit": "parent_length_adaptation_audit_sha256",
        "selection": "parent_length_adaptation_selection_sha256",
        "rows": "parent_length_adaptation_rows_sha256",
        "train_done": "parent_length_adaptation_train_done_sha256",
        "prepare_done": "parent_length_adaptation_prepare_done_sha256",
        "schedule": "parent_length_adaptation_schedule_sha256",
    }
    policy = {field_names[name]: completed.digest(path) for name, path in paths.items()}
    policy_path = tmp_path / "length-adaptation-src-v2/policy.json"
    write(policy_path, policy)
    result = completed.verify_predecessor_rejection(tmp_path)
    assert result["artifact_sha256"]["audit"] == completed.digest(paths["audit"])
    write(paths["selection"], {"tampered": True})
    with pytest.raises(ValueError, match="policy predecessor binding"):
        completed.verify_predecessor_rejection(tmp_path)
