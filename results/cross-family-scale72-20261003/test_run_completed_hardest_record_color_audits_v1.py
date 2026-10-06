from __future__ import annotations
import importlib.util
import json
import sys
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


completed = load("run_completed_hardest_record_color_audits_v1")
decode = load("run_completed_hardest_record_color_decode_audit_v1")


@pytest.fixture(autouse=True)
def synthetic_runtime_pins(monkeypatch):
    for name in ("EVALUATION_MANIFEST_SHA256", "CONFIG_SHA256", "TRAIN_DONE_SHA256"):
        monkeypatch.setattr(completed, name, "a" * 64)
    monkeypatch.setattr(
        completed,
        "CHECKPOINT_SHA256",
        {f"step-{step:05d}.pt": "b" * 64 for step in completed.STEPS},
    )
    monkeypatch.setattr(
        completed, "RECORD_ORDER_CONFIG_SHA256", completed.RECORD_ORDER_CONFIG_SHA256
    )


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def preparation_fixture(root: Path, module: Any = completed) -> dict[str, Any]:
    trainer = load("train_hardest_record_color_v1")
    objective = load("hardest_record_color_objective_v1")
    train = root / module.TRAIN
    config_path = train / "config.json"
    config = module.read(config_path) if config_path.exists() else {}
    schedule, records, negatives = ([], [], [])
    contexts = list(trainer.CONTEXT_ORDER)
    for step in range(1, 129):
        identity = f"{step:064x}"
        base_id = f"synthetic-{step}"
        base_hash = module.hashlib.sha256(base_id.encode()).hexdigest()
        length = module.LENGTHS[(step - 1) // 32]
        permutation, draws = objective.deterministic_permutation_record(identity)
        schedule.append(
            {
                "update": step,
                "base_id": base_id,
                "assigned_length": length,
                "counterfactual": {"id": base_id + "-counterfactual"},
                "case": {
                    "id": base_id,
                    "original_identity": identity,
                    "wrong_identity": f"{step + 128:064x}",
                    "source_tokens": length + 1,
                    "target_prefix_tokens": length,
                },
            }
        )
        records.append(
            {
                "update": step,
                "base_id_sha256": base_hash,
                "original_identity": identity,
                "wrong_identity": f"{step + 128:064x}",
                "assigned_length": length,
                "context_order": contexts,
                "permutation": list(permutation),
                "permutation_draws": draws,
                "permutation_sha256": module.hash_json(list(permutation)),
                "questions_per_context": 8,
                "supervised_tokens_per_context": 16,
                "source_tokens": [length + 1] * 4,
                "target_tokens": [length] * 4,
            }
        )
        negatives.extend(
            (
                {
                    "update": step,
                    "base_id_sha256": base_hash,
                    "context": context,
                    "eligible_count": 8,
                    "total_negatives": 16,
                    "min_negatives": 2,
                    "max_negatives": 2,
                    "ordered_candidates_sha256": "c" * 64,
                }
                for context in contexts
            )
        )
    paths = {
        "record_order_augmentations_sha256": train
        / "prepare/record-order-augmentations.json",
        "record_order_augmentation_audit_sha256": train
        / "prepare/record-order-augmentation-audit.json",
        "hardest_color_negatives_sha256": train
        / "prepare/hardest-color-negatives.json",
        "hardest_color_negative_audit_sha256": train
        / "prepare/hardest-color-negative-audit.json",
    }
    write(train / "prepare/schedule.json", schedule)
    write(paths["record_order_augmentations_sha256"], records)
    write(
        paths["record_order_augmentation_audit_sha256"],
        trainer._augmentation_audit(
            records, module.digest(paths["record_order_augmentations_sha256"])
        ),
    )
    write(paths["hardest_color_negatives_sha256"], negatives)
    negative_audit = {
        "schema_version": "scale72-hardest-record-color-negative-audit/v1",
        "cpu_only": True,
        "total_contexts": 512,
        "updates": 128,
        "context_counts": {name: 128 for name in contexts},
        "eligible_questions": 4096,
        "total_negatives": 8192,
        "min_negatives": 2,
        "max_negatives": 2,
        "min_eligible_per_context": 8,
        "max_eligible_per_context": 8,
        "contexts_without_eligible_questions": 0,
        "distinct_string_token_collisions": 0,
        "negative_records_sha256": module.hash_json(negatives),
        "hardest_color_negatives_sha256": module.digest(
            paths["hardest_color_negatives_sha256"]
        ),
        "development_or_final_text_used": False,
    }
    write(paths["hardest_color_negative_audit_sha256"], negative_audit)
    hashes = {name: module.digest(path) for name, path in paths.items()}
    policy = {
        "augmentation": trainer.AUGMENTATION_POLICY,
        "objective": trainer.OBJECTIVE_POLICY,
        "neighbor_margin_schedule_sha256": module.digest(
            train / "prepare/schedule.json"
        ),
    }
    write(root / "hardest-record-color-src-v1/policy.json", policy)
    config.update(
        hashes,
        augmentation=trainer.AUGMENTATION_POLICY,
        schema_version="scale72-hardest-record-color/v1",
        source="frozen-source",
        objective_policy=trainer.OBJECTIVE_POLICY,
    )
    policy_path = root / "hardest-record-color-src-v1/policy.json"
    config.update(
        candidate=module.TRAIN,
        policy_path=str(policy_path),
        policy_sha256=module.digest(policy_path),
    )
    prior = {
        **config,
        "candidate": "record-order-v1",
        "schema_version": "scale72-record-order/v1",
        "objective_policy": {},
        "policy_path": "old",
        "policy_sha256": "old",
        "neighbor_negatives_sha256": "old",
        "neighbor_negative_audit_sha256": "old",
    }
    del prior["hardest_color_negatives_sha256"]
    del prior["hardest_color_negative_audit_sha256"]
    prior_path = root / "record-order-v1/config.json"
    write(prior_path, prior)
    module.RECORD_ORDER_CONFIG_SHA256 = module.digest(prior_path)
    for name in (
        "schedule.json",
        "record-order-augmentations.json",
        "record-order-augmentation-audit.json",
    ):
        path = root / "record-order-v1/prepare" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((train / "prepare" / name).read_bytes())
    write(config_path, config)
    prepared = {
        **hashes,
        "augmentation": trainer.AUGMENTATION_POLICY,
        "config_sha256": module.digest(config_path),
        "schedule_sha256": policy["neighbor_margin_schedule_sha256"],
    }
    write(train / "prepare/DONE.json", prepared)
    audit = {
        **hashes,
        "validation_passed": True,
        "cpu_only": True,
        "cuda_initialized": False,
        "prepare_done_sha256": module.digest(train / "prepare/DONE.json"),
        "config_sha256": module.digest(config_path),
        "schedule_sha256": policy["neighbor_margin_schedule_sha256"],
        "augmentation_policy_sha256": module.hash_json(trainer.AUGMENTATION_POLICY),
        "augmentation_records_sha256": module.hash_json(records),
        "negative_records_sha256": module.hash_json(negatives),
    }
    audit["record_order_config_comparison"] = module._config_comparison(
        config,
        prior,
        module.digest(prior_path),
        str(policy_path),
        module.digest(policy_path),
        hashes["hardest_color_negatives_sha256"],
        hashes["hardest_color_negative_audit_sha256"],
        trainer.OBJECTIVE_POLICY,
    )
    events = []
    coverage = []
    for item, record in zip(schedule, records, strict=True):
        base = item["base_id"]
        ids = [
            base,
            base + "-counterfactual",
            base + "-record-order",
            base + "-record-order-counterfactual",
        ]
        hashed = [module.hashlib.sha256(v.encode()).hexdigest() for v in ids]
        events.append(
            {
                "step": item["update"],
                "base_id_sha256": hashed[0],
                "case_id_sha256": hashed[0],
                "counterfactual_case_id_sha256": hashed[1],
                "context_id_sha256": hashed,
                "augmentation_record_sha256": module.hash_json(record),
                "metrics": {"eligible_questions": 32, "total_negatives": 64},
            }
        )
        coverage.append({"base_id_sha256": hashed[0]})
    (train / "train").mkdir(exist_ok=True)
    (train / "train/events.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in events)
    )
    write(train / "train/coverage.json", coverage)
    write(
        train / "smoke/result.json",
        {
            k: v
            for k, v in events[96].items()
            if k
            in (
                "base_id_sha256",
                "case_id_sha256",
                "counterfactual_case_id_sha256",
                "context_id_sha256",
            )
        },
    )
    write(train / "prepare/independent-audit.json", audit)
    return module.verify_record_order_preparation(root, config)


def selection_product_hashes(development: Path) -> dict[str, dict[str, str]]:
    return {
        str(step): {
            "rows": completed.digest(development / f"selection-step-{step:05d}.jsonl"),
            "summary": completed.digest(
                development / f"selection-step-{step:05d}.summary.json"
            ),
        }
        for step in completed.STEPS
    }


class FakeTokenizer:
    def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return {1: "blue", 2: "red"}.get(ids[0], "unknown") if ids else ""


def terminal_fixture(tmp_path: Path, *, status: str, exit_code: int) -> None:
    evaluation = tmp_path / completed.EVALUATION
    write(evaluation / "provenance.json", {})
    done = evaluation / "development/DONE.json"
    write(done, {"exit_code": exit_code})
    entry = {
        "stage": "development",
        "exit_code": exit_code,
        "done_sha256": completed.digest(done),
    }
    write(tmp_path / f"{completed.EVALUATION}-development-exit.json", entry)
    write(
        tmp_path / f"{completed.EVALUATION}-development-supervisor.json",
        {
            "status": status,
            "completed": [entry],
            "phase": "development",
            "campaign": completed.EVALUATION,
            "source_version": "hardest-record-color-evaluation-src-v1",
            "evaluation_source_manifest_sha256": "a" * 64,
        },
    )


def rows_fixture(tmp_path: Path) -> tuple[Path, Path]:
    cases_path, rows_path = (tmp_path / "cases.json", tmp_path / "rows.jsonl")
    cases = [
        {"id": f"case-{index}", "answer": "blue", "wrong_answer": "red"}
        for index in range(256)
    ]
    write(cases_path, cases)
    rows = []
    for case_index, case in enumerate(cases):
        for repeat in range(3):
            for order_index, arm in enumerate(decode.rotated_order(repeat, case_index)):
                rows.append(
                    {
                        "case": case["id"],
                        "arm": arm,
                        "repeat": repeat,
                        "order_index": order_index,
                        "measurement": "outer_boundary_cold_source_first_logit",
                        "experiment_stage": "development",
                        "checkpoint_sha256": "a" * 64,
                        "gold": "blue",
                        "counterfactual_gold": "red",
                        "generated_ids": [1],
                        "generated_tokens": [1],
                        "terminated": True,
                        "target_forward_lengths": [100, 10, 1]
                        if arm == "split_native"
                        else [10, 1],
                        "source_tokens": 0 if arm == "native" else 105,
                        "target_prefix_tokens": 100,
                        "suffix_tokens": 10,
                        "target_input_tokens": 110 if arm == "native" else 10,
                        "prefix_cache_tokens": 0 if arm == "native" else 100,
                        "first_result_cache_tokens": 110,
                        "final_cache_tokens": 111,
                        "answer": "blue",
                        "correct": True,
                        "counterfactual_correct": False,
                    }
                )
        for control_index, arm in enumerate(decode.CONTROL_ARMS):
            if arm in completed.SOURCE_CONTEXT_ARMS:
                source_tokens, target_input, prefix_cache, first_cache = (
                    105,
                    10,
                    100,
                    110,
                )
            elif arm == "wrong_native":
                source_tokens, target_input, prefix_cache, first_cache = (
                    0,
                    110,
                    0,
                    110,
                )
            elif arm == "split_native":
                source_tokens, target_input, prefix_cache, first_cache = (
                    0,
                    10,
                    100,
                    110,
                )
            else:
                source_tokens, target_input, prefix_cache, first_cache = (0, 20, 0, 20)
            rows.append(
                {
                    "case": case["id"],
                    "arm": arm,
                    "repeat": 0,
                    "order_index": len(decode.TIMING_ARMS) + control_index,
                    "measurement": "quality_control_instrumented",
                    "experiment_stage": "development",
                    "checkpoint_sha256": "a" * 64,
                    "gold": "blue",
                    "counterfactual_gold": "red",
                    "generated_ids": [1],
                    "generated_tokens": [1],
                    "terminated": True,
                    "target_forward_lengths": [100, 10, 1]
                    if arm == "split_native"
                    else [10, 1],
                    "source_tokens": source_tokens,
                    "target_prefix_tokens": 100,
                    "suffix_tokens": 10,
                    "target_input_tokens": target_input,
                    "prefix_cache_tokens": prefix_cache,
                    "first_result_cache_tokens": first_cache,
                    "final_cache_tokens": first_cache + 1,
                    "answer": "blue",
                    "correct": True,
                    "counterfactual_correct": False,
                }
            )
    rows_path.write_text(
        "".join((json.dumps(row, sort_keys=True) + "\n" for row in rows))
    )
    return (rows_path, cases_path)


def test_terminal_development_is_admitted_without_final(tmp_path: Path) -> None:
    terminal_fixture(
        tmp_path, status="development_complete_independent_audit_pending", exit_code=0
    )
    result = completed.terminal_evaluation(tmp_path)
    assert result["status"] == "development_complete_independent_audit_pending"
    assert result["final_completed"] is False


@pytest.mark.parametrize(
    "artifact",
    [
        "final",
        "-final-supervisor.json",
        "-final-exit.json",
        "-final-launch-reserved.json",
        "-final-FAILED.json",
    ],
)
def test_development_only_audit_refuses_any_final_artifact(
    tmp_path: Path, artifact: str
) -> None:
    terminal_fixture(
        tmp_path, status="development_complete_independent_audit_pending", exit_code=0
    )
    path = (
        tmp_path / completed.EVALUATION / "final"
        if artifact == "final"
        else tmp_path / (completed.EVALUATION + artifact)
    )
    if artifact == "final":
        path.mkdir()
    else:
        path.write_text("do not read final artifact\n")
    with pytest.raises(ValueError, match="refuses final artifacts"):
        completed.terminal_evaluation(tmp_path)


def test_nonterminal_development_is_rejected(tmp_path: Path) -> None:
    write(
        tmp_path / f"{completed.EVALUATION}-development-supervisor.json",
        {"status": "running", "completed": []},
    )
    with pytest.raises(ValueError, match="not terminal"):
        completed.terminal_evaluation(tmp_path)


def test_decode_all_paired_rows_and_eos_trace(tmp_path: Path) -> None:
    rows, cases = rows_fixture(tmp_path)
    result = decode.audit_rows(
        FakeTokenizer(),
        rows_path=rows,
        cases_path=cases,
        expected_stage="development",
        checkpoint_sha256="a" * 64,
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
    next((row for row in rows_data if row["arm"] == "sparse"))["source_tokens"] = 159
    rows.write_text("".join((json.dumps(row) + "\n" for row in rows_data)))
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
    rows_path.write_text(
        "".join((json.dumps(row, sort_keys=True) + "\n" for row in rows))
    )
    with pytest.raises(ValueError):
        decode.audit_rows(
            FakeTokenizer(),
            rows_path=rows_path,
            cases_path=cases,
            expected_stage="development",
            checkpoint_sha256="a" * 64,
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
        candidates.append(
            {
                "step": step,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": checkpoint_hashes[checkpoint.name],
            }
        )
        stem = f"selection-step-{step:05d}"
        rows = [
            {
                "case": f"selection-{index}",
                "arm": "mapped",
                "generated_ids": [1],
                "generated_tokens": [1],
                "terminated": True,
                "target_forward_lengths": [10, 1],
                "first_result_cache_tokens": 10,
                "final_cache_tokens": 11,
                "answer": "blue",
                "gold": "blue",
                "counterfactual_gold": "red",
                "correct": True,
                "counterfactual_correct": False,
            }
            for index in range(512)
        ]
        (development / f"{stem}.jsonl").write_text(
            "".join((json.dumps(row, sort_keys=True) + "\n" for row in rows))
        )
        write(development / f"{stem}.summary.json", {"rows": 512})
    result = decode.audit_selection_products(
        FakeTokenizer(),
        development=development,
        selection={"candidates": candidates},
        terminal_ids={99},
        checkpoint_dir=checkpoint_dir,
        checkpoint_sha256=checkpoint_hashes,
        terminal_products=selection_product_hashes(development),
    )
    assert result["checkpoints"] == 5 and result["total_rows"] == 2560
    assert len(result["artifact_sha256"]) == 10


def test_selection_rejects_candidate_checkpoint_tamper(tmp_path: Path) -> None:
    development = tmp_path / "development"
    development.mkdir()
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    hashes, candidates = ({}, [])
    for step in decode.STEPS:
        checkpoint = checkpoint_dir / f"step-{step:05d}.pt"
        checkpoint.write_bytes(str(step).encode())
        hashes[checkpoint.name] = decode.digest(checkpoint)
        candidates.append(
            {
                "step": step,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": hashes[checkpoint.name],
            }
        )
        stem = f"selection-step-{step:05d}"
        rows = [
            {
                "case": f"selection-{index}",
                "arm": "mapped",
                "generated_ids": [1],
                "generated_tokens": [1],
                "terminated": True,
                "target_forward_lengths": [10, 1],
                "first_result_cache_tokens": 10,
                "final_cache_tokens": 11,
                "answer": "blue",
                "gold": "blue",
                "counterfactual_gold": "red",
                "correct": True,
                "counterfactual_correct": False,
            }
            for index in range(512)
        ]
        (development / f"{stem}.jsonl").write_text(
            "".join((json.dumps(row) + "\n" for row in rows))
        )
        write(development / f"{stem}.summary.json", {"rows": 512})
    candidates[2]["checkpoint_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="candidate checkpoint"):
        decode.audit_selection_products(
            FakeTokenizer(),
            development=development,
            selection={"candidates": candidates},
            terminal_ids={99},
            checkpoint_dir=checkpoint_dir,
            checkpoint_sha256=hashes,
            terminal_products=selection_product_hashes(development),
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
    cases, parent = (tmp_path / "cases.json", tmp_path / "parent.json")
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
    write(
        source / "deployment-manifest.json",
        {
            "version": source.name,
            "files": {"driver.py": completed.digest(source / "driver.py")},
        },
    )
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
    write(
        audit,
        {
            "validation_passed": True,
            "cpu_only": True,
            "case_count": 2,
            "cases_sha256": completed.digest(cases),
            "stale_case_source_metadata_ids": stale,
        },
    )
    write(
        strict,
        {
            "artifact_sha256": {
                "tokenizer_audit": completed.digest(audit),
                "post_timing_tokenizer_audit": completed.digest(audit),
            }
        },
    )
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


def test_stale_source_precedent_rejects_self_consistent_unbound_audit(
    tmp_path: Path,
) -> None:
    cases = tmp_path / "paired-cases.json"
    audit = tmp_path / "parent-tokenizer-audit.json"
    strict = tmp_path / "parent-independent-audit.json"
    write(cases, [{"id": "a"}])
    write(
        audit,
        {
            "validation_passed": True,
            "cpu_only": True,
            "case_count": 1,
            "cases_sha256": completed.digest(cases),
            "stale_case_source_metadata_ids": ["a"],
        },
    )
    write(
        strict,
        {
            "artifact_sha256": {
                "tokenizer_audit": "f" * 64,
                "post_timing_tokenizer_audit": "f" * 64,
            }
        },
    )
    with pytest.raises(ValueError, match="successful V13 CPU audit"):
        completed.verify_stale_source_metadata_precedent(
            cases, ["a"], [10], [100], audit, strict
        )


def test_completed_supervisor_must_match_current_source_and_training_proof() -> None:
    recorded = {
        "candidate": completed.TRAIN,
        "config_sha256": "1" * 64,
        "checkpoint_sha256": {"step-00000.pt": "2" * 64},
        "evaluator_training_provenance": {"train_done_sha256": "e" * 64},
        "train_done_sha256": "e" * 64,
    }
    current = {
        "evaluation_source_manifest_sha256": "a" * 64,
        "training_source_manifest_sha256": "b" * 64,
        "production_source_manifest_sha256": "c" * 64,
        "evaluator_sha256": "d" * 64,
        "returned_provenance": {"train_done_sha256": "e" * 64},
        "completed_training": recorded,
        "training_preparation": {"validation_passed": True},
    }
    admission = {
        "development_receipt_sha256": "3" * 64,
        "development_receipt": {
            **{
                name: current[name]
                for name in (
                    "evaluation_source_manifest_sha256",
                    "training_source_manifest_sha256",
                    "production_source_manifest_sha256",
                    "evaluator_sha256",
                )
            },
            "verified_training": recorded,
        },
    }
    result = completed.bind_completed_supervisor_validation(admission, current)
    assert result["verified_training_sha256"] == completed.hash_json(recorded)
    assert result["training_preparation_sha256"] == completed.hash_json(
        current["training_preparation"]
    )
    admission["development_receipt"]["evaluator_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source/evaluator provenance"):
        completed.bind_completed_supervisor_validation(admission, current)
    admission["development_receipt"]["evaluator_sha256"] = current["evaluator_sha256"]
    admission["development_receipt"]["verified_training"] = {
        **recorded,
        "candidate": "wrong",
    }
    with pytest.raises(ValueError, match="verified-training evidence"):
        completed.bind_completed_supervisor_validation(admission, current)


def test_private_arrays_rehash_without_emitting_text_ids_or_arrays(
    tmp_path: Path,
) -> None:
    result = preparation_fixture(tmp_path)
    assert result["updates"] == 128 and result["total_contexts"] == 512
    assert result["questions"] == 4096 and result["supervised_tokens"] == 8192
    assert (
        result["unique_base_ids"] == 128 and result["unique_factual_identities"] == 256
    )
    assert result["private_arrays_rehashed_on_original_host"] is True
    assert (
        result["private_arrays_emitted"]
        is result["private_arrays_transferred"]
        is False
    )
    assert "synthetic-" not in json.dumps(result)
    assert set((key for key, value in result.items() if isinstance(value, list))) == {
        "context_order"
    }
    assert not (tmp_path / "campaign-v13/data/final.json").exists()


@pytest.mark.parametrize(
    "relative",
    [
        "record-order-augmentations.json",
        "record-order-augmentation-audit.json",
        "hardest-color-negatives.json",
        "hardest-color-negative-audit.json",
        "schedule.json",
    ],
)
def test_any_changed_private_array_or_aggregate_is_rejected(
    tmp_path: Path, relative: str
) -> None:
    preparation_fixture(tmp_path)
    train = tmp_path / completed.TRAIN
    path = train / "prepare" / relative
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="private-array preparation bindings"):
        completed.verify_record_order_preparation(
            tmp_path, completed.read(train / "config.json")
        )


def rebind_fixture_hashes(root: Path) -> None:
    train = root / completed.TRAIN
    config_path = train / "config.json"
    done_path = train / "prepare/DONE.json"
    audit_path = train / "prepare/independent-audit.json"
    hashes = {
        stem.replace("-", "_") + "_sha256": completed.digest(
            train / "prepare" / (stem + ".json")
        )
        for stem in (
            "record-order-augmentations",
            "record-order-augmentation-audit",
            "hardest-color-negatives",
            "hardest-color-negative-audit",
        )
    }
    config = completed.read(config_path)
    config.update(hashes)
    write(config_path, config)
    done = completed.read(done_path)
    done.update(hashes, config_sha256=completed.digest(config_path))
    write(done_path, done)
    audit = completed.read(audit_path)
    audit.update(
        hashes,
        config_sha256=completed.digest(config_path),
        prepare_done_sha256=completed.digest(done_path),
    )
    write(audit_path, audit)


@pytest.mark.parametrize(
    "mutation,message",
    [
        ("permutation", "permutation geometry"),
        ("adjacency", "permutation geometry"),
        ("draws", "permutation geometry"),
        ("token_geometry", "token geometry"),
        ("negative_context", "negative geometry"),
        ("negative_labels", "negative geometry"),
        ("augmentation_count", "aggregates differ"),
        ("negative_count", "aggregates differ"),
    ],
)
def test_array_geometry_recomputes_even_if_hash_receipts_are_rebound(
    tmp_path: Path, mutation: str, message: str
) -> None:
    preparation_fixture(tmp_path)
    train = tmp_path / completed.TRAIN
    if mutation in {"permutation", "adjacency", "draws", "token_geometry"}:
        path = train / "prepare/record-order-augmentations.json"
        records = completed.read(path)
        if mutation in {"permutation", "adjacency"}:
            records[0]["permutation"] = (
                list(range(8))
                if mutation == "permutation"
                else [1, 2, 3, 4, 5, 6, 7, 0]
            )
            records[0]["permutation_sha256"] = completed.hash_json(
                records[0]["permutation"]
            )
        elif mutation == "draws":
            records[0]["permutation_draws"] = 100001
        else:
            records[0]["source_tokens"][2] += 1
        write(path, records)
    elif mutation in {"negative_context", "negative_labels"}:
        path = train / "prepare/hardest-color-negatives.json"
        rows = completed.read(path)
        rows[0]["context" if mutation == "negative_context" else "eligible_count"] = (
            "permuted" if mutation == "negative_context" else 0
        )
        write(path, rows)
    else:
        path = (
            train
            / "prepare"
            / (
                "record-order-augmentation-audit.json"
                if mutation == "augmentation_count"
                else "hardest-color-negative-audit.json"
            )
        )
        aggregate = completed.read(path)
        aggregate["total_contexts"] = 256
        write(path, aggregate)
    rebind_fixture_hashes(tmp_path)
    with pytest.raises(ValueError, match=message):
        completed.verify_record_order_preparation(
            tmp_path, completed.read(train / "config.json")
        )


def test_future_unbound_manifest_is_refused_before_reading_evidence(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(completed, "EVALUATION_MANIFEST_SHA256", None)
    with pytest.raises(ValueError, match="pins unresolved"):
        completed.terminal_evaluation(tmp_path)
    with pytest.raises(ValueError, match="pins unresolved"):
        completed.verify_training_with_evaluator(tmp_path)


def test_new_candidate_does_not_invent_failed_preflight_history():
    assert not hasattr(completed, "RUNTIME_RECOVERY")
    assert not hasattr(completed, "verify_runtime_recovery")


def test_cpu_adapter_reaches_verified_training_sibling_loader_without_sys_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the adapter's spec-loader route with the actual repaired context manager."""
    training = tmp_path / "hardest-record-color-src-v1"
    training.mkdir()
    (training / "neighbor_margin_objective_v1.py").write_text("VALUE = 17\n")
    (training / "hardest_record_color_objective_v1.py").write_text(
        "from neighbor_margin_objective_v1 import VALUE\nANSWER = VALUE + 1\n"
    )
    (training / "train_hardest_record_color_v1.py").write_text(
        "import importlib\ndef _load_bound(root, output, policy):\n    module = importlib.import_module('hardest_record_color_objective_v1')\n    assert module.ANSWER == 18\n    return {'candidate': 'hardest-record-color-v1'}, {}\n"
    )
    for name in (
        "supervise_hardest_record_color_v1.py",
        "audit_hardest_record_color_preparation_v1.py",
        "policy.json",
        "independent-development-validation-lower-lr-v2.json",
        "dev-next-iteration-analysis-v13.md",
    ):
        (training / name).write_text("{}\n")
    train_hashes = {path.name: completed.digest(path) for path in training.iterdir()}
    write(
        training / "deployment-manifest.json",
        {"version": training.name, "files": train_hashes},
    )
    candidate = tmp_path / completed.TRAIN
    write(candidate / "config.json", {"candidate": completed.TRAIN})
    for step in completed.STEPS:
        path = candidate / f"train/checkpoints/step-{step:05d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(str(step).encode())
    evaluation_source = tmp_path / "hardest-record-color-evaluation-src-v1"
    evaluation_source.mkdir()
    evaluator_path = evaluation_source / "evaluate_hardest_record_color_v1.py"
    evaluator_path.write_text(
        (HERE / evaluator_path.name).read_text()
        + "\n"
        + "def verify_training(root):\n    source = root / 'hardest-record-color-src-v1'\n    manifest = read(source / 'deployment-manifest.json')\n    with _verified_training_siblings(source, manifest['files']):\n        spec = importlib.util.spec_from_file_location('fixture_trainer', source / 'train_hardest_record_color_v1.py')\n        module = importlib.util.module_from_spec(spec)\n        spec.loader.exec_module(module)\n        config, _ = module._load_bound(root, root / 'hardest-record-color-v1', source / 'policy.json')\n    checkpoints = [root / 'hardest-record-color-v1/train/checkpoints' / f'step-{step:05d}.pt' for step in (0,32,64,96,128)]\n    return config, checkpoints, {}\n"
    )
    supervisor_path = (
        evaluation_source / "supervise_hardest_record_color_evaluation_v1.py"
    )
    supervisor_path.write_text(
        f"from pathlib import Path\nROOT = Path({str(tmp_path)!r})\nSOURCE = ROOT / 'hardest-record-color-evaluation-src-v1'\nTRAIN_SOURCE = ROOT / 'hardest-record-color-src-v1'\nTRAIN_OUTPUT = ROOT / 'hardest-record-color-v1'\nOUTPUT = ROOT / 'hardest-record-color-evaluation-v1'\ndef verify_training_preparation(_): return {{'validation_passed': True}}\ndef verify_completed_training(evaluator):\n    config, _, _ = evaluator.verify_training(ROOT)\n    return config\n"
    )
    write(
        evaluation_source / "deployment-manifest.json",
        {
            "version": evaluation_source.name,
            "files": {
                path.name: completed.digest(path)
                for path in evaluation_source.iterdir()
            },
        },
    )
    production = tmp_path / "src-v10"
    write(
        production / "deployment-manifest.json",
        {"version": production.name, "files": {}},
    )
    for field, directory in (
        ("EVALUATION_MANIFEST_SHA256", evaluation_source),
        ("TRAINING_MANIFEST_SHA256", training),
        ("PRODUCTION_MANIFEST_SHA256", production),
    ):
        monkeypatch.setattr(
            completed, field, completed.digest(directory / "deployment-manifest.json")
        )
    checkpoints = {
        path.name: completed.digest(path)
        for path in (candidate / "train/checkpoints").glob("*.pt")
    }
    write(candidate / "train/DONE.json", {"checkpoint_sha256": checkpoints})
    monkeypatch.setattr(
        completed, "CONFIG_SHA256", completed.digest(candidate / "config.json")
    )
    monkeypatch.setattr(
        completed, "TRAIN_DONE_SHA256", completed.digest(candidate / "train/DONE.json")
    )
    monkeypatch.setattr(completed, "CHECKPOINT_SHA256", checkpoints)
    names = ("neighbor_margin_objective_v1", "hardest_record_color_objective_v1")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    before = list(sys.path)
    assert str(training) not in sys.path and str(evaluation_source) not in sys.path
    proof = completed.verify_training_with_evaluator(tmp_path)
    assert (
        proof["candidate"] == completed.TRAIN and len(proof["checkpoint_sha256"]) == 5
    )
    assert sys.path == before and all((name not in sys.modules for name in names))


@pytest.mark.parametrize(
    "artifact,field",
    [
        ("events.jsonl", "case_id_sha256"),
        ("events.jsonl", "base_id_sha256"),
        ("events.jsonl", "context_id_sha256"),
        ("events.jsonl", "case_id"),
        ("coverage.json", "base_id_sha256"),
        ("smoke", "case_id_sha256"),
    ],
)
def test_original_host_rejects_hashed_identity_or_privacy_mutations(
    tmp_path, artifact, field
):
    preparation_fixture(tmp_path)
    train = tmp_path / completed.TRAIN
    path = train / ("smoke/result.json" if artifact == "smoke" else "train/" + artifact)
    rows = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if artifact == "events.jsonl"
        else completed.read(path)
    )
    row = rows if artifact == "smoke" else rows[0]
    assert isinstance(row, dict)
    row[field] = ["0" * 64] * 4 if field == "context_id_sha256" else "0" * 64
    if artifact == "events.jsonl":
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        write(path, rows)
    with pytest.raises(ValueError, match="hashed .*identit"):
        completed.verify_record_order_preparation(
            tmp_path, completed.read(train / "config.json")
        )


@pytest.mark.parametrize(
    "pin",
    [
        "EVALUATION_MANIFEST_SHA256",
        "CONFIG_SHA256",
        "TRAIN_DONE_SHA256",
        "CHECKPOINT_SHA256",
    ],
)
def test_each_unresolved_runtime_pin_refuses_before_private_input(
    tmp_path, monkeypatch, pin
):
    monkeypatch.setattr(
        completed,
        pin,
        {f"step-{step:05d}.pt": None for step in completed.STEPS}
        if pin == "CHECKPOINT_SHA256"
        else None,
    )
    monkeypatch.setattr(
        completed, "read", lambda path: pytest.fail("private read before complete pins")
    )
    with pytest.raises(ValueError, match="pins unresolved"):
        completed.terminal_evaluation(tmp_path)
