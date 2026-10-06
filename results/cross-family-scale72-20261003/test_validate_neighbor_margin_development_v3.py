from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("validate_neighbor_margin_development_v3.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("neighbor_margin_validator_v3_tested", SCRIPT)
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
    checkpoint_hashes, candidates = {}, []
    parent_rows = [{
        "case": f"question-{index:03d}", "bucket": 128, "gold": "yes",
        "counterfactual_gold": "no", "source_tokens": 150,
        "target_prefix_tokens": 128, "suffix_tokens": 15,
    } for index in range(512)]
    parent_path = paths["parent"] / "development/selection-step-00000.jsonl"
    parent_path.parent.mkdir(parents=True, exist_ok=True)
    parent_path.write_text("".join(json.dumps(row) + "\n" for row in parent_rows))
    for index, step in enumerate(value.STEPS):
        stem = f"selection-step-{step:05d}"
        correct_count = 300 + index
        rows = [{
            **row, "arm": "mapped", "answer": "yes" if number < correct_count else "no",
            "terminated": True, "correct": number < correct_count,
            "gold_first_token_nll": float(5 - index),
        } for number, row in enumerate(parent_rows)]
        rows_path = paths["evaluation"] / "development" / f"{stem}.jsonl"
        rows_path.parent.mkdir(parents=True, exist_ok=True)
        rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        arm = {"count": 512, "correct": correct_count, "accuracy": correct_count / 512,
               "mean_gold_first_token_nll": float(5 - index)}
        write(paths["evaluation"] / "development" / f"{stem}.summary.json",
              {"validation_errors": [], "arms": {"mapped": arm}, "by_arm": {"mapped": arm}})
        digest = f"{index + 1:064x}"
        checkpoint_hashes[f"step-{step:05d}.pt"] = digest
        candidates.append({
            "step": step, "checkpoint": f"/remote/step-{step:05d}.pt",
            "checkpoint_sha256": digest, "accuracy": correct_count / 512,
            "mean_gold_first_token_nll": float(5 - index), "validation_errors": [],
        })
    write(paths["selection"], {
        "rule": "highest development exact-answer accuracy, then lower first-token NLL, then earliest step",
        **candidates[-1], "candidates": candidates,
    })
    return value, paths, {"checkpoint_sha256": checkpoint_hashes}


def valid_metrics() -> dict[str, Any]:
    return {
        "ce": 1.2, "mse": 0.4, "hinge": 0.3,
        "loss": 1.2 + 0.05 * 0.4 + 0.1 * 0.3,
        "mean_margin": 0.8, "minimum_margin": -0.2, "gradient_norm": 0.9,
        "questions": 16, "supervised_tokens": 32,
        "eligible_pairs": 12, "active_pairs": 4,
        "neighbor_margin": 1.0, "neighbor_margin_weight": 0.1,
        "mse_weight": 0.05, "equal_context_weight": 0.5,
    }


def test_selection_recomputes_all_2560_rows(tmp_path: Path) -> None:
    value, paths, done = selection_fixture(tmp_path)
    selection, products = value._validate_selection(paths, done)
    assert selection["step"] == 128 and len(products) == 10


def test_selection_rejects_correctness_tamper(tmp_path: Path) -> None:
    value, paths, done = selection_fixture(tmp_path)
    path = paths["evaluation"] / "development/selection-step-00064.jsonl"
    rows = value.jsonl(path)
    rows[0]["correct"] = not rows[0]["correct"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="selection correctness differs"):
        value._validate_selection(paths, done)


def test_objective_metrics_reconstruct_loss() -> None:
    module()._validate_objective_metrics(valid_metrics(), "bad objective")


def test_objective_metrics_reject_loss_or_margin_tamper() -> None:
    value = module()
    metrics = valid_metrics()
    metrics["loss"] += 0.01
    with pytest.raises(ValueError, match="bad objective"):
        value._validate_objective_metrics(metrics, "bad objective")
    metrics = valid_metrics()
    metrics["neighbor_margin_weight"] = 0.2
    with pytest.raises(ValueError, match="bad objective"):
        value._validate_objective_metrics(metrics, "bad objective")



@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hinge", -0.1),
        ("gradient_norm", 0.0),
        ("minimum_margin", 0.9),
    ],
)
def test_objective_metrics_reject_impossible_telemetry(field: str, value: float) -> None:
    validator = module()
    metrics = valid_metrics()
    metrics[field] = value
    if field == "hinge":
        metrics["loss"] = metrics["ce"] + 0.05 * metrics["mse"] + 0.1 * metrics["hinge"]
    with pytest.raises(ValueError, match="bad objective"):
        validator._validate_objective_metrics(metrics, "bad objective")


def test_objective_metrics_require_active_hinge_consistency() -> None:
    validator = module()
    metrics = valid_metrics()
    metrics["active_pairs"] = 0
    with pytest.raises(ValueError, match="bad objective"):
        validator._validate_objective_metrics(metrics, "bad objective")
    metrics = valid_metrics()
    metrics["hinge"] = 0.0
    metrics["loss"] = metrics["ce"] + 0.05 * metrics["mse"]
    with pytest.raises(ValueError, match="bad objective"):
        validator._validate_objective_metrics(metrics, "bad objective")

def test_negative_summary_requires_nonzero_pairs_and_no_collisions() -> None:
    value = module()
    digest = "1" * 64
    record = {
        "schema_version": "scale72-neighbor-margin-negative-audit/v1",
        "cpu_only": True, "total_contexts": 256, "updates": 128,
        "context_counts": {"counterfactual": 128, "original": 128},
        "neighbor_negatives_sha256": digest, "eligible_pairs": 1024,
        "min_eligible_per_context": 2, "max_eligible_per_context": 7,
        "contexts_without_eligible_pairs": 0, "distinct_string_token_collisions": 0,
        "development_or_final_text_used": False,
    }
    value._validate_negative_summary(record, negatives_sha256=digest)
    record["distinct_string_token_collisions"] = 1
    with pytest.raises(ValueError, match="negative summary differs"):
        value._validate_negative_summary(record, negatives_sha256=digest)


def test_negative_summary_rejects_wrong_artifact_hash() -> None:
    value = module()
    record = {
        "schema_version": "scale72-neighbor-margin-negative-audit/v1",
        "cpu_only": True, "total_contexts": 256, "updates": 128,
        "context_counts": {"counterfactual": 128, "original": 128},
        "neighbor_negatives_sha256": "1" * 64, "eligible_pairs": 512,
        "min_eligible_per_context": 1, "max_eligible_per_context": 4,
        "contexts_without_eligible_pairs": 0, "distinct_string_token_collisions": 0,
        "development_or_final_text_used": False,
    }
    with pytest.raises(ValueError, match="negative summary differs"):
        value._validate_negative_summary(record, negatives_sha256="2" * 64)


def test_real_predecessor_rejection_is_bound() -> None:
    value = module()
    result = value._validate_predecessor(value._paths(value.DEFAULT_EVIDENCE))
    assert result["audit"] == value.PREDECESSOR_AUDIT_SHA256


def test_predecessor_hash_pin_rejects_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    value = module()
    monkeypatch.setattr(value, "PREDECESSOR_AUDIT_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="predecessor rejection differs"):
        value._validate_predecessor(value._paths(value.DEFAULT_EVIDENCE))


def test_scope_distinguishes_unadapted_and_adapted_selection() -> None:
    value = module()
    coverage = [{"step": 1, "assigned_length": 1024}, {"step": 2, "assigned_length": 8192}]
    assert value._selection_scope(0, coverage)[:2] == (False, [])
    assert value._selection_scope(2, coverage)[:2] == (True, [1024, 8192])


def test_actual_metadata_passes_with_frozen_schedules_absent() -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    assert not (paths["candidate"] / "prepare/schedule.json").exists()
    assert not (paths["predecessor_candidate"] / "prepare/schedule.json").exists()
    assert not (paths["evidence"] / "length-adaptation-v1/prepare/schedule.json").exists()
    result = value.audit(value.DEFAULT_EVIDENCE)
    assert result["protocol_valid"] is True
    assert result["scientific_acceptance_passed"] is False
    assert result["verdict"] == "REJECTED.json"
    assert result["raw_rows"] == 3840
    assert result["selected_adaptation_step"] == 64


@pytest.mark.parametrize("field", ["minimum_eligible_per_context", "maximum_eligible_per_context"])
def test_actual_preparation_extrema_remain_checked(
    field: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    original_read = value.read

    def altered_read(path: Path) -> Any:
        record = original_read(path)
        if path == paths["prepare_audit"]:
            record[field] += 1
        return record

    monkeypatch.setattr(value, "read", altered_read)
    with pytest.raises(ValueError, match="independent preparation audit differs"):
        value._validate_candidate_preparation(paths)


def test_actual_predecessor_schedule_is_bound_to_pinned_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    original_read = value.read

    def altered_read(path: Path) -> Any:
        record = original_read(path)
        if path == paths["predecessor_candidate"] / "prepare/DONE.json":
            record["schedule_sha256"] = "0" * 64
        return record

    monkeypatch.setattr(value, "read", altered_read)
    with pytest.raises(ValueError, match="predecessor rejection differs"):
        value._validate_predecessor(paths)


def test_actual_evaluator_predecessor_is_distinct_and_hash_bound(tmp_path: Path) -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    inherited = value.read(paths["predecessor_audit"])["predecessor_rejection_sha256"]
    policy = value.read(paths["candidate_policy"])
    assert value.sha(paths["evaluator_predecessor_audit"]) == inherited["audit"]
    assert inherited["audit"] == policy["parent_length_adaptation_audit_sha256"]
    assert inherited["audit"] != value.PREDECESSOR_AUDIT_SHA256
    altered = value.read(paths["evaluator_predecessor_audit"])
    altered["protocol_valid"] = False
    replacement = tmp_path / "altered-evaluator-predecessor-audit.json"
    write(replacement, altered)
    paths["evaluator_predecessor_audit"] = replacement
    with pytest.raises(ValueError, match="predecessor rejection differs"):
        value._validate_predecessor(paths)


@pytest.mark.parametrize("field", ["predecessor_rejection_sha256", "predecessor_schedule_sha256"])
def test_actual_evaluator_provenance_still_rejects_tampering(
    field: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    original_read = value.read
    selection, train_done = original_read(paths["selection"]), original_read(paths["train"])

    def altered_read(path: Path) -> Any:
        record = original_read(path)
        if path == paths["development_supervisor"]:
            record["verified_training"]["evaluator_training_provenance"][field] = "0" * 64
        return record

    monkeypatch.setattr(value, "read", altered_read)
    with pytest.raises(ValueError, match="supervisor/exit provenance differs"):
        value._validate_evaluation_provenance(paths, selection, train_done, False)


def test_actual_cpu_audit_provenance_still_rejects_wrong_predecessor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    original_read = value.read
    selection, train_done = original_read(paths["selection"]), original_read(paths["train"])

    def altered_read(path: Path) -> Any:
        record = original_read(path)
        if path == paths["checkpoint_audit"]:
            record["evaluator_training_validation"]["returned_provenance"][
                "predecessor_rejection_sha256"
            ] = value.PREDECESSOR_AUDIT_SHA256
        return record

    monkeypatch.setattr(value, "read", altered_read)
    with pytest.raises(ValueError, match="original-host checkpoint hash audit differs"):
        value._validate_cpu_audits(
            paths, selection, train_done, paths["evaluation"] / "development/REJECTED.json"
        )


def test_actual_stale_case_hash_uses_frozen_order_and_rejects_sorted_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    original_read = value.read
    selection, train_done = original_read(paths["selection"]), original_read(paths["train"])
    case_ids = [case["id"] for case in original_read(paths["cases"])]
    tokenizer = original_read(paths["tokenizer_audit"])
    parent_tokenizer = original_read(paths["parent_tokenizer_audit"])
    assert case_ids == parent_tokenizer["stale_case_source_metadata_ids"]
    assert tokenizer["stale_case_source_metadata_ids_sha256"] == value.hash_json(case_ids)
    assert value.hash_json(sorted(case_ids)) != value.hash_json(case_ids)

    def altered_read(path: Path) -> Any:
        record = original_read(path)
        if path == paths["tokenizer_audit"]:
            record["stale_case_source_metadata_ids_sha256"] = value.hash_json(sorted(case_ids))
        return record

    monkeypatch.setattr(value, "read", altered_read)
    with pytest.raises(ValueError, match="development tokenizer audit differs"):
        value._validate_cpu_audits(
            paths, selection, train_done, paths["evaluation"] / "development/REJECTED.json"
        )
