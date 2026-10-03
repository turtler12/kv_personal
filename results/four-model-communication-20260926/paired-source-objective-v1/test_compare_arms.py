"""CPU tests for the prospective paired-source development comparison."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("paired_compare_test", HERE / "compare_arms.py")
assert SPEC and SPEC.loader
COMPARE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = COMPARE
SPEC.loader.exec_module(COMPARE)


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


class FakeFrozenScorer:
    @staticmethod
    def validate_rows(
        _protocol: Any, _selection: Any, _tokenization: Any, rows: list[dict[str, Any]],
    ) -> dict[Any, Any]:
        result = {}
        for row in rows:
            key = (row["inventory"], row["case_id"], row["arm"], row["variant"])
            if key in result:
                raise ValueError("duplicate")
            row["_derived_generation"] = {
                "exact": row["generation_ids"] == row["gold_ids"],
                "eos": row["stopped_with_eos"],
                "exact_eos": (
                    row["generation_ids"] == row["gold_ids"] and row["stopped_with_eos"]
                ),
            }
            result[key] = row
        if len(result) != 384:
            raise ValueError("inventory")
        return result

    @classmethod
    def score_rows(
        cls, protocol: Any, selection: Any, tokenization: Any, rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        by_key = cls.validate_rows(protocol, selection, tokenization, rows)
        cases = []
        for case in selection["cases"]:
            case_id = case["id"]
            cases.append({
                "case_id": case_id,
                "native_valid": True,
                "native_full_parity": {"valid": True},
                "R": by_key[("primary", case_id, "mapped", "original")]["R"],
            })
        return {
            "schema": "fake-frozen-report",
            "protocol_sha256": protocol["protocol_sha256"],
            "cases": cases,
            "quality_certified": False,
            "promotion_allowed": False,
        }


class FakeRuntimeValidate:
    calls = 0

    @classmethod
    def validate_runtime_row(
        cls, row: dict[str, Any], token_case: dict[str, Any], *, expected_runtime: dict[str, str],
    ) -> None:
        assert row["case_id"] == token_case["case_id"]
        if any(row["runtime_provenance"].get(key) != value
               for key, value in expected_runtime.items()):
            raise ValueError("runtime provenance changed")
        cls.calls += 1


def _rows(case_ids: list[str], arm_name: str, mode: str) -> list[dict[str, Any]]:
    rows = []
    inventory = (
        ("primary", "split_native"),
        ("primary", "mapped"),
        ("primary", "source_zero"),
        ("auxiliary", "full_native"),
        ("auxiliary", "zero_target"),
        ("auxiliary", "no_context"),
    )
    for index, case_id in enumerate(case_ids):
        for group, measurement_arm in inventory:
            for variant in ("original", "counterfactual"):
                exact = measurement_arm in {"split_native", "full_native"}
                if measurement_arm == "mapped":
                    if arm_name == "control":
                        exact = index < 8
                    elif arm_name == "sensitivity":
                        exact = index < 16
                    if mode == "answer_only" and arm_name == "sensitivity":
                        exact = index < 16 and variant == "original"
                    if mode == "wrong_changed" and arm_name == "sensitivity":
                        exact = False
                eos = exact
                if mode == "missing_eos" and arm_name == "sensitivity" and measurement_arm == "mapped":
                    eos = False
                rows.append({
                    "inventory": group,
                    "case_id": case_id,
                    "arm": measurement_arm,
                    "variant": variant,
                    "gold_ids": [1 if variant == "original" else 2],
                    "generation_ids": (
                        [1 if variant == "original" else 2] if exact else [9 + index]
                    ),
                    "stopped_with_eos": eos,
                    "R": 0.1 if arm_name == "sensitivity" else 0.0,
                })
    return rows


def _fixture(
    tmp_path: Path, *, mode: str = "pass", sensitivity_fit: int = 29,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    case_ids = [f"dev-{index:02d}" for index in range(32)]
    protocol = {"protocol_sha256": "a" * 64}
    selection = {"cases": [{"id": case_id} for case_id in case_ids]}
    tokenization = {
        "runtime": {"source_identity": "source", "target_identity": "target"},
        "cases": [{"case_id": case_id} for case_id in case_ids],
    }
    bindings = {}
    for name, value in (
        ("protocol", protocol), ("selection", selection), ("tokenization", tokenization),
    ):
        path = tmp_path / f"{name}.json"
        _write(path, value)
        bindings[name] = _binding(path)
    plan_path = tmp_path / "PLAN.md"
    plan_path.write_text("frozen paired-source prospective decision plan\n")
    bindings["plan"] = _binding(plan_path)
    scorer_path = tmp_path / "scorer.py"
    scorer_path.write_text("# frozen scorer\n")
    runtime_validate_path = tmp_path / "runtime_validate.py"
    runtime_validate_path.write_text("# frozen runtime validator\n")
    setattr(FakeFrozenScorer, "__file__", str(scorer_path))
    setattr(FakeRuntimeValidate, "__file__", str(runtime_validate_path))
    bindings["scorer"] = _binding(scorer_path)
    bindings["runtime_validate"] = _binding(runtime_validate_path)
    runtime_config_path = tmp_path / "runtime-config.json"
    _write(runtime_config_path, {"models": {"phi3": {"artifact_manifest": {
        "manifest_sha256": "c" * 64,
    }}}})
    bindings["runtime_config"] = _binding(runtime_config_path)

    train_fit = {
        "control": _fit(tmp_path, "control", 20, 3),
        "sensitivity": _fit(tmp_path, "sensitivity", sensitivity_fit, min(7, sensitivity_fit)),
    }
    evaluations = {}
    for arm_index, arm in enumerate(COMPARE.ARMS):
        pid = 9000 + arm_index
        checkpoint = {"path": f"/checkpoint-{arm}.pt", "sha256": f"{arm_index + 1}" * 64,
                      "bytes": 100 + arm_index}
        protocol_inputs: dict[str, Any] = {
            "checkpoint": checkpoint, "source_manifest": {"sha256": "f" * 64}
        }
        if arm != "parent":
            endpoint = dict(train_fit[arm]["stage_result"])
            endpoint["path"] = f"/remote/train-{arm}-v1/result.json"
            protocol_inputs["endpoint_result"] = endpoint
        evaluation_protocol = {
            "schema": "paired-source-evaluation-protocol/v1", "arm": arm,
            "expected_rows": 384, "training_allowed": False,
            "quality_certified": False, "promotion_allowed": False,
            "inputs": protocol_inputs,
            "checkpoint_expectation": {
                "arm": arm, "step": 4608 if arm == "parent" else 64,
            },
        }
        protocol_path = tmp_path / f"{arm}-evaluation-protocol.json"
        _write(protocol_path, evaluation_protocol)
        protocol_binding = _binding(protocol_path)
        plan_sha = f"{arm_index + 4}" * 64
        evaluation_plan = {
            "plan_sha256": plan_sha,
            "bindings": {
                "checkpoint": checkpoint,
                "protocol": protocol_binding,
                "runtime_measure.py": {"sha256": "e" * 64},
                "runtime_validate.py": dict(bindings["runtime_validate"]),
                "scorer.py": dict(bindings["scorer"]),
            },
            "runtime_views": {"config": dict(bindings["runtime_config"])},
            "paired_source_evaluation": {
                "arm": arm, "protocol_sha256": protocol_binding["sha256"],
                "capture_plan_sha256": "d" * 64, "expected_rows": 384,
            },
        }
        plan_file = tmp_path / f"{arm}-evaluation-plan.json"
        _write(plan_file, evaluation_plan)
        rows = _rows(case_ids, arm, mode)
        for row in rows:
            row.update(
                source_capture_manifest_sha256="f" * 64,
                capture_plan_sha256="d" * 64,
                plan_sha256=plan_sha,
                runtime_provenance={
                    "model_identity": "target", "source_identity": "source",
                    "process_artifact_id": f"cuda-counterfactual-recipient-{pid}",
                    "process_artifact_sha256": plan_sha,
                    "checkpoint_sha256": checkpoint["sha256"],
                    "runtime_measure_sha256": "e" * 64,
                    "model_artifacts_sha256": "c" * 64,
                },
            )
        raw_path = tmp_path / f"{arm}.jsonl"
        raw_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        report = FakeFrozenScorer.score_rows(protocol, selection, tokenization, rows)
        score_path = tmp_path / f"{arm}-score.json"
        _write(score_path, report)
        raw_binding, score_binding = _binding(raw_path), _binding(score_path)
        result = {
            "schema": "paired-source-endpoint-evaluation-result/v1",
            "physical_rows": 384, "runtime_validations": 384,
            "score_sha256": score_binding["sha256"],
            "raw_rows_sha256": raw_binding["sha256"],
            "evaluated_checkpoint": {"arm": arm, "step": 4608 if arm == "parent" else 64,
                                     "sha256": checkpoint["sha256"]},
            "checkpoint_step": 4608 if arm == "parent" else 64,
            "checkpoint_arm": arm, "checkpoint_sha256": checkpoint["sha256"],
            "checkpoint_evidence": {"arm": arm, "step": 4608 if arm == "parent" else 64,
                                    "sha256": checkpoint["sha256"],
                                    "bytes": checkpoint["bytes"],
                                    "state_manifest": {"x": 1},
                                    "endpoint_stage_result_sha256": (
                                        None if arm == "parent"
                                        else protocol_inputs["endpoint_result"]["sha256"]
                                    )},
            "adapter_frozen": {"before_state_manifest": {"x": 1},
                               "after_state_manifest": {"x": 1}, "identical": True},
            "final_cleanup": {"allocated_after_cublas_clear": 0},
            "quality_certified": False, "promotion_allowed": False,
        }
        result_path = tmp_path / f"{arm}-result.json"
        _write(result_path, result)
        result_binding = _binding(result_path)
        done_path = tmp_path / f"{arm}-DONE.json"
        _write(done_path, {"pid": pid, "arm": arm, "protocol_sha256": protocol_binding["sha256"],
                          "result_sha256": result_binding["sha256"],
                          "quality_certified": False, "promotion_allowed": False})
        exit_path = tmp_path / f"{arm}-exit.json"
        _write(exit_path, {"pid": pid, "returncode": 0, "error": None,
                          "driver_running": False, "protocol_sha256": protocol_binding["sha256"],
                          "quality_certified": False})
        release_path = tmp_path / f"{arm}-release.json"
        _write(release_path, {"pid": pid, "protocol_sha256": protocol_binding["sha256"],
                             "result_sha256": result_binding["sha256"],
                             "checkpoint_sha256": checkpoint["sha256"],
                             "gpu_lane_released": True})
        evaluations[arm] = {
            "protocol": protocol_binding, "evaluation_plan": _binding(plan_file),
            "result": result_binding, "done": _binding(done_path),
            "exit": _binding(exit_path), "release": _binding(release_path),
            "raw_rows": raw_binding, "score": score_binding,
        }

    reference = json.loads(Path(evaluations["parent"]["score"]["path"]).read_text())
    for row in reference["cases"][30:]:
        row["native_valid"] = False
    reference_path = tmp_path / "pre-study-reference-score.json"
    _write(reference_path, reference)
    bindings["reference_score"] = _binding(reference_path)
    contract = {
        "schema": "paired-source-development-decision/v1",
        "defined_before_new_capture_or_training": True,
        "frozen_native_valid_case_ids": case_ids[:30],
        "gates": dict(COMPARE.EXPECTED_GATES),
        "reference_score_sha256": bindings["reference_score"]["sha256"],
        "quality_certified": False,
        "promotion_allowed": False,
    }
    contract_path = tmp_path / "contract.json"
    _write(contract_path, contract)
    bindings["decision_contract"] = _binding(contract_path)
    return bindings, evaluations, train_fit


def _fit(tmp_path: Path, arm: str, positive: int, satisfied: int) -> dict[str, Any]:
    root = tmp_path / f"train-{arm}-v1"
    root.mkdir()
    prepared_path = tmp_path / "prepared-pairs-v3.json"
    if not prepared_path.exists():
        body = {
            "schema": "paired-source-objective-prepared-pairs/v1",
            "pairs": [{"case_id": f"train-{index}"} for index in range(16)],
        }
        body["prepared_sha256"] = hashlib.sha256(json.dumps(
            {key: value for key, value in body.items() if key != "prepared_sha256"},
            sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest()
        _write(prepared_path, body)
    prepared = json.loads(prepared_path.read_text())
    path = root / "result.json"
    _write(path, {
        "schema": "paired-source-training-stage-result/v1",
        "arm": arm, "updates": 64, "training_rows": 64,
        "prepared_sha256": prepared["prepared_sha256"],
        "train_margins": {
            "directions": 32,
            "positive_margins": positive,
            "fully_satisfied_margins": satisfied,
        },
    })
    updates = root / "training.jsonl"
    updates.write_text("".join(json.dumps({
        "step": step, "case_id": f"train-{(step - 1) % 16}", "arm": arm,
        "optimizer_updates": 1, "grad_norm": 1.0,
    }) + "\n" for step in range(1, 65)))
    margins = root / "train-margins.jsonl"
    values = [1.25] * satisfied + [0.25] * (positive - satisfied) + [-0.25] * (32 - positive)
    margins.write_text("".join(json.dumps({
        "case_id": f"train-{index // 2}",
        "variant": "original" if index % 2 == 0 else "counterfactual",
        "margin": value, "positive": value > 0, "fully_satisfied": value >= 1,
    }) + "\n" for index, value in enumerate(values)))
    return {"stage_result": _binding(path), "training_rows": _binding(updates),
            "margin_rows": _binding(margins), "prepared": _binding(prepared_path)}


def test_comparison_passes_only_prospective_gates_and_separates_train_fit(
    tmp_path: Path,
) -> None:
    frozen, evaluations, train_fit = _fixture(tmp_path)
    result = COMPARE.compare_arms(
        FakeFrozenScorer, FakeRuntimeValidate,
        frozen=frozen,
        evaluations=evaluations,
        train_fit=train_fit,
    )
    assert result["advance_larger_development"] is True
    assert result["failed_criteria"] == []
    assert result["pair_exact_eos"] == {"control": 8, "sensitivity": 16, "gain": 8}
    assert result["answer_exact_eos"] == {"control": 16, "sensitivity": 32, "gain": 16}
    assert result["train_fit_diagnostic"]["sensitivity"]["positive_gt_zero"] == 29
    assert result["train_fit_diagnostic"]["sensitivity"]["satisfied_gte_one"] == 7
    assert result["parent_reference_comparison"]["byte_identical"] is False
    assert result["parent_reference_comparison"]["R_delta_parent_minus_reference_max_abs"] == 0
    assert result["quality_certified"] is False and result["promotion_allowed"] is False


@pytest.mark.parametrize("mode", ["wrong_changed", "missing_eos"])
def test_changed_wrong_output_or_gold_without_eos_is_not_success(
    tmp_path: Path, mode: str,
) -> None:
    frozen, evaluations, train_fit = _fixture(tmp_path, mode=mode)
    result = COMPARE.compare_arms(
        FakeFrozenScorer, FakeRuntimeValidate, frozen=frozen, evaluations=evaluations,
        train_fit=train_fit,
    )
    assert result["advance_larger_development"] is False
    assert result["pair_exact_eos"]["sensitivity"] == 0
    assert "sensitivity_both_variants_exact_eos_pairs" in result["failed_criteria"]


def test_answer_gain_does_not_substitute_for_both_variant_pair_gain(tmp_path: Path) -> None:
    frozen, evaluations, train_fit = _fixture(tmp_path, mode="answer_only")
    result = COMPARE.compare_arms(
        FakeFrozenScorer, FakeRuntimeValidate, frozen=frozen, evaluations=evaluations,
        train_fit=train_fit,
    )
    assert result["answer_exact_eos"]["sensitivity"] == 16
    assert result["pair_exact_eos"]["sensitivity"] == 0
    assert result["criteria"]["sensitivity_both_variants_exact_eos_pairs"] is False


def test_fixed_native_valid_set_cannot_be_reduced_after_outcomes(tmp_path: Path) -> None:
    frozen, evaluations, train_fit = _fixture(tmp_path)
    contract_path = Path(frozen["decision_contract"]["path"])
    contract = json.loads(contract_path.read_text())
    contract["frozen_native_valid_case_ids"][-1] = "outcome-dependent-replacement"
    _write(contract_path, contract)
    frozen["decision_contract"] = _binding(contract_path)
    with pytest.raises(COMPARE.ComparisonError, match="reference score"):
        COMPARE.compare_arms(
            FakeFrozenScorer, FakeRuntimeValidate, frozen=frozen, evaluations=evaluations,
            train_fit=train_fit,
        )


def test_bound_raw_input_tamper_is_rejected_before_scoring(tmp_path: Path) -> None:
    frozen, evaluations, train_fit = _fixture(tmp_path)
    Path(evaluations["control"]["raw_rows"]["path"]).write_text("{}\n")
    with pytest.raises(COMPARE.ComparisonError, match="frozen binding"):
        COMPARE.compare_arms(
            FakeFrozenScorer, FakeRuntimeValidate, frozen=frozen, evaluations=evaluations,
            train_fit=train_fit,
        )


def test_swapped_endpoint_or_unrelated_training_result_is_rejected(tmp_path: Path) -> None:
    frozen, evaluations, train_fit = _fixture(tmp_path)
    swapped_evaluations = dict(evaluations)
    swapped_evaluations["control"], swapped_evaluations["sensitivity"] = (
        evaluations["sensitivity"], evaluations["control"]
    )
    with pytest.raises(COMPARE.ComparisonError, match="provenance"):
        COMPARE.compare_arms(
            FakeFrozenScorer, FakeRuntimeValidate, frozen=frozen,
            evaluations=swapped_evaluations, train_fit=train_fit,
        )
    swapped_fit = dict(train_fit)
    swapped_fit["control"], swapped_fit["sensitivity"] = (
        train_fit["sensitivity"], train_fit["control"]
    )
    with pytest.raises(COMPARE.ComparisonError, match="evaluated endpoint result"):
        COMPARE.compare_arms(
            FakeFrozenScorer, FakeRuntimeValidate, frozen=frozen,
            evaluations=evaluations, train_fit=swapped_fit,
        )


def test_runtime_provenance_mutation_is_replayed_and_rejected(tmp_path: Path) -> None:
    frozen, evaluations, train_fit = _fixture(tmp_path)
    records = evaluations["control"]
    raw_path = Path(records["raw_rows"]["path"])
    rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
    rows[0]["runtime_provenance"]["checkpoint_sha256"] = "0" * 64
    raw_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    records["raw_rows"] = _binding(raw_path)
    result_path = Path(records["result"]["path"])
    result = json.loads(result_path.read_text())
    result["raw_rows_sha256"] = records["raw_rows"]["sha256"]
    _write(result_path, result)
    records["result"] = _binding(result_path)
    for name in ("done", "release"):
        path = Path(records[name]["path"])
        value = json.loads(path.read_text())
        value["result_sha256"] = records["result"]["sha256"]
        _write(path, value)
        records[name] = _binding(path)
    with pytest.raises(ValueError, match="runtime provenance changed"):
        COMPARE.compare_arms(
            FakeFrozenScorer, FakeRuntimeValidate, frozen=frozen,
            evaluations=evaluations, train_fit=train_fit,
        )


def test_train_fit_is_required_and_sensitivity_needs_28_positive(tmp_path: Path) -> None:
    frozen, evaluations, _train_fit_records = _fixture(tmp_path)
    absent = COMPARE.compare_arms(
        FakeFrozenScorer, FakeRuntimeValidate, frozen=frozen, evaluations=evaluations,
    )
    assert absent["advance_larger_development"] is False
    assert "sensitivity_train_fit_positive_28_of_32" in absent["failed_criteria"]

    failed_root = tmp_path / "failed"
    failed_root.mkdir()
    frozen, evaluations, train_fit = _fixture(failed_root, sensitivity_fit=27)
    failed = COMPARE.compare_arms(
        FakeFrozenScorer, FakeRuntimeValidate, frozen=frozen,
        evaluations=evaluations, train_fit=train_fit,
    )
    assert failed["train_fit_diagnostic"]["sensitivity"]["positive_gt_zero"] == 27
    assert failed["advance_larger_development"] is False
