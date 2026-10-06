from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "hybrid_local_validator_v2_tested", HERE / "validate_neighbor_kv_hybrids_v2.py"
    )
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


@pytest.fixture
def actual() -> tuple[Any, dict[str, Path], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    value = module()
    paths = value._paths(value.DEFAULT_EVIDENCE)
    return value, paths, value.jsonl(paths["rows"]), value.read(paths["cases"]), value.jsonl(paths["reference_rows"])


def validate(actual: tuple[Any, ...]) -> dict[str, Any]:
    value, _, rows, cases, references = actual
    return value.validate_rows(rows, cases, references, [151643, 151645])


def altered_path(actual: tuple[Any, ...], tmp_path: Path, name: str, record: Any) -> dict[str, Path]:
    paths = dict(actual[1])
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(record, allow_nan=False))
    paths[name] = path
    return paths


def test_actual_complete_product_and_rescues_are_recomputed(actual: tuple[Any, ...]) -> None:
    value, paths, _, _, _ = actual
    result = validate(actual)
    assert result == value.read(paths["done"])["summary"]
    assert len(result["groups"]) == 32
    assert all(group["requests"] == 64 for group in result["groups"].values())
    assert result["conditional_outcomes"] == {
        "mapped_k_native_v_conditional_rescue": 10,
        "mapped_k_native_v_native_regression": 77,
        "native_k_mapped_v_conditional_rescue": 15,
        "native_k_mapped_v_native_regression": 31,
    }


def test_actual_source_lineage_receipts_and_placement(actual: tuple[Any, ...]) -> None:
    value, paths, _, _, _ = actual
    value._validate_sources(paths)
    assert value._validate_reference(paths) == [151643, 151645]
    done = value.read(paths["done"])
    value._validate_placement(done, value.read(paths["config"]))
    value._validate_receipts(paths, done)
    value._validate_provenance(paths)


def test_duplicate_replacing_missing_row_fails_despite_balanced_counts(actual: tuple[Any, ...]) -> None:
    rows = actual[2]
    # Another case in the same bucket/context/arm leaves all 32 group counts unchanged.
    index = next(i for i, row in enumerate(rows) if row["bucket"] == rows[0]["bucket"]
                 and row["context"] == rows[0]["context"] and row["arm"] == rows[0]["arm"]
                 and row["case"] != rows[0]["case"])
    rows[index] = copy.deepcopy(rows[0])
    with pytest.raises(ValueError, match="case/context/arm product"):
        validate(actual)


def test_missing_row_fails(actual: tuple[Any, ...]) -> None:
    actual[2].pop()
    with pytest.raises(ValueError, match="raw-row count"):
        validate(actual)


@pytest.mark.parametrize("field,new_value,message", [
    ("bucket", 8192, "bucket"),
    ("key_source", "mapped", "arm sources"),
    ("reference_parity", False, "arm sources"),
    ("finite_logits", False, "logits/NLL"),
    ("first_logits_sha256", "0" * 63, "logits/NLL"),
    ("expected_first_token_nll", float("nan"), "logits/NLL"),
    ("expected_first_token_nll", -0.1, "logits/NLL"),
    ("expected_first_token_nll", True, "logits/NLL"),
    ("terminal_eos_id", None, "terminal EOS"),
    ("terminal_eos_id", 42, "terminal EOS"),
    ("first_token_id", 0, "first token"),
    ("terminated", 1, "generated sequence"),
    ("correct", 1, "correctness"),
])
def test_actual_row_field_tampering_fails(
    actual: tuple[Any, ...], field: str, new_value: Any, message: str,
) -> None:
    actual[2][0][field] = new_value
    with pytest.raises(ValueError, match=message):
        validate(actual)


def test_swapped_correctness_uses_counterfactual_gold(actual: tuple[Any, ...]) -> None:
    cases = {case["id"]: case for case in actual[3]}
    row = next(row for row in actual[2] if row["context"] == "swapped"
               and row["reference_kind"] is None
               and cases[row["case"]]["answer"] != cases[row["case"]]["wrong_answer"])
    row["answer"] = cases[row["case"]]["answer"]
    row["correct"] = True
    with pytest.raises(ValueError, match="active-context correctness"):
        validate(actual)


def test_unmixed_anchor_behavior_drift_fails(actual: tuple[Any, ...]) -> None:
    row = actual[2][0]
    row["generated_ids"] = [1]
    row["first_token_id"] = 1
    with pytest.raises(ValueError, match="unmixed frozen reference anchor"):
        validate(actual)


def test_mixed_arm_cannot_claim_reference_parity(actual: tuple[Any, ...]) -> None:
    row = next(row for row in actual[2] if row["reference_kind"] is None)
    row["reference_parity"] = True
    with pytest.raises(ValueError, match="arm sources/reference flags"):
        validate(actual)


@pytest.mark.parametrize("mutation", ["length", "dtype", "boolean-shape"])
def test_cache_geometry_tamper_fails(actual: tuple[Any, ...], mutation: str) -> None:
    geometry = actual[2][0]["cache_geometry"]
    if mutation == "length":
        geometry["tokens"] += 1
    elif mutation == "dtype":
        geometry["dtype"] = "torch.float32"
    else:
        geometry["key_shape"][0] = True
    with pytest.raises(ValueError, match="cache geometry"):
        validate(actual)


def test_generated_eos_in_answer_array_fails(actual: tuple[Any, ...]) -> None:
    actual[2][0]["generated_ids"] = [151645]
    with pytest.raises(ValueError, match="generated sequence"):
        validate(actual)


def test_terminated_eighth_saved_token_is_impossible(actual: tuple[Any, ...]) -> None:
    actual[2][0]["generated_ids"] = [1] * 8
    with pytest.raises(ValueError, match="terminal EOS/length"):
        validate(actual)


def test_summary_tamper_fails_before_cpu_audit(
    actual: tuple[Any, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    value, paths, _, _, _ = actual
    done = value.read(paths["done"])
    done["summary"]["conditional_outcomes"]["native_k_mapped_v_conditional_rescue"] += 1
    paths = altered_path(actual, tmp_path, "done", done)
    monkeypatch.setattr(value, "_paths", lambda _: paths)
    with pytest.raises(ValueError, match="completion/independent summary"):
        value.audit(value.DEFAULT_EVIDENCE)


def test_forged_training_provenance_fails(actual: tuple[Any, ...], tmp_path: Path) -> None:
    value, paths, _, _, _ = actual
    provenance = value.read(paths["provenance"])
    provenance["training"]["checkpoint_sha256"]["step-00064.pt"] = "0" * 64
    paths = altered_path(actual, tmp_path, "provenance", provenance)
    with pytest.raises(ValueError, match="training/input provenance"):
        value._validate_provenance(paths)


def test_checkpoint_and_lineage_stay_hash_bound(actual: tuple[Any, ...], tmp_path: Path) -> None:
    value, paths, _, _, _ = actual
    selection = value.read(paths["selection"])
    selection["checkpoint_sha256"] = "0" * 64
    paths = altered_path(actual, tmp_path, "selection", selection)
    with pytest.raises(ValueError, match="reference audit"):
        value._validate_reference(paths)


def test_incomplete_supervisor_is_rejected(actual: tuple[Any, ...], tmp_path: Path) -> None:
    value, paths, _, _, _ = actual
    supervisor = value.read(paths["supervisor"])
    supervisor["status"] = "running"
    paths = altered_path(actual, tmp_path, "supervisor", supervisor)
    with pytest.raises(ValueError, match="supervisor/exit/launch"):
        value._validate_receipts(paths, value.read(paths["done"]))


def test_full_audit_refuses_missing_independent_decode_evidence(
    actual: tuple[Any, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    value, paths, _, _, _ = actual
    paths["cpu_audit"] = tmp_path / "absent-cpu-audit.json"
    monkeypatch.setattr(value, "_paths", lambda _: paths)
    with pytest.raises(ValueError, match="independent original-host CPU decode audit is required"):
        value.audit(value.DEFAULT_EVIDENCE)


def test_completed_original_host_cpu_audit_and_full_local_validation(actual: tuple[Any, ...]) -> None:
    value, paths, _, _, _ = actual
    result = value.audit(value.DEFAULT_EVIDENCE)
    assert result["protocol_valid"] is True and result["rows"] == 2048
    assert result["unmixed_anchor_rows"] == 1024
    assert result["quality_or_speed_claim"] is False
    preserved = value.read(paths["output"] / "independent-validation.json")
    assert {key: item for key, item in result.items() if key != "validator_sha256"} == {
        key: item for key, item in preserved.items() if key != "validator_sha256"
    }


@pytest.mark.parametrize("field,new_value", [
    ("status", "failed"), ("rows_sha256", "0" * 64),
    ("checkpoint_sha256", "0" * 64), ("auditor_sha256", "0" * 64),
    ("decoded_sequence_sha256", "0" * 64), ("cuda_initialized", True),
    ("cache_geometry_verified", False), ("expected_answer_single_token_verified", False),
    ("failures", ["decode differs"]), ("terminal_eos_ids_allowed", [151645]),
])
def test_cpu_audit_tamper_is_rejected(
    actual: tuple[Any, ...], tmp_path: Path, field: str, new_value: Any,
) -> None:
    value, paths, rows, _, _ = actual
    record = value.read(paths["cpu_audit"])
    record[field] = new_value
    paths = altered_path(actual, tmp_path, "cpu_audit", record)
    with pytest.raises(ValueError, match="CPU decode audit binding"):
        value._validate_cpu_audit(paths, rows, [151643, 151645])


@pytest.mark.parametrize("field,new_value", [
    ("exit_code", 1), ("audit_sha256", "0" * 64),
])
def test_cpu_wrapper_receipt_tamper_is_rejected(
    actual: tuple[Any, ...], tmp_path: Path, field: str, new_value: Any,
) -> None:
    value, paths, rows, _, _ = actual
    record = value.read(paths["cpu_exit"])
    record[field] = new_value
    paths = altered_path(actual, tmp_path, "cpu_exit", record)
    with pytest.raises(ValueError, match="CPU audit source/exit binding"):
        value._validate_cpu_audit(paths, rows, [151643, 151645])


def test_cpu_source_manifest_tamper_is_rejected(actual: tuple[Any, ...], tmp_path: Path) -> None:
    value, paths, rows, _, _ = actual
    record = value.read(paths["cpu_manifest"])
    record["files"][paths["auditor"].name] = "0" * 64
    paths = altered_path(actual, tmp_path, "cpu_manifest", record)
    with pytest.raises(ValueError, match="CPU audit source/exit binding"):
        value._validate_cpu_audit(paths, rows, [151643, 151645])
