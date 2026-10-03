"""Focused contract tests for the independent sparse-final validator."""

from __future__ import annotations

import importlib.util
from copy import deepcopy
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def _load_validator() -> ModuleType:
    path = Path(__file__).with_name("validate_final.py")
    spec = importlib.util.spec_from_file_location("sparse_final_validator", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validator = _load_validator()


def _case(case_id: str = "case-1", bucket: int = 1024) -> dict[str, Any]:
    return {
        "id": case_id,
        "bucket": bucket,
        "answer": "red",
        "wrong_answer": "blue",
        "source_tokens": 11,
        "target_prefix_tokens": 10,
    }


def _row(
    case: dict[str, Any],
    arm: str,
    repeat: int,
    order_index: int,
    *,
    terminated: bool = True,
) -> dict[str, Any]:
    is_core = arm in validator.CORE
    is_transfer = arm in {
        "dense",
        "sparse",
        "wrong_source",
        "source_zero",
        "target_zero",
    }
    target_prefix_tokens = case["target_prefix_tokens"]
    suffix_tokens = 2
    generated_ids = [101] if terminated else list(range(201, 209))
    answer = (
        case["wrong_answer"]
        if arm in {"wrong_source", "wrong_native"}
        else case["answer"]
    )
    if not terminated:
        answer = "unrelated"

    if arm == "split_native":
        prefix_cache_tokens = target_prefix_tokens
        target_input_tokens = suffix_tokens
        trace = [target_prefix_tokens, suffix_tokens]
    elif is_transfer:
        prefix_cache_tokens = target_prefix_tokens
        target_input_tokens = suffix_tokens
        trace = [suffix_tokens]
    elif arm == "no_context":
        prefix_cache_tokens = 0
        target_input_tokens = suffix_tokens
        trace = [suffix_tokens]
    else:
        prefix_cache_tokens = 0
        target_input_tokens = target_prefix_tokens + suffix_tokens
        trace = [target_input_tokens]

    # evaluate_one performs one-token target forwards after each emitted token
    # except the last token when generation reaches max_new_tokens.
    decode_forwards = len(generated_ids) if terminated else len(generated_ids) - 1
    trace.extend([1] * decode_forwards)
    first_result_cache_tokens = prefix_cache_tokens + target_input_tokens
    first_forwards = 2 if arm == "split_native" else 1
    correct = terminated and answer == case["answer"]
    counterfactual_correct = terminated and answer == case["wrong_answer"]
    return {
        "case": case["id"],
        "repeat": repeat,
        "arm": arm,
        "order_index": order_index,
        "checkpoint_sha256": validator.CHECKPOINT,
        "experiment_schema_version": validator.SCHEMA,
        "experiment_stage": "fresh_final",
        "selection": None,
        "bucket": case["bucket"],
        "gold": case["answer"],
        "counterfactual_gold": case["wrong_answer"],
        "evaluator_arm": "mapped" if arm in {"dense", "sparse"} else arm,
        "measurement": (
            "outer_boundary_cold_source_first_logit"
            if is_core
            else "quality_control_instrumented"
        ),
        "timing_mode": (
            "end_to_end_noninstrumented"
            if is_core
            else "instrumented_breakdown"
        ),
        "stage_ms": None if is_core else {},
        "finite_logits": True,
        "total_first_logit_ms": 3.0,
        "decode_ms": 1.0,
        "gold_first_token_nll": 0.5,
        "terminated": terminated,
        # evaluate_one deliberately omits the EOS token from generated IDs.
        "generated_ids": generated_ids,
        "generated_tokens": generated_ids,
        "answer": answer,
        "correct": correct,
        "counterfactual_correct": counterfactual_correct,
        "source_tokens": case["source_tokens"] if is_transfer else 0,
        "target_prefix_tokens": target_prefix_tokens,
        "suffix_tokens": suffix_tokens,
        "prefix_cache_tokens": prefix_cache_tokens,
        "first_result_cache_tokens": first_result_cache_tokens,
        "final_cache_tokens": first_result_cache_tokens + len(trace) - first_forwards,
        "target_input_tokens": target_input_tokens,
        "target_context_prefilled": arm in {"native", "split_native", "wrong_native"},
        "target_forward_lengths": trace,
    }


def _rows(cases: list[dict[str, Any]], *, controls: bool = True) -> list[dict[str, Any]]:
    rows = []
    for case_index, case in enumerate(cases):
        for repeat in range(3):
            offset = (case_index + repeat) % 3
            order = validator.CORE[offset:] + validator.CORE[:offset]
            rows.extend(
                _row(case, arm, repeat, position)
                for position, arm in enumerate(order)
            )
        if controls:
            rows.extend(
                _row(
                    case,
                    arm,
                    0,
                    3 + index,
                    terminated=arm not in {"source_zero", "target_zero", "no_context"},
                )
                for index, arm in enumerate(validator.CONTROLS)
            )
    return rows


def test_check_rows_accepts_actual_evaluator_semantics_and_negative_controls() -> None:
    cases = [_case()]
    rows = _rows(cases)
    indexed = validator.check_rows(
        rows, cases, stage="fresh_final", controls=True
    )
    assert len(indexed) == 15
    for arm in ("source_zero", "target_zero", "no_context"):
        row = indexed[(cases[0]["id"], 0, arm)]
        assert row["terminated"] is False
        assert len(row["generated_ids"]) == 8
        assert row["correct"] is False


def test_check_rows_rejects_missing_row() -> None:
    cases = [_case()]
    with pytest.raises(ValueError, match="row count"):
        validator.check_rows(
            _rows(cases)[:-1], cases, stage="fresh_final", controls=True
        )


def test_check_rows_rejects_duplicate_row() -> None:
    cases = [_case()]
    rows = _rows(cases)
    rows[-1] = deepcopy(rows[-2])
    with pytest.raises(ValueError, match="row order/identity mismatch|duplicate row"):
        validator.check_rows(rows, cases, stage="fresh_final", controls=True)


def test_check_rows_rejects_wrong_order() -> None:
    cases = [_case()]
    rows = _rows(cases)
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError, match="row order/identity mismatch"):
        validator.check_rows(rows, cases, stage="fresh_final", controls=True)


def test_check_rows_rejects_wrong_checkpoint() -> None:
    cases = [_case()]
    rows = _rows(cases)
    rows[0]["checkpoint_sha256"] = "wrong"
    with pytest.raises(ValueError, match="wrong checkpoint"):
        validator.check_rows(rows, cases, stage="fresh_final", controls=True)


def test_audit_rejects_missing_done_before_reading_other_artifacts(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="DONE.json is required"):
        validator.audit(tmp_path)


def _valid_config():
    dense = dict(precision="bf16_folded", metadata_overlap=True,
                 cache_builder="batched", compile_mapper=False,
                 alignment_mode="dense", layer_chunk_size=8)
    sparse = dict(dense, alignment_mode="sparse")
    return dict(checkpoint_step=512, schema_version=validator.SCHEMA,
                lengths=list(validator.LENGTHS), selection=None,
                variants=dict(dense=dict(name="optimized_bf16_chunk8", config=dense),
                              sparse=dict(name="optimized_sparse_bf16_chunk8", config=sparse)),
                arguments=dict(dev_count=2, final_count=64, timing_repeats=3,
                    expected_step=512, layer_chunk_size=8, target_first_gpu_layers=6,
                    target_revision="9216db5781bf21249d130ec9da846c4624c16137",
                    source_device="cuda:0", mapper_device="cuda:0", target_device="cuda:1",
                    attention="sdpa", target_dtype="bfloat16"))


def test_fixed_32b_chunked_configuration():
    validator.validate_runtime_config(_valid_config(), {"selection": None})


@pytest.mark.parametrize("field,wrong", [("target_first_gpu_layers", 0),
    ("layer_chunk_size", 0), ("expected_step", 256), ("target_revision", "wrong")])
def test_rejects_changed_32b_placement_chunk_checkpoint(field, wrong):
    config = _valid_config()
    config["arguments"][field] = wrong
    with pytest.raises(ValueError):
        validator.validate_runtime_config(config, {"selection": None})


def test_rejects_hidden_dense_sparse_configuration_difference():
    config = _valid_config()
    config["variants"]["sparse"]["config"]["layer_chunk_size"] = 4
    with pytest.raises(ValueError, match="outside alignment"):
        validator.validate_runtime_config(config, {"selection": None})
