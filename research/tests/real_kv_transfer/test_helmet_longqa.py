from __future__ import annotations

import copy

import pytest
import torch

from router.research.real_kv_transfer.helmet_longqa import (
    CASE_SCHEMA,
    CATEGORY,
    DATASET_REVISION,
    HELMET_REVISION,
    LENGTH_BUCKET,
    MODEL_INPUT_MAX_TOKENS,
    QUESTION_MARKER,
    SEQUENTIAL_EXECUTION,
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    TARGET_ARTIFACT_SCHEMA,
    TARGET_DECODING,
    TARGET_MODEL_ID,
    TARGET_REVISION,
    _demo_text,
    _processed_row,
    score_target_artifact,
    validate_cases,
)
from router.research.real_kv_transfer.llama_8b_to_70b_saliency_longbench_v2 import (
    select_pilot_cases,
)
from router.research.real_kv_transfer.llama_8b_to_70b_sequential_longbench_v2 import (
    _greedy_generate_at_split_positions,
)


def _row(row_id: int, answer_index: int = 1) -> dict[str, object]:
    options = [f"option-{row_id}-{index}" for index in range(4)]
    return {
        "id": row_id,
        "context": "story",
        "input": f"question-{row_id}",
        "options": options,
        "answer": [options[answer_index]],
    }


def _case(case_id: int = 1, answer: str = "B") -> dict[str, object]:
    full_prompt = f"story{QUESTION_MARKER}question\nanswer"
    return {
        "schema_version": CASE_SCHEMA,
        "id": f"infbench-choice-{case_id}",
        "upstream_id": case_id,
        "category": CATEGORY,
        "benchmark_category": "HELMET LongQA",
        "length_bucket": LENGTH_BUCKET,
        "prefix": full_prompt[:-1],
        "probe": full_prompt[-1:],
        "question_marker": QUESTION_MARKER,
        "tokenization_add_special_tokens": False,
        "prompt_sha256": "a" * 64,
        "expected_answer": answer,
        "helmet_answers": [answer, f"{answer}. option"],
        "source_token_count": 100,
        "target_token_count": 100,
        "max_context_tokens": MODEL_INPUT_MAX_TOKENS,
        "official_standard_100": case_id == 1,
        "provenance": {
            "helmet_revision": HELMET_REVISION,
            "dataset_revision": DATASET_REVISION,
        },
    }


def test_processed_row_and_seeded_demo_selection_are_deterministic() -> None:
    rows = [_processed_row(_row(index)) for index in range(5)]
    first, first_ids = _demo_text(rows[0], rows, seed=42, shots=2)
    second, second_ids = _demo_text(rows[0], rows, seed=42, shots=2)

    assert rows[0]["expected_answer"] == "B"
    assert first == second
    assert first_ids == second_ids
    assert 0 not in first_ids
    assert len(first_ids) == 2
    assert "[story text]" in first


def test_helmet_cases_dispatch_through_shared_sparse_exact_selector() -> None:
    cases = [_case(index) for index in range(1, 4)]

    validate_cases(cases)
    selected = select_pilot_cases(cases, pilot_limit=2)

    assert [case["id"] for case in selected] == [
        "infbench-choice-1",
        "infbench-choice-3",
    ]


def test_helmet_pilot_100_uses_official_seeded_membership() -> None:
    cases = [_case(index) for index in range(1, 102)]
    for index, case in enumerate(cases):
        case["official_standard_100"] = index != 50

    selected = select_pilot_cases(cases, pilot_limit=100)

    assert len(selected) == 100
    assert "infbench-choice-51" not in {str(case["id"]) for case in selected}


def test_helmet_validation_rejects_extra_special_tokens() -> None:
    case = _case()
    case["tokenization_add_special_tokens"] = True

    with pytest.raises(ValueError, match="extra special tokens"):
        validate_cases([case])


def test_helmet_greedy_audit_preserves_original_and_compact_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    def advance(
        _model: object,
        _token: torch.Tensor,
        cache: object,
        *,
        original_position: int,
        compact_cache_position: int,
    ) -> tuple[torch.Tensor, object, int]:
        calls.append((original_position, compact_cache_position))
        logits = torch.full((1, 12), -1.0)
        logits[0, 9] = 5.0
        return logits, cache, 9

    monkeypatch.setattr(
        "router.research.real_kv_transfer.llama_8b_to_70b_sequential_longbench_v2._eos_token_ids",
        lambda _tokenizer, _model: {9},
    )
    monkeypatch.setattr(
        "router.research.real_kv_transfer.llama_8b_to_70b_sequential_longbench_v2._state_with_split_positions",
        advance,
    )
    initial = torch.full((1, 12), -1.0)
    initial[0, 2] = 5.0

    generated = _greedy_generate_at_split_positions(
        object(),
        initial,
        object(),
        tokenizer=object(),
        max_new_tokens=10,
        original_next_position=100,
        compact_next_position=50,
    )

    assert generated == [2, 9]
    assert calls == [(100, 50)]


def test_paired_helmet_report_scores_quality_and_ttft() -> None:
    cases = [_case(1, "A"), _case(2, "B")]
    cases[0]["official_standard_100"] = False
    cases[1]["official_standard_100"] = True
    rows = [
        {
            "case_id": "infbench-choice-1",
            "variant": "target_native",
            "prediction": "A",
            "decoding": TARGET_DECODING,
            "ttft_ms": 100.0,
            "official_greedy_response": "A",
            "end_to_end_ms": 110.0,
        },
        {
            "case_id": "infbench-choice-1",
            "variant": "saliency_repaired_kv",
            "prediction": "A",
            "decoding": TARGET_DECODING,
            "choice_logits": {"A": 4.0, "B": 1.0, "C": 0.0, "D": -1.0},
            "source_choice_logits": {"A": 3.0, "B": 1.0, "C": 0.0, "D": -1.0},
            "ttft_ms": 40.0,
            "official_greedy_response": "A",
            "end_to_end_ms": 45.0,
        },
        {
            "case_id": "infbench-choice-2",
            "variant": "target_native",
            "prediction": "A",
            "decoding": TARGET_DECODING,
            "ttft_ms": 200.0,
            "official_greedy_response": "A",
            "end_to_end_ms": 210.0,
        },
        {
            "case_id": "infbench-choice-2",
            "variant": "saliency_repaired_kv",
            "prediction": "B",
            "decoding": TARGET_DECODING,
            "choice_logits": {"A": 1.0, "B": 4.0, "C": 0.0, "D": -1.0},
            "source_choice_logits": {"A": 1.0, "B": 3.0, "C": 0.0, "D": -1.0},
            "ttft_ms": 80.0,
            "official_greedy_response": "B",
            "end_to_end_ms": 90.0,
        },
    ]

    cases_sha = "c" * 64
    artifact = {
        "schema_version": TARGET_ARTIFACT_SCHEMA,
        "complete": True,
        "execution": SEQUENTIAL_EXECUTION,
        "cases_file": {"sha256": cases_sha},
        "case_ids": [case["id"] for case in cases],
        "source": {
            "model_id": SOURCE_MODEL_ID,
            "revision": SOURCE_REVISION,
            "dtype": "bfloat16",
        },
        "target": {
            "model_id": TARGET_MODEL_ID,
            "revision": TARGET_REVISION,
            "quantization": "bitsandbytes-nf4-double-quant",
            "cuda_shards": [0, 1],
        },
        "repair_config": {
            "cases_sha256": cases_sha,
            "block_size": 64,
            "selected_token_budget": 39_680,
            "selected_token_fraction": 0.25,
            "category_selected_token_fractions": {CATEGORY: 0.395},
            "min_selected_token_budget": 1_536,
            "raw_head": 128,
            "raw_tail": 128,
            "attention_layer_count": 4,
            "prefill_chunk_size": 2_048,
            "attention_query_chunk_size": 16,
            "attention_query_chunk_policy": "max_chunk_bounded_by_prefix_token_product",
            "attention_query_chunk_token_ceiling": 400_000,
            "block_halo": 8,
            "selector_query_tail_tokens": 0,
            "cache_mode": "sparse_exact",
            "selection_mode": "mean",
            "source_logit_weight": 0.0,
            "category_source_logit_weights": {
                "Multi-Document QA": 0.15,
                CATEGORY: 0.4,
            },
            "execution": SEQUENTIAL_EXECUTION,
        },
        "rows": rows,
    }
    report = score_target_artifact(
        cases,
        artifact,
        cases_sha256=cases_sha,
        bootstrap_samples=200,
    )

    assert report["native"]["accuracy"] == 0.5
    assert report["candidate"]["accuracy"] == 1.0
    assert report["quality_point_gate_candidate_not_more_than_5_points_below_native"]
    assert report["ttft"]["median_candidate_native_ratio"] == pytest.approx(0.4)

    tampered = copy.deepcopy(artifact)
    tampered["cases_file"]["sha256"] = "d" * 64
    with pytest.raises(ValueError, match="cases SHA-256 changed"):
        score_target_artifact(
            cases,
            tampered,
            cases_sha256=cases_sha,
            bootstrap_samples=20,
        )
