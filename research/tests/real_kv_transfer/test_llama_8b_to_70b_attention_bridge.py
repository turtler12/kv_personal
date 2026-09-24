from __future__ import annotations

import pytest

from research.router.research.real_kv_transfer.llama_8b_to_70b_attention_bridge import (
    _score_bridge_rows,
    aggregate_layer_attention_scores,
    build_parser,
    select_attention_blocks,
    select_query_coverage_blocks,
)


def test_aggregate_layer_attention_scores_averages_aligned_layers() -> None:
    assert aggregate_layer_attention_scores(
        [[0.0, 0.4, 0.8], [0.2, 0.6, 1.0]]
    ) == pytest.approx([0.1, 0.5, 0.9])
    with pytest.raises(ValueError, match="equal non-zero"):
        aggregate_layer_attention_scores([[1.0], [1.0, 2.0]])


def test_select_attention_blocks_reserves_edges_and_retains_document_order() -> None:
    scores = [0.0] * 16
    scores[4:8] = [0.5, 0.4, 0.3, 0.2]
    scores[8:12] = [0.1, 0.1, 0.1, 0.1]
    selection = select_attention_blocks(
        scores,
        block_size=4,
        token_budget=8,
        raw_head=2,
        raw_tail=2,
    )
    assert selection.positions == (0, 1, 4, 5, 6, 7, 14, 15)
    assert selection.block_starts == (4,)
    assert selection.block_scores == pytest.approx((1.4,))


def test_select_attention_blocks_uses_strongest_tokens_for_partial_final_block() -> (
    None
):
    selection = select_attention_blocks(
        [0.0, 0.0, 0.1, 0.9, 0.8, 0.2],
        block_size=4,
        token_budget=3,
        raw_head=1,
        raw_tail=0,
    )
    assert selection.positions == (0, 2, 3)
    assert selection.block_starts == (0,)


def test_select_attention_blocks_validates_budget_contract() -> None:
    with pytest.raises(ValueError, match="must not exceed"):
        select_attention_blocks(
            [1.0, 2.0],
            block_size=1,
            token_budget=1,
            raw_head=1,
            raw_tail=1,
        )


def test_query_coverage_selection_preserves_a_low_magnitude_query_term() -> None:
    selection = select_query_coverage_blocks(
        [
            [30.0, 30.0, 20.0, 20.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0],
        ],
        block_size=2,
        token_budget=4,
        raw_head=0,
        raw_tail=0,
    )
    assert selection.positions == (0, 1, 4, 5)
    assert set(selection.block_starts) == {0, 4}


def test_query_coverage_selection_validates_score_matrix() -> None:
    with pytest.raises(ValueError, match="equal non-zero"):
        select_query_coverage_blocks(
            [[1.0], [1.0, 2.0]],
            block_size=1,
            token_budget=1,
            raw_head=0,
            raw_tail=0,
        )
    with pytest.raises(ValueError, match="finite and non-negative"):
        select_query_coverage_blocks(
            [[-1.0]],
            block_size=1,
            token_budget=1,
            raw_head=0,
            raw_tail=0,
        )


def test_cli_exposes_bridge_and_benchmark_controls(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--cases",
            str(tmp_path / "cases.jsonl"),
            "--output",
            str(tmp_path / "out.json"),
            "--block-size",
            "32",
            "--selected-token-budget",
            "1024",
            "--raw-head",
            "64",
            "--raw-tail",
            "96",
            "--attention-layer-count",
            "6",
            "--target-max-memory",
            '{"0":"10GiB","1":"70GiB","cpu":"128GiB"}',
        ]
    )
    assert args.block_size == 32
    assert args.selected_token_budget == 1024
    assert args.raw_head == 64
    assert args.raw_tail == 96
    assert args.attention_layer_count == 6
    assert args.target_max_memory[0] == "10GiB"


def test_bridge_scoring_uses_honest_variant_name() -> None:
    cases = [
        {
            "id": "case",
            "task": "niah_single_2",
            "context_length": 8192,
            "expected_answer_atoms": ["1234567"],
        }
    ]
    rows = [
        {
            "case_id": "case",
            "variant": "target_native",
            "response": "1234567",
            "ttft_ms": 100.0,
        },
        {
            "case_id": "case",
            "variant": "attention_bridge",
            "response": "1234567",
            "ttft_ms": 40.0,
        },
    ]
    report = _score_bridge_rows(cases, rows)
    assert "attention_bridge" in report["aggregates"]
    assert "mapped" not in report["aggregates"]
    assert report["ttft"]["attention_bridge_mean_ms"] == 40.0
