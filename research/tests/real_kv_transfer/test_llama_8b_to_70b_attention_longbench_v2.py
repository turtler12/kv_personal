from __future__ import annotations

import pytest

from research.router.research.real_kv_transfer.llama_8b_to_70b_attention_longbench_v2 import (
    VARIANTS,
    build_parser,
    parse_case,
    score_rows,
    validate_config,
)
from research.router.research.real_kv_transfer.longbench_v2 import CATEGORIES


def _cases() -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for index in range(60):
        cases.append(
            {
                "id": f"case-{index:02d}",
                "category": CATEGORIES[index % len(CATEGORIES)],
                "prefix": (
                    "You are answering a LongBench v2 multiple-choice task.\n"
                    "Choose exactly one option. Return only A, B, C, or D.\n\n"
                    f"Evidence:\nevidence {index}\n\nQuestion:\nquestion {index}?\n\n"
                    "A. one\nB. two\nC. three\nD. four\n\nAnswer:"
                ),
                "probe": " ",
                "prompt_sha256": "hash",
                "expected_answer": "ABCD"[index % 4],
                "source_token_count": 100,
                "target_token_count": 100,
                "length_bucket": "short",
            }
        )
    return cases


def test_parse_case_preserves_exact_prompt_and_moves_question_to_query() -> None:
    case = _cases()[0]
    parsed = parse_case(case)
    assert parsed.document_text + parsed.query_text == case["prefix"] + case["probe"]
    assert parsed.document_text.endswith("Evidence:\nevidence 0")
    assert parsed.query_text.startswith("\n\nQuestion:\nquestion 0?")
    assert parsed.query_text.endswith("Answer: ")

    with pytest.raises(ValueError, match="Question marker"):
        parse_case({**case, "prefix": "no canonical marker"})


def test_score_rows_reports_attention_bridge_retention_without_mapped_label() -> None:
    cases = _cases()
    rows = []
    for index, case in enumerate(cases):
        expected = str(case["expected_answer"])
        for variant in VARIANTS:
            prediction = expected
            if variant == "attention_bridge" and index < 3:
                prediction = "B" if expected != "B" else "C"
            rows.append(
                {
                    "case_id": case["id"],
                    "variant": variant,
                    "prediction": prediction,
                    "ttft_ms": 100.0 if variant == "target_native" else 40.0,
                }
            )

    report = score_rows(cases, rows)
    assert set(report["variants"]) == {"target_native", "attention_bridge"}
    assert "mapped" not in report["variants"]
    assert report["variants"]["target_native"]["accuracy"] == 1.0
    assert report["variants"]["attention_bridge"]["accuracy"] == pytest.approx(
        0.95
    )
    assert report["quality_retention"] == pytest.approx(0.95)
    assert report["ttft_speedup"] == pytest.approx(2.5)


def test_config_and_cli_cover_attention_budget_and_memory_contract(tmp_path) -> None:
    validate_config(
        block_size=32,
        selected_token_budget=1024,
        raw_head=64,
        raw_tail=96,
        attention_layer_count=6,
    )
    with pytest.raises(ValueError, match="must not exceed"):
        validate_config(
            block_size=32,
            selected_token_budget=100,
            raw_head=64,
            raw_tail=96,
            attention_layer_count=6,
        )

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
    assert args.attention_layer_count == 6
    assert args.target_max_memory == {0: "10GiB", 1: "70GiB", "cpu": "128GiB"}
