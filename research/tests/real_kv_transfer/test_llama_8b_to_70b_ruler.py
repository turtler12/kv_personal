from __future__ import annotations

import pytest

from research.router.research.real_kv_transfer.llama_8b_to_70b_ruler import (
    build_parser,
    filter_cases,
    parse_csv_ints,
    score_paired_rows,
    split_mapped_prefix,
)


def _case(case_id: str, task: str, length: int, expected: str) -> dict[str, object]:
    return {
        "id": case_id,
        "task": task,
        "context_length": length,
        "expected_answer_atoms": [expected],
    }


def test_filter_cases_preserves_order_and_applies_limit() -> None:
    cases = [
        _case("a", "niah_single_2", 8192, "1234567"),
        _case("b", "niah_multikey_1", 32768, "2345678"),
        _case("c", "niah_single_2", 32768, "3456789"),
    ]
    selected = filter_cases(
        cases,
        context_lengths=(32768,),
        tasks=("niah_single_2",),
        limit=1,
    )
    assert [row["id"] for row in selected] == ["c"]
    with pytest.raises(ValueError, match="limit"):
        filter_cases(cases, limit=0)


def test_split_mapped_prefix_keeps_query_out_of_source_input() -> None:
    mapped, repair = split_mapped_prefix([1, 2, 3, 4, 5], 2)
    assert mapped == [1, 2, 3]
    assert repair == [4, 5]
    assert split_mapped_prefix([1, 2], 0) == ([1, 2], [])
    with pytest.raises(ValueError, match="source prefix"):
        split_mapped_prefix([1, 2], 2)


def test_official_scoring_reports_paired_quality_retention() -> None:
    cases = [_case("a", "niah_single_2", 8192, "1234567")]
    rows = [
        {
            "case_id": "a",
            "variant": "target_native",
            "response": "1234567",
            "ttft_ms": 100.0,
        },
        {
            "case_id": "a",
            "variant": "mapped",
            "response": "1234567",
            "ttft_ms": 40.0,
        },
    ]
    report = score_paired_rows(cases, rows)
    assert report["aggregates"]["target_native"]["exact_set_match"] == 1.0
    assert report["quality_retention"] == {
        "f1": 1.0,
        "official_ruler_containment": 1.0,
    }
    assert report["ttft"]["speedup"] == 2.5
    rows[-1]["response"] = "7654321"
    degraded = score_paired_rows(cases, rows)
    assert degraded["quality_retention"]["f1"] == 0.0


def test_scoring_rejects_unpaired_results() -> None:
    cases = [_case("a", "niah_single_2", 8192, "1234567")]
    with pytest.raises(ValueError, match="missing paired"):
        score_paired_rows(
            cases,
            [{"case_id": "a", "variant": "target_native", "response": "1234567"}],
        )


def test_cli_filters_and_nf4_memory_parse(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--cases",
            str(tmp_path / "cases.jsonl"),
            "--mapper",
            str(tmp_path / "mapper.safetensors"),
            "--output",
            str(tmp_path / "out.json"),
            "--context-lengths",
            "8192,32768",
            "--tasks",
            "niah_single_2,niah_multikey_1",
            "--target-max-memory",
            '{"0":"10GiB","1":"70GiB","cpu":"128GiB"}',
        ]
    )
    assert args.context_lengths == (8192, 32768)
    assert args.tasks == ("niah_single_2", "niah_multikey_1")
    assert args.target_max_memory[0] == "10GiB"
    with pytest.raises(Exception):
        parse_csv_ints("0")
