import pytest

import prepare_deepseek_longbench_compression as prepare


def test_passage_retrieval_query_requests_the_expected_identifier() -> None:
    query = prepare.format_query("passage_retrieval_en", "A description of a pine tree.")
    assert "Which numbered paragraph" in query
    assert "Paragraph N" in query
    assert "pine tree" in query


def test_other_dataset_query_is_unchanged() -> None:
    assert prepare.format_query("hotpotqa", "Who won?") == "Who won?"


def test_prepare_row_records_complete_selector_latency() -> None:
    ticks = iter([10.0, 10.0125])
    row = prepare.prepare_row(
        {
            "_id": "example",
            "dataset": "hotpotqa",
            "context": "The answer is amber.",
            "input": "What is the answer?",
            "answers": ["amber"],
        },
        budget_fraction=1.0,
        target_chars=100,
        keep_head=0,
        keep_tail=0,
        clock=lambda: next(ticks),
    )

    assert row["compression"]["selector_latency_ms"] == pytest.approx(12.5)
