from __future__ import annotations

import argparse
import json

import pytest

from research.router.research.real_kv_transfer import llama_8b_longbench_logits as runner
from research.router.research.real_kv_transfer.longbench_v2 import CATEGORIES


def _cases() -> list[dict[str, object]]:
    return [
        {
            "id": f"case-{index:02d}",
            "category": CATEGORIES[index % len(CATEGORIES)],
            "prefix": (
                "Instructions\n\nEvidence:\nitem\n\nQuestion:\nquestion?\n\n"
                "A. one\nB. two\nC. three\nD. four\n\nAnswer:"
            ),
            "probe": " ",
            "prompt_sha256": "hash",
            "expected_answer": "ABCD"[index % 4],
            "source_token_count": 100,
            "target_token_count": 100,
            "length_bucket": "short",
        }
        for index in range(60)
    ]


def test_case_id_parser_and_filter_are_strict_and_preserve_frozen_order() -> None:
    cases = _cases()
    assert runner.parse_case_ids("case-03, case-01") == ("case-03", "case-01")
    selected = runner.select_cases(cases, ("case-03", "case-01"))
    assert [case["id"] for case in selected] == ["case-01", "case-03"]
    with pytest.raises(argparse.ArgumentTypeError, match="duplicates"):
        runner.parse_case_ids("case-01,case-01")
    with pytest.raises(argparse.ArgumentTypeError, match="non-empty"):
        runner.parse_case_ids("case-01,")
    with pytest.raises(ValueError, match="unknown case_ids"):
        runner.select_cases(cases, ("missing",))


def test_score_rows_reports_accuracy_categories_and_ttft() -> None:
    cases = _cases()[:6]
    rows = []
    for index, case in enumerate(cases):
        expected = str(case["expected_answer"])
        prediction = expected if index < 5 else ("A" if expected != "A" else "B")
        rows.append(
            {
                "case_id": case["id"],
                "variant": runner.VARIANT,
                "prediction": prediction,
                "ttft_ms": 10.0 + index,
            }
        )
    report = runner.score_rows(cases, rows)
    assert report["total"] == 6
    assert report["correct"] == 5
    assert report["accuracy"] == pytest.approx(5 / 6)
    assert report["mean_ttft_ms"] == pytest.approx(12.5)
    assert set(report["categories"]) == set(CATEGORIES)
    assert all(item["total"] == 1 for item in report["categories"].values())
    with pytest.raises(ValueError, match="missing source rows"):
        runner.score_rows(cases, rows[:-1])


def test_resume_requires_identical_source_config_hash_and_case_ids(tmp_path) -> None:
    output = tmp_path / "source.json"
    config = runner._source_config(
        source_nf4=False,
        source_max_memory={0: "70GiB", "cpu": "0GiB"},
        prefill_chunk_size=2048,
    )
    artifact = {
        "schema_version": runner.SCHEMA_VERSION,
        "source_config": config,
        "benchmark": {
            "cases_file_sha256": "cases-hash",
            "selected_case_ids": ["case-01"],
        },
        "rows": [{"case_id": "case-01", "variant": runner.VARIANT}],
    }
    output.write_text(json.dumps(artifact), encoding="utf-8")
    rows = runner._resume_rows(
        output_path=output,
        resume=True,
        config=config,
        cases_file_sha256="cases-hash",
        case_ids=["case-01"],
    )
    assert len(rows) == 1
    with pytest.raises(ValueError, match="source configuration changed"):
        runner._resume_rows(
            output_path=output,
            resume=True,
            config={**config, "prefill_chunk_size": 1024},
            cases_file_sha256="cases-hash",
            case_ids=["case-01"],
        )
    with pytest.raises(ValueError, match="frozen LongBench cases changed"):
        runner._resume_rows(
            output_path=output,
            resume=True,
            config=config,
            cases_file_sha256="other",
            case_ids=["case-01"],
        )
    assert (
        runner._resume_rows(
            output_path=output,
            resume=False,
            config=config,
            cases_file_sha256="other",
            case_ids=["different"],
        )
        == []
    )


def test_parser_exposes_source_only_runtime_controls(tmp_path) -> None:
    args = runner.build_parser().parse_args(
        [
            "--cases",
            str(tmp_path / "cases.jsonl"),
            "--case-ids",
            "case-03,case-01",
            "--output",
            str(tmp_path / "out.json"),
            "--prefill-chunk-size",
            "1024",
            "--source-max-memory",
            '{"0":"70GiB","cpu":"0GiB"}',
            "--source-nf4",
            "--no-resume",
        ]
    )
    assert args.case_ids == ("case-03", "case-01")
    assert args.prefill_chunk_size == 1024
    assert args.source_max_memory == {0: "70GiB", "cpu": "0GiB"}
    assert args.source_nf4 is True
    assert args.resume is False

    defaults = runner.build_parser().parse_args(
        [
            "--cases",
            str(tmp_path / "cases.jsonl"),
            "--output",
            str(tmp_path / "out.json"),
        ]
    )
    assert defaults.source_nf4 is False
    assert defaults.resume is True
    assert defaults.prefill_chunk_size == 2048
