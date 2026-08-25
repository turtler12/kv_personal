from __future__ import annotations

import json
from pathlib import Path

import pytest

from router.research.real_kv_transfer import ruler_recall

PREFIX_HASH = "a" * 64
PROBE_HASH = "b" * 64


def _official_row(*answers: str) -> dict[str, object]:
    answers = answers or ("1234567",)
    facts = " ".join(f"The magic value is {answer}." for answer in answers)
    return {
        "input": f"Essay before. {facts}\nWhat is the magic value?",
        "outputs": list(answers),
        "answer_prefix": " Answer:",
        "length": 4096,
        "token_position_answer": 128,
    }


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _result(case_id: object, variant: str, response: str, **extra: object) -> dict[str, object]:
    return {
        "schema_version": ruler_recall.RESULT_SCHEMA,
        "case_id": case_id,
        "variant": variant,
        "response": response,
        "generation_truncated": False,
        "prefix_token_sha256": PREFIX_HASH,
        "probe_token_sha256": PROBE_HASH,
        "needle_normalized_positions": [0.25],
        "kl32": 0.25,
        "first_token_kl": 0.5,
        "first_token_top1_agreement": 1.0,
        "continuation_token_agreement": 0.75,
        **extra,
    }


def test_cli_import_validate_evaluate_end_to_end(tmp_path: Path) -> None:
    official = tmp_path / "official.jsonl"
    cases_path = tmp_path / "cases.jsonl"
    results_path = tmp_path / "results.jsonl"
    eval_path = tmp_path / "eval.json"
    per_example_path = tmp_path / "per_example.jsonl"
    _write_jsonl(official, [_official_row()])

    assert ruler_recall.main(
        [
            "import-ruler",
            "--input",
            str(official),
            "--output",
            str(cases_path),
            "--task",
            "niah_single_2",
            "--context-length",
            "4096",
        ]
    ) == 0
    cases = ruler_recall.read_jsonl(cases_path)
    case = cases[0]
    assert case["prefix"] + case["probe"] == case["input"] + case["answer_prefix"]
    assert case["expected_answer_atoms"] == ["1234567"]
    assert case["atom_character_offsets"][0]["start"] == str(case["input"]).index(
        "1234567"
    )
    assert case["provenance"]["random_seed"] == 42
    assert "_source_line" not in case

    responses = {
        "target_native": "1234567",
        "direct": "1234567 and 1234567",
        "mapped": "1234567 plus 7654321",
        "no_context": "I do not know",
        "shuffled_cache": "7654321",
    }
    rows = [_result(case["id"], variant, response) for variant, response in responses.items()]
    _write_jsonl(results_path, rows)

    assert ruler_recall.main(
        ["validate", "--cases", str(cases_path), "--results", str(results_path)]
    ) == 0
    assert ruler_recall.main(
        [
            "evaluate",
            "--cases",
            str(cases_path),
            "--results",
            str(results_path),
            "--output",
            str(eval_path),
            "--per-example-output",
            str(per_example_path),
        ]
    ) == 0
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == ruler_recall.EVAL_SCHEMA
    mapped = next(row for row in payload["per_example"] if row["variant"] == "mapped")
    assert mapped["precision"] == 0.5
    assert mapped["recall"] == 1.0
    assert mapped["hallucinated_count"] == 1
    mapped_aggregate = next(
        row for row in payload["aggregates"]["variant"] if row["variant"] == "mapped"
    )
    assert mapped_aggregate["hallucination_rate"] == 1.0
    assert mapped_aggregate["mean_hallucinated_count"] == 1.0
    assert payload["validity"] == {
        "generation_truncation_gate_passed": True,
        "generation_truncation_rate": 0.0,
        "generation_truncation_rate_max": 0.01,
        "missing_required_rows": [],
        "retention_interpretable": True,
        "token_hash_mismatches": 0,
    }
    direct_retention = next(
        row for row in payload["native_relative"] if row["variant"] == "direct"
    )
    assert direct_retention["native_ratio"] == 1.0
    assert direct_retention["paired_f1_delta_bootstrap_95ci"] == [0.0, 0.0]
    assert payload["aggregates"]["variant_position"][0]["position_bin"] == "early"
    assert per_example_path.read_text(encoding="utf-8").count("\n") == 5


def test_import_rejects_missing_final_what_marker() -> None:
    with pytest.raises(ValueError, match="query marker"):
        ruler_recall.import_ruler_rows(
            [{**_official_row(), "input": "No final question 1234567"}],
            task="niah_single_2",
            context_length=4096,
            source="synthetic",
        )


def test_import_enforces_task_answer_cardinality() -> None:
    with pytest.raises(ValueError, match="requires 4 distinct answer atoms"):
        ruler_recall.import_ruler_rows(
            [_official_row()],
            task="niah_multivalue",
            context_length=4096,
            source="synthetic",
        )


def test_select_balanced_cases_is_outcome_blind_and_stable(tmp_path: Path) -> None:
    positions = [100, 200, 300, 1500, 1600, 1700, 3000, 3100, 3200]
    rows = [
        {**_official_row(str(1_234_567 + index)), "token_position_answer": position}
        for index, position in enumerate(positions)
    ]
    cases = ruler_recall.import_ruler_rows(
        rows,
        task="niah_single_2",
        context_length=4096,
        source="synthetic",
    )
    selected, manifest = ruler_recall.select_balanced_cases(
        list(reversed(cases)), samples_per_cell=6
    )
    assert [case["sample_index"] for case in selected] == [0, 1, 3, 4, 6, 7]
    assert manifest["outcome_blind"] is True
    assert manifest["position_quotas_per_cell"] == {
        "early": 2,
        "middle": 2,
        "late": 2,
    }

    pool_path = tmp_path / "pool.jsonl"
    output_path = tmp_path / "selected.jsonl"
    manifest_path = tmp_path / "selection.json"
    _write_jsonl(pool_path, cases)
    assert ruler_recall.main(
        [
            "select-balanced",
            "--cases",
            str(pool_path),
            "--output",
            str(output_path),
            "--manifest",
            str(manifest_path),
            "--samples-per-cell",
            "6",
        ]
    ) == 0
    written = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert written["selected_case_count"] == 6
    assert len(written["cases_sha256"]) == 64


def test_multi_atom_selection_position_uses_all_hidden_details() -> None:
    case = {
        "prefix": "x" * 900,
        "token_position_answer": 900,
        "ruler_length": 1000,
        "atom_character_offsets": [
            {"start": 90},
            {"start": 270},
            {"start": 450},
            {"start": 630},
        ],
    }
    # The official field records the final needle and is late. The center of all
    # hidden details is middle, which is the outcome-blind balancing proxy.
    assert ruler_recall._position_bin(ruler_recall._selection_position(case)) == "middle"


def test_validate_rejects_missing_required_variant() -> None:
    cases = ruler_recall.import_ruler_rows(
        [_official_row()],
        task="niah_single_2",
        context_length=4096,
        source="synthetic",
    )
    results = [_result(cases[0]["id"], "target_native", "1234567")]
    with pytest.raises(ValueError, match="missing required result rows"):
        ruler_recall.validate_results(results, cases)


def test_validate_rejects_bad_atom_offset() -> None:
    cases = ruler_recall.import_ruler_rows(
        [_official_row()],
        task="niah_single_2",
        context_length=4096,
        source="synthetic",
    )
    cases[0]["atom_character_offsets"][0]["start"] = 0
    with pytest.raises(ValueError, match="offset does not identify atom"):
        ruler_recall.validate_cases(cases)


def test_validate_rejects_nonfinite_kl_and_hash_mismatch() -> None:
    cases = ruler_recall.import_ruler_rows(
        [_official_row()],
        task="niah_single_2",
        context_length=4096,
        source="synthetic",
    )
    rows = [
        _result(cases[0]["id"], variant, "1234567")
        for variant in ruler_recall.REQUIRED_VARIANTS
    ]
    rows[0]["kl32"] = float("nan")
    with pytest.raises(ValueError, match="finite and nonnegative"):
        ruler_recall.validate_results(rows, cases)
    rows[0]["kl32"] = 0.1
    rows[1]["prefix_token_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="token hash or needle position mismatch"):
        ruler_recall.validate_results(rows, cases)


def test_extracts_distinct_seven_digit_atoms_only() -> None:
    assert ruler_recall.extract_answer_atoms(
        "1234567 1234567 01234567 7654321"
    ) == ["1234567", "7654321"]


def test_fidelity_link_reports_kl_failure_discrimination() -> None:
    cases = ruler_recall.import_ruler_rows(
        [_official_row("1234567"), _official_row("2345678"), _official_row("3456789")],
        task="niah_single_2",
        context_length=4096,
        source="synthetic",
    )
    rows: list[dict[str, object]] = []
    for index, case in enumerate(cases):
        answer = str(case["expected_answer_atoms"][0])
        for variant in ruler_recall.REQUIRED_VARIANTS:
            response = answer
            kl32 = 0.01
            if variant == "mapped" and index > 0:
                response = "7654321"
                kl32 = 1.0 + index
            rows.append(_result(case["id"], variant, response, kl32=kl32))
    payload = ruler_recall.evaluate(cases, rows)
    mapped = next(row for row in payload["fidelity_link"] if row["variant"] == "mapped")
    assert mapped["target_native_correct_count"] == 3
    assert mapped["spearman_kl32_vs_f1"] < 0
    assert mapped["kl32_failure_auroc"] == 1.0
    assert mapped["kl32_failure_auprc"] == 1.0
