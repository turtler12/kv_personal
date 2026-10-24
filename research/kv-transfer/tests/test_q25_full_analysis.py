import importlib.util
import json
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[3] / "campaign/q25-full-benchmark/analyze.py"
SPEC = importlib.util.spec_from_file_location("q25_full_analyze", SCRIPT)
assert SPEC and SPEC.loader
analyze = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = analyze
SPEC.loader.exec_module(analyze)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_repository_native_scoring_routes():
    mc = analyze.score_result(
        {"case_id": "mc", "task": "quality", "output": {"correct": True}},
        {"id": "mc", "task": "quality", "expected": "B"},
    )
    assert mc["score"] == 1.0
    assert mc["metric"] == "correct"

    locomo_case = {
        "id": "loc", "task": "locomo", "expected": "two foxes",
        "source": {"case_id": "loc", "dataset": "locomo", "expected_answer": "two foxes", "answers": ["two foxes"], "metadata": {"category": 1}},
    }
    locomo = analyze.score_result(
        {"case_id": "loc", "task": "locomo", "output": {"text": "I saw two foxes!"}}, locomo_case,
    )
    assert locomo["score"] == pytest.approx(2 / 3)
    assert locomo["details"]["contains_reference"] == 1.0

    ruler = analyze.score_result(
        {"case_id": "r", "task": "niah_multiquery", "output": {"response": "Answers: 1234567 and 7654321, plus 1111111"}},
        {"id": "r", "task": "niah_multiquery", "expected": ["1234567", "7654321"], "source": {"expected_answer_atoms": ["1234567", "7654321"]}},
    )
    assert ruler["score"] == pytest.approx(0.8)
    assert ruler["details"]["containment"] == 1.0
    assert ruler["details"]["exact_set_match"] is False

    nested_ruler = analyze.score_result(
        {"case_id": "r2", "task": "niah_single_2", "output": {"text": "the key is 1234567"}},
        {"id": "r2", "task": "niah_single_2", "source": {"expected": {"expected_answer_atoms": ["1234567"]}}},
    )
    assert nested_ruler["score"] == 1.0

    zebra = analyze.score_result(
        {"case_id": "z", "task": "zebralogic", "output": {"text": "</think> Answer: C"}},
        {"id": "z", "task": "zebralogic", "expected": "C", "source": {"answer": "C", "context": "puzzle", "question": "question"}},
    )
    assert zebra["score"] == 1.0
    assert zebra["details"]["extracted"] == "C"

    raw_zebra = analyze.score_result(
        {"case_id": "z2", "task": "zebralogic", "output": {"text": "Answer: B"}},
        {"id": "z2", "task": "zebralogic", "expected_answer": "B", "context": "puzzle", "question": "question"},
    )
    assert raw_zebra["score"] == 1.0
    assert raw_zebra["details"]["expected"] == "B"


def test_report_task_groups_campaign_benchmarks():
    assert analyze.report_task({"task": "generic"}, {"dataset": "mrcr"}) == "mrcr"
    assert analyze.report_task({"task": "generic"}, {"dataset": "locomo"}) == "locomo"
    assert analyze.report_task({"task": "niah_multiquery"}, {"task": "niah_multiquery"}) == "ruler"
    assert analyze.report_task({"task": "bamboo_paperqa_16k"}, {}) == "bamboo_paperqa"
    assert analyze.report_task({"task": "longbench2_28k"}, {}) == "longbench_v2"


def test_paired_bootstrap_is_deterministic_and_paired():
    rows = [
        analyze.Scored("a", "toy", "native-3b", 0.0, "correct", {}),
        analyze.Scored("a", "toy", "native-7b", 1.0, "correct", {}),
        analyze.Scored("a", "toy", "transfer-3b-72b", 1.0, "correct", {}),
        analyze.Scored("b", "toy", "native-3b", 1.0, "correct", {}),
        analyze.Scored("b", "toy", "native-7b", 0.0, "correct", {}),
        analyze.Scored("b", "toy", "transfer-3b-72b", 1.0, "correct", {}),
    ]
    first = analyze.paired_bootstrap(rows, resamples=1000, seed=7)
    second = analyze.paired_bootstrap(rows, resamples=1000, seed=7)
    assert first == second
    task = {row["baseline_arm"]: row for row in first if row["task"] == "toy"}
    assert task["native-3b"]["delta"] == 0.5
    assert task["native-7b"]["delta"] == 0.5
    assert task["native-3b"]["n_pairs"] == 2


def test_analysis_emits_json_csv_and_png(tmp_path):
    cases = tmp_path / "cases.jsonl"
    results_a = tmp_path / "results-a.jsonl"
    results_b = tmp_path / "results-b.jsonl"
    write_jsonl(cases, [
        {"id": "a", "task": "quality", "expected": "A"},
        {"id": "b", "task": "quality", "expected": "B"},
    ])
    write_jsonl(results_a, [
        {"case_id": "a", "task": "quality", "arm": "native-3b", "output": {"correct": False}},
        {"case_id": "a", "task": "quality", "arm": "native-7b", "output": {"correct": True}},
        {"case_id": "a", "task": "quality", "arm": "transfer-3b-72b", "output": {"correct": True}},
    ])
    write_jsonl(results_b, [
        {"case_id": "b", "task": "quality", "arm": "native-3b", "output": {"correct": True}},
        {"case_id": "b", "task": "quality", "arm": "native-7b", "output": {"correct": False}},
        {"case_id": "b", "task": "quality", "arm": "transfer-3b-72b", "output": {"correct": True}},
    ])
    prefix = tmp_path / "report"
    payload = analyze.analyze([cases], [results_a, results_b], prefix, resamples=200, seed=11)
    assert payload["bootstrap"] == {"resamples": 200, "seed": 11, "confidence": 0.95, "method": "paired percentile"}
    for suffix in (".json", ".csv", ".png"):
        path = prefix.with_suffix(suffix)
        assert path.exists() and path.stat().st_size > 0
    assert "record_type,task,arm" in prefix.with_suffix(".csv").read_text(encoding="utf-8")
    assert prefix.with_suffix(".png").read_bytes().startswith(b"\x89PNG")


def test_duplicate_results_and_missing_cases_fail(tmp_path):
    path = tmp_path / "results.jsonl"
    row = {"case_id": "a", "arm": "native-3b", "output": {"correct": True}}
    write_jsonl(path, [row, row])
    with pytest.raises(ValueError, match="duplicate"):
        analyze.load_results([path])
    with pytest.raises(ValueError, match="missing canonical case"):
        analyze.score_rows([row], {})
