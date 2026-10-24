import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "campaign" / "q25-full-benchmark" / "dataset_adapters.py"
SPEC = importlib.util.spec_from_file_location("q25_dataset_adapters", MODULE_PATH)
adapters = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(adapters)


def mrcr_record(item_id="upstream-7", body="A tiny poem"):
    prefix = "AbC123"
    return {
        "id": item_id,
        "prompt": json.dumps([
            {"role": "system", "content": "Keep spacing  exact."},
            {"role": "user", "content": "Write a poem about moss."},
            {"role": "assistant", "content": body},
            {"role": "user", "content": "Return the first poem, with the prefix."},
        ]),
        "answer": prefix + body,
        "random_string_to_prepend": prefix,
        "needle_count": 2,
        "date_added": "2025-12-05",
    }


def locomo_document():
    return {
        "conversation": {
            "speaker_a": "Ada",
            "speaker_b": "Bo",
            "session_2_date_time": "Tuesday",
            "session_2": [{"speaker": "Bo", "dia_id": "D2:1", "text": "Second session text."}],
            "session_1_date_time": "Monday",
            "session_1": [
                {"speaker": "Ada", "dia_id": "D1:1", "text": "I saw  two foxes."},
                {"speaker": "Bo", "dia_id": "D1:2", "text": "That's unusual!"},
            ],
        },
        "qa": [
            {"id": "qa-original", "question": "What did Ada see?", "answer": "Two foxes", "evidence": ["D1:1"], "category": 1},
            {"question": "When was the second session?", "answer": "Tuesday", "evidence": ["D2:1"], "category": 2},
        ],
    }


def test_mrcr_adapter_preserves_id_prompt_provenance_and_official_score():
    record = mrcr_record()
    case = adapters.adapt_mrcr_record(record, source_index=4, source_name="fixture.jsonl")

    assert case["case_id"] == "upstream-7"
    assert case["query"] == "Return the first poem, with the prefix."
    assert "System: Keep spacing  exact." in case["context"]
    assert case["provenance"]["prompt"] == record["prompt"]
    assert case["provenance"]["answer"] == record["answer"]
    assert case["provenance"]["source"]["revision"] == "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"

    assert adapters.score_answer("A tiny poem", case)["score"] == 0
    assert adapters.score_answer("AbC123A tiny poem", case) == {
        "score": 1.0, "sequence_matcher": 1.0, "prefix_ok": True, "exact_match": 1.0,
    }
    partial = adapters.score_answer("AbC123A tiny tune", case)["score"]
    assert 0 < partial < 1


def test_locomo_adapter_orders_sessions_and_keeps_exact_source_objects():
    document = locomo_document()
    cases = list(adapters.adapt_locomo_document(document, conversation_index=3))

    assert [case["case_id"] for case in cases] == ["qa-original", "locomo:3:qa:1"]
    assert cases[0]["context"].index("[Session 1 | Monday]") < cases[0]["context"].index("[Session 2 | Tuesday]")
    assert "Ada: I saw  two foxes." in cases[0]["context"]
    assert cases[0]["provenance"]["conversation"] == document["conversation"]
    assert cases[0]["provenance"]["qa"] is document["qa"][0]
    assert cases[0]["metadata"]["evidence"] == ["D1:1"]
    assert cases[0]["provenance"]["source"]["revision"] == "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376"


def test_locomo_normalized_generative_scoring_uses_best_reference():
    case = {"dataset": "locomo", "expected_answer": "The two foxes", "answers": ["The two foxes", "a pair of foxes"]}
    exact = adapters.score_answer("two foxes!", case)
    assert exact["score"] == 1
    assert exact["exact_match"] == 1
    assert exact["contains_reference"] == 1

    partial = adapters.score_answer("I remember foxes", case)
    assert partial["score"] == pytest.approx(0.4)
    assert partial["exact_match"] == 0


def test_locomo_adversarial_questions_require_abstention():
    case = {"dataset": "locomo", "answers": ["No information available"], "metadata": {"category": 5}}
    assert adapters.score_locomo("That is not mentioned in the conversation.", case)["score"] == 1.0
    assert adapters.score_locomo("The answer is Tuesday.", case)["score"] == 0.0


def test_selection_is_deterministic_and_outcome_blind():
    cases = [{"case_id": f"id-{index}", "expected_answer": f"answer-{index}", "model_score": index} for index in range(12)]
    selected = adapters.select_cases(cases, limit=5, seed="fixed")
    mutated = [{**case, "expected_answer": "changed", "model_score": -999} for case in reversed(cases)]
    selected_mutated = adapters.select_cases(mutated, limit=5, seed="fixed")

    assert [case["case_id"] for case in selected] == [case["case_id"] for case in selected_mutated]
    assert [case["case_id"] for case in selected] == [case["case_id"] for case in adapters.select_cases(cases, limit=5, seed="fixed")]
    assert adapters.select_cases(cases, limit=0, seed="fixed") == []
    with pytest.raises(ValueError, match="non-negative"):
        adapters.select_cases(cases, limit=-1)


def test_cli_emits_canonical_jsonl_from_local_mrcr_fixture(tmp_path):
    source = tmp_path / "mrcr.jsonl"
    output = tmp_path / "cases.jsonl"
    records = [mrcr_record("b", "body b"), mrcr_record("a", "body a")]
    source.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--dataset", "mrcr", "--input", str(source),
         "--output", str(output), "--limit", "1", "--seed", "fixture"],
        check=True, text=True, capture_output=True,
    )
    summary = json.loads(result.stdout)
    emitted = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert summary == {"cases": 1, "dataset": "mrcr", "output": str(output)}
    assert len(emitted) == 1
    assert {"case_id", "dataset", "context", "query", "expected_answer", "answers", "scorer", "metadata", "provenance"} <= emitted[0].keys()
    assert emitted[0]["provenance"]["source_name"] == "mrcr.jsonl"


def test_cli_emits_all_locomo_questions_without_network(tmp_path):
    source = tmp_path / "locomo.json"
    output = tmp_path / "locomo.jsonl"
    source.write_text(json.dumps([locomo_document()]), encoding="utf-8")

    assert adapters.main(["--dataset", "locomo", "--input", str(source), "--output", str(output)]) == 0
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["query"] for row in rows] == ["What did Ada see?", "When was the second session?"]
