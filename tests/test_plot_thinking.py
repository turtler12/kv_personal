from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).parents[1]
DEMO = ROOT / "demos" / "onetriangle-transfer"
sys.path.insert(0, str(DEMO))


def _load():
    path = DEMO / "plot_thinking.py"
    spec = importlib.util.spec_from_file_location("plot_thinking", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


plot_thinking = _load()
import compositional_probe  # noqa: E402


def _artifacts() -> tuple[dict, dict]:
    documents = compositional_probe.build_probe(32, 20261004)[:4]
    selected = []
    thinking_rows = []
    closed_rows = []
    for document in documents:
        questions = []
        for question_index, question in enumerate(document["questions"]):
            question_id = (
                f"{document['id']}:q{question_index}:{question['category']}"
            )
            questions.append({**question, "question_id": question_id})
            for arm_index, arm in enumerate(plot_thinking.ARMS):
                common = {
                    "document_id": document["id"],
                    "category": question["category"],
                    "services": question["services"],
                    "query": question["query"],
                    "answer": question["answer"],
                    "arm": arm,
                    "context_tokens": 700,
                }
                passed = (question_index + arm_index) % 2 == 0
                thinking_rows.append(
                    {
                        **common,
                        "question_id": question_id,
                        "score": {
                            "raw_exact_eos": False,
                            "parsed_final_exact_eos": passed,
                            "valid_delimiter": True,
                            "eos": True,
                            "truncated": False,
                        },
                        "decode": {
                            "generated_tokens": 100 + arm_index,
                            "generation_token_ids": [1, 2],
                        },
                    }
                )
                closed_rows.append(
                    {
                        **common,
                        "question_index": question_index,
                        "correct": passed,
                        "decode": {
                            "generated_tokens": 4 + arm_index,
                            "generation_token_ids": [1, 2],
                        },
                    }
                )
        selected.append({**document, "questions": questions})
    thinking = {
        "status": "complete",
        "provenance": {"mapper_sha256": "mapper", "max_new_tokens": 1024},
        "dataset": {"generated_documents": 32, "selected_documents": selected},
        "rows": thinking_rows,
    }
    closed = {
        "status": "complete",
        "provenance": {"mapper_sha256": "mapper", "max_new_tokens": 48},
        "rows": closed_rows,
    }
    return thinking, closed


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value))


def test_matched_comparison_validates_and_renders(tmp_path: Path) -> None:
    thinking, closed = _artifacts()
    thinking_path = tmp_path / "thinking.json"
    closed_path = tmp_path / "closed.json"
    _write(thinking_path, thinking)
    _write(closed_path, closed)
    _, _, metrics = plot_thinking.load_comparison(thinking_path, closed_path)
    assert len(metrics["arms"]) == 3
    assert all(item["total"] == 8 for item in metrics["arms"])
    assert all(item["thinking_raw_passed"] == 0 for item in metrics["arms"])
    result = plot_thinking.plot(
        thinking_path, closed_path, tmp_path / "thinking-comparison.png"
    )
    assert Path(result["png"]).is_file()
    assert Path(result["svg"]).is_file()


@pytest.mark.parametrize("failure", ["mapper", "gold", "incomplete"])
def test_comparison_refuses_mismatched_or_incomplete_inputs(
    tmp_path: Path, failure: str
) -> None:
    thinking, closed = _artifacts()
    if failure == "mapper":
        closed["provenance"]["mapper_sha256"] = "different"
    elif failure == "gold":
        closed["rows"][0]["answer"] = "wrong"
    else:
        thinking["rows"].pop()
    thinking_path = tmp_path / "thinking.json"
    closed_path = tmp_path / "closed.json"
    _write(thinking_path, thinking)
    _write(closed_path, closed)
    with pytest.raises(ValueError):
        plot_thinking.load_comparison(thinking_path, closed_path)
