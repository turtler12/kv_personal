from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest


DEMO = Path(__file__).parents[1]
REPO = Path(__file__).parents[3]
sys.path.insert(0, str(DEMO))

import qasper_data  # noqa: E402
import qasper_probe  # noqa: E402


def _annotation(
    *,
    unanswerable: bool = False,
    extractive: list[str] | None = None,
    yes_no: bool | None = None,
    free_form: str = "",
) -> dict:
    return {
        "unanswerable": unanswerable,
        "extractive_spans": extractive or [],
        "yes_no": yes_no,
        "free_form_answer": free_form,
        "evidence": [],
        "highlighted_evidence": [],
    }


def _paper(paper_id: str, question_prefix: str, answer: dict | None = None) -> dict:
    annotation = answer or _annotation(free_form="reference answer")
    return {
        "id": paper_id,
        "title": f"title sentinel {paper_id}",
        "abstract": f"abstract sentinel {paper_id}",
        "full_text": {
            "section_name": ["Methods", "Results"],
            "paragraphs": [
                [f"Paper paragraph {paper_id} one."],
                [f"Paper paragraph {paper_id} two."],
            ],
        },
        "figures_and_tables": {
            "file": ["figure-1.png"],
            "caption": [f"Caption sentinel {paper_id}."],
        },
        "qas": {
            "question": [
                f"{question_prefix} question zero?",
                f"{question_prefix} question one?",
            ],
            "question_id": [f"{question_prefix}-q0", f"{question_prefix}-q1"],
            "answers": [
                {"answer": [annotation]},
                {"answer": [annotation]},
            ],
        },
    }


def _metadata(split: str) -> dict:
    return {"split": split, "bytes": 1, "sha256": split * 8, "rows": 1}


def _tokenize(text: str) -> list[int]:
    return list(text.encode())


def _freeze(train: list[dict], validation: list[dict], papers: int = 16) -> dict:
    return qasper_data.freeze_selection(
        train,
        validation,
        _tokenize,
        train_metadata=_metadata("train"),
        validation_metadata=_metadata("validation"),
        scorer_metadata={"bytes": 1, "sha256": "scorer"},
        tokenizer_metadata={"vocab_sha256": "tokenizer"},
        papers=papers,
    )


def test_official_answer_f1_and_reference_semantics() -> None:
    assert qasper_data.token_f1_score("The cat, sat!", "cat sat") == 1.0
    assert qasper_data.token_f1_score("cat", "cat sat") == pytest.approx(2 / 3)

    annotations = {
        "answer": [
            _annotation(extractive=["alpha", "beta"]),
            _annotation(free_form="gamma delta"),
            _annotation(yes_no=True),
            _annotation(yes_no=False),
            _annotation(unanswerable=True, free_form="must be ignored"),
        ]
    }
    references = qasper_data.official_answer_references(annotations)
    assert references == [
        {"text": "alpha, beta", "type": "extractive"},
        {"text": "gamma delta", "type": "abstractive"},
        {"text": "Yes", "type": "boolean"},
        {"text": "No", "type": "boolean"},
        {"text": "Unanswerable", "type": "none"},
    ]
    yes = qasper_data.score_prediction("yes", references)
    assert yes["answer_f1"] == 1.0
    assert yes["normalized_exact"]
    assert yes["chosen_reference_type"] == "boolean"
    unanswerable = qasper_data.score_prediction("Unanswerable", references)
    assert unanswerable["answer_f1"] == 1.0
    assert unanswerable["chosen_reference_type"] == "none"


def test_full_evaluation_matches_pinned_official_evaluator() -> None:
    evaluator_path = (
        REPO
        / "results/onetriangle-qwen-generalization-20261004/data"
        / "official-qasper-evaluator-afd0fb9.py"
    )
    spec = importlib.util.spec_from_file_location("official_qasper_evaluator", evaluator_path)
    assert spec and spec.loader
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    gold = {
        "mixed": [
            {"text": "alpha beta", "type": "extractive"},
            {"text": "Yes", "type": "boolean"},
        ],
        "abstract": [{"text": "gamma delta", "type": "abstractive"}],
        "none": [{"text": "Unanswerable", "type": "none"}],
        "empty": [{"text": "nonempty", "type": "extractive"}],
        "missing": [{"text": "missing answer", "type": "abstractive"}],
    }
    predictions = {
        "mixed": "yes",
        "abstract": "The gamma, delta!",
        "none": "Unanswerable",
        "empty": "",
    }
    official_gold = {
        question_id: [
            {"answer": ref["text"], "type": ref["type"], "evidence": []}
            for ref in refs
        ]
        for question_id, refs in gold.items()
    }
    official_predictions = {
        question_id: {"answer": answer, "evidence": []}
        for question_id, answer in predictions.items()
    }
    expected = evaluator.evaluate(official_gold, official_predictions)
    observed = qasper_data.evaluate_predictions(gold, predictions)
    assert observed["Answer F1"] == expected["Answer F1"]
    assert observed["Answer F1 by type"] == expected["Answer F1 by type"]
    assert observed["Missing predictions"] == expected["Missing predictions"]


def test_complete_paper_renderer_includes_all_non_qa_fields_without_leakage() -> None:
    paper = _paper("validation-paper", "SECRET_QUESTION")
    paper["qas"]["answers"][0]["answer"][0]["free_form_answer"] = "SECRET_ANSWER"
    context = qasper_data.render_paper_context(paper)
    assert context == (
        "Title:\ntitle sentinel validation-paper\n\n"
        "Abstract:\nabstract sentinel validation-paper\n\n"
        "Section 1: Methods\n\nPaper paragraph validation-paper one.\n\n"
        "Section 2: Results\n\nPaper paragraph validation-paper two.\n\n"
        "Figures and tables:\n\nFigure/table record 1:\n"
        "File: figure-1.png\nCaption: Caption sentinel validation-paper."
    )
    for forbidden in ("SECRET_QUESTION", "SECRET_ANSWER"):
        assert forbidden not in context


def test_selection_is_split_disjoint_deterministic_and_outcome_independent() -> None:
    train = [_paper("train-paper", "train")]
    validation = [
        _paper(f"validation-{index:02d}", f"validation-{index:02d}")
        for index in range(20)
    ]
    first = _freeze(train, validation)
    for paper in validation:
        for answers in paper["qas"]["answers"]:
            answers["answer"] = [_annotation(unanswerable=True)]
    second = _freeze(train, validation)

    def identity(document: dict) -> list[tuple[str, list[str]]]:
        return [
            (
                paper["paper_id"],
                [question["question_id"] for question in paper["questions"]],
            )
            for paper in document["papers"]
        ]

    assert identity(first) == identity(second)
    assert len(first["papers"]) == 16
    assert all(len(paper["questions"]) == 2 for paper in first["papers"])
    assert first["split_integrity"]["paper_id_overlap"] == 0
    assert first["split_integrity"]["question_id_overlap"] == 0
    assert first["provenance"]["test_split_accessed"] is False

    overlapping = [_paper("train-paper", "different-question")]
    with pytest.raises(AssertionError, match="paper IDs overlap"):
        _freeze(train, overlapping, papers=1)


def test_source_admission_and_frozen_contents_reject_tampering(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"pinned")
    pin = {
        "bytes": 6,
        "sha256": qasper_data.sha256_bytes(b"pinned"),
    }
    qasper_data.validate_exact_file(source, pin)
    source.write_bytes(b"tampered")
    with pytest.raises(AssertionError, match="pinned file mismatch"):
        qasper_data.validate_exact_file(source, pin)

    frozen = _freeze(
        [_paper("train-paper", "train")],
        [
            _paper(f"validation-{index:02d}", f"validation-{index:02d}")
            for index in range(20)
        ],
    )
    qasper_data.validate_frozen_selection(frozen, _tokenize)

    selection = copy.deepcopy(frozen)
    selection["papers"][0]["questions"][0]["query"] += " tampered"
    with pytest.raises(AssertionError, match="query layout changed"):
        qasper_data.validate_frozen_selection(selection, _tokenize)

    selection = copy.deepcopy(frozen)
    selection["papers"][0]["questions"][0]["references"][0]["text"] = "tampered"
    with pytest.raises(AssertionError, match="answer references changed"):
        qasper_data.validate_frozen_selection(selection, _tokenize)

    selection = copy.deepcopy(frozen)
    selection["papers"][0]["prefix_tokens"] += 1
    with pytest.raises(AssertionError, match="prefix token count changed"):
        qasper_data.validate_frozen_selection(selection, _tokenize)


def test_expected_selection_receipt_is_immutable(tmp_path: Path) -> None:
    data = REPO / "results/onetriangle-qwen-generalization-20261004/data"
    selection_path = data / "qasper-selection.json"
    receipt_path = data / "qasper-selection-receipt.json"
    receipt = qasper_data.validate_selection_receipt(selection_path, receipt_path)
    assert (
        receipt["selection_semantic_sha256"]
        == qasper_data.EXPECTED_SELECTION_SEMANTIC_SHA256
    )

    altered_selection = tmp_path / "selection.json"
    selection = json.loads(selection_path.read_text())
    selection["papers"][0]["questions"][0]["question"] += " altered"
    altered_selection.write_text(json.dumps(selection, indent=2) + "\n")
    with pytest.raises(AssertionError, match="selection file hash changed"):
        qasper_data.validate_selection_receipt(altered_selection, receipt_path)

    altered_receipt = tmp_path / "receipt.json"
    altered_receipt.write_bytes(receipt_path.read_bytes() + b" ")
    with pytest.raises(AssertionError, match="receipt file hash changed"):
        qasper_data.validate_selection_receipt(selection_path, altered_receipt)


def test_invalid_annotations_are_excluded_before_selection_ranking() -> None:
    invalid = _paper("invalid-paper", "invalid")
    invalid["qas"]["answers"][0] = {"answer": [{}]}
    validation = [invalid] + [
        _paper(f"validation-{index:02d}", f"validation-{index:02d}")
        for index in range(2)
    ]
    frozen = _freeze([_paper("train-paper", "train")], validation, papers=2)
    record = next(
        item for item in frozen["eligibility"] if item["paper_id"] == "invalid-paper"
    )
    assert not record["eligible"]
    assert record["scoreable_question_count"] == 1
    assert record["invalid_questions"][0]["question_id"] == "invalid-q0"
    assert "fewer_than_required_scoreable_questions" in record["exclusion_reasons"]


def test_runtime_suffix_identity_uses_exact_ids_hash_and_forward_length() -> None:
    query = qasper_data.build_query("What is reported?")
    suffix_ids = _tokenize(qasper_data._closed_suffix_wire(query))
    question = {
        "query_tokens": len(_tokenize(query)),
        "suffix_token_ids": suffix_ids,
        "suffix_tokens": len(suffix_ids),
        "suffix_token_sha256": qasper_data.token_ids_sha256(suffix_ids),
    }
    decode = {
        "query_tokens": question["query_tokens"],
        "suffix_token_ids": suffix_ids,
        "suffix_token_sha256": question["suffix_token_sha256"],
        "target_forward_lengths": [len(suffix_ids), 1],
    }
    qasper_probe.require_suffix_identity(decode, question)
    decode["suffix_token_ids"] = suffix_ids[:-1]
    with pytest.raises(AssertionError, match="suffix token IDs"):
        qasper_probe.require_suffix_identity(decode, question)


def test_complete_coverage_and_zero_prefix_evidence_fail_closed() -> None:
    selection = {
        "papers": [
            {
                "paper_id": "paper",
                "questions": [
                    {"question_id": "q0"},
                    {"question_id": "q1"},
                ],
            }
        ]
    }
    rows = [
        {"paper_id": "paper", "question_id": question, "arm": arm}
        for question in ("q0", "q1")
        for arm in qasper_probe.ARMS
    ]
    preparations = [
        {
            "paper_id": "paper",
            "mapped_transfer": {
                "target_prefill_tokens": 0,
                "target_forward_lengths": [],
                "mapper": {"sha256": qasper_data.MAPPER_SHA256},
            },
        }
    ]
    qasper_probe.validate_complete_coverage(rows, preparations, selection)
    with pytest.raises(AssertionError, match="coverage mismatch"):
        qasper_probe.validate_complete_coverage(rows[:-1], preparations, selection)
    preparations[0]["mapped_transfer"]["target_forward_lengths"] = [3]
    with pytest.raises(AssertionError, match="zero-prefix evidence"):
        qasper_probe.validate_complete_coverage(rows, preparations, selection)
