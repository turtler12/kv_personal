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

import musique_data  # noqa: E402
import musique_probe  # noqa: E402


def _row() -> dict:
    return {
        "id": "2hop__fixture",
        "paragraphs": [
            {
                "idx": 7,
                "title": "Visible title",
                "paragraph_text": "Visible passage text.",
                "is_supporting": True,
            },
            {
                "idx": 3,
                "title": "Second title",
                "paragraph_text": "Second passage text.",
                "is_supporting": False,
            },
        ],
        "question": "SECRET QUESTION?",
        "question_decomposition": [{}, {}],
        "answer": "SECRET ANSWER",
        "answer_aliases": ["SECRET ALIAS"],
        "answerable": True,
    }


def test_renderer_preserves_raw_order_and_excludes_annotations() -> None:
    row = _row()
    context, audit = musique_data.render_context(row)
    assert context == (
        musique_data.PREFIX_INSTRUCTION
        + "\n\nPassage 1\nIndex: 7\nTitle: Visible title\nText: Visible passage text."
        + "\n\nPassage 2\nIndex: 3\nTitle: Second title\nText: Second passage text."
    )
    assert [item["idx"] for item in audit] == [7, 3]
    for forbidden in (
        "SECRET QUESTION",
        "SECRET ANSWER",
        "SECRET ALIAS",
        "is_supporting",
        "question_decomposition",
    ):
        assert forbidden not in context


def test_schema_admission_and_seed_are_fail_closed_and_deterministic() -> None:
    row = _row()
    hops, reasons = musique_data.validate_schema(row)
    assert hops == 2 and reasons == []
    assert musique_data.generation_seed(row["id"]) == 4808251897029733538
    assert musique_data.generation_seed(row["id"]) < 2**63
    invalid = copy.deepcopy(row)
    invalid["paragraphs"][1]["idx"] = 7
    invalid["answerable"] = False
    _, reasons = musique_data.validate_schema(invalid)
    assert reasons == ["answerable_not_true", "duplicate_paragraph_idx"]


def test_answer_metric_matches_pinned_official_implementation() -> None:
    scorer = (
        REPO
        / "results/onetriangle-qwen-generalization-20261004/data/musique"
        / "official_scorer/metrics/answer.py"
    )
    metric_dir = str(scorer.parents[1])
    sys.path.insert(0, metric_dir)
    try:
        spec = importlib.util.spec_from_file_location("musique_official_answer", scorer)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(metric_dir)
    fixtures = [
        ("The Eiffel Tower!", ["Eiffel Tower", "Tour Eiffel"]),
        ("alpha beta", ["alpha gamma", "beta"]),
        ("", [""]),
    ]
    for prediction, references in fixtures:
        observed = musique_data.answer_score(prediction, references)
        assert observed["f1"] == module.metric_max_over_ground_truths(
            module.compute_f1, prediction, references
        )
        assert observed["em"] == module.metric_max_over_ground_truths(
            module.compute_exact, prediction, references
        )


class _Tokenizer:
    eos_token_id = 99

    @staticmethod
    def decode(ids, skip_special_tokens=True):
        del skip_special_tokens
        return " ".join(str(value) for value in ids)


def test_thinking_parser_requires_exactly_one_actual_close_token() -> None:
    parsed = musique_probe.parse_thinking_output([1, 2, 42, 3, 4, 99], 42, _Tokenizer())
    assert parsed["parse_ok"]
    assert parsed["reasoning_token_ids"] == [1, 2]
    assert parsed["final_token_ids"] == [3, 4]
    assert parsed["final_text"] == "3 4"
    missing = musique_probe.parse_thinking_output([1, 2, 3], 42, _Tokenizer())
    duplicate = musique_probe.parse_thinking_output([42, 1, 42], 42, _Tokenizer())
    assert missing["parse_failure"] == "missing_closing_think"
    assert duplicate["parse_failure"] == "duplicate_closing_think"


def test_native_coverage_retains_parse_failures_but_rejects_missing_keys() -> None:
    selection = {"cases": [{"id": "a"}, {"id": "b"}]}
    rows = [
        {"id": case_id, "arm": arm, "parse": {"parse_ok": False}}
        for case_id in ("a", "b")
        for arm in musique_probe.NATIVE_ARMS
    ]
    assert musique_probe.coverage(rows, selection, musique_probe.NATIVE_ARMS)["complete"]
    report = musique_probe.coverage(rows[:-1], selection, musique_probe.NATIVE_ARMS)
    assert not report["complete"]
    assert report["missing"] == [{"id": "b", "arm": "target_native"}]


def test_runtime_identity_requires_sampling_and_exact_suffix() -> None:
    case = {
        "context_sha256": "context",
        "prefix_tokens": 10,
        "prefix_token_sha256": "prefix",
        "query_tokens": 2,
        "suffix_token_ids": [7, 8, 9],
        "suffix_token_sha256": musique_data.token_ids_sha256([7, 8, 9]),
        "suffix_tokens": 3,
        "generation_seed": 11,
    }
    prefill = {
        "context_sha256": "context",
        "context_tokens": 10,
        "token_sha256": "prefix",
    }
    decode = {
        "query_tokens": 2,
        "suffix_token_ids": [7, 8, 9],
        "suffix_token_sha256": case["suffix_token_sha256"],
        "target_forward_lengths": [3, 1],
        "sampling_policy": {
            "mode": "sample",
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "seed": 11,
        },
    }
    musique_probe.require_runtime_identity(prefill, prefill, decode, case)
    decode["sampling_policy"]["seed"] = 12
    with pytest.raises(AssertionError, match="sampling policy"):
        musique_probe.require_runtime_identity(prefill, prefill, decode, case)


def test_native_prefill_forward_audit_is_required_for_both_arms() -> None:
    source = {
        "context_tokens": 5,
        "forward_audit": "model_forward_pre_hook",
        "forward_lengths": [5],
    }
    target = copy.deepcopy(source)
    musique_probe.require_native_prefill_evidence(source, target)
    target["forward_lengths"] = []
    with pytest.raises(AssertionError, match="prefill forward evidence"):
        musique_probe.require_native_prefill_evidence(source, target)


def test_mapped_gate_recomputes_raw_native_rows_instead_of_stored_summary() -> None:
    cases = []
    for hop, count in musique_data.SELECTION_BY_HOP.items():
        cases.extend(
            {
                "id": f"{hop}hop-{index}",
                "hop_count": hop,
                "answer": "correct",
                "answer_aliases": [],
            }
            for index in range(count)
        )
    rows = []
    for case in cases:
        for arm, final_text in (
            ("source_native", "wrong"),
            ("target_native", "correct"),
        ):
            rows.append(
                {
                    "id": case["id"],
                    "hop_count": case["hop_count"],
                    "arm": arm,
                    "parse": {"parse_ok": True, "final_text": final_text},
                    "score": {"f1": 0.0, "em": 0.0},
                }
            )
    native = {
        "status": "complete",
        "evaluable": True,
        "summary": {"native_headroom_gate": False},
        "rows": rows,
    }
    recomputed = musique_probe.validate_native_gate(native, {"cases": cases})
    assert recomputed["native_headroom_gate"]
    native["rows"][0]["hop_count"] = 4
    with pytest.raises(AssertionError, match="hop count"):
        musique_probe.validate_native_gate(native, {"cases": cases})
    native["rows"][0]["hop_count"] = cases[0]["hop_count"]
    native["rows"] = rows[:-1]
    with pytest.raises(AssertionError, match="raw coverage"):
        musique_probe.validate_native_gate(native, {"cases": cases})


def test_frozen_selection_and_receipt_are_pinned(tmp_path: Path) -> None:
    data = REPO / "results/onetriangle-qwen-generalization-20261004/data"
    selection_path = data / "musique-selection.json"
    receipt_path = data / "musique-selection-receipt.json"
    selection = json.loads(selection_path.read_text())
    musique_data.validate_selection(
        selection,
        expected_semantic_sha256=musique_data.EXPECTED_SELECTION_SEMANTIC_SHA256,
    )
    musique_data.validate_receipt(selection_path, receipt_path)
    altered = tmp_path / "selection.json"
    selection["cases"][0]["question"] += " altered"
    altered.write_text(json.dumps(selection, indent=2) + "\n")
    with pytest.raises(AssertionError, match="selection file hash changed"):
        musique_data.validate_receipt(altered, receipt_path)
