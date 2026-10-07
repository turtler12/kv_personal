"""CPU-only tests for public natural-document case selection."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


_MODULE_PATH = Path(__file__).with_name("natural_data.py")
_SPEC = importlib.util.spec_from_file_location("qwen_ministral_natural_data", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_DATA = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_DATA)


class WordTokenizer:
    truncation_side = "right"

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> list[int]:
        assert add_special_tokens is False
        values = list(range(len(text.replace("\n", " \n ").split())))
        if not truncation or max_length is None:
            return values
        return values[-max_length:] if self.truncation_side == "left" else values[:max_length]

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        assert skip_special_tokens is True
        assert clean_up_tokenization_spaces is False
        return " ".join(f"decoded_{token}" for token in token_ids)


def _row(name: str, words: int, answer: str = "B") -> dict[str, object]:
    context = " ".join(f"{name}_evidence_{index}" for index in range(words))
    return {
        "_id": name,
        "context": context,
        "question": f"Which conclusion is supported in document {name}?",
        "choices": [
            f"unsupported alternative {name} alpha",
            f"supported conclusion {name}",
            f"unsupported alternative {name} gamma",
            f"unsupported alternative {name} delta",
        ],
        "answer": answer,
        "category": "Single-Document QA",
        "length": "short",
    }


def _rows_for_split(split: str, count: int, words: int, prefix: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    candidate = 0
    while len(rows) < count:
        row = _row(f"{prefix}-{candidate}", words)
        if _DATA.split_for_document(row) == split:
            rows.append(row)
        candidate += 1
    return rows


def test_make_case_preserves_whole_context_and_choices_in_suffix() -> None:
    row = _rows_for_split("final", 1, 9_000, "one")[0]
    case = _DATA.make_natural_case(row, WordTokenizer(), 16_384, split="final")

    assert str(row["context"]) in case["prefix"]
    assert str(row["question"]) not in case["prefix"]
    assert str(row["question"]) in case["suffix"]
    for choice in row["choices"]:  # type: ignore[union-attr]
        assert choice in case["suffix"]
        assert choice not in case["prefix"]
    assert case["answer"] == "B"
    assert case["supervised_answer"] == "The correct answer is (B)"
    assert case["no_context_prefix"] == ""
    assert case["metadata"]["context_was_truncated"] is False
    assert case["metadata"]["context_was_padded"] is False
    assert case["target_prefix_tokens"] + case["target_suffix_tokens"] + 160 <= 16_384


def test_parser_matches_public_longbench_answer_forms() -> None:
    assert _DATA.parse_natural_answer("The correct answer is (C)") == "C"
    assert _DATA.parse_natural_answer("**The correct answer is D**") == "D"
    assert _DATA.parse_natural_answer("C") is None
    assert _DATA.parse_natural_answer("The answer might be (A)") is None


def test_wrong_source_uses_other_document_and_preserves_original_prompt_and_answer() -> None:
    tokenizer = WordTokenizer()
    rows = _rows_for_split("final", 2, 9_000, "wrong-source")
    case = _DATA.make_natural_case(rows[0], tokenizer, 16_384, split="final")
    donor = _DATA.make_natural_case(rows[1], tokenizer, 16_384, split="final")
    donor["source_plain_tokens"] = 9_123

    paired = _DATA.natural_wrong_source_case(case, donor)

    assert paired["id"] == case["id"]
    assert paired["prefix"] == case["prefix"]
    assert paired["suffix"] == case["suffix"]
    assert paired["answer"] == case["answer"]
    assert paired["supervised_answer"] == case["supervised_answer"]
    assert paired["wrong_prefix"] == donor["prefix"]
    assert paired["wrong_prefix"] != case["prefix"]
    assert paired["wrong_answer"] == case["answer"]
    assert paired["wrong_source"] == {
        "id": donor["id"],
        "document_sha256": donor["document_sha256"],
        "split": "final",
        "budget": 16_384,
        "source_token_count": 9_123,
        "target_token_count": donor["target_prefix_tokens"],
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"split": "dev"}, "same split"),
        ({"budget": 32_768}, "same budget"),
        ({"document_sha256": ""}, "document_sha256"),
        ({"prefix": ""}, "prefix"),
    ],
)
def test_wrong_source_rejects_invalid_donor(change: dict[str, object], message: str) -> None:
    tokenizer = WordTokenizer()
    rows = _rows_for_split("final", 2, 9_000, "invalid-donor")
    case = _DATA.make_natural_case(rows[0], tokenizer, 16_384, split="final")
    donor = _DATA.make_natural_case(rows[1], tokenizer, 16_384, split="final")
    donor.update(change)

    with pytest.raises(ValueError, match=message):
        _DATA.natural_wrong_source_case(case, donor)


def test_wrong_source_rejects_duplicate_document_or_existing_control() -> None:
    tokenizer = WordTokenizer()
    rows = _rows_for_split("final", 2, 9_000, "duplicate-donor")
    case = _DATA.make_natural_case(rows[0], tokenizer, 16_384, split="final")
    donor = _DATA.make_natural_case(rows[1], tokenizer, 16_384, split="final")

    duplicate_document = dict(donor, document_sha256=case["document_sha256"])
    with pytest.raises(ValueError, match="no eligible donor"):
        _DATA.natural_wrong_source_case(case, duplicate_document)

    controlled = dict(case, wrong_prefix=donor["prefix"])
    with pytest.raises(ValueError, match="already contains"):
        _DATA.natural_wrong_source_case(controlled, donor)


def test_wrong_source_selector_skips_self_and_oversized_donor_then_uses_first_fit() -> None:
    tokenizer = WordTokenizer()
    rows = _rows_for_split("final", 3, 9_000, "selector")
    case, oversized, fitting = [
        _DATA.make_natural_case(row, tokenizer, 16_384, split="final") for row in rows
    ]
    limit = fitting["target_prefix_tokens"]
    oversized["target_prefix_tokens"] = limit + 1

    paired = _DATA.select_natural_wrong_source_case(
        case,
        [case, oversized, fitting],
        max_target_prefix_tokens=limit,
    )

    assert paired["wrong_source"]["id"] == fitting["id"]
    assert paired["wrong_prefix"] == fitting["prefix"]
    assert paired["suffix"] == case["suffix"]
    assert paired["answer"] == case["answer"]


def test_wrong_source_selector_rejects_invalid_limit_or_no_eligible_donor() -> None:
    tokenizer = WordTokenizer()
    rows = _rows_for_split("final", 2, 9_000, "selector-none")
    case, donor = [
        _DATA.make_natural_case(row, tokenizer, 16_384, split="final") for row in rows
    ]
    limit = donor["target_prefix_tokens"] - 1

    with pytest.raises(ValueError, match="positive integer"):
        _DATA.select_natural_wrong_source_case(
            case, [donor], max_target_prefix_tokens=0
        )
    with pytest.raises(ValueError, match="no eligible"):
        _DATA.select_natural_wrong_source_case(
            case, [case, donor], max_target_prefix_tokens=limit
        )


def test_document_hash_split_is_deterministic_and_disjoint() -> None:
    row = _row("stable", 20)
    assert _DATA.split_for_document(row) == _DATA.split_for_document(row)
    changed = dict(row, context=str(row["context"]) + " changed")
    assert _DATA.document_sha256(row) != _DATA.document_sha256(changed)

    groups = {
        split: {
            _DATA.document_sha256(candidate)
            for candidate in _rows_for_split(split, 8, 20, split)
        }
        for split in ("train", "dev", "final")
    }
    assert groups["train"].isdisjoint(groups["dev"])
    assert groups["train"].isdisjoint(groups["final"])
    assert groups["dev"].isdisjoint(groups["final"])


def test_builds_64_distinct_final_documents_within_each_budget_when_available() -> None:
    rows = _rows_for_split("final", 64, 9_000, "b16")
    rows += _rows_for_split("final", 64, 20_000, "b32")
    result = _DATA.build_natural_case_sets(
        rows,
        WordTokenizer(),
        cases_per_budget=64,
        require_count=True,
    )

    cases_16 = result["cases_by_budget"][16_384]
    cases_32 = result["cases_by_budget"][32_768]
    hashes_16 = {case["document_sha256"] for case in cases_16}
    hashes_32 = {case["document_sha256"] for case in cases_32}
    assert len(cases_16) == len(hashes_16) == 64
    assert len(cases_32) == len(hashes_32) == 64
    assert result["availability"]["budgets"][16_384]["shortfall"] == 0
    assert result["availability"]["budgets"][32_768]["shortfall"] == 0


def test_duplicate_documents_are_counted_once() -> None:
    row = _rows_for_split("final", 1, 9_000, "duplicate")[0]
    duplicate = dict(row, _id="duplicate-second-question", question="A second question?")
    result = _DATA.build_natural_case_sets(
        [row, duplicate], WordTokenizer(), budgets=(16_384,), cases_per_budget=2
    )

    assert result["availability"]["unique_documents"] == 1
    assert result["availability"]["duplicate_document_rows"] == 1
    assert result["availability"]["budgets"][16_384]["selected_documents"] == 1


def test_reports_shortfall_without_claiming_unavailable_count() -> None:
    rows = _rows_for_split("final", 3, 9_000, "short")
    result = _DATA.build_natural_case_sets(
        rows, WordTokenizer(), budgets=(16_384,), cases_per_budget=64
    )
    report = result["availability"]["budgets"][16_384]
    assert report["eligible_documents"] == 3
    assert report["selected_documents"] == 3
    assert report["shortfall"] == 61

    with pytest.raises(ValueError, match="requested 64"):
        _DATA.build_natural_case_sets(
            rows,
            WordTokenizer(),
            budgets=(16_384,),
            cases_per_budget=64,
            require_count=True,
        )


def test_rejects_undersized_and_oversized_documents_without_truncation() -> None:
    tokenizer = WordTokenizer()
    short = _rows_for_split("final", 1, 1_000, "too-short")[0]
    long = _rows_for_split("final", 1, 17_000, "too-long")[0]

    with pytest.raises(ValueError, match="below minimum"):
        _DATA.make_natural_case(short, tokenizer, 16_384, split="final")
    with pytest.raises(ValueError, match="exceeds"):
        _DATA.make_natural_case(long, tokenizer, 16_384, split="final")


def test_optional_truncation_fallback_is_budgeted_and_reports_support_risk() -> None:
    class CharacterTokenizer:
        truncation_side = "right"

        def encode(
            self,
            text: str,
            add_special_tokens: bool = False,
            truncation: bool = False,
            max_length: int | None = None,
        ) -> list[int]:
            values = [ord(character) for character in text]
            if not truncation or max_length is None:
                return values
            return values[-max_length:] if self.truncation_side == "left" else values[:max_length]

        def decode(
            self,
            token_ids: list[int],
            skip_special_tokens: bool = True,
            clean_up_tokenization_spaces: bool = False,
        ) -> str:
            return "".join(chr(token) for token in token_ids)

    row = _rows_for_split("final", 1, 4_000, "fallback")[0]
    original_context = str(row["context"])
    case = _DATA.make_natural_case(
        row,
        CharacterTokenizer(),
        16_384,
        split="final",
        minimum_document_tokens=8_193,
        allow_truncation=True,
    )

    assert case["target_prefix_tokens"] + case["target_suffix_tokens"] + 160 <= 16_384
    assert case["metadata"]["context_was_truncated"] is True
    assert case["metadata"]["context_was_padded"] is False
    assert case["metadata"]["retained_context_tokens"] > 8_192
    assert "support" in case["metadata"]["support_risk"]
    assert case["metadata"]["truncation_strategy"] == "head_tail_middle_drop"
    assert case["metadata"]["dropped_token_span"]["minimum_dropped_tokens"] == 1
    assert original_context[:100] in case["prefix"]
    assert original_context[-100:] in case["prefix"]
    assert "middle of source document omitted" in case["prefix"]
