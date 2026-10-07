"""Deterministic LongBench v2 natural-document cases for held-out evaluation.

This module performs selection and formatting only.  It never loads a model or
downloads data implicitly.  Callers provide public upstream rows and a tokenizer.
Exact-fit contexts are preferred; an explicit head-tail fallback can truncate
the middle with support-risk metadata.  Text is never artificially padded.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any


UPSTREAM_DATASET = "THUDM/LongBench-v2"
UPSTREAM_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
DEFAULT_SEED = 20261007
DEFAULT_BUDGETS = (16_384, 32_768)
DEFAULT_CASES_PER_BUDGET = 64
DEFAULT_RESERVE = 160
_SPLITS = ("train", "dev", "final")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stable_json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return _sha256(encoded)


def _encode(tokenizer: Any, text: str) -> list[int]:
    try:
        values = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        values = tokenizer.encode(text)
    return [int(value) for value in values]


def _encode_bounded(tokenizer: Any, text: str, max_tokens: int) -> list[int]:
    """Encode at most one sentinel token beyond an eligibility limit."""

    try:
        values = tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_tokens + 1,
        )
    except TypeError:
        return _encode(tokenizer, text)
    return [int(value) for value in values]


def _encode_bounded_side(
    tokenizer: Any, text: str, max_tokens: int, *, side: str
) -> list[int]:
    """Bounded encoding from the left or right without leaving tokenizer state changed."""

    if side not in {"left", "right"}:
        raise ValueError("side must be left or right")
    if hasattr(tokenizer, "truncation_side"):
        original_side = tokenizer.truncation_side
        try:
            tokenizer.truncation_side = side
            return _encode_bounded(tokenizer, text, max_tokens)[: max_tokens + 1]
        finally:
            tokenizer.truncation_side = original_side
    values = _encode(tokenizer, text)
    return values[: max_tokens + 1] if side == "right" else values[-(max_tokens + 1) :]


def _decode(tokenizer: Any, token_ids: Sequence[int]) -> str:
    try:
        return str(
            tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        )
    except TypeError:
        return str(tokenizer.decode(token_ids))


def _context(row: Mapping[str, Any]) -> str:
    value = row.get("context", row.get("evidence", row.get("passage")))
    if not isinstance(value, str) or not value.strip():
        raise ValueError("row context/evidence/passage must be a non-empty string")
    return value.strip()


def _question(row: Mapping[str, Any]) -> str:
    value = row.get("question", row.get("input"))
    if not isinstance(value, str) or not value.strip():
        raise ValueError("row question/input must be a non-empty string")
    return value.strip()


def _choices(row: Mapping[str, Any]) -> tuple[str, str, str, str]:
    values = row.get("choices", row.get("options"))
    if values is None and all(f"choice_{letter}" in row for letter in "ABCD"):
        values = [row[f"choice_{letter}"] for letter in "ABCD"]
    if isinstance(values, Mapping):
        values = [values.get(letter) for letter in "ABCD"]
    if not (
        isinstance(values, Sequence)
        and not isinstance(values, (str, bytes))
        and len(values) == 4
        and all(isinstance(value, str) and value.strip() for value in values)
    ):
        raise ValueError("row choices/options must contain four non-empty strings")
    return tuple(str(value).strip() for value in values)  # type: ignore[return-value]


def _answer(row: Mapping[str, Any]) -> str:
    value = row.get("answer")
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 3:
        return "ABCD"[value]
    if isinstance(value, str):
        normalized = value.strip().upper()
        if normalized in set("ABCD"):
            return normalized
        if normalized in {"0", "1", "2", "3"}:
            return "ABCD"[int(normalized)]
    raise ValueError("row answer must be A/B/C/D or 0/1/2/3")


def _row_id(row: Mapping[str, Any]) -> str:
    value = row.get("_id", row.get("id", row.get("uid")))
    if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value):
        return str(value)
    raise ValueError("row must contain _id, id, or uid")


def document_sha256(row_or_context: Mapping[str, Any] | str) -> str:
    """Return the stable identity used to keep documents split-disjoint."""

    context = _context(row_or_context) if isinstance(row_or_context, Mapping) else row_or_context.strip()
    if not context:
        raise ValueError("context must be non-empty")
    return _sha256(context)


def split_for_document(row_or_context: Mapping[str, Any] | str, seed: int = DEFAULT_SEED) -> str:
    """Assign a document to a stable 60/20/20 train/dev/final hash split."""

    digest = document_sha256(row_or_context)
    bucket = int(_sha256(f"{seed}:{digest}")[:8], 16) % 100
    return "train" if bucket < 60 else "dev" if bucket < 80 else "final"


def build_suffix(row: Mapping[str, Any]) -> str:
    """Format the question and all choices outside the cached source document."""

    choices = _choices(row)
    return (
        "Answer the question using the evidence. Choose exactly one option. Respond "
        "exactly as: The correct answer is (LETTER), replacing LETTER with A, B, C, or D.\n\n"
        f"Question:\n{_question(row)}\n\n"
        f"A. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}\n\nAnswer:"
    )


def parse_natural_answer(text: str) -> str | None:
    """Parse the two answer forms accepted by LongBench's public scorer."""

    normalized = text.replace("*", "")
    parenthesized = re.search(r"The correct answer is \(([A-D])\)", normalized)
    if parenthesized:
        return parenthesized.group(1)
    bare = re.search(r"The correct answer is ([A-D])", normalized)
    return bare.group(1) if bare else None


def _optional_token_count(case: Mapping[str, Any], *keys: str) -> int | None:
    metadata = case.get("metadata")
    sources = (case, metadata) if isinstance(metadata, Mapping) else (case,)
    for source in sources:
        for key in keys:
            if key not in source:
                continue
            value = source[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{key} must be a non-negative integer when present")
            return value
    return None


def natural_wrong_source_case(
    case: Mapping[str, Any], donor: Mapping[str, Any]
) -> dict[str, Any]:
    """Pair a question with a different same-split, same-budget document.

    The returned control keeps the original prefix, suffix, answer, and
    supervised answer unchanged.  Only ``wrong_prefix`` points at the unrelated
    donor document, and ``wrong_answer`` remains the original expected answer.
    """

    for label, value in (("case", case), ("donor", donor)):
        for key in ("id", "document_sha256", "split", "budget", "prefix"):
            if key not in value:
                raise ValueError(f"{label} is missing required field {key}")
        if not isinstance(value["id"], str) or not value["id"]:
            raise ValueError(f"{label} id must be a non-empty string")
        if not isinstance(value["document_sha256"], str) or not value["document_sha256"]:
            raise ValueError(f"{label} document_sha256 must be a non-empty string")
        if value["split"] not in _SPLITS:
            raise ValueError(f"{label} split must be one of {_SPLITS}")
        if not isinstance(value["budget"], int) or isinstance(value["budget"], bool) or value["budget"] <= 0:
            raise ValueError(f"{label} budget must be a positive integer")
        if not isinstance(value["prefix"], str) or not value["prefix"]:
            raise ValueError(f"{label} prefix must be a non-empty string")
    for key in ("suffix", "answer", "supervised_answer"):
        if key not in case or not isinstance(case[key], str) or not case[key]:
            raise ValueError(f"case {key} must be a non-empty string")
    if "wrong_prefix" in case or "wrong_source" in case:
        raise ValueError("case already contains a wrong-source control")
    if case["split"] != donor["split"]:
        raise ValueError("wrong-source donor must use the same split")
    if case["budget"] != donor["budget"]:
        raise ValueError("wrong-source donor must use the same budget")
    if case["id"] == donor["id"]:
        raise ValueError("wrong-source donor must have a different case id")
    if case["document_sha256"] == donor["document_sha256"]:
        raise ValueError("no eligible donor: wrong-source document identity is duplicated")

    paired = dict(case)
    paired["wrong_prefix"] = donor["prefix"]
    paired["wrong_answer"] = case["answer"]
    paired["wrong_source"] = {
        "id": donor["id"],
        "document_sha256": donor["document_sha256"],
        "split": donor["split"],
        "budget": donor["budget"],
        "source_token_count": _optional_token_count(
            donor, "source_token_count", "source_plain_tokens"
        ),
        "target_token_count": _optional_token_count(
            donor, "target_token_count", "target_prefix_tokens"
        ),
    }
    return paired


def select_natural_wrong_source_case(
    case: Mapping[str, Any],
    donors: Sequence[Mapping[str, Any]],
    *,
    max_target_prefix_tokens: int,
) -> dict[str, Any]:
    """Select the first deterministic donor that fits the original query budget.

    Donor order is caller-owned and must be frozen before outcomes.  This helper
    only applies structural and token-budget eligibility; it never filters on a
    model answer or score.
    """

    if (
        not isinstance(max_target_prefix_tokens, int)
        or isinstance(max_target_prefix_tokens, bool)
        or max_target_prefix_tokens <= 0
    ):
        raise ValueError("max_target_prefix_tokens must be a positive integer")
    case_id = case.get("id")
    case_document = case.get("document_sha256")
    case_split = case.get("split")
    case_budget = case.get("budget")
    for donor in donors:
        if donor.get("id") == case_id or donor.get("document_sha256") == case_document:
            continue
        if donor.get("split") != case_split or donor.get("budget") != case_budget:
            continue
        target_tokens = donor.get("target_prefix_tokens")
        if (
            not isinstance(target_tokens, int)
            or isinstance(target_tokens, bool)
            or target_tokens < 0
            or target_tokens > max_target_prefix_tokens
        ):
            continue
        return natural_wrong_source_case(case, donor)
    raise ValueError("no eligible wrong-source donor fits the original query budget")


def make_natural_case(
    row: Mapping[str, Any],
    tokenizer: Any,
    budget: int,
    *,
    split: str | None = None,
    seed: int = DEFAULT_SEED,
    reserve: int = DEFAULT_RESERVE,
    minimum_document_tokens: int | None = None,
    dataset_revision: str = UPSTREAM_REVISION,
    allow_truncation: bool = False,
) -> dict[str, Any]:
    """Build one whole-document multiple-choice case or reject it.

    The default lower bound is half the target budget, making 16K and 32K pools
    genuinely long and non-overlapping by length.  Prefix, suffix, and reserve
    must fit the budget exactly as tokenized; oversized documents are rejected.
    """

    if budget <= 0 or reserve < 0:
        raise ValueError("budget must be positive and reserve non-negative")
    if split is not None and split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}")
    minimum = budget // 2 if minimum_document_tokens is None else minimum_document_tokens
    if minimum < 0 or minimum >= budget:
        raise ValueError("minimum_document_tokens must be in [0, budget)")

    context = _context(row)
    assigned_split = split_for_document(context, seed)
    if split is not None and assigned_split != split:
        raise ValueError(f"document belongs to {assigned_split}, not requested split {split}")
    choices = _choices(row)
    prefix = f"Evidence:\n{context}\n\n"
    suffix = build_suffix(row)
    suffix_tokens = len(_encode(tokenizer, suffix))
    available_prefix_tokens = budget - reserve - suffix_tokens
    if available_prefix_tokens <= 0:
        raise ValueError("suffix and reserve exceed the requested budget")
    original_prefix_tokens = len(_encode_bounded(tokenizer, prefix, available_prefix_tokens))
    if original_prefix_tokens < minimum:
        raise ValueError(
            f"document has {original_prefix_tokens} prefix tokens, below minimum {minimum}"
        )
    context_was_truncated = original_prefix_tokens > available_prefix_tokens
    retained_context_tokens: int | None = None
    support_risk: str | None = None
    if context_was_truncated and not allow_truncation:
        raise ValueError(
            f"document needs more than {budget} tokens, exceeds {budget}"
        )
    if context_was_truncated:
        if not hasattr(tokenizer, "decode"):
            raise ValueError("tokenizer must provide decode when allow_truncation=True")
        omission_marker = "\n\n[... middle of source document omitted ...]\n\n"
        framing_tokens = len(_encode(tokenizer, f"Evidence:\n{omission_marker}\n\n"))
        context_limit = max(2, available_prefix_tokens - framing_tokens - 8)
        half_limit = context_limit // 2 + 1
        head_ids = _encode_bounded_side(
            tokenizer, context, half_limit, side="right"
        )[:half_limit]
        tail_ids = _encode_bounded_side(
            tokenizer, context, half_limit, side="left"
        )[-half_limit:]

        def truncated_prefix(retained: int) -> tuple[str, int, int]:
            head_count = (retained + 1) // 2
            tail_count = retained // 2
            head = _decode(tokenizer, head_ids[:head_count])
            tail = _decode(tokenizer, tail_ids[-tail_count:]) if tail_count else ""
            return f"Evidence:\n{head}{omission_marker}{tail}\n\n", head_count, tail_count

        retained = min(context_limit, len(head_ids) + len(tail_ids))
        prefix, retained_head_tokens, retained_tail_tokens = truncated_prefix(retained)
        # The framing reserve normally makes this fit on the first pass.  Some
        # decoders normalize boundaries, so trim a few retained tokens if the
        # re-encoded text grows unexpectedly.
        for _ in range(16):
            encoded_length = len(
                _encode_bounded(tokenizer, prefix, available_prefix_tokens)
            )
            if encoded_length <= available_prefix_tokens:
                break
            retained -= max(8, encoded_length - available_prefix_tokens + 4)
            if retained <= 0:
                raise ValueError("tokenizer normalization leaves no room for context")
            prefix, retained_head_tokens, retained_tail_tokens = truncated_prefix(retained)
        else:
            raise ValueError("could not fit normalized head-tail context in budget")
        retained_context_tokens = retained_head_tokens + retained_tail_tokens
        support_risk = "answer support may have been removed by head-tail middle truncation"
    else:
        retained_head_tokens = retained_tail_tokens = None
    prefix_tokens = len(_encode(tokenizer, prefix))
    if prefix_tokens > available_prefix_tokens:
        raise AssertionError("bounded natural prefix still exceeds token budget")

    doc_hash = document_sha256(context)
    row_id = _row_id(row)
    case_id = f"longbench-v2:{assigned_split}:b{budget}:{row_id}:{doc_hash[:12]}"
    return {
        "id": case_id,
        "split": assigned_split,
        "task": "longbench_v2_multiple_choice",
        "prefix": prefix,
        "suffix": suffix,
        "answer": _answer(row),
        "supervised_answer": f"The correct answer is ({_answer(row)})",
        "no_context_prefix": "",
        "target_prefix_tokens": prefix_tokens,
        "target_suffix_tokens": suffix_tokens,
        "no_context_prefix_tokens": 0,
        "budget": budget,
        "document_sha256": doc_hash,
        "metadata": {
            "upstream_dataset": UPSTREAM_DATASET,
            "upstream_revision": dataset_revision,
            "upstream_row_id": row_id,
            "upstream_row_sha256": _stable_json_sha256(row),
            "upstream_length": row.get("length"),
            "category": row.get("category", row.get("domain")),
            "choices": list(choices),
            "context_was_truncated": context_was_truncated,
            "context_was_padded": False,
            "retained_context_tokens": retained_context_tokens,
            "retained_head_tokens": retained_head_tokens,
            "retained_tail_tokens": retained_tail_tokens,
            "dropped_token_span": (
                {
                    "start_after_token": retained_head_tokens,
                    "end_before_last_tokens": retained_tail_tokens,
                    "minimum_dropped_tokens": 1,
                    "exact_original_token_count_known": False,
                }
                if context_was_truncated
                else None
            ),
            "truncation_strategy": "head_tail_middle_drop" if context_was_truncated else None,
            "support_risk": support_risk,
            "minimum_document_tokens": minimum,
            "reserved_generation_tokens": reserve,
        },
    }


def build_natural_case_sets(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    split: str = "final",
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    cases_per_budget: int = DEFAULT_CASES_PER_BUDGET,
    seed: int = DEFAULT_SEED,
    reserve: int = DEFAULT_RESERVE,
    require_count: bool = False,
    dataset_revision: str = UPSTREAM_REVISION,
    allow_truncation_fallback: bool = False,
) -> dict[str, Any]:
    """Select deterministic, document-disjoint natural cases for each budget.

    Rows sharing a context count as one document.  Every budget uses the same
    genuinely-long lower bound (half the smallest budget), which permits paired
    evaluation of a document at 16K and 32K.  Exact-fit documents are selected
    before any explicitly enabled truncation fallback.  When public data cannot
    supply the requested count, the availability report states the shortfall;
    ``require_count=True`` turns that condition into an error.
    """

    if split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}")
    normalized_budgets = tuple(sorted(set(int(budget) for budget in budgets)))
    if not normalized_budgets or any(budget <= 0 for budget in normalized_budgets):
        raise ValueError("budgets must contain positive integers")
    if cases_per_budget <= 0:
        raise ValueError("cases_per_budget must be positive")

    unique_rows: dict[str, Mapping[str, Any]] = {}
    invalid_rows = 0
    for row in rows:
        try:
            doc_hash = document_sha256(row)
            _row_id(row)
            _question(row)
            _choices(row)
            _answer(row)
        except ValueError:
            invalid_rows += 1
            continue
        existing = unique_rows.get(doc_hash)
        if existing is None or _row_id(row) < _row_id(existing):
            unique_rows[doc_hash] = row

    split_rows = [
        row for doc_hash, row in unique_rows.items() if split_for_document(row, seed) == split
    ]
    cases_by_budget: dict[int, list[dict[str, Any]]] = {}
    availability: dict[int, dict[str, int]] = {}
    minimum_long_document_tokens = normalized_budgets[0] // 2
    for budget in normalized_budgets:
        eligible: list[dict[str, Any]] = []
        below_window = oversized = 0
        for row in split_rows:
            try:
                case = make_natural_case(
                    row,
                    tokenizer,
                    budget,
                    split=split,
                    seed=seed,
                    reserve=reserve,
                    minimum_document_tokens=minimum_long_document_tokens + 1,
                    dataset_revision=dataset_revision,
                    allow_truncation=allow_truncation_fallback,
                )
            except ValueError as exc:
                if "below minimum" in str(exc):
                    below_window += 1
                elif "exceeds" in str(exc):
                    oversized += 1
                else:
                    raise
                continue
            eligible.append(case)
        eligible.sort(
            key=lambda case: (
                bool(case["metadata"]["context_was_truncated"]),
                _sha256(f"{seed}:{budget}:{case['document_sha256']}:{case['id']}"),
            )
        )
        selected = eligible[:cases_per_budget]
        cases_by_budget[budget] = selected
        availability[budget] = {
            "eligible_documents": len(eligible),
            "selected_documents": len(selected),
            "requested_documents": cases_per_budget,
            "shortfall": max(0, cases_per_budget - len(selected)),
            "below_length_window": below_window,
            "over_budget": oversized,
            "eligible_exact_fit": sum(
                not case["metadata"]["context_was_truncated"] for case in eligible
            ),
            "eligible_with_support_risk": sum(
                bool(case["metadata"]["context_was_truncated"]) for case in eligible
            ),
            "selected_with_support_risk": sum(
                bool(case["metadata"]["context_was_truncated"]) for case in selected
            ),
        }
        if require_count and len(selected) < cases_per_budget:
            raise ValueError(
                f"budget {budget} has {len(selected)} eligible {split} documents; "
                f"requested {cases_per_budget}"
            )
    return {
        "cases_by_budget": cases_by_budget,
        "availability": {
            "upstream_dataset": UPSTREAM_DATASET,
            "upstream_revision": dataset_revision,
            "input_rows": len(rows),
            "invalid_rows": invalid_rows,
            "unique_documents": len(unique_rows),
            "duplicate_document_rows": len(rows) - invalid_rows - len(unique_rows),
            "split": split,
            "split_documents": len(split_rows),
            "budgets": availability,
        },
    }
