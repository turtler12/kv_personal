#!/usr/bin/env python3
"""Offline-friendly MRCR and LoCoMo adapters for the Q25 full benchmark.

The output schema deliberately uses only JSON values and common runner fields:
``case_id``, ``dataset``, ``context``, ``query``, ``expected_answer``, and
``answers``.  ``provenance`` retains the unmodified upstream values needed to
audit every rendered field.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import string
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

MRCR_SOURCE = {
    "repository": "openai/mrcr",
    "revision": "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d",
    "url": "https://huggingface.co/datasets/openai/mrcr",
}
LOCOMO_SOURCE = {
    "repository": "snap-research/LoCoMo",
    "revision": "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376",
    "path": "data/locomo10.json",
    "url": "https://github.com/snap-research/LoCoMo",
}

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")
_SESSION = re.compile(r"^session_(\d+)$")


def normalize_text(value: Any) -> str:
    """SQuAD-style normalization for deterministic generative QA scoring."""
    text = str(value).lower()
    text = "".join(character for character in text if character not in string.punctuation)
    text = _ARTICLES.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def token_f1(prediction: Any, reference: Any) -> float:
    predicted = normalize_text(prediction).split()
    expected = normalize_text(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def _references(case: Mapping[str, Any]) -> list[str]:
    values = case.get("answers") or [case.get("expected_answer", "")]
    return [str(value) for value in values]


def score_locomo(prediction: str, case: Mapping[str, Any]) -> dict[str, Any]:
    """Score LoCoMo against all references, with token F1 as the primary score."""
    if int(case.get("metadata", {}).get("category", 0)) == 5:
        lowered = prediction.lower()
        correct = float("no information available" in lowered or "not mentioned" in lowered)
        return {
            "score": correct,
            "adversarial_abstention": correct,
            "exact_match": correct,
            "contains_reference": correct,
        }
    references = _references(case)
    normalized_prediction = normalize_text(prediction)
    exact = max(float(normalized_prediction == normalize_text(ref)) for ref in references)
    f1 = max(token_f1(prediction, ref) for ref in references)
    contains = max(
        float(bool(normalize_text(ref)) and normalize_text(ref) in normalized_prediction)
        for ref in references
    )
    return {"score": f1, "token_f1": f1, "exact_match": exact, "contains_reference": contains}


def score_mrcr(prediction: str, case: Mapping[str, Any]) -> dict[str, Any]:
    """Implement the official MRCR prefix gate and SequenceMatcher ratio."""
    prefix = str(case.get("metadata", {}).get("random_string_to_prepend", ""))
    reference = str(case["expected_answer"])
    prefix_ok = bool(prefix) and prediction.startswith(prefix)
    if not prefix_ok:
        ratio = 0.0
    else:
        predicted_body = prediction.removeprefix(prefix)
        reference_body = reference.removeprefix(prefix)
        ratio = float(SequenceMatcher(None, predicted_body, reference_body).ratio())
    return {
        "score": ratio,
        "sequence_matcher": ratio,
        "prefix_ok": prefix_ok,
        "exact_match": float(prediction.strip() == reference.strip()),
    }


def score_answer(prediction: str, case: Mapping[str, Any]) -> dict[str, Any]:
    dataset = str(case.get("dataset", "")).lower()
    if dataset == "mrcr":
        return score_mrcr(prediction, case)
    if dataset == "locomo":
        return score_locomo(prediction, case)
    raise ValueError(f"unsupported dataset for scoring: {dataset!r}")


def _parse_messages(value: Any) -> list[dict[str, Any]]:
    messages = json.loads(value) if isinstance(value, str) else value
    if not isinstance(messages, list) or not messages:
        raise ValueError("MRCR prompt must be a non-empty JSON message list")
    if any(not isinstance(message, dict) or "role" not in message or "content" not in message for message in messages):
        raise ValueError("each MRCR message must contain role and content")
    return messages


def _render_messages(messages: Sequence[Mapping[str, Any]]) -> str:
    return "\n\n".join(f"{str(message['role']).capitalize()}: {message['content']}" for message in messages)


def adapt_mrcr_record(record: Mapping[str, Any], *, source_index: int, source_name: str) -> dict[str, Any]:
    messages = _parse_messages(record["prompt"])
    query_message = messages[-1]
    context_messages = messages[:-1]
    answer = str(record["answer"])
    upstream_id = record.get("id", record.get("_id"))
    case_id = str(upstream_id) if upstream_id is not None else f"mrcr:{source_name}:{source_index}"
    prefix = str(record.get("random_string_to_prepend", ""))
    if not prefix:
        raise ValueError(f"MRCR record {case_id} lacks random_string_to_prepend")
    return {
        "case_id": case_id,
        "dataset": "mrcr",
        "context": _render_messages(context_messages),
        "query": str(query_message["content"]),
        "expected_answer": answer,
        "answers": [answer],
        "scorer": "mrcr_sequence_matcher_v1",
        "metadata": {
            "random_string_to_prepend": prefix,
            "needle_count": record.get("needle_count"),
            "date_added": record.get("date_added"),
        },
        "provenance": {
            "source": MRCR_SOURCE,
            "source_name": source_name,
            "source_index": source_index,
            "upstream_id": upstream_id,
            "prompt": record["prompt"],
            "context_messages": context_messages,
            "query_message": query_message,
            "answer": record["answer"],
        },
    }


def _session_numbers(conversation: Mapping[str, Any]) -> list[int]:
    numbers = []
    for key in conversation:
        match = _SESSION.match(key)
        if match and isinstance(conversation[key], list):
            numbers.append(int(match.group(1)))
    return sorted(numbers)


def render_locomo_conversation(conversation: Mapping[str, Any]) -> str:
    """Render sessions in numeric order without changing utterance text."""
    sections = []
    for number in _session_numbers(conversation):
        session_key = f"session_{number}"
        date = conversation.get(f"{session_key}_date_time")
        heading = f"[Session {number}" + (f" | {date}" if date is not None else "") + "]"
        turns = [f"{turn['speaker']}: {turn['text']}" for turn in conversation[session_key]]
        sections.append("\n".join([heading, *turns]))
    return "\n\n".join(sections)


def adapt_locomo_document(document: Mapping[str, Any], *, conversation_index: int) -> Iterator[dict[str, Any]]:
    conversation = document["conversation"]
    context = render_locomo_conversation(conversation)
    for qa_index, qa in enumerate(document["qa"]):
        upstream_id = qa.get("id", qa.get("qa_id"))
        case_id = str(upstream_id) if upstream_id is not None else f"locomo:{conversation_index}:qa:{qa_index}"
        category = int(qa.get("category", 0))
        answer = str(qa["answer"]) if "answer" in qa else "No information available"
        yield {
            "case_id": case_id,
            "dataset": "locomo",
            "context": context,
            "query": str(qa["question"]),
            "expected_answer": answer,
            "answers": [answer],
            "scorer": "normalized_token_f1_v1",
            "metadata": {
                "conversation_index": conversation_index,
                "qa_index": qa_index,
                "category": category,
                "adversarial_answer": qa.get("adversarial_answer"),
                "evidence": qa.get("evidence", []),
                "speakers": [conversation.get("speaker_a"), conversation.get("speaker_b")],
            },
            "provenance": {
                "source": LOCOMO_SOURCE,
                "conversation_index": conversation_index,
                "qa_index": qa_index,
                "upstream_id": upstream_id,
                "conversation": conversation,
                "qa": qa,
            },
        }


def _read_json_records(path: Path) -> Iterator[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError(f"{path}:{line_number} is not a JSON object")
                    yield value
        return
    if path.suffix.lower() == ".parquet":
        try:
            import pandas as pd
            frame = pd.read_parquet(path)
        except ImportError as error:
            raise RuntimeError("reading parquet requires pandas plus pyarrow or fastparquet") from error
        yield from frame.to_dict(orient="records")
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        yield from value
    elif isinstance(value, dict):
        yield value
    else:
        raise ValueError(f"{path} must contain a JSON object or array")


def iter_cases(dataset: str, paths: Sequence[Path]) -> Iterator[dict[str, Any]]:
    if dataset == "mrcr":
        for path in paths:
            for source_index, record in enumerate(_read_json_records(path)):
                yield adapt_mrcr_record(record, source_index=source_index, source_name=path.name)
    elif dataset == "locomo":
        conversation_index = 0
        for path in paths:
            for document in _read_json_records(path):
                yield from adapt_locomo_document(document, conversation_index=conversation_index)
                conversation_index += 1
    else:
        raise ValueError(f"unsupported dataset: {dataset}")


def select_cases(cases: Iterable[dict[str, Any]], *, limit: int | None, seed: str = "q25") -> list[dict[str, Any]]:
    """Select by seeded case-ID hash, never by context, query, answer, or outcome."""
    materialized = list(cases)
    if limit is None:
        return materialized
    if limit < 0:
        raise ValueError("limit must be non-negative")
    ranked = sorted(
        materialized,
        key=lambda case: (
            hashlib.sha256(f"{seed}\0{case['case_id']}".encode()).hexdigest(),
            case["case_id"],
        ),
    )
    return ranked[:limit]


def write_jsonl(cases: Iterable[Mapping[str, Any]], output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
            count += 1
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("mrcr", "locomo"))
    parser.add_argument("--input", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", default="q25")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selected = select_cases(iter_cases(args.dataset, args.input), limit=args.limit, seed=args.seed)
    count = write_jsonl(selected, args.output)
    print(json.dumps({"dataset": args.dataset, "output": str(args.output), "cases": count}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
