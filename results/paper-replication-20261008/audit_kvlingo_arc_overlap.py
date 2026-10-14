#!/usr/bin/env python3
"""Audit exact normalized ARC question reuse in the frozen KV-Lingo cohort.

Normalization is Unicode NFKC followed by casefolding. Unicode punctuation,
symbols, separators, control characters, and whitespace are replaced by one
ASCII space; runs of spaces are collapsed. Matches require token boundaries.
This is an exact normalized-text audit only: it does not detect paraphrases,
translations, semantic overlap, or fragments shorter than a full question.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import unicodedata
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable


DEFAULT_ROOT = Path("/private/tmp/kvlingo-seed44-staging-20261009")
DEFAULT_KVLINGO = DEFAULT_ROOT / "data/kvlingo-v003.jsonl"
DEFAULT_ARC = DEFAULT_ROOT / "data/arc-challenge-v002.jsonl"
DEFAULT_IDENTITY = Path(
    "results/paper-replication-20261008/kvlingo-seed44-staging-identity.json"
)
DEFAULT_OUTPUT = Path(
    "results/paper-replication-20261008/kvlingo-arc-overlap-audit.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text: str) -> str:
    """Return punctuation-insensitive, whitespace-collapsed NFKC casefold text."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    output: list[str] = []
    pending_space = False
    for char in folded:
        category = unicodedata.category(char)
        if char.isspace() or category[0] in {"P", "S", "Z", "C"}:
            pending_space = bool(output)
            continue
        if pending_space:
            output.append(" ")
            pending_space = False
        output.append(char)
    return "".join(output).strip()


def load_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: row must be an object")
            yield value


def expected_hash(identity_path: Path, relative_suffix: str) -> str:
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    matches = [
        item["sha256"]
        for item in identity.get("files", [])
        if item.get("relative") == relative_suffix
    ]
    if len(matches) != 1:
        raise ValueError(
            f"identity must contain exactly one {relative_suffix!r} entry; found {len(matches)}"
        )
    return str(matches[0])


class AhoCorasick:
    """Small standard-library multi-pattern matcher."""

    def __init__(self, patterns: list[str]) -> None:
        self.transitions: list[dict[str, int]] = [{}]
        self.failures = [0]
        self.outputs: list[list[int]] = [[]]
        for pattern_id, pattern in enumerate(patterns):
            state = 0
            for char in pattern:
                child = self.transitions[state].get(char)
                if child is None:
                    child = self._new_state()
                    self.transitions[state][char] = child
                state = child
            self.outputs[state].append(pattern_id)

        queue: deque[int] = deque()
        for state in self.transitions[0].values():
            queue.append(state)
        while queue:
            parent = queue.popleft()
            for char, child in self.transitions[parent].items():
                queue.append(child)
                failure = self.failures[parent]
                while failure and char not in self.transitions[failure]:
                    failure = self.failures[failure]
                self.failures[child] = self.transitions[failure].get(char, 0)
                self.outputs[child].extend(self.outputs[self.failures[child]])

    def _new_state(self) -> int:
        self.transitions.append({})
        self.failures.append(0)
        self.outputs.append([])
        return len(self.transitions) - 1

    def find(self, text: str) -> dict[int, int]:
        """Return the first end offset for each matching pattern id."""
        found: dict[int, int] = {}
        state = 0
        for offset, char in enumerate(text):
            while state and char not in self.transitions[state]:
                state = self.failures[state]
            state = self.transitions[state].get(char, 0)
            for pattern_id in self.outputs[state]:
                found.setdefault(pattern_id, offset + 1)
        return found


def verify_input(path: Path, identity_path: Path, relative_suffix: str) -> dict[str, Any]:
    expected = expected_hash(identity_path, relative_suffix)
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": actual,
        "identity_relative_path": relative_suffix,
        "identity_match": True,
    }


def compact_excerpt(text: str, start: int, length: int, radius: int = 80) -> str:
    left = max(0, start - radius)
    right = min(len(text), start + length + radius)
    excerpt = text[left:right]
    if left:
        excerpt = "…" + excerpt
    if right < len(text):
        excerpt += "…"
    return excerpt


def audit(kvlingo_path: Path, arc_path: Path, identity_path: Path) -> dict[str, Any]:
    inputs = {
        "kvlingo": verify_input(
            kvlingo_path, identity_path, "data/kvlingo-v003.jsonl"
        ),
        "arc": verify_input(
            arc_path, identity_path, "data/arc-challenge-v002.jsonl"
        ),
        "staging_identity": {
            "path": str(identity_path.resolve()),
            "sha256": sha256_file(identity_path),
        },
    }

    arc_rows = list(load_jsonl(arc_path))
    questions = [normalize(str(row["question"])) for row in arc_rows]
    if any(not question for question in questions):
        raise ValueError("ARC contains an empty normalized question")
    # Surround both patterns and documents with spaces to enforce normalized
    # token boundaries rather than matching inside a longer word.
    patterns = [f" {question} " for question in questions]
    matcher = AhoCorasick(patterns)
    normalized_choices = [
        [normalize(str(choice)) for choice in row["choices"]] for row in arc_rows
    ]
    matches: dict[str, list[dict[str, Any]]] = {"prefix": [], "continuation": []}
    rows_by_split: Counter[str] = Counter()
    total_rows = 0

    for kv_row in load_jsonl(kvlingo_path):
        total_rows += 1
        split = str(kv_row.get("split"))
        rows_by_split[split] += 1
        for field in ("prefix", "continuation"):
            normalized_field = normalize(str(kv_row.get(field, "")))
            padded_field = f" {normalized_field} "
            found = matcher.find(padded_field)
            for arc_index, end in sorted(found.items()):
                question = questions[arc_index]
                pattern = patterns[arc_index]
                start = end - len(pattern)
                choices_present = [
                    bool(choice) and f" {choice} " in padded_field
                    for choice in normalized_choices[arc_index]
                ]
                word_count = len(question.split())
                matches[field].append(
                    {
                        "arc_id": arc_rows[arc_index]["id"],
                        "arc_source_id": arc_rows[arc_index]["source_id"],
                        "arc_question": arc_rows[arc_index]["question"],
                        "arc_question_normalized": question,
                        "arc_question_words": word_count,
                        "short_question_candidate": word_count < 6,
                        "kvlingo_id": kv_row["id"],
                        "kvlingo_split": split,
                        "kvlingo_stage": kv_row.get("stage"),
                        "kvlingo_layout": kv_row.get("layout"),
                        "kvlingo_reasoning": kv_row.get("reasoning"),
                        "field": field,
                        "all_choices_present_in_field": all(choices_present),
                        "choices_present": choices_present,
                        "normalized_excerpt": compact_excerpt(
                            padded_field, start, len(pattern)
                        ),
                    }
                )

    def field_summary(field: str) -> dict[str, Any]:
        field_matches = matches[field]
        return {
            "full_question_match_instances": len(field_matches),
            "distinct_arc_questions_matched": len(
                {match["arc_id"] for match in field_matches}
            ),
            "distinct_kvlingo_rows_matched": len(
                {match["kvlingo_id"] for match in field_matches}
            ),
            "question_and_all_choices_match_instances": sum(
                bool(match["all_choices_present_in_field"])
                for match in field_matches
            ),
            "short_question_candidate_instances": sum(
                bool(match["short_question_candidate"]) for match in field_matches
            ),
            "instances_by_split": dict(
                sorted(Counter(match["kvlingo_split"] for match in field_matches).items())
            ),
        }

    summaries = {
        "prefix": field_summary("prefix"),
        "continuation": field_summary("continuation"),
    }
    strong_matches = sum(
        summary["question_and_all_choices_match_instances"]
        for summary in summaries.values()
    )
    non_short_matches = sum(
        summary["full_question_match_instances"]
        - summary["short_question_candidate_instances"]
        for summary in summaries.values()
    )
    return {
        "schema": "kvlingo-arc-exact-overlap-audit.v1",
        "inputs": inputs,
        "scope": {
            "kvlingo_rows": total_rows,
            "kvlingo_rows_by_split": dict(sorted(rows_by_split.items())),
            "arc_questions": len(arc_rows),
            "distinct_normalized_arc_questions": len(set(questions)),
            "fields_audited_separately": ["prefix", "continuation"],
        },
        "method": {
            "normalization": (
                "Unicode NFKC, casefold, replace Unicode punctuation/symbol/separator/"
                "control characters and whitespace with spaces, collapse whitespace, strip"
            ),
            "matching": (
                "exact full normalized ARC question as a token-bounded substring; choices "
                "use the same token-bounded normalization within the same field"
            ),
            "short_question_candidate_rule": "fewer than 6 normalized words",
            "limitations": [
                "no semantic, paraphrase, translation, or approximate matching",
                "no claim that a short generic exact match proves benchmark contamination",
                "prefix and continuation evidence is reported separately and not merged",
            ],
        },
        "assessment": {
            "actionable_exact_reuse_found": bool(strong_matches or non_short_matches),
            "strong_question_and_all_choices_matches": strong_matches,
            "non_short_full_question_matches": non_short_matches,
            "qualification": (
                "Strong exact reuse is any field containing a full ARC question and all "
                "choice texts. Question-only matches under six words are retained as "
                "generic short candidates and are not, by themselves, classified as "
                "benchmark contamination."
            ),
        },
        "summary": summaries,
        "matches": matches,
    }


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kvlingo", type=Path, default=DEFAULT_KVLINGO)
    parser.add_argument("--arc", type=Path, default=DEFAULT_ARC)
    parser.add_argument("--identity", type=Path, default=DEFAULT_IDENTITY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = audit(args.kvlingo, args.arc, args.identity)
    atomic_write_json(args.output, result)
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
