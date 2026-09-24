"""Deterministic workflow inputs; gold labels never enter router prompts."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path


def load_functional(path: Path) -> list[dict]:
    from router.research.real_kv_transfer.functional_benchmark import read_jsonl, validate_cases

    cases = read_jsonl(path)
    validate_cases(cases)
    return [{"id": c["id"], "category": c["category"], "context": c["prefix"],
             "tasks": [{"question": c["probe"], "scorer": c["scorer"]}]} for c in cases]


def make_cases(count: int, *, seed: int, records: int = 128, choice_mode: bool = False,
               categories: tuple[str, ...] = ("lookup", "addition", "comparison")) -> list[dict]:
    """Two distinct subtasks share a randomized ledger; no training-set reuse."""
    if count <= 0 or records < 8:
        raise ValueError("positive count and at least eight records required")
    kinds = ("lookup", "addition", "comparison")
    if not categories or len(set(categories)) != len(categories) or any(c not in kinds for c in categories):
        raise ValueError("categories must be a nonempty selection of lookup, addition, comparison")
    rng = random.Random(seed)
    cases = []
    for index in range(count):
        values = [rng.randrange(1000, 9999) for _ in range(records)]
        names = [f"item-{rng.getrandbits(32):08x}" for _ in values]
        if len(set(names)) != records:
            raise ValueError("unexpected key collision")
        picks = rng.sample(range(records), 4)
        kind = kinds.index(categories[index % len(categories)])
        tasks = []
        for a, b in (picks[:2], picks[2:]):
            if kind == 0:
                question = f"What is the value of {names[a]}? Return only the integer."
                answer = str(values[a])
            elif kind == 1:
                question = (f"Add the values of {names[a]} and {names[b]}. "
                            "Return only the integer sum.")
                answer = str(values[a] + values[b])
            else:
                question = (f"Which has the larger value: {names[a]} or {names[b]}? "
                            "Return only its item identifier.")
                answer = names[a] if values[a] > values[b] else names[b]
            choices = None
            if choice_mode:
                question = question.removesuffix(" Return only the integer.").removesuffix(" Return only the integer sum.")
                if kind == 2:
                    options = rng.sample(range(records), 8)
                    choices = [names[i] for i in options]
                    answer = names[max(options, key=lambda i: values[i])]
                    question = "Which of the listed identifiers has the largest value in the ledger?"
                else:
                    candidates = {answer}
                    while len(candidates) < 8:
                        candidates.add(str(rng.randrange(1000, 19999 if kind == 1 else 9999)))
                    choices = sorted(candidates)
                    rng.shuffle(choices)
            task = {"question": question, "scorer": {"type": "exact", "expected": answer}}
            if choices is not None:
                task["choices"] = choices
            tasks.append(task)
        text = "The following is the complete inventory ledger. Each identifier is unique.\n"
        text += "\n".join(f"{name}: {value}" for name, value in zip(names, values))
        cases.append({"id": f"ledger-{seed}-{records}-{index:04d}",
                      "category": ("lookup", "addition", "comparison")[kind],
                      "context": text, "tasks": tasks})
    return cases


def case_hash(cases: list[dict]) -> str:
    return hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()


def validate_ledger_cases(cases: list[dict]) -> None:
    """Validate the domain/scorer contract before inference, without supplying gold."""
    from .ledger_verification import parse_ledger_question

    if not cases:
        raise ValueError("ledger evidence requires nonempty cases")
    for case in cases:
        if not case.get("tasks"):
            raise ValueError("ledger evidence requires nonempty tasks")
        for task in case["tasks"]:
            parsed = parse_ledger_question(task["question"])
            scorer = task.get("scorer", {})
            expected = scorer.get("expected")
            if task.get("choices") is not None or scorer.get("type") != "exact":
                raise ValueError("ledger evidence requires free tasks with exact scorers")
            if parsed.kind != case.get("category"):
                raise ValueError("ledger evidence category does not match question kind")
            canonical = (isinstance(expected, str) and (
                expected in parsed.identifiers if parsed.kind == "comparison"
                else re.fullmatch(r"[0-9]+", expected) is not None))
            if not canonical:
                raise ValueError("ledger evidence requires canonical expected answers")


def score(case: dict, responses: list[dict]) -> tuple[float, list[dict]]:
    from router.research.real_kv_transfer.functional_benchmark import score_response

    scored = []
    for task, response in zip(case["tasks"], responses, strict=True):
        quality, passed = score_response(task, response["text"])
        # An unfinished answer is not accepted merely because it contains a keyword.
        if response.get("truncated", False) or not response.get("format_complete", True):
            quality, passed = 0.0, False
        attempts = []
        for attempt in response.get("attempts", []):
            aq, ap = score_response(task, attempt["text"])
            if attempt.get("truncated", False) or not attempt.get("format_complete", True):
                aq, ap = 0.0, False
            attempts.append({**attempt, "correct": ap, "score": aq})
        scored.append({**response, "correct": passed, "score": quality, "attempts": attempts})
    return sum(r["score"] for r in scored) / len(scored), scored
