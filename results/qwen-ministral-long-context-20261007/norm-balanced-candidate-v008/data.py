"""Deterministic synthetic long-context QA cases for KV-transfer experiments.

The generator deliberately uses only a tokenizer's ``encode`` method.  It does
not load models, import torch, or depend on private/legacy experiment data.
"""

from __future__ import annotations

import hashlib
import random
import string
from typing import Any


_VALID_SPLITS = frozenset({"train", "dev", "final"})
_VALID_TASKS = frozenset({"lookup", "composition", "prose"})
_WORDS = (
    "archive harbor cedar lantern meadow copper winter orchard summit river "
    "museum market village garden compass library workshop station gallery "
    "bridge valley coast forest journal parcel fountain theater observatory"
).split()


def _encode(tokenizer: Any, text: str) -> list[int]:
    """Encode text without model-added special tokens when supported."""

    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        encoded = tokenizer.encode(text)
    return [int(token) for token in encoded]


def _digest(*parts: object, size: int = 12) -> str:
    payload = "\0".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:size].upper()


def _nonce(rng: random.Random, length: int = 12) -> str:
    alphabet = string.ascii_uppercase + string.digits
    return "".join(rng.choice(alphabet) for _ in range(length))


def _distractor_record(
    rng: random.Random, namespace: str, ordinal: int, task: str
) -> str:
    """Create a plausible record whose schema does not reveal target relevance."""

    # Half of the records use the current task's schema; the rest rotate through
    # all schemas so a model cannot locate a queried fact from formatting alone.
    schema = task if ordinal % 2 == 0 else ("lookup", "composition", "prose")[ordinal % 3]
    record_id = _digest(namespace, "distractor", ordinal, size=12)
    if schema == "lookup":
        key = f"KEY-{record_id}"
        value = f"NONCE-{_nonce(rng)}"
        return f"Registry entry {key}: the exact retrieval value is {value}.\n"
    if schema == "composition":
        side = "first" if ordinal % 4 < 2 else "second"
        key_prefix = "LEFT" if side == "first" else "RIGHT"
        value_prefix = "L" if side == "first" else "R"
        return (
            f"Code ledger {key_prefix}-{record_id}: {side} code word is "
            f"{value_prefix}{_nonce(rng, 7)}.\n"
        )

    subject = f"Project {record_id.title()}"
    city = rng.choice(
        ("Meridian", "Alderwick", "Northhaven", "Bellweather", "Eastmere", "Westford")
    )
    year = rng.randint(2030, 2160)
    detail = " ".join(rng.choice(_WORDS) for _ in range(rng.randint(5, 12)))
    return (
        f"A regional history notes that {subject} first opened its public research "
        f"office in {city} in {year}. The office coordinated {detail} studies.\n"
    )


def _target_records(
    *, task: str, namespace: str, rng: random.Random
) -> tuple[list[str], str, str, list[str]]:
    """Return target records, question, answer, and fact identities."""

    if task == "lookup":
        key = f"KEY-{_digest(namespace, 'lookup-key')}"
        answer = f"NONCE-{_nonce(rng)}"
        record = f"Registry entry {key}: the exact retrieval value is {answer}.\n"
        suffix = f"Question: What is the exact retrieval value for {key}? Answer:"
        return [record], suffix, answer, [key]

    if task == "composition":
        left_key = f"LEFT-{_digest(namespace, 'left-key')}"
        right_key = f"RIGHT-{_digest(namespace, 'right-key')}"
        left = f"L{_nonce(rng, 7)}"
        right = f"R{_nonce(rng, 7)}"
        records = [
            f"Code ledger {left_key}: first code word is {left}.\n",
            f"Code ledger {right_key}: second code word is {right}.\n",
        ]
        suffix = (
            f"Question: Join the first code word for {left_key} and the second code "
            f"word for {right_key} with a hyphen. Answer:"
        )
        return records, suffix, f"{left}-{right}", [left_key, right_key]

    subject = f"Project {_digest(namespace, 'prose-subject', size=8).title()}"
    city = rng.choice(("Meridian", "Alderwick", "Northhaven", "Bellweather"))
    year = rng.randint(2041, 2098)
    answer = f"{city} in {year}"
    record = (
        f"A regional history notes that {subject} first opened its public research "
        f"office in {city} in {year}. The office coordinated local field studies.\n"
    )
    suffix = (
        f"Question: Where and when did {subject} first open its research office? "
        "Answer using exactly this format: <city> in <year>. Do not add punctuation "
        "or other words. Answer:"
    )
    return [record], suffix, answer, [subject]


def _changed_target_records(
    *, task: str, namespace: str, rng: random.Random, identities: list[str]
) -> tuple[list[str], str]:
    """Create a counterfactual with the same queried identities and new values."""

    if task == "lookup":
        answer = f"NONCE-{_nonce(rng)}"
        return [f"Registry entry {identities[0]}: the exact retrieval value is {answer}.\n"], answer
    if task == "composition":
        left = f"L{_nonce(rng, 7)}"
        right = f"R{_nonce(rng, 7)}"
        return [
            f"Code ledger {identities[0]}: first code word is {left}.\n",
            f"Code ledger {identities[1]}: second code word is {right}.\n",
        ], f"{left}-{right}"
    city = rng.choice(("Eastmere", "Stonebridge", "Clearwater", "Westford"))
    year = rng.randint(2101, 2160)
    answer = f"{city} in {year}"
    return [
        f"A regional history notes that {identities[0]} first opened its public research "
        f"office in {city} in {year}. The office coordinated local field studies.\n"
    ], answer


def _assemble(blocks: list[str], target_indexes: list[int]) -> tuple[str, list[dict[str, int]]]:
    pieces = ["Reference dossier. Use only the records below.\n\n"]
    positions: list[dict[str, int]] = []
    offset = len(pieces[0])
    target_numbers = {record_index: fact_index for fact_index, record_index in enumerate(target_indexes)}
    for index, block in enumerate(blocks):
        if index in target_numbers:
            positions.append(
                {
                    "fact_index": target_numbers[index],
                    "record_index": index,
                    "char_start": offset,
                    "char_end": offset + len(block),
                }
            )
        pieces.append(block)
        offset += len(block)
    pieces.append("\nEnd of dossier.\n")
    return "".join(pieces), sorted(positions, key=lambda position: position["fact_index"])


def _place_targets(
    distractors: list[str], targets: list[str], placement_ratios: list[float]
) -> tuple[list[str], list[int]]:
    """Insert logical target facts into independently selected record gaps."""

    target_gaps = [round(len(distractors) * ratio) for ratio in placement_ratios]
    blocks: list[str] = []
    target_indexes = [-1] * len(targets)
    for gap in range(len(distractors) + 1):
        for fact_index, target_gap in enumerate(target_gaps):
            if target_gap == gap:
                target_indexes[fact_index] = len(blocks)
                blocks.append(targets[fact_index])
        if gap < len(distractors):
            blocks.append(distractors[gap])
    if any(index < 0 for index in target_indexes):
        raise AssertionError("failed to place all target facts")
    return blocks, target_indexes


def generate_case(
    split: str,
    index: int,
    budget: int,
    tokenizer: Any,
    task: str = "lookup",
    seed: int = 20261007,
    reserve: int = 64,
) -> dict[str, Any]:
    """Generate one deterministic, token-budgeted long-context QA case.

    ``budget`` bounds prefix + suffix + ``reserve``.  Target facts are never
    truncated: only whole distractor records are added or removed.  The target's
    placement stratum cycles across beginning, early-middle, late-middle, and end.
    """

    if split not in _VALID_SPLITS:
        raise ValueError(f"split must be one of {sorted(_VALID_SPLITS)}")
    if task not in _VALID_TASKS:
        raise ValueError(f"task must be one of {sorted(_VALID_TASKS)}")
    if index < 0:
        raise ValueError("index must be non-negative")
    if budget <= 0 or reserve < 0:
        raise ValueError("budget must be positive and reserve non-negative")

    namespace = f"kvx-v1:{seed}:{split}:b{budget}:i{index}:{task}"
    rng = random.Random(int(_digest(namespace, "case-seed", size=16), 16))
    wrong_rng = random.Random(int(_digest(namespace, "wrong-seed", size=16), 16))
    targets, suffix, answer, identities = _target_records(
        task=task, namespace=namespace, rng=rng
    )
    wrong_targets, wrong_answer = _changed_target_records(
        task=task, namespace=namespace, rng=wrong_rng, identities=identities
    )
    if answer == wrong_answer:
        raise AssertionError("counterfactual answer unexpectedly matches")

    suffix_tokens = len(_encode(tokenizer, suffix))
    available_prefix_tokens = budget - reserve - suffix_tokens
    if available_prefix_tokens <= 0:
        raise ValueError("budget cannot fit suffix and reserve")

    # Generate enough complete distractor records to approach the prefix budget.
    distractors: list[str] = []
    estimated = len(_encode(tokenizer, "".join(targets)))
    ordinal = 0
    while estimated < available_prefix_tokens:
        block = _distractor_record(rng, namespace, ordinal, task)
        block_tokens = len(_encode(tokenizer, block))
        if block_tokens <= 0:
            raise ValueError("tokenizer produced no tokens for a non-empty record")
        distractors.append(block)
        estimated += block_tokens
        ordinal += 1
        if ordinal > budget * 2:
            raise ValueError("tokenizer did not make progress toward the token budget")

    stratum = index % 4
    placement_ranges = ((0.03, 0.12), (0.22, 0.38), (0.62, 0.78), (0.88, 0.97))
    placement_strata = [stratum]
    if task == "composition":
        placement_strata.append((stratum + 2) % 4)
    placement_ratios = [rng.uniform(*placement_ranges[value]) for value in placement_strata]
    blocks, target_indexes = _place_targets(distractors, targets, placement_ratios)

    # Tokenization across text boundaries is not always additive, and the
    # counterfactual value can tokenize longer than the original value. Remove
    # the same whole distractors from both variants until both provably fit.
    while True:
        prefix, positions = _assemble(blocks, target_indexes)
        prefix_tokens = len(_encode(tokenizer, prefix))
        wrong_blocks = list(blocks)
        for target_index, replacement in zip(target_indexes, wrong_targets, strict=True):
            wrong_blocks[target_index] = replacement
        wrong_prefix, _ = _assemble(wrong_blocks, target_indexes)
        wrong_prefix_tokens = len(_encode(tokenizer, wrong_prefix))
        if (
            prefix_tokens <= available_prefix_tokens
            and wrong_prefix_tokens <= available_prefix_tokens
        ):
            break
        removable = next(
            (i for i in range(len(blocks) - 1, -1, -1) if i not in target_indexes),
            None,
        )
        if removable is None:
            raise ValueError("budget cannot fit the required target facts")
        blocks.pop(removable)
        target_indexes = [i - 1 if i > removable else i for i in target_indexes]

    for position in positions:
        char_start = position["char_start"]
        char_end = position["char_end"]
        position["token_start"] = len(_encode(tokenizer, prefix[:char_start]))
        position["token_end"] = len(_encode(tokenizer, prefix[:char_end]))

    case_id = f"{split}-b{budget}-{task}-{index:05d}-{_digest(namespace, 'id', size=10)}"
    metadata = {
        "namespace": namespace,
        "identity_keys": identities,
        "placement_stratum": stratum,
        "placement_strata": placement_strata,
        "target_fact_count": len(targets),
        "distractor_count": len(blocks) - len(targets),
        "record_count": len(blocks),
        "wrong_prefix_tokens": wrong_prefix_tokens,
        "prefix_fill_ratio": prefix_tokens / available_prefix_tokens,
    }
    return {
        "id": case_id,
        "split": split,
        "task": task,
        "prefix": prefix,
        "suffix": suffix,
        "answer": answer,
        "wrong_prefix": wrong_prefix,
        "wrong_answer": wrong_answer,
        "target_prefix_tokens": prefix_tokens,
        "target_suffix_tokens": suffix_tokens,
        "budget": budget,
        "fact_positions": positions,
        "metadata": metadata,
    }
