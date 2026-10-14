"""Pure CPU preparation of four training contexts at a fixed total-token budget.

No model loading, filesystem access, split selection, or retries occur here. The
caller supplies already-fixed bases and tokenizers. Returned text and question
labels are private preparation payloads, not transferable progress metadata.

The filler, identity, and permutation algorithms preserve the frozen scale72
recipe; tests compare them directly with its source functions. The original
``cross_family_prefill.make_cases`` can be injected into generate_training_bases
without importing the production model stack into this module.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from collections.abc import Callable, Collection, Sequence
from typing import Any

FACT = re.compile(r"The (\w+) box is (\w+)\.")
QUESTION = re.compile(r"What color is the (\w+) box\?")
FILLER = " Neutral archive filler sentence without relevant facts."
SYSTEM_PROMPT = ("Use the supplied box records. Answer with exactly one lowercase color word. "
                 "Do not add punctuation or explanation.")
BUDGETS = (8192, 16384, 32768, 49152, 65536)
SOURCE_CAPACITY = 131072
TARGET_CAPACITY = 65536
MAX_NEW_TOKENS = 8
AUGMENTATION_SEED = 202610052
MAXIMUM_DRAWS = 100000
CONTEXT_ORDER = ("original", "counterfactual", "permuted", "permuted_counterfactual")


def identity(prefix: str) -> str:
    """Frozen order- and padding-independent identity of eight factual records."""
    facts = sorted(FACT.findall(prefix))
    if len(facts) != 8 or len({name for name, _ in facts}) != 8:
        raise ValueError("expected eight distinct factual records")
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


def token_hash(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def add_filler(prefix: str, count: int, placement: int) -> str:
    """Frozen filler placement: before, after, or halfway through the records."""
    if type(count) is not int or count < 0 or type(placement) is not int or placement not in (0, 1, 2):
        raise ValueError("invalid filler count or placement")
    facts = list(FACT.finditer(prefix))
    if len(facts) != 8:
        raise ValueError("expected eight facts")
    at = (facts[0].start(), facts[-1].end(), facts[3].end())[placement]
    return prefix[:at] + FILLER * count + ("\n" if count else "") + prefix[at:]


def valid_permutation(permutation: Sequence[int]) -> bool:
    return (len(permutation) == 8
            and all(type(index) is int for index in permutation)
            and sorted(permutation) == list(range(8))
            and all(index != value for index, value in enumerate(permutation))
            and all(right != left + 1 for left, right in zip(permutation, permutation[1:])))


def deterministic_permutation_record(original_identity: str) -> tuple[tuple[int, ...], int]:
    """First structurally valid draw from the unchanged identity-seeded PRNG."""
    if not isinstance(original_identity, str) or re.fullmatch(r"[0-9a-f]{64}", original_identity) is None:
        raise ValueError("record permutation requires the original identity SHA256")
    seed_value = int.from_bytes(hashlib.sha256(
        f"record-order-v1:{AUGMENTATION_SEED}:{original_identity}".encode("ascii")).digest(), "big")
    rng = random.Random(seed_value)
    for draw in range(1, MAXIMUM_DRAWS + 1):
        permutation = list(range(8))
        rng.shuffle(permutation)
        if valid_permutation(permutation):
            return tuple(permutation), draw
    raise RuntimeError("no valid record permutation within the fixed draw bound")


def non_fact_segments(prefix: str) -> list[str]:
    matches = list(FACT.finditer(prefix))
    return [prefix[left:right] for left, right in zip(
        [0] + [match.end() for match in matches],
        [match.start() for match in matches] + [len(prefix)], strict=True)]


def permute_case(case: dict[str, Any], permutation: Sequence[int]) -> dict[str, Any]:
    """Move only whole FACT spans, identically in factual/counterfactual text."""
    _validate_base(case)
    if not valid_permutation(permutation):
        raise ValueError("permutation must move every record and break directed adjacency")
    result = copy.deepcopy(case)
    for key in ("prefix", "wrong_prefix"):
        matches = list(FACT.finditer(case[key]))
        gaps = non_fact_segments(case[key])
        parts = [gaps[0]]
        for slot, source_index in enumerate(permutation):
            parts.extend((matches[source_index].group(0), gaps[slot + 1]))
        result[key] = "".join(parts)
        if non_fact_segments(result[key]) != gaps or identity(result[key]) != identity(case[key]):
            raise AssertionError("permutation changed factual identity or non-fact bytes")
    result["id"] = f"{case['id']}-record-order"
    return result


def _validate_base(base: dict[str, Any]) -> tuple[str, str]:
    for key in ("id", "prefix", "wrong_prefix", "suffix", "empty", "answer", "wrong_answer"):
        if not isinstance(base.get(key), str) or not base[key]:
            raise ValueError(f"base requires a nonempty {key}")
    original, wrong = FACT.findall(base["prefix"]), FACT.findall(base["wrong_prefix"])
    pair = identity(base["prefix"]), identity(base["wrong_prefix"])
    if (pair[0] == pair[1] or [name for name, _ in original] != [name for name, _ in wrong]
            or non_fact_segments(base["prefix"]) != non_fact_segments(base["wrong_prefix"])
            or sorted(color for _, color in original) != sorted(color for _, color in wrong)
            or sum(left != right for left, right in zip(original, wrong, strict=True)) != 2):
        raise ValueError("base requires the original two-record color swap with matching fact slots")
    question = QUESTION.findall(base["suffix"])
    if (len(question) != 1 or question != QUESTION.findall(base["empty"])
            or question[0] not in dict(original)
            or base["answer"] != dict(original)[question[0]]
            or base["wrong_answer"] != dict(wrong)[question[0]]):
        raise ValueError("base question or labels disagree with its factual records")
    for key, expected in zip(("original_identity", "wrong_identity"), pair, strict=True):
        if key in base and base[key] != expected:
            raise ValueError(f"base {key} is stale")
    return pair


def generate_training_bases(
    make_cases: Callable[..., list[dict[str, Any]]], target_tokenizer: Any, *,
    seed: int, count: int, excluded_identities: Collection[str],
) -> list[dict[str, Any]]:
    """Call the original short-base generator once; refuse collisions, never retry.

    The caller must supply the complete, independently verified identity registry.
    A collision fails this fixed batch instead of selecting another fact set.
    """
    if type(seed) is not int or seed < 0 or type(count) is not int or count <= 0:
        raise ValueError("seed/count must be nonnegative/positive integers")
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
           for value in excluded_identities):
        raise ValueError("identity exclusions must be SHA256 strings")
    bases = make_cases(target_tokenizer, seed, count, 8, stable_history=True, system_prompt=SYSTEM_PROMPT)
    if len(bases) != count:
        raise ValueError("original generator returned a different base count")
    result, reserved = [], set(excluded_identities)
    for index, raw in enumerate(bases):
        pair = _validate_base(raw)
        if set(pair) & reserved:
            raise ValueError("fixed generated factual identity collides; no retries permitted")
        reserved.update(pair)
        base = copy.deepcopy(raw)
        base.update(id=f"train-{seed}-{index:04d}", base_id=f"train-{seed}-{index:04d}",
                    original_identity=pair[0], wrong_identity=pair[1], generation_seed=seed)
        result.append(base)
    return result


def _ids(tokenizer: Any, text: str) -> list[int]:
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if not ids or any(type(value) is not int or value < 0 for value in ids):
        raise ValueError("tokenizer must return nonempty nonnegative integer token IDs")
    return ids


def questions_for_case(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Eight questions in context record order, with reciprocal counterfactual labels."""
    _validate_base(case)
    wrong = dict(FACT.findall(case["wrong_prefix"]))
    return [{"record_name": name,
             "suffix": QUESTION.sub(f"What color is the {name} box?", case["suffix"]),
             "empty": QUESTION.sub(f"What color is the {name} box?", case["empty"]),
             "answer": color, "wrong_answer": wrong[name]}
            for name, color in FACT.findall(case["prefix"])]


def _swap(case: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(case)
    for left, right in (("prefix", "wrong_prefix"), ("answer", "wrong_answer"),
                        ("original_identity", "wrong_identity")):
        result[left], result[right] = result[right], result[left]
    result["id"] = f"{case['id']}-counterfactual"
    return result


def extend_training_base(
    base: dict[str, Any], budget: int, placement: int,
    source_tokenizer: Any, target_tokenizer: Any,
) -> list[dict[str, Any]]:
    """Return original/swapped/permuted/permuted-swapped contexts at one budget.

    ``budget`` includes the longest of all eight question suffixes and eight
    generated tokens. All four source lengths and all four target lengths must
    match. Failure never changes the base, permutation, or requested placement.
    Runtime/model RoPE capacity still requires independent host admission.
    """
    if type(budget) is not int or budget not in BUDGETS:
        raise ValueError("budget must be one of 8K/16K/32K/48K/64K total tokens")
    return _extend_training_base(base, budget, placement, source_tokenizer, target_tokenizer,
                                 source_capacity=SOURCE_CAPACITY, target_capacity=TARGET_CAPACITY)


def _extend_training_base(
    base: dict[str, Any], budget: int, placement: int,
    source_tokenizer: Any, target_tokenizer: Any, *, source_capacity: int, target_capacity: int,
) -> list[dict[str, Any]]:
    """Same geometry with explicit smaller capacities for meaningful CPU tests."""
    if (any(type(value) is not int or value <= 0 for value in (budget, source_capacity, target_capacity))
            or budget > target_capacity or type(placement) is not int or placement not in (0, 1, 2)):
        raise ValueError("invalid total budget, capacity, or placement")
    pair = _validate_base(base)
    permutation, draws = deterministic_permutation_record(pair[0])
    questions = questions_for_case(base)
    max_suffix = max(len(_ids(target_tokenizer, question["suffix"])) for question in questions)
    cap = budget - max_suffix - MAX_NEW_TOKENS
    if len(_ids(target_tokenizer, base["prefix"])) > cap:
        raise ValueError("base plus longest question and decode reserve exceeds total budget")
    def prefix_count(count: int) -> int:
        return len(_ids(target_tokenizer, add_filler(base["prefix"], count, placement)))
    low, high = 0, budget
    if prefix_count(high) <= cap:
        raise ValueError("fixed filler search bound did not bracket the total budget")
    while low < high:
        middle = (low + high + 1) // 2
        if prefix_count(middle) <= cap:
            low = middle
        else:
            high = middle - 1
    actual, next_count = prefix_count(low), prefix_count(low + 1)
    if not actual <= cap < next_count:
        raise ValueError("filler search did not produce a maximal feasible prefix")
    original = copy.deepcopy(base)
    original.update(id=f"{base['id']}-t{budget}", base_id=base.get("base_id", base["id"]),
                    prefix=add_filler(base["prefix"], low, placement),
                    wrong_prefix=add_filler(base["wrong_prefix"], low, placement),
                    original_identity=pair[0], wrong_identity=pair[1])
    permuted = permute_case(original, permutation)
    contexts = [original, _swap(original), permuted, _swap(permuted)]
    eos = getattr(target_tokenizer, "eos_token_id", None)
    if type(eos) is not int or eos < 0:
        raise ValueError("target tokenizer requires a valid EOS ID for answer/EOS supervision")
    colors = sorted({color for _, color in FACT.findall(original["prefix"])})
    color_ids = {color: _ids(target_tokenizer, color) for color in colors}
    if (any(len(ids) != 1 or ids[0] == eos for ids in color_ids.values())
            or len({ids[0] for ids in color_ids.values()}) != len(colors)):
        raise ValueError("record colors require distinct single-token non-EOS labels")
    for context_name, case in zip(CONTEXT_ORDER, contexts, strict=True):
        expected_pair = pair if context_name in ("original", "permuted") else pair[::-1]
        if _validate_base(case) != expected_pair:
            raise ValueError("padding or permutation changed factual identity")
        source_ids, target_ids = _ids(source_tokenizer, case["prefix"]), _ids(target_tokenizer, case["prefix"])
        if len(source_ids) > source_capacity or len(target_ids) + max_suffix + MAX_NEW_TOKENS > budget:
            raise ValueError("source or target runtime capacity exceeded")
        question_rows = questions_for_case(case)
        for question in question_rows:
            suffix_ids = _ids(target_tokenizer, question["suffix"])
            for tokenizer, prefix_ids in ((source_tokenizer, source_ids), (target_tokenizer, target_ids)):
                if (_ids(tokenizer, case["prefix"] + question["suffix"])
                        != prefix_ids + _ids(tokenizer, question["suffix"])):
                    raise ValueError("tokenization crosses a prefix/question boundary")
            for key in ("answer", "wrong_answer"):
                if (_ids(target_tokenizer, question["suffix"] + question[key])
                        != suffix_ids + color_ids[question[key]]):
                    raise ValueError("tokenization crosses a question/answer boundary")
            question.update(suffix_tokens=len(suffix_ids), answer_token_id=color_ids[question["answer"]][0],
                            wrong_answer_token_id=color_ids[question["wrong_answer"]][0],
                            target_total_tokens=len(target_ids) + len(suffix_ids) + MAX_NEW_TOKENS)
        case.update(context_name=context_name, bucket=budget, total_token_budget=budget,
                    source_tokens=len(source_ids), target_prefix_tokens=len(target_ids),
                    source_token_hash=token_hash(source_ids), target_token_hash=token_hash(target_ids),
                    wrong_source_tokens=len(_ids(source_tokenizer, case["wrong_prefix"])),
                    wrong_target_prefix_tokens=len(_ids(target_tokenizer, case["wrong_prefix"])),
                    wrong_source_token_hash=token_hash(_ids(source_tokenizer, case["wrong_prefix"])),
                    wrong_target_token_hash=token_hash(_ids(target_tokenizer, case["wrong_prefix"])),
                    filler_placement=placement, added_filler_count=low,
                    max_question_suffix_tokens=max_suffix, max_new_tokens=MAX_NEW_TOKENS,
                    unused_budget_tokens=budget - len(target_ids) - max_suffix - MAX_NEW_TOKENS,
                    next_padding_unit_tokens=next_count - actual, permutation=list(permutation),
                    permutation_draws=draws, permutation_sha256=hashlib.sha256(
                        json.dumps(list(permutation), separators=(",", ":")).encode("ascii")).hexdigest(),
                    augmentation_seed=AUGMENTATION_SEED, questions=question_rows,
                    questions_per_context=8, supervised_tokens_per_context=16)
    if len({case["source_tokens"] for case in contexts}) != 1 or len({case["target_prefix_tokens"] for case in contexts}) != 1:
        raise ValueError("four-context token lengths differ; no resampling permitted")
    def question_map(case: dict[str, Any]) -> dict[str, tuple[str, str, str, str]]:
        return {q["record_name"]: (q["suffix"], q["empty"], q["answer"], q["wrong_answer"])
                for q in case["questions"]}
    if question_map(contexts[0]) != question_map(contexts[2]) or question_map(contexts[1]) != question_map(contexts[3]):
        raise ValueError("record permutation changed question labels")
    return contexts
