"""Immutable synthetic recall splits for larger cross-family experiments."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection
from typing import Any

from .cross_family_prefill import make_cases
from .cross_family_training import enumerate_training_questions

FACT = re.compile(r"The (\w+) box is (\w+)\.")
FILLER = " Neutral archive filler sentence without relevant facts."
SYSTEM_PROMPT = ("Use the supplied box records. Answer with exactly one lowercase color word. "
                 "Do not add punctuation or explanation.")


def identity(prefix: str) -> str:
    facts = sorted(FACT.findall(prefix))
    if len(facts) != 8 or len({name for name, _ in facts}) != 8:
        raise ValueError("expected eight distinct factual records")
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


def token_hash(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def add_filler(prefix: str, count: int, placement: int) -> str:
    facts = list(FACT.finditer(prefix))
    if len(facts) != 8:
        raise ValueError("expected eight facts")
    at = (facts[0].start(), facts[-1].end(), facts[3].end())[placement]
    return prefix[:at] + FILLER * count + ("\n" if count else "") + prefix[at:]


def expand_questions(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expanded = []
    for case in cases:
        wrong_facts = dict(FACT.findall(case["wrong_prefix"]))
        for i, question in enumerate(enumerate_training_questions(case)):
            match = re.search(r"What color is the (\w+) box\?", question["suffix"])
            if match is None:
                raise ValueError("training question does not contain a box name")
            name = match.group(1)
            expanded.append({**question, "id": f"{case['id']}-q{i}",
                             "wrong_answer": wrong_facts[name]})
    return expanded


def generate_splits(source_tokenizer: Any, target_tokenizer: Any, *, seed: int,
                    train_count: int = 64, dev_count: int = 16, test_count: int = 192,
                    buckets: tuple[int, ...] = (128, 256, 512, 1024),
                    warmup_count: int = 4,
                    excluded_identities: Collection[str] = ()) -> dict[str, list[dict[str, Any]]]:
    """Reject only predetermined geometry/identity failures, never model outcomes."""
    if any(not isinstance(value, str) or not value for value in excluded_identities):
        raise ValueError("excluded identities must be non-empty strings")
    reserved = set(excluded_identities)
    result = {}
    counts = {"train": train_count, "dev": dev_count, "test": test_count,
              "warmup": warmup_count}
    for split_index, (split, count) in enumerate(counts.items()):
        rows = []
        accepted, attempts = 0, 0
        while accepted < count:
            attempts += 1
            if attempts > count * 100 + 100:
                raise ValueError(f"cannot satisfy token geometry for {split}")
            candidate_seed = seed + split_index * 1_000_000 + attempts
            base = make_cases(target_tokenizer, candidate_seed, 1, 8,
                              stable_history=True, system_prompt=SYSTEM_PROMPT)[0]
            ids = {identity(base["prefix"]), identity(base["wrong_prefix"])}
            if len(ids) != 2 or ids & reserved:
                continue
            placement = accepted % 3
            variants = []
            valid = True
            for bucket in buckets:
                lo, hi = 0, bucket
                while lo < hi:
                    mid = (lo + hi) // 2
                    n = len(target_tokenizer.encode(add_filler(base["prefix"], mid, placement), add_special_tokens=False))
                    if n < bucket:
                        lo = mid + 1
                    else:
                        hi = mid
                prefix = add_filler(base["prefix"], lo, placement)
                wrong = add_filler(base["wrong_prefix"], lo, placement)
                source_ids = source_tokenizer.encode(prefix, add_special_tokens=False)
                target_ids = target_tokenizer.encode(prefix, add_special_tokens=False)
                if not bucket <= len(target_ids) < bucket + 12 or max(len(source_ids), len(target_ids)) > 4096:
                    valid = False
                    break
                if (len(source_tokenizer.encode(wrong, add_special_tokens=False)) != len(source_ids)
                        or len(target_tokenizer.encode(wrong, add_special_tokens=False)) != len(target_ids)):
                    valid = False
                    break
                case = {**base, "id": f"{split}-{seed}-{accepted:04d}-t{bucket}",
                        "base_id": f"{split}-{seed}-{accepted:04d}", "bucket": bucket,
                        "prefix": prefix, "wrong_prefix": wrong,
                        "original_identity": identity(prefix), "wrong_identity": identity(wrong),
                        "source_tokens": len(source_ids), "target_prefix_tokens": len(target_ids),
                        "source_token_hash": token_hash(source_ids), "target_token_hash": token_hash(target_ids),
                        "filler_count": lo, "filler_placement": placement}
                for q in expand_questions([case]):
                    suffix_ids = target_tokenizer.encode(q["suffix"], add_special_tokens=False)
                    answer_ids = target_tokenizer.encode(q["answer"], add_special_tokens=False)
                    if (target_ids + suffix_ids != target_tokenizer.encode(prefix + q["suffix"], add_special_tokens=False)
                            or suffix_ids + answer_ids != target_tokenizer.encode(q["suffix"] + q["answer"], add_special_tokens=False)):
                        valid = False
                        break
                if not valid:
                    break
                variants.append(case)
            if not valid:
                continue
            rows.extend(variants)
            reserved.update(ids)
            accepted += 1
        result[split] = rows
    validate_splits(result)
    return result


def validate_splits(splits: dict[str, list[dict[str, Any]]]) -> None:
    owners: dict[str, str] = {}
    for split, cases in splits.items():
        if len({case["id"] for case in cases}) != len(cases):
            raise ValueError("duplicate case ids")
        for case in cases:
            for field in ("prefix", "wrong_prefix"):
                fingerprint = identity(case[field])
                if fingerprint in owners and owners[fingerprint] != split:
                    raise ValueError("factual identities leak across splits")
                owners[fingerprint] = split
