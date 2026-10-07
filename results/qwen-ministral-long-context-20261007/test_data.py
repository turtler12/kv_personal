"""CPU-only tests for the synthetic long-context dataset generator."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


_MODULE_PATH = Path(__file__).with_name("data.py")
_SPEC = importlib.util.spec_from_file_location("qwen_ministral_long_context_data", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_DATA = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_DATA)
generate_case = _DATA.generate_case


class WordTokenizer:
    """Small deterministic tokenizer adequate for budget/invariant tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return list(range(len(text.replace("\n", " \n ").split())))


@pytest.mark.parametrize("task", ["lookup", "composition", "prose"])
def test_case_is_deterministic_and_budget_bounded(task: str) -> None:
    tokenizer = WordTokenizer()
    first = generate_case("dev", 7, 2048, tokenizer, task=task, reserve=80)
    second = generate_case("dev", 7, 2048, tokenizer, task=task, reserve=80)

    assert first == second
    assert first["target_prefix_tokens"] + first["target_suffix_tokens"] + 80 <= 2048
    assert len(tokenizer.encode(first["prefix"])) == first["target_prefix_tokens"]
    assert len(tokenizer.encode(first["suffix"])) == first["target_suffix_tokens"]
    assert first["metadata"]["distractor_count"] >= 10
    assert len(first["fact_positions"]) == first["metadata"]["target_fact_count"]


def test_train_dev_final_and_length_namespaces_are_disjoint() -> None:
    tokenizer = WordTokenizer()
    cases = [
        generate_case(split, 3, budget, tokenizer)
        for split in ("train", "dev", "final")
        for budget in (2048, 16384, 32768)
    ]
    ids = {case["id"] for case in cases}
    identities = {tuple(case["metadata"]["identity_keys"]) for case in cases}

    assert len(ids) == len(cases)
    assert len(identities) == len(cases)


@pytest.mark.parametrize("budget", [2048, 16384, 32768, 65536])
def test_supported_scale_has_many_realistic_distractors(budget: int) -> None:
    tokenizer = WordTokenizer()
    case = generate_case("final", 11, budget, tokenizer, task="prose")

    assert case["target_prefix_tokens"] + case["target_suffix_tokens"] + 64 <= budget
    assert case["metadata"]["distractor_count"] >= max(10, budget // 256)
    assert "background material" not in case["prefix"]
    assert case["target_prefix_tokens"] >= int((budget - 64) * 0.90)


@pytest.mark.parametrize(
    ("task", "schema_marker"),
    [
        ("lookup", "the exact retrieval value is"),
        ("composition", "Code ledger"),
        ("prose", "A regional history notes that Project"),
    ],
)
def test_many_distractors_share_the_target_record_format(
    task: str, schema_marker: str
) -> None:
    case = generate_case("dev", 5, 2048, WordTokenizer(), task=task)

    target_count = case["metadata"]["target_fact_count"]
    assert case["prefix"].count(schema_marker) >= target_count + 8
    assert "background material" not in case["prefix"]


@pytest.mark.parametrize("index", range(4))
def test_composition_target_facts_are_widely_separated(index: int) -> None:
    case = generate_case("final", index, 16384, WordTokenizer(), task="composition")
    first, second = case["fact_positions"]
    token_distance = abs(first["token_start"] - second["token_start"])
    record_distance = abs(first["record_index"] - second["record_index"])

    first_stratum, second_stratum = case["metadata"]["placement_strata"]
    assert second_stratum == (first_stratum + 2) % 4
    assert token_distance > case["target_prefix_tokens"] * 0.40
    assert record_distance > case["metadata"]["record_count"] * 0.40


@pytest.mark.parametrize("task", ["lookup", "composition", "prose"])
def test_counterfactual_changes_only_queried_fact_values(task: str) -> None:
    case = generate_case("train", 2, 2048, WordTokenizer(), task=task)

    assert case["prefix"] != case["wrong_prefix"]
    assert case["answer"] != case["wrong_answer"]
    answer_parts = case["answer"].split("-") if task == "composition" else [case["answer"]]
    wrong_parts = (
        case["wrong_answer"].split("-") if task == "composition" else [case["wrong_answer"]]
    )
    assert all(part in case["prefix"] for part in answer_parts)
    assert all(part in case["wrong_prefix"] for part in wrong_parts)
    assert all(part not in case["wrong_prefix"] for part in answer_parts)
    assert all(part not in case["prefix"] for part in wrong_parts)
    for identity in case["metadata"]["identity_keys"]:
        assert identity in case["prefix"]
        assert identity in case["wrong_prefix"]


@pytest.mark.parametrize("task", ["lookup", "composition", "prose"])
def test_suffix_does_not_reveal_answer(task: str) -> None:
    case = generate_case("final", 4, 2048, WordTokenizer(), task=task)
    assert case["answer"] not in case["suffix"]
    assert case["wrong_answer"] not in case["suffix"]


@pytest.mark.parametrize("split", ["train", "dev", "final"])
def test_prose_suffix_requires_exact_city_in_year_without_leaking_facts(split: str) -> None:
    case = generate_case(split, 4, 2048, WordTokenizer(), task="prose")
    city, year = case["answer"].rsplit(" in ", 1)
    wrong_city, wrong_year = case["wrong_answer"].rsplit(" in ", 1)

    assert "<city> in <year>" in case["suffix"]
    assert "Do not add punctuation or other words" in case["suffix"]
    assert city not in case["suffix"]
    assert year not in case["suffix"]
    assert wrong_city not in case["suffix"]
    assert wrong_year not in case["suffix"]


def test_target_placement_cycles_across_four_context_strata() -> None:
    tokenizer = WordTokenizer()
    ratios = []
    for index in range(4):
        case = generate_case("dev", index, 16384, tokenizer)
        token_start = case["fact_positions"][0]["token_start"]
        ratios.append(token_start / case["target_prefix_tokens"])

    assert ratios[0] < 0.15
    assert 0.20 < ratios[1] < 0.40
    assert 0.60 < ratios[2] < 0.80
    assert ratios[3] > 0.85


def test_rejects_invalid_or_too_small_requests() -> None:
    tokenizer = WordTokenizer()
    with pytest.raises(ValueError, match="split"):
        generate_case("test", 0, 2048, tokenizer)
    with pytest.raises(ValueError, match="task"):
        generate_case("dev", 0, 2048, tokenizer, task="math")
    with pytest.raises(ValueError, match="cannot fit"):
        generate_case("dev", 0, 4, tokenizer)


def test_joint_budget_fit_removes_whole_distractors_for_longer_counterfactual() -> None:
    baseline = generate_case(
        "train", 183, 8192, WordTokenizer(), task="lookup", seed=20261007, reserve=160
    )

    class AdversarialTokenizer(WordTokenizer):
        def __init__(self, expensive_value: str) -> None:
            self.expensive_value = expensive_value

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            values = super().encode(text, add_special_tokens=add_special_tokens)
            surcharge = 200 if self.expensive_value in text else 0
            return list(range(len(values) + surcharge))

    tokenizer = AdversarialTokenizer(baseline["wrong_answer"])
    case = generate_case(
        "train", 183, 8192, tokenizer, task="lookup", seed=20261007, reserve=160
    )

    available = 8192 - case["target_suffix_tokens"] - 160
    assert case["target_prefix_tokens"] <= available
    assert case["metadata"]["wrong_prefix_tokens"] <= available
    assert case["target_prefix_tokens"] + case["target_suffix_tokens"] + 160 <= 8192
    assert case["metadata"]["wrong_prefix_tokens"] + case["target_suffix_tokens"] + 160 <= 8192
    assert len(tokenizer.encode(case["prefix"])) == case["target_prefix_tokens"]
    assert len(tokenizer.encode(case["wrong_prefix"])) == case["metadata"]["wrong_prefix_tokens"]
    assert case["metadata"]["distractor_count"] < baseline["metadata"]["distractor_count"]
    assert case["metadata"]["identity_keys"] == baseline["metadata"]["identity_keys"]
    assert case["answer"] == baseline["answer"]
    assert case["wrong_answer"] == baseline["wrong_answer"]
    original_record = case["prefix"][: case["prefix"].index(case["answer"])].count("Registry entry")
    wrong_record = case["wrong_prefix"][: case["wrong_prefix"].index(case["wrong_answer"])].count("Registry entry")
    assert original_record == wrong_record


def test_joint_budget_fit_rejects_when_required_target_itself_cannot_fit() -> None:
    class ImpossibleTargetTokenizer(WordTokenizer):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if "Registry entry" in text:
                return list(range(1_000))
            return super().encode(text, add_special_tokens=add_special_tokens)

    with pytest.raises(ValueError, match="budget cannot fit the required target facts"):
        generate_case(
            "dev", 0, 128, ImpossibleTargetTokenizer(), task="lookup", reserve=16
        )
