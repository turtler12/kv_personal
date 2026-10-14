"""CPU-only contract tests; production pure functions are extracted without model imports."""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import random
import re
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRODUCTION = REPO / "research/router/research/real_kv_transfer"
LEGACY = HERE.parent / "cross-family-scale72-20261003"
spec = importlib.util.spec_from_file_location("long_context_prepare_cases_tested", HERE / "prepare_cases.py")
assert spec is not None and spec.loader is not None
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class Tokenizer:
    """Lexical tokens, explicit separators, and a deliberately longer last name."""
    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        pieces = re.findall(r"[A-Za-z0-9_]+|[^A-Za-z0-9_]", text)
        result = []
        for piece in pieces:
            count = 3 if piece == "willow" else 1
            result.extend(2 + int(hashlib.sha256(f"{piece}:{part}".encode()).hexdigest()[:10], 16)
                          for part in range(count))
        return result

    def apply_chat_template(self, messages: list[dict[str, str]], *, tokenize: bool,
                            add_generation_prompt: bool, enable_thinking: bool) -> str:
        assert tokenize is False and enable_thinking is False
        result = "".join(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
                         for message in messages)
        return result + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def base_fixture() -> dict[str, Any]:
    names = ("cedar", "maple", "pine", "oak", "elm", "birch", "ash", "willow")
    colors = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
    wrong = (colors[1], colors[0], *colors[2:])
    def prefix(values: tuple[str, ...]) -> str:
        return "Box records:\n" + "\n".join(f"The {name} box is {color}." for name, color in zip(names, values, strict=True)) + "\n"
    return {"id": "fixed-base", "base_id": "fixed-base", "records": 8,
            "prefix": prefix(colors), "wrong_prefix": prefix(wrong),
            "suffix": "<|im_start|>user\nWhat color is the cedar box?\n<|im_start|>assistant\n",
            "empty": "System\nWhat color is the cedar box?\nassistant\n",
            "answer": "red", "wrong_answer": "blue"}


def small_extend(base: dict[str, Any] | None = None, *, budget: int = 512, placement: int = 0,
                 source: Any = None, target: Any = None, source_capacity: int = 2048,
                 target_capacity: int = 1024) -> list[dict[str, Any]]:
    return prepare._extend_training_base(
        base_fixture() if base is None else base, budget, placement,
        Tokenizer() if source is None else source, Tokenizer() if target is None else target,
        source_capacity=source_capacity, target_capacity=target_capacity)


def source_functions(path: Path, names: set[str], namespace: dict[str, Any]) -> dict[str, Any]:
    """Compile only requested pure definitions, never import the model module."""
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == names
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    code = ast.fix_missing_locations(ast.Module(body=[future, *selected], type_ignores=[]))
    exec(compile(code, str(path), "exec"), namespace)
    return namespace


def original_make_cases() -> Any:
    path = PRODUCTION / "cross_family_prefill.py"
    constants: dict[str, Any] = {"random": random}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"COLORS", "NAMES"}:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
    return source_functions(path, {"make_cases"}, constants)["make_cases"]


@pytest.mark.parametrize("placement", [0, 1, 2])
def test_four_context_product_questions_identity_and_maximal_padding(placement: int) -> None:
    base = base_fixture()
    before = copy.deepcopy(base)
    contexts = small_extend(base, placement=placement)
    assert base == before
    assert [case["context_name"] for case in contexts] == list(prepare.CONTEXT_ORDER)
    assert len({case["id"] for case in contexts}) == 4
    assert len({case["source_tokens"] for case in contexts}) == 1
    assert len({case["target_prefix_tokens"] for case in contexts}) == 1
    pair = prepare.identity(base["prefix"]), prepare.identity(base["wrong_prefix"])
    for index, case in enumerate(contexts):
        assert (case["original_identity"], case["wrong_identity"]) == (pair if index % 2 == 0 else pair[::-1])
        assert case["wrong_target_prefix_tokens"] == case["target_prefix_tokens"]
        assert case["wrong_source_tokens"] == case["source_tokens"]
        assert len(case["questions"]) == 8
        assert case["supervised_tokens_per_context"] == 16
        assert all(question["target_total_tokens"] <= 512 for question in case["questions"])
        assert 0 <= case["unused_budget_tokens"] < case["next_padding_unit_tokens"]
        # The original selected question is short; the last question sets the cap.
        by_name = {question["record_name"]: question for question in case["questions"]}
        assert by_name["willow"]["suffix_tokens"] == by_name["cedar"]["suffix_tokens"] + 2
        assert case["max_question_suffix_tokens"] == by_name["willow"]["suffix_tokens"]
        assert sum(q["answer"] != q["wrong_answer"] for q in case["questions"]) == 2
        assert all(prepare.QUESTION.findall(q["empty"]) == [q["record_name"]] for q in case["questions"])
    def mapping(case: dict[str, Any]) -> dict[str, tuple[str, str, str]]:
        return {q["record_name"]: (q["suffix"], q["answer"], q["wrong_answer"]) for q in case["questions"]}
    assert mapping(contexts[0]) == mapping(contexts[2])
    assert mapping(contexts[1]) == mapping(contexts[3])
    assert contexts[2]["prefix"] != contexts[0]["prefix"]
    contexts[0]["questions"][0]["answer"] = "mutated"
    assert all(q["answer"] != "mutated" for q in contexts[2]["questions"])


@pytest.mark.parametrize("budget", prepare.BUDGETS)
def test_all_public_budgets_reserve_all_questions_and_eight_decode_tokens(budget: int) -> None:
    # Only this small parameterized test uses the actual long budgets.
    contexts = prepare.extend_training_base(base_fixture(), budget, 2, Tokenizer(), Tokenizer())
    for case in contexts:
        assert case["total_token_budget"] == budget
        assert case["max_new_tokens"] == 8
        assert case["source_tokens"] <= 131072
        assert case["target_prefix_tokens"] + case["max_question_suffix_tokens"] + 8 <= budget <= 65536


def test_matched_base_across_lengths_keeps_identity_permutation_labels_and_placement() -> None:
    short, long = small_extend(budget=512, placement=1), small_extend(budget=1024, placement=1)
    for left, right in zip(short, long, strict=True):
        for field in ("base_id", "original_identity", "wrong_identity", "permutation", "permutation_draws",
                      "permutation_sha256", "filler_placement", "augmentation_seed"):
            assert left[field] == right[field]
        assert left["target_prefix_tokens"] < right["target_prefix_tokens"]
        assert [(q["record_name"], q["suffix"], q["answer"], q["wrong_answer"]) for q in left["questions"]] == [
            (q["record_name"], q["suffix"], q["answer"], q["wrong_answer"]) for q in right["questions"]]


def test_frozen_identity_filler_and_permutation_functions_match() -> None:
    original = source_functions(PRODUCTION / "cross_family_scale_data.py", {"identity", "token_hash", "add_filler"},
                                {"hashlib": hashlib, "json": json, "FACT": prepare.FACT, "FILLER": prepare.FILLER})
    record_order = source_functions(LEGACY / "record_order_objective_v1.py",
                                    {"valid_permutation", "deterministic_permutation_record", "non_fact_segments", "permute_case"},
                                    {"hashlib": hashlib, "random": random, "re": re, "copy": copy,
                                     "FACT": prepare.FACT, "RECORDS": 8, "AUGMENTATION_SEED": 202610052,
                                     "MAXIMUM_DRAWS": 100000})
    base = base_fixture()
    assert prepare.identity(base["prefix"]) == original["identity"](base["prefix"])
    assert prepare.token_hash([2, 3, 7]) == original["token_hash"]([2, 3, 7])
    for count in (0, 1, 17):
        for placement in (0, 1, 2):
            assert prepare.add_filler(base["prefix"], count, placement) == original["add_filler"](base["prefix"], count, placement)
    state = random.getstate()
    for index in range(128):
        fingerprint = hashlib.sha256(str(index).encode()).hexdigest()
        actual = prepare.deterministic_permutation_record(fingerprint)
        assert actual == record_order["deterministic_permutation_record"](fingerprint)
        assert prepare.valid_permutation(actual[0])
    assert random.getstate() == state
    permutation, _ = prepare.deterministic_permutation_record(prepare.identity(base["prefix"]))
    assert prepare.permute_case(base, permutation) == record_order["permute_case"](base, permutation)


def test_question_labels_match_original_enumeration_and_teacher_forcing() -> None:
    import torch
    functions = source_functions(PRODUCTION / "cross_family_training.py",
                                  {"enumerate_training_questions", "pack_teacher_forcing"},
                                  {"_FACT_PATTERN": prepare.FACT, "_QUESTION_PATTERN": prepare.QUESTION,
                                   "torch": torch})
    tokenizer = Tokenizer()
    for case in small_extend():
        expected = functions["enumerate_training_questions"](case)
        assert [(q["suffix"], q["answer"]) for q in case["questions"]] == [(q["suffix"], q["answer"]) for q in expected]
        for question in case["questions"]:
            for answer_key in ("answer", "wrong_answer"):
                batch = functions["pack_teacher_forcing"](tokenizer, [{**question, "answer": question[answer_key]}], "cpu", 1)
                suffix = tokenizer.encode(question["suffix"])
                answer = tokenizer.encode(question[answer_key])
                assert batch["input_ids"].tolist() == [suffix + answer]
                assert batch["labels"].tolist() == [[-100] * (len(suffix) - 1) + answer + [1]]
                assert batch["attention_mask"].tolist() == [[1] * (len(suffix) + 1)]


def test_original_generator_injection_and_no_global_rng_mutation() -> None:
    state = random.getstate()
    bases = prepare.generate_training_bases(original_make_cases(), Tokenizer(), seed=202610091, count=4,
                                            excluded_identities=[])
    assert random.getstate() == state
    assert len({base[key] for base in bases for key in ("original_identity", "wrong_identity")}) == 8
    assert all(len(small_extend(base)) == 4 for base in bases)


def test_fixed_generator_collision_refuses_without_retry() -> None:
    calls = []
    def generator(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append((args, kwargs))
        return [base_fixture()]
    with pytest.raises(ValueError, match="collides; no retries"):
        prepare.generate_training_bases(generator, Tokenizer(), seed=7, count=1,
                                         excluded_identities=[prepare.identity(base_fixture()["wrong_prefix"])])
    assert len(calls) == 1
    assert calls[0][1] == {"stable_history": True, "system_prompt": prepare.SYSTEM_PROMPT}


@pytest.mark.parametrize("mutation", ["duplicate_name", "stale_identity", "wrong_label", "wrong_question", "nonfact_change", "not_swap"])
def test_malformed_facts_or_labels_refuse(mutation: str) -> None:
    base = base_fixture()
    if mutation == "duplicate_name":
        base["prefix"] = base["prefix"].replace("The maple", "The cedar")
    elif mutation == "stale_identity":
        base["original_identity"] = "0" * 64
    elif mutation == "wrong_label":
        base["answer"] = "blue"
    elif mutation == "wrong_question":
        base["empty"] = base["empty"].replace("cedar", "maple")
    elif mutation == "nonfact_change":
        base["wrong_prefix"] += "extra"
    else:
        base["wrong_prefix"] = base["wrong_prefix"].replace("The pine box is green.", "The pine box is red.")
    with pytest.raises(ValueError):
        small_extend(base)


@pytest.mark.parametrize("budget", [True, 0, 1024, 65537, 131072])
def test_public_budget_restriction(budget: Any) -> None:
    with pytest.raises(ValueError, match="budget"):
        prepare.extend_training_base(base_fixture(), budget, 0, Tokenizer(), Tokenizer())


@pytest.mark.parametrize("kwargs", [{"budget": 128}, {"source_capacity": 100}, {"target_capacity": 511},
                                   {"placement": -1}, {"placement": True}])
def test_capacity_placement_and_longest_suffix_fail_closed(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        small_extend(**kwargs)


@pytest.mark.parametrize("kind", ["source_boundary", "target_boundary", "wrong_answer_boundary", "color_collision", "multitoken_color", "eos_color", "source_order_length", "target_order_length"])
def test_tokenizer_boundary_collision_and_permutation_geometry_refuse(kind: str) -> None:
    class BrokenTokenizer(Tokenizer):
        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            ids = super().encode(text, add_special_tokens=add_special_tokens)
            if kind in ("source_boundary", "target_boundary") and "Box records:" in text and "What color" in text:
                return ids + [17]
            if kind == "wrong_answer_boundary" and "What color is the cedar" in text and text.endswith("blue"):
                return ids + [17]
            if kind == "color_collision" and text == "blue":
                return super().encode("red")
            if kind == "multitoken_color" and text == "red":
                return ids + [17]
            if kind == "eos_color" and text == "red":
                return [1]
            if kind.endswith("order_length") and "Box records:" in text and prepare.FACT.findall(text)[0][0] != "cedar":
                return ids + [17]
            return ids
    kwargs: dict[str, Any] = {"source" if kind.startswith("source") else "target": BrokenTokenizer()}
    with pytest.raises(ValueError):
        small_extend(**kwargs)


def test_geometry_failure_does_not_resample_permutation(monkeypatch: pytest.MonkeyPatch) -> None:
    original = prepare.deterministic_permutation_record
    calls = []
    def counted(fingerprint: str) -> tuple[tuple[int, ...], int]:
        calls.append(fingerprint)
        return original(fingerprint)
    monkeypatch.setattr(prepare, "deterministic_permutation_record", counted)
    with pytest.raises(ValueError, match="capacity"):
        small_extend(source_capacity=100)
    assert calls == [prepare.identity(base_fixture()["prefix"])]


def test_invalid_permutation_and_fixed_draw_bound_refuse(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="permutation"):
        prepare.permute_case(base_fixture(), list(range(8)))
    monkeypatch.setattr(prepare, "MAXIMUM_DRAWS", 0)
    with pytest.raises(RuntimeError, match="draw bound"):
        prepare.deterministic_permutation_record(prepare.identity(base_fixture()["prefix"]))
