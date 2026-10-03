from __future__ import annotations

import ast
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("prepare.py")
SPEC = importlib.util.spec_from_file_location("curriculum_prepare", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
PREPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREPARE)


class WordChatTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [sum(map(ord, word)) for word in text.split()]

    def apply_chat_template(
        self, messages: list[dict[str, str]], *, tokenize: bool,
        add_generation_prompt: bool, enable_thinking: bool,
    ) -> str:
        del tokenize, enable_thinking
        text = "".join(f"<{item['role']}> {item['content']} </{item['role']}>\n" for item in messages)
        return text + ("<assistant> " if add_generation_prompt else "")


@pytest.fixture(scope="module")
def generated() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tokenizer = WordChatTokenizer()
    helper = PREPARE.load_frozen_helper()
    return PREPARE.prepare_cases(tokenizer, tokenizer, helper=helper)


def test_generation_is_deterministic_balanced_and_group_disjoint(generated):
    train, dev = generated
    tokenizer = WordChatTokenizer()
    helper = PREPARE.load_frozen_helper()
    repeated = PREPARE.prepare_cases(tokenizer, tokenizer, helper=helper)
    assert (train, dev) == repeated
    assert len(train) == 128 and len(dev) == 32
    train_groups = {case["base_facts_sha256"] for case in train}
    dev_groups = {case["base_facts_sha256"] for case in dev}
    assert len(train_groups) == 32 and len(dev_groups) == 8
    assert train_groups.isdisjoint(dev_groups)
    train_all_facts = {
        PREPARE.factual_identity([(item["name"], item["color"]) for item in case[field]])
        for case in train for field in ("facts", "wrong_facts")
    }
    dev_all_facts = {
        PREPARE.factual_identity([(item["name"], item["color"]) for item in case[field]])
        for case in dev for field in ("facts", "wrong_facts")
    }
    assert train_all_facts.isdisjoint(dev_all_facts)
    for cases, expected in ((train, 4), (dev, 1)):
        base_cases = [case for case in cases if case["bucket"] == 90]
        assert {case["query_record_index"] for case in base_cases} == set(range(8))
        assert all(sum(case["answer"] == color for case in base_cases) == expected for color in PREPARE.COLORS)
        assert all(len([case for case in cases if case["base_id"] == base]) == 4
                   for base in {case["base_id"] for case in cases})
        for target in PREPARE.TARGET_LENGTHS:
            placements = [case["placement"] for case in cases if case["bucket"] == target]
            counts = [placements.count(name) for name in PREPARE.PLACEMENTS]
            assert max(counts) - min(counts) <= 1
            assert all(abs(case["target_prefix_tokens"] - target) <= 8
                       for case in cases if case["bucket"] == target)


def test_counterfactual_swaps_facts_and_preserves_dual_token_lengths(generated):
    train, _ = generated
    tokenizer = WordChatTokenizer()
    for case in train:
        facts = [(item["name"], item["color"]) for item in case["facts"]]
        wrong = [(item["name"], item["color"]) for item in case["wrong_facts"]]
        changed = [index for index, pair in enumerate(zip(facts, wrong, strict=True)) if pair[0] != pair[1]]
        assert len(changed) == 2
        assert sorted(facts[index][1] for index in changed) == sorted(wrong[index][1] for index in changed)
        assert case["wrong_answer"] != case["answer"]
        assert len(tokenizer.encode(case["prefix"])) == len(tokenizer.encode(case["wrong_prefix"]))
        assert tokenizer.encode(case["prefix"]) + tokenizer.encode(case["suffix"]) == tokenizer.encode(case["prefix"] + case["suffix"])


def test_cases_are_consumed_by_unchanged_training_question_enumerator(generated):
    training_path = PREPARE.CROSS_FAMILY / "mps-train-v8-lower-lr" / "execution-training.py"
    source = training_path.read_text()
    tree = ast.parse(source)
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "enumerate_training_questions"
    )
    namespace: dict[str, Any] = {
        "Any": Any,
        "Mapping": __import__("collections.abc").abc.Mapping,
        "_FACT_PATTERN": re.compile(r"The (\w+) box is (\w+)\."),
        "_QUESTION_PATTERN": re.compile(r"What color is the \w+ box\?"),
    }
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, str(training_path), "exec"), namespace)
    enumerate_questions = namespace["enumerate_training_questions"]
    for case in generated[0] + generated[1]:
        questions = enumerate_questions(case)
        expected = dict(re.findall(r"The (\w+) box is (\w+)\.", case["prefix"]))
        assert len(questions) == 8
        assert {question["answer"] for question in questions} == set(expected.values())
        assert all(len(re.findall(r"What color is the \w+ box\?", question["suffix"])) == 1
                   for question in questions)


def test_exclusion_parser_uses_underlying_facts(tmp_path):
    first = {
        "prefix": "padding The cedar box is red. more The oak box is blue.",
        "suffix": "question",
    }
    second = {
        "prefix": "different padding The oak box is blue. then The cedar box is red.",
        "suffix": "other question",
        "facts": [{"name": "cedar", "color": "red"}, {"name": "oak", "color": "blue"}],
        "wrong_prefix": "The oak box is red. The cedar box is blue.",
        "target_prefix": "The maple box is green. The elm box is white.",
    }
    path = tmp_path / "prior-cases.json"
    path.write_text(json.dumps({"cases": [first, second]}))
    identities = PREPARE.exclusion_identities([path])
    assert identities == {
        PREPARE.factual_identity([("cedar", "red"), ("oak", "blue")]),
        PREPARE.factual_identity([("cedar", "blue"), ("oak", "red")]),
        PREPARE.factual_identity([("elm", "white"), ("maple", "green")]),
    }


def test_exclusion_parser_fails_closed_for_missing_or_invalid_inventory(tmp_path):
    with pytest.raises(FileNotFoundError):
        PREPARE.exclusion_identities([tmp_path / "missing.json"])
    invalid = tmp_path / "invalid.json"
    invalid.write_text("not JSON")
    with pytest.raises(json.JSONDecodeError):
        PREPARE.exclusion_identities([invalid])


def test_exclusion_inventory_binds_exact_input_bytes(tmp_path):
    path = tmp_path / "prior-cases.json"
    path.write_text(json.dumps([{"prefix": "The cedar box is red."}]))
    first_identities, first_inventory = PREPARE.read_exclusion_inputs([path])
    path.write_text(json.dumps([{"prefix": "The cedar box is blue."}]))
    second_identities, second_inventory = PREPARE.read_exclusion_inputs([path])
    assert first_identities != second_identities
    assert first_inventory[0]["sha256"] != second_inventory[0]["sha256"]
    assert first_inventory[0]["bytes"] == len(json.dumps([{"prefix": "The cedar box is red."}]).encode())
    assert second_inventory[0]["bytes"] == len(path.read_bytes())
    assert first_inventory[0]["path"] == str(path)


def test_write_json_is_exclusive_and_preserves_existing_content(tmp_path):
    destination = tmp_path / "train-cases.json"
    PREPARE.write_json(destination, [{"id": "first"}])
    original = destination.read_bytes()
    with pytest.raises(FileExistsError):
        PREPARE.write_json(destination, [{"id": "replacement"}])
    assert destination.read_bytes() == original


def test_main_refuses_any_existing_destination_before_generation(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text("existing")
    monkeypatch.setattr(PREPARE, "parse_args", lambda: SimpleNamespace(output=tmp_path))
    with pytest.raises(FileExistsError, match="manifest.json"):
        PREPARE.main()


def test_publication_serializes_all_artifacts_before_first_write(tmp_path):
    destinations = [tmp_path / name for name in ("train.json", "dev.json", "manifest.json")]
    with pytest.raises(TypeError):
        PREPARE.publish_json(destinations, [[], [], {"invalid": {"set"}}])
    assert not any(path.exists() for path in destinations)


def test_real_local_tokenizers_if_available():
    config_path = PREPARE.CROSS_FAMILY / "mps-train-v8-lower-lr" / "config.json"
    config = json.loads(config_path.read_text())
    source_path, target_path = Path(config["source"]), Path(config["target"])
    if not source_path.exists() or not target_path.exists():
        pytest.skip("frozen local tokenizer snapshots are unavailable")
    transformers = pytest.importorskip("transformers")
    source = transformers.AutoTokenizer.from_pretrained(str(source_path), local_files_only=True)
    target = transformers.AutoTokenizer.from_pretrained(str(target_path), local_files_only=True)
    helper = PREPARE.load_frozen_helper()
    base = PREPARE.make_base(__import__("random").Random(20261001), 0, "train", 20261001)
    cases = PREPARE.render_base(base, "train", helper, source, target)
    assert len(cases) == 4
    assert max(case["source_prefix_tokens"] for case in cases) <= 2048
