from __future__ import annotations

import copy
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("prepare_data.py")
SPEC = importlib.util.spec_from_file_location("diversity_prepare_data", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
DATA = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = DATA
SPEC.loader.exec_module(DATA)


class WordChatTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [sum(map(ord, word)) for word in text.split()]

    def apply_chat_template(
        self, messages: list[dict[str, str]], *, tokenize: bool,
        add_generation_prompt: bool, enable_thinking: bool,
    ) -> str:
        del tokenize, enable_thinking
        text = "".join(
            f"<{item['role']}> {item['content']} </{item['role']}>\n"
            for item in messages
        )
        return text + ("<assistant> " if add_generation_prompt else "")


@pytest.fixture(scope="module")
def generated() -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    tokenizer = WordChatTokenizer()
    return DATA.prepare_dataset(
        tokenizer,
        tokenizer,
        helper=DATA.PREPARE.load_frozen_helper(),
        enumerate_questions=DATA.load_enumerator(),
    )


def identity(case: dict[str, Any], field: str) -> str:
    return DATA.PREPARE.factual_identity(
        [(item["name"], item["color"]) for item in case[field]]
    )


def test_generation_is_deterministic_balanced_and_group_disjoint(generated):
    train, dev_documents, dev_questions = generated
    tokenizer = WordChatTokenizer()
    repeated = DATA.prepare_dataset(
        tokenizer,
        tokenizer,
        helper=DATA.PREPARE.load_frozen_helper(),
        enumerate_questions=DATA.load_enumerator(),
    )
    assert repeated == generated
    assert (len(train), len(dev_documents), len(dev_questions)) == (256, 128, 1024)
    assert len({case["base_id"] for case in train}) == 64
    assert len({case["base_id"] for case in dev_documents}) == 32

    owners: dict[str, str] = {}
    for case in train + dev_questions:
        for field in ("facts", "wrong_facts"):
            value = identity(case, field)
            assert owners.setdefault(value, case["base_id"]) == case["base_id"]

    train_base = [case for case in train if case["bucket"] == 90]
    assert Counter(
        (case["query_record_index"], case["answer"]) for case in train_base
    ) == Counter({(query, color): 1 for query in range(8) for color in DATA.COLORS})
    dev_base = [case for case in dev_documents if case["bucket"] == 90]
    assert Counter(case["query_record_index"] for case in dev_base) == Counter(
        {index: 4 for index in range(8)}
    )
    assert Counter(case["answer"] for case in dev_base) == Counter(
        {color: 4 for color in DATA.COLORS}
    )
    for documents, expected in ((train, 64), (dev_documents, 32)):
        facts = Counter(
            fact["color"] for case in documents if case["bucket"] == 90
            for fact in case["facts"]
        )
        assert facts == Counter({color: expected for color in DATA.COLORS})
        for bucket in DATA.TARGET_LENGTHS:
            counts = Counter(
                case["placement"] for case in documents if case["bucket"] == bucket
            )
            assert max(counts.values()) - min(counts.values()) <= 1
    for bucket in DATA.TARGET_LENGTHS:
        rows = [case for case in dev_questions if case["bucket"] == bucket]
        assert Counter(case["query_record_index"] for case in rows) == Counter(
            {index: 32 for index in range(8)}
        )
        assert Counter(case["answer"] for case in rows) == Counter(
            {color: 32 for color in DATA.COLORS}
        )


def test_counterfactuals_geometry_enumerator_and_tensor_byte_bound(generated):
    train, dev_documents, dev_questions = generated
    tokenizer = WordChatTokenizer()
    enumerator = DATA.load_enumerator()
    assert all(len(enumerator(case)) == 8 for case in train)
    assert Counter(case["evaluation_base_id"] for case in dev_questions) == Counter(
        {case["id"]: 8 for case in dev_documents}
    )
    for case in train + dev_questions:
        facts = case["facts"]
        wrong = case["wrong_facts"]
        changed = [
            index for index, pair in enumerate(zip(facts, wrong, strict=True))
            if pair[0] != pair[1]
        ]
        assert len(changed) == 2 and case["query_record_index"] in changed
        assert case["answer"] != case["wrong_answer"]
        assert len(tokenizer.encode(case["prefix"])) == len(
            tokenizer.encode(case["wrong_prefix"])
        )
        assert tokenizer.encode(case["prefix"]) + tokenizer.encode(case["suffix"]) == tokenizer.encode(
            case["prefix"] + case["suffix"]
        )
    for case in train:
        assert case["capture_tensor_payload_bytes"] == (
            case["target_prefix_tokens"] * 169_984
        )
        assert DATA.capture_tensor_payload_bytes(case) == case["capture_tensor_payload_bytes"]


def make_manifest(tmp_path: Path, generated):
    train, dev_documents, dev_questions = generated
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "tokenizer.json").write_text("source tokenizer")
    (target / "tokenizer.json").write_text("target tokenizer")
    audit = tmp_path / "completion-audit.json"
    audit.write_text(json.dumps({"complete": True}))
    return DATA.build_manifest(
        train,
        dev_documents,
        dev_questions,
        source_path=source,
        target_path=target,
        helper_path=DATA.PREPARE.DEFAULT_HELPER,
        enumerator_path=DATA.FROZEN_ENUMERATOR,
        exclusion_inventory=[],
        excluded=set(),
        heldout_completion_audit=audit,
    )


def test_manifest_validation_detects_leakage_metadata_and_group_drift(
    tmp_path, generated
):
    train, dev_documents, dev_questions = generated
    manifest = make_manifest(tmp_path, generated)
    tokenizer = WordChatTokenizer()
    DATA.validate_data(
        train,
        dev_documents,
        dev_questions,
        manifest,
        excluded_identities=set(),
        source_tokenizer=tokenizer,
        target_tokenizer=tokenizer,
    )

    leaked = identity(train[0], "facts")
    with pytest.raises(ValueError, match="overlaps exclusions"):
        DATA.validate_data(
            train, dev_documents, dev_questions, manifest,
            excluded_identities={leaked},
        )

    changed = copy.deepcopy(dev_documents)
    changed[4]["facts"] = copy.deepcopy(changed[0]["facts"])
    with pytest.raises(ValueError, match="identity|base facts"):
        DATA.validate_data(
            train, changed, dev_questions, manifest, excluded_identities=set()
        )

    bad_manifest = copy.deepcopy(manifest)
    bad_manifest["capture_tensor_storage"]["tensor_payload_bytes_total"] += 1
    with pytest.raises(ValueError, match="storage bound"):
        DATA.validate_data(
            train, dev_documents, dev_questions, bad_manifest,
            excluded_identities=set(),
        )


def test_exclusions_include_current_heldout_v2_and_bind_exact_bytes(tmp_path):
    paths = DATA.exclusion_paths()
    expected = (
        DATA.CURRICULUM / "heldout-v1/data-v2/heldout-cases.json"
    ).resolve()
    assert expected in paths
    identities, inventory = DATA.read_exclusions([expected])
    assert identities
    assert inventory == [{
        "path": str(expected),
        "sha256": DATA.PREPARE.file_sha(expected),
        "bytes": expected.stat().st_size,
    }]

    artifact = tmp_path / "cases.json"
    artifact.write_text(json.dumps({"prefix": "The cedar box is red."}))
    first_identities, first_inventory = DATA.read_exclusions([artifact])
    artifact.write_text(json.dumps({"prefix": "The cedar box is tan."}))
    second_identities, second_inventory = DATA.read_exclusions([artifact])
    assert first_identities != second_identities
    assert first_inventory != second_inventory


def test_publication_is_exclusive_and_serializes_before_first_write(tmp_path, generated):
    manifest = make_manifest(tmp_path, generated)
    output = tmp_path / "data"
    output.mkdir()
    DATA.publish_dataset(output, *generated, manifest)
    assert sorted(path.name for path in output.iterdir()) == [
        "dev-cases.json", "dev-documents.json", "manifest.json", "train-cases.json"
    ]
    original = (output / "train-cases.json").read_bytes()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        DATA.publish_dataset(output, *generated, manifest)
    assert (output / "train-cases.json").read_bytes() == original

    empty = tmp_path / "empty"
    empty.mkdir()
    unserializable = dict(manifest)
    unserializable["bad"] = object()
    with pytest.raises(TypeError):
        DATA.publish_dataset(empty, *generated, unserializable)
    assert list(empty.iterdir()) == []
