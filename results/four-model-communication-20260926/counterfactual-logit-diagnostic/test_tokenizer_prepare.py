from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).with_name("tokenizer_prepare.py")
SPEC = importlib.util.spec_from_file_location("counterfactual_tokenizer_prepare", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_canonical_sha256_is_order_independent() -> None:
    left = {"b": [2, 1], "a": {"value": 3}}
    right = {"a": {"value": 3}, "b": [2, 1]}
    assert MODULE.canonical_sha256(left) == MODULE.canonical_sha256(right)


def test_checked_answer_content_requires_stable_boundaries() -> None:
    class StableTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert not add_special_tokens
            return [ord(char) for char in text]

    rendered = {
        "prefix": "prefix",
        "suffix": "suffix",
        "empty": "empty",
        "prefix_ids": [ord(char) for char in "prefix"],
        "suffix_ids": [ord(char) for char in "suffix"],
        "empty_ids": [ord(char) for char in "empty"],
    }
    assert MODULE.checked_answer_content_ids(
        StableTokenizer(), [rendered, rendered], rendered, "gold"
    ) == [ord(char) for char in "gold"]


def test_frozen_manifest_validates_and_detects_mutation() -> None:
    path = MODULE_PATH.with_name("tokenization-v1.json")
    if not path.exists():
        pytest.skip("frozen tokenization manifest has not been prepared")
    manifest = json.loads(path.read_text())
    MODULE.validate_manifest(manifest, verify_bindings=True)
    changed = copy.deepcopy(manifest)
    changed["cases"][0]["suffix"]["ids"][0] += 1
    with pytest.raises(ValueError, match="tokenization_sha256"):
        MODULE.validate_manifest(changed, verify_bindings=False)
