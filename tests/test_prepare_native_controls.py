"""Contracts for tokenizer-exact native-cache numerical control data."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


MODULE_PATH = (Path(__file__).parents[1] / "research" / "paper_replication"
               / "prepare_native_controls.py")
SPEC = importlib.util.spec_from_file_location("prepare_native_controls", MODULE_PATH)
assert SPEC and SPEC.loader
controls = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = controls
SPEC.loader.exec_module(controls)


class CharacterTokenizer:
    def __call__(self, text: str, **_kwargs):
        return {"input_ids": [ord(character) for character in text],
                "offset_mapping": [(index, index + 1) for index in range(len(text))]}

    def decode(self, ids, **_kwargs):
        return "".join(chr(token) for token in ids)


def test_controls_have_exact_receiver_prefix_lengths_and_public_provenance() -> None:
    public = [
        {"id": "alpha", "text": "Public alpha context.", "dataset": "open-r1", "split": "train"},
        {"id": "beta", "text": "Public beta context.", "dataset": "hotpotqa", "split": "train"},
    ]
    framing = controls.ChatFraming((1, 2), (3,))
    rows, metadata = controls.build_controls(
        public, CharacterTokenizer(), framing, [64, 128, 256], "Diagnostic question.")
    assert [row["construction"]["target_receiver_prefix_tokens"] for row in rows] == [64, 128, 256]
    for row in rows:
        content_ids, _ = controls.encode_with_offsets(CharacterTokenizer(), row["text"])
        assert len(content_ids) + len(framing.front) == row["construction"]["target_receiver_prefix_tokens"]
        assert row["construction"]["engineering_only"] is True
        assert row["construction"]["not_a_paper_benchmark"] is True
        assert row["construction"]["public_occurrences"]
        assert all(len(item["public_row_sha256"]) == 64
                   for item in row["construction"]["public_occurrences"])
        assert set(row["construction"]["unique_public_row_ids"]) <= {"alpha", "beta"}
        assert "answer" not in row
    assert metadata["engineering_only"] is True
    assert metadata["targets"] == [64, 128, 256]


def test_public_jsonl_validation_and_hashes(tmp_path: Path) -> None:
    path = tmp_path / "public.jsonl"
    row = {"id": "one", "text": "public text", "dataset": "d", "split": "train"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    loaded = controls.load_public_rows(path)
    assert loaded == [row]
    first = controls._row_hash(row)
    changed = dict(row, text="changed")
    assert controls._row_hash(changed) != first

    path.write_text(json.dumps({"id": "bad", "text": ""}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty text"):
        controls.load_public_rows(path)


def test_exact_prefix_refuses_short_reservoir() -> None:
    with pytest.raises(ValueError, match="shorter"):
        controls._exact_context_prefix(CharacterTokenizer(), "abc", 4)
