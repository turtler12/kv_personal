from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("audit_length_adaptation_preparation_v2.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("length_adaptation_audit_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class Tokenizer:
    eos_token_id = 99
    pad_token_id = 0

    def encode(self, value: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return [len(part) for part in value.split()]


def cases() -> list[dict[str, Any]]:
    return [
        {"id": f"case-{index}", "base_id": f"base-{index:03d}", "prefix": f"fact {index}"}
        for index in range(128)
    ]


def test_independent_seeds_preserve_assignment_but_change_order():
    value = module()
    assert value.SCHEMA == "scale72-length-adaptation-lower-lr-preparation-audit/v1"
    first = value._expected_order(cases(), Tokenizer(), 17, 18)
    second = value._expected_order(cases(), Tokenizer(), 17, 19)
    assert first != second
    assert sorted(first) == sorted(second)
    assert len({row[0] for row in first}) == 128
    assert {length: sum(row[1] == length for row in first) for length in value.LENGTHS} == {
        length: 32 for length in value.LENGTHS
    }


def test_context_checks_all_eight_answer_eos_labels(monkeypatch):
    torch = pytest.importorskip("torch")
    value = module()
    tokenizer = Tokenizer()
    prefix = "a b c d e f g h "
    context = {
        "prefix": prefix,
        "wrong_prefix": prefix,
        "source_tokens": 8,
        "target_prefix_tokens": 8,
    }

    class Data:
        @staticmethod
        def token_hash(ids):
            return value.hash_json(ids)

        @staticmethod
        def expand_questions(_):
            return [{"suffix": " q ", "answer": "x"} for _ in range(8)]

    context.update(
        source_token_hash=value.hash_json([1] * 8),
        target_token_hash=value.hash_json([1] * 8),
        wrong_source_token_hash=value.hash_json([1] * 8),
        wrong_target_token_hash=value.hash_json([1] * 8),
    )

    class Scale:
        @staticmethod
        def pack_teacher_forcing(_tokenizer, questions, device, eos):
            assert len(questions) == 1 and device == "cpu"
            return {"labels": torch.tensor([[-100, 1, eos]])}

    source_len, target_len, labels = value._check_context(
        context, tokenizer, tokenizer, Data, Scale, tokenizer.eos_token_id
    )
    assert source_len == target_len == 8
    assert labels == [[1, 99]] * 8


def test_context_rejects_bad_eos_label():
    torch = pytest.importorskip("torch")
    value = module()
    tokenizer = Tokenizer()
    ids = [1] * 8
    context = {
        "prefix": "a b c d e f g h ", "wrong_prefix": "a b c d e f g h ",
        "source_tokens": 8, "target_prefix_tokens": 8,
        "source_token_hash": value.hash_json(ids), "target_token_hash": value.hash_json(ids),
        "wrong_source_token_hash": value.hash_json(ids),
        "wrong_target_token_hash": value.hash_json(ids),
    }

    class Data:
        token_hash = staticmethod(value.hash_json)
        expand_questions = staticmethod(lambda _: [{"suffix": " q ", "answer": "x"}] * 8)

    class Scale:
        pack_teacher_forcing = staticmethod(
            lambda *_: {"labels": torch.tensor([[-100, 1, 98]])}
        )

    with pytest.raises(ValueError, match="answer/EOS"):
        value._check_context(context, tokenizer, tokenizer, Data, Scale, 99)


def test_write_is_exclusive(tmp_path):
    value = module()
    path = tmp_path / "audit.json"
    value.write_exclusive(path, {"ok": True})
    assert json.loads(path.read_text()) == {"ok": True}
    with pytest.raises(FileExistsError):
        value.write_exclusive(path, {"ok": False})
