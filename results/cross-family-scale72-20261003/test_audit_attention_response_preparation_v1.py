from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("audit_attention_response_preparation_v1.py")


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
    assert value.SCHEMA == "scale72-attention-response-preparation-audit/v1"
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


def neighbor_fixture(colors: list[str], *, collide: bool = False):
    torch = pytest.importorskip("torch")
    names = [f"box{index}" for index in range(8)]
    prefix = " ".join(
        f"The {name} box is {color}." for name, color in zip(names, colors, strict=True)
    )

    class Data:
        @staticmethod
        def expand_questions(_):
            return [
                {
                    "suffix": f" What color is the {name} box? Answer: ",
                    "answer": color,
                }
                for name, color in zip(names, colors, strict=True)
            ]

    class ColorTokenizer:
        @staticmethod
        def encode(text, *, add_special_tokens):
            assert add_special_tokens is False
            return [len(part) for part in text.split()]

    color_ids = {color: 7 if collide else index + 10 for index, color in enumerate(set(colors))}

    class Scale:
        @staticmethod
        def pack_teacher_forcing(_tokenizer, questions, device, eos):
            assert device == "cpu" and len(questions) == 1
            return {"labels": torch.tensor([[-100, color_ids[questions[0]["answer"]], eos]])}

    return {"prefix": prefix}, Data, ColorTokenizer(), Scale


def test_neighbor_record_audits_first_same_color_and_boundary_hashes():
    value = module()
    context, data, tokenizer, scale = neighbor_fixture(
        ["red", "red", "blue", "green", "green", "yellow", "black", "white"]
    )
    record, collisions = value._neighbor_context_record(
        update=3,
        base_id="base-3",
        context_name="counterfactual",
        context=context,
        tokenizer=tokenizer,
        eos=99,
        data=data,
        scale=scale,
    )
    assert collisions == 0
    assert record["eligible_count"] == 5
    assert record["skipped_first_count"] == 1
    assert record["skipped_same_color_count"] == 2
    assert len(record["ordered_pairs_sha256"]) == 64
    assert record["base_id_sha256"] == value.hashlib.sha256(b"base-3").hexdigest()
    assert "base_id" not in record


def test_neighbor_record_rejects_distinct_color_token_collision():
    value = module()
    context, data, tokenizer, scale = neighbor_fixture(
        ["red", "blue", "green", "yellow", "black", "white", "orange", "purple"],
        collide=True,
    )
    with pytest.raises(ValueError, match="distinct neighbor colors"):
        value._neighbor_context_record(
            update=1,
            base_id="base-1",
            context_name="original",
            context=context,
            tokenizer=tokenizer,
            eos=99,
            data=data,
            scale=scale,
        )


def test_neighbor_record_rejects_nonadjacent_color_token_collision():
    torch = pytest.importorskip("torch")
    value = module()
    colors = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple"]
    context, data, tokenizer, _ = neighbor_fixture(colors)
    color_ids = {color: index + 10 for index, color in enumerate(colors)}
    color_ids["green"] = color_ids["red"]

    class NonAdjacentCollisionScale:
        @staticmethod
        def pack_teacher_forcing(_tokenizer, questions, device, eos):
            return {"labels": torch.tensor([[-100, color_ids[questions[0]["answer"]], eos]])}

    with pytest.raises(ValueError, match="distinct neighbor colors"):
        value._neighbor_context_record(
            update=1,
            base_id="base-1",
            context_name="original",
            context=context,
            tokenizer=tokenizer,
            eos=99,
            data=data,
            scale=NonAdjacentCollisionScale,
        )


def test_neighbor_record_requires_nonzero_eligible_pairs():
    value = module()
    context, data, tokenizer, scale = neighbor_fixture(["red"] * 8)
    with pytest.raises(ValueError, match="no eligible"):
        value._neighbor_context_record(
            update=1,
            base_id="base-1",
            context_name="original",
            context=context,
            tokenizer=tokenizer,
            eos=99,
            data=data,
            scale=scale,
        )


def test_neighbor_record_rejects_negative_without_answer_eos_pair():
    torch = pytest.importorskip("torch")
    value = module()
    context, data, tokenizer, _ = neighbor_fixture(
        ["red", "blue", "green", "yellow", "black", "white", "orange", "purple"]
    )

    class BadScale:
        @staticmethod
        def pack_teacher_forcing(_tokenizer, questions, device, eos):
            assert device == "cpu" and len(questions) == 1
            return {"labels": torch.tensor([[-100, 12, eos, eos]])}

    with pytest.raises(ValueError, match="one token followed by EOS"):
        value._neighbor_context_record(
            update=1,
            base_id="base-1",
            context_name="counterfactual",
            context=context,
            tokenizer=tokenizer,
            eos=99,
            data=data,
            scale=BadScale,
        )


def test_write_is_exclusive(tmp_path):
    value = module()
    path = tmp_path / "audit.json"
    value.write_exclusive(path, {"ok": True})
    assert json.loads(path.read_text()) == {"ok": True}
    with pytest.raises(FileExistsError):
        value.write_exclusive(path, {"ok": False})


def test_completed_actual_metadata_and_schedule_hash_receipt(monkeypatch):
    """Never fetch the private schedule; exercise its already audited hash binding."""
    target = module()
    evidence = Path(__file__).parent / "remote-evidence"
    schedule = evidence / "neighbor-margin-v1/prepare/schedule.json"
    frozen_hash = target.read(evidence / "neighbor-margin-v1/prepare/DONE.json")["schedule_sha256"]
    original_sha = target.sha
    monkeypatch.setattr(target, "sha", lambda path: frozen_hash if path == schedule else original_sha(path))
    policy = {field: target.sha(evidence / relative)
              for field, relative in target.EVIDENCE_POLICY_PATHS.items()}
    policy["lower_lr_schedule_sha256"] = frozen_hash
    result = target.check_completed_evidence(evidence, policy)
    assert result["hybrid_audit_sha256"] == "2700a4c730e037079c3405f6b99e354b7f12ff56d9f57b658fcfa63b95d2d185"
    policy["hybrid_cpu_exit_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="evidence hash differs"):
        target.check_completed_evidence(evidence, policy)
