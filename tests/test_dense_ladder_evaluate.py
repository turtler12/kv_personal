from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from dense_ladder import evaluate, plot


class CharacterTokenizer:
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(character) % 127 + 1 for character in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(chr(token - 1) for token in ids)


class BoundaryMergingTokenizer(CharacterTokenizer):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = super().encode(text, add_special_tokens=add_special_tokens)
        if text.endswith("Answer: A"):
            return ids[:-10] + [126]
        return ids


class LeadingNewlineMergingTokenizer(CharacterTokenizer):
    """Model the Qwen boundary where a new leading newline retokenizes the prompt."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = super().encode(text, add_special_tokens=add_special_tokens)
        if text.endswith("\n\n\nAnswer: A"):
            return ids[:-11] + [126]
        return ids


class FakeReceiver(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()), requires_grad=False)
        self.config = SimpleNamespace()
        self.lm_head = nn.Identity()


class IdentityAdapter(nn.Module):
    def forward(self, cache: Any) -> Any:
        return cache


def test_canonical_unaware_wire_has_no_question_or_gold() -> None:
    secret = "SECRET QUESTION\nA. no\nB. yes"
    wire = evaluate.canonical_receiver_text("mmlu_redux")
    assert secret not in wire
    assert "A. no" not in wire
    assert "Answer: A" not in wire
    assert wire.endswith("<|im_start|>assistant\n")
    assert secret in evaluate.canonical_source_text(secret)


def test_choice_labels_support_a_through_j() -> None:
    question = "Pick one\n" + "\n".join(
        f"{chr(65 + index)}. option {index}" for index in range(10)
    )
    labels = evaluate._choice_labels(
        {"id": "ten", "question": question, "gold_answer": "J"}
    )
    assert labels == tuple("ABCDEFGHIJ")


def test_choice_labels_use_terminal_a_block_after_roman_body_list() -> None:
    question = (
        "Mergesort can be implemented with which structures?\n"
        "I. A singly linked list\n"
        "II. A doubly linked list\n"
        "III. An array\n"
        "A. None\n"
        "B. III only\n"
        "C. I and II only\n"
        "D. I, II, and III"
    )
    assert evaluate._choice_labels(
        {"id": "roman", "question": question, "gold_answer": "D"}
    ) == ("A", "B", "C", "D")


@pytest.mark.parametrize(
    "question",
    (
        "q\nA. one\nC. three",
        "q\nA. one\nB. two\nI. trailing label-like ambiguity",
    ),
)
def test_inferred_choice_block_rejects_gaps_and_trailing_label_ambiguity(
    question: str,
) -> None:
    with pytest.raises(ValueError, match="consecutive from A"):
        evaluate._choice_labels(
            {"id": "ambiguous", "question": question, "gold_answer": "A"}
        )


def test_explicit_choice_labels_remain_authoritative() -> None:
    row = {
        "id": "explicit",
        "question": "body\nI. roman item without rendered answer lines",
        "gold_answer": "B",
        "choice_labels": ["A", "B", "C", "D"],
    }
    assert evaluate._choice_labels(row) == ("A", "B", "C", "D")


def test_contextual_tokenization_rejects_cross_boundary_merge() -> None:
    tokenizer = BoundaryMergingTokenizer()
    with pytest.raises(ValueError, match="merges across"):
        evaluate._contextual_completion_ids(tokenizer, "prompt\n", "Answer: A")


def test_answer_continuation_omits_newline_that_merges_qwen_boundary() -> None:
    tokenizer = LeadingNewlineMergingTokenizer()
    prompt, continuation = evaluate._contextual_completion_ids(
        tokenizer, "prompt\n\n", "Answer: A"
    )
    assert prompt == tokenizer.encode("prompt\n\n")
    assert continuation == tokenizer.encode("Answer: A")
    with pytest.raises(ValueError, match="merges across"):
        evaluate._contextual_completion_ids(tokenizer, "prompt\n\n", "\nAnswer: A")


def test_forced_choice_sums_every_continuation_token(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer = CharacterTokenizer()
    model = FakeReceiver()
    calls = 0

    def fake_suffix_hidden(_model: Any, ids: torch.Tensor, _cache: Any) -> torch.Tensor:
        nonlocal calls
        calls += 1
        length = ids.shape[1]
        logits = torch.zeros(1, length, 128)
        # The continuation is `Answer: X`; favor A at every continuation position.
        prompt_length = len(tokenizer.encode("prompt\n"))
        for position in range(prompt_length - 1, length):
            target = tokenizer.encode("Answer: A")[position - (prompt_length - 1)]
            logits[0, position, target] = 4.0
        return logits

    monkeypatch.setattr(evaluate, "suffix_hidden", fake_suffix_hidden)
    result = evaluate.score_forced_choices(
        model,
        tokenizer,
        None,
        prompt_text="prompt\n",
        labels=("A", "B"),
        device="cpu",
    )
    assert result["prediction"] == "A"
    assert result["candidate_token_counts"] == {"A": 9, "B": 9}
    assert result["candidate_logprobs"]["A"] > result["candidate_logprobs"]["B"]
    assert calls == 1
    for label in ("A", "B"):
        prompt, continuation = evaluate._contextual_completion_ids(
            tokenizer, "prompt\n", f"Answer: {label}"
        )
        hidden = fake_suffix_hidden(
            model, torch.tensor([prompt + continuation[:-1]]), None
        )
        logits = hidden[:, len(prompt) - 1 :]
        targets = torch.tensor(continuation)
        reference = torch.log_softmax(logits[0], dim=-1).gather(
            1, targets[:, None]
        ).sum()
        assert result["candidate_logprobs"][label] == pytest.approx(float(reference))


def test_evaluate_target_emits_controls_deranged_cache_and_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tokenizer = CharacterTokenizer()
    model = FakeReceiver()
    rows = [
        {
            "id": "r1",
            "task": "arc_challenge",
            "question": "q1\nA. x\nB. y",
            "gold_answer": "A",
        },
        {
            "id": "r2",
            "task": "arc_challenge",
            "question": "q2\nA. x\nB. y",
            "gold_answer": "B",
        },
    ]
    loaded: list[str] = []

    def cache_loader(row: dict[str, Any]) -> Any:
        loaded.append(row["id"])
        value = 1.0 if row["id"] == "r1" else 2.0
        tensor = torch.full((1, 1, 1, 1), value)
        return ((tensor, tensor.clone()),)

    monkeypatch.setattr(evaluate, "prefill_content", lambda *_args: cache_loader(rows[0]))
    monkeypatch.setattr(evaluate, "content_to_cache", lambda _model, content: content)

    def fake_score(
        _model: Any,
        _tokenizer: Any,
        cache: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if cache is None:
            winner = "B"
        else:
            winner = "A" if float(cache[0][0].flatten()[0]) == 1.0 else "B"
        return {
            "prediction": winner,
            "candidate_logprobs": {"A": float(winner == "A"), "B": float(winner == "B")},
            "candidate_token_counts": {"A": 2, "B": 2},
            "candidate_token_ids": {"A": [1, 2], "B": [1, 3]},
        }

    monkeypatch.setattr(evaluate, "score_forced_choices", fake_score)
    destination = tmp_path / "rows.jsonl"
    result = evaluate.evaluate_target(
        model,
        tokenizer,
        rows,
        cache_loader,
        {
            "h04_to_h17": {
                "adapter": IdentityAdapter(),
                "provenance": {
                    "regime": "zero_shot_weight_variant",
                    "source_node": "H0.6",
                    "adapter_train_source": "H0.6",
                    "adapter_train_target": "H1.7",
                    "phase1_steps": 100,
                    "phase2_steps": 10,
                    "checkpoint_sha": "checkpoint",
                },
            }
        },
        "H1.7",
        destination,
        {"sample_manifest_sha": "abc", "study_type": "pilot"},
        "cpu",
    )
    records = [json.loads(line) for line in destination.read_text().splitlines()]
    assert result["observations"] == 8
    assert {row["mode"] for row in records} == {
        "native",
        "no_source",
        "mapped_unaware",
        "wrong_cache",
    }
    wrong = [row for row in records if row["mode"] == "wrong_cache"]
    assert {(row["id"], row["wrong_source_id"]) for row in wrong} == {
        ("r1", "r2"),
        ("r2", "r1"),
    }
    assert all(row["regime"] == "wrong_cache" for row in wrong)
    assert all(row["provenance"]["adapter_regime"] == "zero_shot_weight_variant" for row in wrong)
    assert all(row["valid"] for row in records)
    mapped = [row for row in records if row["mode"] == "mapped_unaware"]
    assert all(row["regime"] == "zero_shot_weight_variant" for row in mapped)
    assert all(row["provenance"]["phase1_steps"] == 100 for row in mapped)
    assert not (tmp_path / "rows.jsonl.tmp").exists()
    assert len(plot.load_rows([destination])) == 8


def test_one_row_task_rejects_degenerate_wrong_cache(tmp_path: Path) -> None:
    row = {
        "id": "only",
        "task": "openbookqa",
        "question": "q\nA. x\nB. y",
        "gold_answer": "A",
    }
    with pytest.raises(ValueError, match="at least two rows"):
        evaluate.evaluate_target(
            FakeReceiver(),
            CharacterTokenizer(),
            [row],
            lambda _row: ((torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1)),),
            [evaluate.AdapterEvaluation("a", IdentityAdapter(), {"regime": "trained_pair"})],
            "H0.6",
            tmp_path / "out.jsonl",
            {},
            "cpu",
        )


def test_adapter_specific_cache_loader_overrides_global_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [
        {"id": "a", "task": "medqa", "question": "q\nA. x\nB. y", "gold_answer": "A"},
        {"id": "b", "task": "medqa", "question": "q\nA. x\nB. y", "gold_answer": "B"},
    ]
    global_calls: list[str] = []
    specific_calls: list[str] = []

    def make_cache(value: float) -> Any:
        tensor = torch.full((1, 1, 1, 1), value)
        return ((tensor, tensor.clone()),)

    monkeypatch.setattr(evaluate, "prefill_content", lambda *_args: make_cache(1))
    monkeypatch.setattr(evaluate, "content_to_cache", lambda _model, content: content)
    monkeypatch.setattr(
        evaluate,
        "score_forced_choices",
        lambda *_args, **_kwargs: {
            "prediction": "A",
            "candidate_logprobs": {"A": 1.0, "B": 0.0},
            "candidate_token_counts": {"A": 1, "B": 1},
            "candidate_token_ids": {"A": [1], "B": [2]},
        },
    )

    def global_loader(row: dict[str, Any]) -> Any:
        global_calls.append(row["id"])
        return make_cache(2)

    def specific_loader(row: dict[str, Any]) -> Any:
        specific_calls.append(row["id"])
        return {"content": make_cache(3), "row_id": row["id"]}

    evaluate.evaluate_target(
        FakeReceiver(),
        CharacterTokenizer(),
        rows,
        global_loader,
        [
            evaluate.AdapterEvaluation(
                "source-h04",
                IdentityAdapter(),
                {"regime": "trained_pair", "source_node": "H0.6"},
                specific_loader,
            )
        ],
        "H1.7",
        tmp_path / "specific.jsonl",
        {},
        "cpu",
    )
    assert global_calls == []
    assert specific_calls == ["a", "b", "b", "a"]


def test_baseline_only_evaluation_does_not_require_staged_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [
        {"id": "a", "task": "medqa", "question": "q\nA. x\nB. y", "gold_answer": "A"},
        {"id": "b", "task": "medqa", "question": "q\nA. x\nB. y", "gold_answer": "B"},
    ]
    tensor = torch.zeros(1, 1, 1, 1)
    monkeypatch.setattr(evaluate, "prefill_content", lambda *_args: ((tensor, tensor),))
    monkeypatch.setattr(evaluate, "content_to_cache", lambda _model, content: content)
    monkeypatch.setattr(
        evaluate,
        "score_forced_choices",
        lambda *_args, **_kwargs: {
            "prediction": "A",
            "candidate_logprobs": {"A": 1.0, "B": 0.0},
            "candidate_token_counts": {"A": 1, "B": 1},
            "candidate_token_ids": {"A": [1], "B": [2]},
        },
    )
    result = evaluate.evaluate_target(
        FakeReceiver(),
        CharacterTokenizer(),
        rows,
        lambda _row: pytest.fail("baseline-only run loaded a staged source cache"),
        [],
        "H1.7",
        tmp_path / "baselines.jsonl",
        {},
        "cpu",
    )
    assert result["observations"] == 4
