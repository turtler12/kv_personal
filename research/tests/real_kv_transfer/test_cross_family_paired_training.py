"""CPU contracts for paired original/counterfactual mapper updates."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from research.router.research.real_kv_transfer import cross_family_scale


class TinyMapper(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.1))
        self.y_scale = 1.0

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * self.weight


class TinyTarget(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.generation_config = SimpleNamespace(eos_token_id=2)

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_values: torch.Tensor,
        use_cache: bool,
        logits_to_keep: int,
    ) -> Any:
        del attention_mask, use_cache, logits_to_keep
        value = past_key_values.mean() * self.scale
        token_logits = torch.stack((value, -value, torch.zeros_like(value)))
        logits = token_logits.view(1, 1, 3).expand(1, input_ids.shape[1], 3)
        return SimpleNamespace(logits=logits)


class CountingSgd(torch.optim.SGD):
    def __init__(self, parameters: Any) -> None:
        super().__init__(parameters, lr=0.01)
        self.step_count = 0

    def step(self, closure: Any = None) -> Any:
        self.step_count += 1
        return super().step(closure)


def _runtime() -> Any:
    source = torch.nn.Linear(1, 1, bias=False)
    source.requires_grad_(False)
    return SimpleNamespace(
        mapper=TinyMapper(),
        source=source,
        target=TinyTarget(),
        mapper_device="cpu",
        target_input_device="cpu",
        target_tokenizer=object(),
    )


def _capture(source: float, target: float) -> dict[str, torch.Tensor]:
    return {
        "source": torch.tensor([[[source]]]),
        "target": torch.tensor([[[target]]]),
    }


@pytest.fixture
def training_mocks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    packed_answers: list[str] = []

    def expand(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
        case = cases[0]
        return [{**case, "question_index": index} for index in range(8)]

    def pack(
        tokenizer: Any, cases: list[dict[str, Any]], device: str, eos_id: int
    ) -> dict[str, torch.Tensor]:
        del tokenizer
        assert device == "cpu" and eos_id == 2
        answer = cases[0]["answer"]
        packed_answers.append(answer)
        answer_id = {"red": 0, "blue": 1}[answer]
        return {
            "input_ids": torch.zeros((1, 2), dtype=torch.long),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
            "labels": torch.tensor([[answer_id, eos_id]], dtype=torch.long),
        }

    monkeypatch.setattr(cross_family_scale, "expand_questions", expand)
    monkeypatch.setattr(cross_family_scale, "pack_teacher_forcing", pack)
    monkeypatch.setattr(
        cross_family_scale,
        "build_cache_from_content",
        lambda prediction, target, normalize_keys: prediction,
    )
    return packed_answers


def _run(
    case: dict[str, Any],
    capture: dict[str, torch.Tensor],
    *,
    counterfactual: tuple[dict[str, Any], dict[str, torch.Tensor]] | None = None,
) -> tuple[Any, CountingSgd, dict[str, float]]:
    runtime = _runtime()
    optimizer = CountingSgd(runtime.mapper.parameters())
    metrics = cross_family_scale.train_update(
        runtime,
        case,
        capture,
        optimizer,
        counterfactual=counterfactual,
    )
    return runtime, optimizer, metrics


def test_paired_update_averages_context_gradients_and_steps_once(
    training_mocks: list[str],
) -> None:
    original = {"answer": "red", "context": "original"}
    swapped = {"answer": "blue", "context": "swapped"}
    original_capture = _capture(0.2, 0.03)
    swapped_capture = _capture(0.3, -0.02)

    original_runtime, _, original_metrics = _run(original, original_capture)
    swapped_runtime, _, swapped_metrics = _run(swapped, swapped_capture)
    training_mocks.clear()
    paired_runtime, optimizer, paired_metrics = _run(
        original,
        original_capture,
        counterfactual=(swapped, swapped_capture),
    )

    initial = torch.tensor(0.1)
    expected = 0.5 * (
        (original_runtime.mapper.weight.detach() - initial)
        + (swapped_runtime.mapper.weight.detach() - initial)
    )
    torch.testing.assert_close(paired_runtime.mapper.weight.detach() - initial, expected)
    assert optimizer.step_count == 1
    assert training_mocks == ["red"] * 8 + ["blue"] * 8
    assert paired_metrics["questions"] == 16
    assert paired_metrics["supervised_tokens"] == 32
    assert paired_metrics["ce"] == pytest.approx(
        0.5 * (original_metrics["ce"] + swapped_metrics["ce"])
    )
    assert paired_metrics["mse"] == pytest.approx(
        0.5 * (original_metrics["mse"] + swapped_metrics["mse"])
    )
    assert paired_metrics["loss"] == pytest.approx(
        0.5 * (original_metrics["loss"] + swapped_metrics["loss"])
    )
    assert paired_metrics["gradient_norm"] > 0
    assert all(torch.isfinite(torch.tensor(value)) for value in paired_metrics.values())
    assert all(parameter.grad is None for parameter in paired_runtime.source.parameters())
    assert all(parameter.grad is None for parameter in paired_runtime.target.parameters())


def test_single_context_omitted_keyword_matches_explicit_none(
    training_mocks: list[str],
) -> None:
    case = {"answer": "red"}
    capture = _capture(0.2, 0.03)
    first_runtime = _runtime()
    first_optimizer = CountingSgd(first_runtime.mapper.parameters())
    first = cross_family_scale.train_update(first_runtime, case, capture, first_optimizer)
    second_runtime = _runtime()
    second_optimizer = CountingSgd(second_runtime.mapper.parameters())
    second = cross_family_scale.train_update(
        second_runtime, case, capture, second_optimizer, counterfactual=None
    )

    assert first_optimizer.step_count == second_optimizer.step_count == 1
    assert first == pytest.approx(second)
    torch.testing.assert_close(first_runtime.mapper.weight, second_runtime.mapper.weight)
    assert first["questions"] == 8
    assert first["supervised_tokens"] == 16
    assert training_mocks == ["red"] * 16


def test_paired_update_rejects_nonfinite_objective_before_step(
    training_mocks: list[str],
) -> None:
    del training_mocks
    runtime = _runtime()
    optimizer = CountingSgd(runtime.mapper.parameters())
    with pytest.raises(FloatingPointError, match="nonfinite answer/cache objective"):
        cross_family_scale.train_update(
            runtime,
            {"answer": "red"},
            _capture(0.2, 0.03),
            optimizer,
            counterfactual=({"answer": "blue"}, _capture(0.3, float("nan"))),
        )
    assert optimizer.step_count == 0
    assert all(parameter.grad is None for parameter in runtime.source.parameters())
    assert all(parameter.grad is None for parameter in runtime.target.parameters())
