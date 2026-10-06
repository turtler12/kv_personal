from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[2] / "research/router/research"
for path in (HERE, RESEARCH):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import neighbor_margin_objective_v1 as objective  # noqa: E402
from router.research.real_kv_transfer import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    cross_family_multigpu,
    cross_family_scale as legacy,
)
from router.research.real_kv_transfer.cross_family_scale_data import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    expand_questions,
)


class Tokenizer:
    pad_token_id = 0

    def __init__(self, *, collision: bool = False, multi: str | None = None) -> None:
        self.colors = {
            "red": 11, "blue": 12, "green": 13, "orange": 14,
            "purple": 15, "white": 16,
        }
        if collision:
            self.colors["blue"] = self.colors["red"]
        self.multi = multi

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        if text in self.colors:
            if text == self.multi:
                return [self.colors[text], 99]
            return [self.colors[text]]
        for color, token in self.colors.items():
            if text.endswith(color):
                prefix = text[: -len(color)]
                return self.encode(prefix, add_special_tokens=False) + self.encode(
                    color, add_special_tokens=False,
                )
        return [100 + (ord(char) % 31) for char in text]


def case(prefix_colors: list[tuple[str, str]]) -> dict[str, str]:
    facts = "\n".join(f"The {name} box is {color}." for name, color in prefix_colors)
    reverse = "\n".join(
        f"The {name} box is {color}." for name, color in reversed(prefix_colors)
    )
    return {
        "id": "case", "prefix": facts, "wrong_prefix": reverse,
        "suffix": "What color is the redbox box?", "answer": prefix_colors[0][1],
    }


def test_margin_gradient_sign_and_saturation() -> None:
    logits = torch.tensor([0.0, 0.2, 0.5], requires_grad=True)
    hinge, signed = objective.margin_hinge(logits, 1, 2, 1.0)
    assert signed.item() == pytest.approx(-0.3)
    assert hinge.item() == pytest.approx(1.3)
    hinge.backward()
    assert logits.grad is not None
    assert logits.grad.tolist() == pytest.approx([0.0, -1.0, 1.0])

    saturated = torch.tensor([0.0, 2.0, 0.5], requires_grad=True)
    zero, _ = objective.margin_hinge(saturated, 1, 2, 1.0)
    assert zero.item() == 0.0
    zero.backward()
    assert saturated.grad is not None
    assert saturated.grad.tolist() == pytest.approx([0.0, 0.0, 0.0])


def test_equal_context_formula_and_zero_margin_weight_old_objective_parity() -> None:
    ce = [torch.tensor(2.0), torch.tensor(4.0)]
    mse = [torch.tensor(6.0), torch.tensor(10.0)]
    hinge = [torch.tensor(1.0), torch.tensor(3.0)]
    total = 0.5 * sum(
        (c + 0.05 * m + 0.1 * h for c, m, h in zip(ce, mse, hinge, strict=True)),
        start=torch.tensor(0.0),
    )
    assert total.item() == pytest.approx(3.6)
    old = 0.5 * sum(
        (c + 0.05 * m + 0.0 * h for c, m, h in zip(ce, mse, hinge, strict=True)),
        start=torch.tensor(0.0),
    )
    assert old.item() == pytest.approx(3.4)


def test_active_counterfactual_prefix_controls_neighbor_order() -> None:
    active = case([("redbox", "orange"), ("bluebox", "purple"), ("greenbox", "white")])
    questions = expand_questions([active])
    pairs, audit = objective.neighbor_pairs(active, questions, Tokenizer(), 2)
    assert pairs == {1: (15, 14), 2: (16, 15)}
    assert [record[3] for record in audit["pair_records"]] == ["orange", "purple"]
    assert audit["eligible_count"] == 2
    assert audit["skipped_first_count"] == 1
    assert audit["skipped_same_color_count"] == 0


def test_same_color_is_skipped_but_each_context_requires_a_valid_pair() -> None:
    active = case([("redbox", "red"), ("bluebox", "red"), ("greenbox", "blue")])
    pairs, audit = objective.neighbor_pairs(
        active, expand_questions([active]), Tokenizer(), 2,
    )
    assert pairs == {2: (12, 11)}
    assert audit["skipped_same_color_count"] == 1

    invalid = case([("redbox", "red"), ("bluebox", "red")])
    with pytest.raises(ValueError, match="no valid"):
        objective.neighbor_pairs(invalid, expand_questions([invalid]), Tokenizer(), 2)


def test_answer_token_collisions_and_multitoken_answers_are_refused() -> None:
    active = case([("redbox", "red"), ("bluebox", "blue")])
    questions = expand_questions([active])
    with pytest.raises(ValueError, match="share an answer token"):
        objective.neighbor_pairs(active, questions, Tokenizer(collision=True), 2)
    with pytest.raises(ValueError, match="one token"):
        objective.neighbor_pairs(active, questions, Tokenizer(multi="blue"), 2)


class ToyMapper(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(0.2))
        self.register_buffer("y_scale", torch.ones(1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * self.theta


class ToyReceiver(torch.nn.Module):
    coefficients: torch.Tensor
    generation_config: Any

    def __init__(self) -> None:
        super().__init__()
        self.generation_config = type("Generation", (), {"eos_token_id": 2})()
        coefficients = torch.zeros(32)
        coefficients[11:17] = torch.tensor([0.1, 0.3, -0.2, 0.4, -0.1, 0.2])
        self.register_buffer("coefficients", coefficients)

    def forward(self, *, input_ids, past_key_values, logits_to_keep, **kwargs):
        del input_ids, kwargs
        scalar = past_key_values.reshape(-1)[0]
        logits = scalar * self.coefficients.view(1, 1, -1)
        logits = logits.expand(1, logits_to_keep, -1).clone()
        return type("Output", (), {"logits": logits})()


class ToyRuntime:
    def __init__(self) -> None:
        self.mapper = ToyMapper()
        self.source = torch.nn.Module()
        self.target = ToyReceiver()
        self.target_tokenizer = Tokenizer()
        self.mapper_device = torch.device("cpu")
        self.target_input_device = torch.device("cpu")


def toy_context(colors: list[str]) -> dict[str, str]:
    names = ["redbox", "bluebox", "greenbox"][: len(colors)]
    facts = list(zip(names, colors, strict=True))
    return case(facts)


def toy_capture() -> dict[str, torch.Tensor]:
    return {"source": torch.ones(1, 1, 1), "target": torch.zeros(1, 1, 1)}


def run_update(runtime: ToyRuntime, *, new: bool, margin_weight: float):
    original = toy_context(["red", "red", "blue"])
    swapped = toy_context(["orange", "purple", "white"])
    optimizer = torch.optim.SGD(runtime.mapper.parameters(), lr=0.01)
    if new:
        metrics = objective.train_update(
            runtime, original, toy_capture(), optimizer, mse_weight=0.05,
            counterfactual=(swapped, toy_capture()), margin_weight=margin_weight,
            margin=1.0,
        )
    else:
        metrics = legacy.train_update(
            runtime, original, toy_capture(), optimizer, mse_weight=0.05,
            counterfactual=(swapped, toy_capture()),
        )
    assert runtime.mapper.theta.grad is not None
    return metrics, runtime.mapper.theta.grad.detach().clone(), runtime.mapper.theta.detach().clone()


def test_zero_margin_weight_matches_production_objective_and_update(monkeypatch) -> None:
    monkeypatch.setattr(legacy, "build_cache_from_content", lambda value, *args, **kwargs: value)
    monkeypatch.setattr(
        cross_family_multigpu, "build_cache_from_content",
        lambda value, *args, **kwargs: value,
    )
    old_metrics, old_grad, old_parameter = run_update(
        ToyRuntime(), new=False, margin_weight=0.0,
    )
    new_metrics, new_grad, new_parameter = run_update(
        ToyRuntime(), new=True, margin_weight=0.0,
    )
    assert new_metrics["ce"] == pytest.approx(old_metrics["ce"], abs=1e-7)
    assert new_metrics["mse"] == pytest.approx(old_metrics["mse"], abs=1e-7)
    assert new_metrics["loss"] == pytest.approx(old_metrics["loss"], abs=1e-7)
    torch.testing.assert_close(new_grad, old_grad, rtol=0, atol=1e-7)
    torch.testing.assert_close(new_parameter, old_parameter, rtol=0, atol=1e-7)


def test_actual_update_uses_equal_context_hinge_with_unequal_pair_counts(monkeypatch) -> None:
    monkeypatch.setattr(
        cross_family_multigpu, "build_cache_from_content",
        lambda value, *args, **kwargs: value,
    )
    monkeypatch.setattr(legacy, "build_cache_from_content", lambda value, *args, **kwargs: value)
    baseline, baseline_grad, _ = run_update(ToyRuntime(), new=True, margin_weight=0.0)
    metrics, margin_grad, _ = run_update(ToyRuntime(), new=True, margin_weight=0.1)

    theta = torch.tensor(0.2, requires_grad=True)
    coeff = ToyReceiver().coefficients
    # Original has one valid red->blue pair; counterfactual has two.
    h1 = torch.relu(1.0 - theta * (coeff[12] - coeff[11]))
    h2 = torch.relu(1.0 - theta * (coeff[15] - coeff[14]))
    h3 = torch.relu(1.0 - theta * (coeff[16] - coeff[15]))
    equal_context = 0.5 * (h1 + 0.5 * (h2 + h3))
    pooled = (h1 + h2 + h3) / 3.0
    assert metrics["eligible_pairs"] == 3
    assert metrics["hinge"] == pytest.approx(float(equal_context.detach()), abs=1e-7)
    assert metrics["hinge"] != pytest.approx(float(pooled.detach()), abs=1e-5)
    expected_margin_grad = torch.autograd.grad(0.1 * equal_context, theta)[0]
    assert float(margin_grad - baseline_grad) == pytest.approx(
        float(expected_margin_grad), abs=1e-6,
    )
    assert metrics["loss"] == pytest.approx(
        float(baseline["loss"]) + 0.1 * float(equal_context.detach()), abs=1e-7,
    )
