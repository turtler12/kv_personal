from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F


SCRIPT = Path(__file__).with_name("microbatch_training_v2.py")
SPEC = importlib.util.spec_from_file_location(
    "long_context_microbatch_training_v2", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
MICRO = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MICRO
SPEC.loader.exec_module(MICRO)

OLD_SCRIPT = Path(__file__).with_name("microbatch_training.py")
OLD_SPEC = importlib.util.spec_from_file_location(
    "long_context_microbatch_training_frozen", OLD_SCRIPT
)
assert OLD_SPEC is not None and OLD_SPEC.loader is not None
OLD = importlib.util.module_from_spec(OLD_SPEC)
sys.modules[OLD_SPEC.name] = OLD
OLD_SPEC.loader.exec_module(OLD)


class ToyMapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[0.2, -0.1], [0.3, 0.4]]))
        self.bias = torch.nn.Parameter(torch.tensor([0.05, -0.02]))
        self.register_buffer("y_scale", torch.tensor([1.2, 0.8]))

    def forward(self, value):
        return value @ self.weight + self.bias


class ToyTarget(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Parameter(
            torch.tensor([[0.1, -0.2, 0.3, 0.05, -0.1], [-0.3, 0.2, 0.1, -0.05, 0.4]]),
            requires_grad=False,
        )
        self.generation_config = SimpleNamespace(eos_token_id=4)
        self.calls = 0

    def forward(
        self, *, input_ids, attention_mask, past_key_values, use_cache, logits_to_keep
    ):
        del attention_mask, use_cache
        self.calls += 1
        context = past_key_values.mean(dim=1)
        token_signal = input_ids.float().unsqueeze(-1) * torch.linspace(
            0.01, 0.05, self.projection.shape[-1]
        )
        logits = context @ self.projection
        logits = logits[:, None, :].expand(-1, input_ids.shape[1], -1) + token_signal
        return SimpleNamespace(logits=logits[:, -logits_to_keep:, :])


class CountingOptimizer:
    def __init__(self, parameters):
        self.inner = torch.optim.AdamW(
            parameters, lr=1e-5, weight_decay=0.001, eps=1e-6, foreach=False
        )
        self.zero_calls = 0
        self.step_calls = 0

    @property
    def param_groups(self):
        return self.inner.param_groups

    def zero_grad(self, *args, **kwargs):
        self.zero_calls += 1
        return self.inner.zero_grad(*args, **kwargs)

    def step(self, *args, **kwargs):
        self.step_calls += 1
        return self.inner.step(*args, **kwargs)


def pack(_tokenizer: Any, rows, device, _eos):
    maximum = max(len(row["input_ids"]) for row in rows)
    inputs = torch.zeros(len(rows), maximum, dtype=torch.long, device=device)
    mask = torch.zeros_like(inputs)
    labels = torch.full_like(inputs, -100)
    for index, row in enumerate(rows):
        length = len(row["input_ids"])
        inputs[index, :length] = torch.tensor(row["input_ids"], device=device)
        mask[index, :length] = 1
        labels[index, :length] = torch.tensor(row["labels"], device=device)
    return {"input_ids": inputs, "attention_mask": mask, "labels": labels}


def cache(prediction, _target, _normalize, batch_size):
    return prediction.expand(batch_size, -1, -1)


def questions():
    result = []
    for index in range(8):
        length = 2 + index % 3
        supervised = 1 + index % length
        labels = [-100] * (length - supervised) + [index % 5] * supervised
        result.append(
            {
                "input_ids": [(index + offset) % 5 for offset in range(length)],
                "labels": labels,
            }
        )
    return result


def combined_step(mapper, target, optimizer, capture_value, rows):
    batch = pack(None, rows, "cpu", 4)
    optimizer.zero_grad(set_to_none=True)
    prediction = mapper(capture_value["source"].float())
    mse = (
        ((prediction - capture_value["target"].float()) / mapper.y_scale)
        .square()
        .mean()
    )
    prefix_mask = batch["attention_mask"].new_ones((len(rows), prediction.shape[1]))
    translated = cache(prediction, target, False, len(rows))
    first = int(torch.nonzero((batch["labels"] != -100).any(dim=0))[0])
    keep = batch["input_ids"].shape[-1] - first
    output = target(
        input_ids=batch["input_ids"],
        attention_mask=torch.cat((prefix_mask, batch["attention_mask"]), -1),
        past_key_values=translated,
        use_cache=True,
        logits_to_keep=keep,
    )
    labels = batch["labels"][:, first:]
    ce = F.cross_entropy(output.logits.float().reshape(-1, 5), labels.reshape(-1))
    loss = ce + 0.05 * mse
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        mapper.parameters(), 1.0, error_if_nonfinite=True
    )
    gradients = [parameter.grad.detach().clone() for parameter in mapper.parameters()]
    optimizer.step()
    return float(loss), float(norm), gradients


def test_microbatch_matches_combined_loss_gradients_and_adamw_update():
    torch.manual_seed(7)
    mapper_combined = ToyMapper()
    mapper_micro = copy.deepcopy(mapper_combined)
    target_combined = ToyTarget()
    target_micro = copy.deepcopy(target_combined)
    optimizer_combined = CountingOptimizer(mapper_combined.parameters())
    optimizer_micro = CountingOptimizer(mapper_micro.parameters())
    capture_value = {
        "source": torch.tensor([[[0.4, -0.2], [0.1, 0.3]]]),
        "target": torch.tensor([[[0.2, 0.1], [-0.1, 0.5]]]),
    }
    rows = questions()
    combined_loss, combined_norm, combined_gradients = combined_step(
        mapper_combined, target_combined, optimizer_combined, capture_value, rows
    )
    record = MICRO.microbatch_training_step(
        mapper=mapper_micro,
        target=target_micro,
        target_tokenizer=None,
        capture=capture_value,
        questions=rows,
        optimizer=optimizer_micro,
        pack_teacher_forcing=pack,
        cache_from_content=cache,
        device="cpu",
    )
    assert record["total_supervised_tokens"] == sum(
        sum(label != -100 for label in row["labels"]) for row in rows
    )
    assert record["loss"] == pytest.approx(combined_loss, abs=2e-7)
    assert record["grad_norm"] == pytest.approx(combined_norm, abs=2e-7)
    for observed, expected in zip(
        mapper_micro.parameters(), mapper_combined.parameters(), strict=True
    ):
        assert torch.allclose(observed, expected, atol=2e-7, rtol=0)
    for observed, expected in zip(
        (parameter.grad for parameter in mapper_micro.parameters()),
        combined_gradients,
        strict=True,
    ):
        assert observed is not None
        assert torch.allclose(observed, expected, atol=2e-7, rtol=0)
    assert target_micro.calls == 8
    assert record["target_forwards"] == 8
    assert all(row["batch_size"] == 1 for row in record["forwards"])
    assert optimizer_micro.zero_calls == 1 and optimizer_micro.step_calls == 1


def test_three_updates_match_frozen_helper_parameter_loss_and_gradients():
    mapper_old = ToyMapper()
    mapper_v2 = copy.deepcopy(mapper_old)
    target_old = ToyTarget()
    target_v2 = copy.deepcopy(target_old)
    optimizer_old = CountingOptimizer(mapper_old.parameters())
    optimizer_v2 = CountingOptimizer(mapper_v2.parameters())
    capture_value = {
        "source": torch.tensor([[[0.4, -0.2], [0.1, 0.3]]]),
        "target": torch.tensor([[[0.2, 0.1], [-0.1, 0.5]]]),
    }
    for _ in range(3):
        kwargs = {
            "target_tokenizer": None,
            "capture": capture_value,
            "questions": questions(),
            "pack_teacher_forcing": pack,
            "cache_from_content": cache,
            "device": "cpu",
        }
        old_record = OLD.microbatch_training_step(
            mapper=mapper_old,
            target=target_old,
            optimizer=optimizer_old,
            **kwargs,
        )
        v2_record = MICRO.microbatch_training_step(
            mapper=mapper_v2,
            target=target_v2,
            optimizer=optimizer_v2,
            **kwargs,
        )
        for field in ("loss", "ce_mean", "mse_mean", "grad_norm"):
            assert v2_record[field] == pytest.approx(old_record[field], abs=1e-12)
        for observed, expected in zip(
            mapper_v2.parameters(), mapper_old.parameters(), strict=True
        ):
            assert torch.equal(observed, expected)
            assert observed.grad is not None and expected.grad is not None
            assert torch.equal(observed.grad, expected.grad)
    assert target_old.calls == target_v2.calls == 24
    assert optimizer_old.zero_calls == optimizer_v2.zero_calls == 3
    assert optimizer_old.step_calls == optimizer_v2.step_calls == 3


def test_cpu_cleanup_observer_never_calls_mps(monkeypatch):
    mps_calls = []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: mps_calls.append("sync"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: mps_calls.append("empty"))
    events = []
    mapper = ToyMapper()
    MICRO.microbatch_training_step(
        mapper=mapper,
        target=ToyTarget(),
        target_tokenizer=None,
        capture={"source": torch.ones(1, 2, 2), "target": torch.zeros(1, 2, 2)},
        questions=questions(),
        optimizer=CountingOptimizer(mapper.parameters()),
        pack_teacher_forcing=pack,
        cache_from_content=cache,
        device="cpu",
        memory_observer=events.append,
    )
    assert mps_calls == []
    assert events[0] == {
        "event": "update:after-zero-grad-cleanup",
        "microbatch": None,
    }
    assert [row["event"] for row in events].count("microbatch:before-forward") == 8
    assert [row["event"] for row in events].count("microbatch:before-backward") == 8
    assert [row["event"] for row in events].count("microbatch:before-cleanup") == 8
    assert [row["event"] for row in events].count("microbatch:after-cleanup") == 8
    assert events[-1] == {"event": "update:after-step", "microbatch": None}

    events.clear()
    MICRO.release_mps_memory(
        "mps", events.append, label="runner:after-baseline", microbatch=None
    )
    assert mps_calls == ["sync", "empty"]
    assert events == [{"event": "runner:after-baseline", "microbatch": None}]


def test_nonfinite_accumulated_gradient_fails_before_optimizer_step():
    mapper = ToyMapper()
    target = ToyTarget()
    optimizer = CountingOptimizer(mapper.parameters())
    hook = mapper.weight.register_hook(
        lambda gradient: torch.full_like(gradient, float("nan"))
    )
    capture_value = {"source": torch.ones(1, 2, 2), "target": torch.zeros(1, 2, 2)}
    events = []
    try:
        with pytest.raises(FloatingPointError, match="nonfinite gradients"):
            MICRO.microbatch_training_step(
                mapper=mapper,
                target=target,
                target_tokenizer=None,
                capture=capture_value,
                questions=questions(),
                optimizer=optimizer,
                pack_teacher_forcing=pack,
                cache_from_content=cache,
                device="cpu",
                memory_observer=events.append,
            )
    finally:
        hook.remove()
    assert target.calls == 8
    assert optimizer.zero_calls == 1 and optimizer.step_calls == 0
    assert [row["event"] for row in events].count("microbatch:after-cleanup") == 8
    assert all(row["event"] != "update:after-step" for row in events)


def test_requires_exactly_eight_questions():
    mapper = ToyMapper()
    with pytest.raises(ValueError, match="exactly eight"):
        MICRO.microbatch_training_step(
            mapper=mapper,
            target=ToyTarget(),
            target_tokenizer=None,
            capture={"source": torch.ones(1, 2, 2), "target": torch.zeros(1, 2, 2)},
            questions=questions()[:7],
            optimizer=CountingOptimizer(mapper.parameters()),
            pack_teacher_forcing=pack,
            cache_from_content=cache,
            device="cpu",
        )
