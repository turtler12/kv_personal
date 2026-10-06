from __future__ import annotations

import gc
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
import weakref

import pytest
import torch


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import attention_response_objective_v1 as objective  # noqa: E402
import neighbor_margin_objective_v1 as neighbor  # noqa: E402
from router.research.real_kv_transfer.cross_family_training import (  # noqa: E402
    enumerate_training_questions, pack_teacher_forcing,
)


class ToyCache:
    def __init__(self, layers: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.layers = layers


def cache_pairs(cache: ToyCache) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple(cache.layers)


def dynamic_cache(layers) -> ToyCache:
    # Match the production dynamic(pairs): exactly one clone of each K and V.
    return ToyCache([(key.clone(), value.clone()) for key, value in layers])


def expand_questions(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expanded = []
    for case in cases:
        wrong_facts = dict(re.findall(r"The (\w+) box is (\w+)\.", case["wrong_prefix"]))
        for index, question in enumerate(enumerate_training_questions(case)):
            match = re.search(r"What color is the (\w+) box\?", question["suffix"])
            assert match is not None
            name = match.group(1)
            expanded.append({**question, "id": f"{case['id']}-q{index}",
                             "wrong_answer": wrong_facts[name]})
    return expanded


class Tokenizer:
    pad_token_id = 0
    colors = {"red": 11, "blue": 12, "green": 13, "orange": 14, "purple": 15, "white": 16}

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        if text in self.colors:
            return [self.colors[text]]
        for color, token in self.colors.items():
            if text.endswith(color):
                return self.encode(text[:-len(color)], add_special_tokens=False) + [token]
        match = re.search(r"What color is the box(\d+) box\?", text)
        assert match, text
        return [3, 4] + [5] * int(match.group(1)) + [6]


def context(name: str, colors: list[str]) -> dict[str, Any]:
    prefix = "\n".join(f"The box{index} box is {color}." for index, color in enumerate(colors))
    return {
        "id": name, "prefix": prefix, "wrong_prefix": prefix,
        "suffix": "What color is the box0 box?", "answer": colors[0],
    }


ORIGINAL = context("original", ["red", "red", "blue", "blue", "green", "green", "orange", "orange"])
SWAPPED = context("swapped", ["orange", "purple", "white", "red", "blue", "green", "orange", "purple"])


class ToyMapper(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.4), requires_grad=False)
        self.bias = torch.nn.Parameter(torch.tensor(0.05), requires_grad=False)
        self.down = torch.nn.Parameter(torch.tensor(0.15))
        self.up = torch.nn.Parameter(torch.tensor(0.2))
        self.register_buffer("y_scale", torch.ones(1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * self.weight + torch.nn.functional.silu(value * self.down) * self.up + self.bias


class ToyLayer(torch.nn.Module):
    self_attn: Any

    def __init__(self) -> None:
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.o_proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.self_attn.o_proj.weight.copy_(torch.eye(4, dtype=torch.bfloat16))


class ToyReceiver(torch.nn.Module):
    dtype = torch.bfloat16
    model: Any

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=80, hidden_size=4)
        self.generation_config = SimpleNamespace(eos_token_id=[2, 31])
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([ToyLayer() for _ in range(80)])
        self.register_buffer("coefficients", torch.linspace(-0.3, 0.3, 128).reshape(4, 32))
        self.prefix_forwards = 0
        self.suffix_forwards = 0
        self.native_refs: list[Any] = []
        self.native_pointers: list[int] = []
        self.teacher_starts: list[tuple[float, int]] = []
        self.teacher_inputs: list[list[torch.Tensor]] = []
        self.grad_modes: list[bool] = []
        self.inject: str | None = None

    def forward(self, *, input_ids: torch.Tensor, past_key_values=None,
                logits_to_keep=1, **kwargs: Any) -> Any:
        del kwargs
        if past_key_values is None:
            self.prefix_forwards += 1
            length = input_ids.shape[1]
            offset = float(input_ids[0, 0]) / 64.0
            layers = []
            for layer in range(80):
                key = (torch.arange(4).float() * 0.05 + offset + layer / 256.0)
                value = key + 0.5
                layers.append((key.to(torch.bfloat16).reshape(1, 1, 1, 4).expand(1, 1, length, 4),
                               value.to(torch.bfloat16).reshape(1, 1, 1, 4).expand(1, 1, length, 4)))
            cache = dynamic_cache(layers)
            self.native_refs.append(weakref.ref(cache))
            self.native_pointers.append(cache_pairs(cache)[0][0].data_ptr())
            return SimpleNamespace(past_key_values=cache, logits=torch.zeros(1, 1, 32))
        self.suffix_forwards += 1
        self.grad_modes.append(torch.is_grad_enabled())
        cache_layers = cache_pairs(past_key_values)
        if not torch.is_grad_enabled():
            self.teacher_starts.append((float(cache_layers[0][0][0, 0, 0, 0]),
                                        cache_layers[0][0].data_ptr()))
        observed = []
        position = torch.arange(input_ids.shape[1]).float()
        hidden = None
        for index, (layer, (key, value)) in enumerate(zip(self.model.layers, cache_layers, strict=True)):
            k, v = key.float().mean(), value.float().mean()
            signal = torch.stack((k + 0.03 * position, v - 0.02 * position,
                                  k - v + input_ids[0].float() * 0.01,
                                  1.0 + position * 0.02), dim=-1)[None].to(torch.bfloat16)
            if self.inject == "nonfinite" and index == 5:
                signal = signal.clone()
                signal[0, -1, 0] = float("nan")
            if self.inject == "shape" and index == 5:
                signal = signal[:, :-1]
            if self.inject == "exception" and index == 5:
                raise RuntimeError("injected receiver failure")
            observed.append(signal.detach().clone())
            if self.inject == "missing" and index == 5:
                continue
            hidden = layer.self_attn.o_proj(signal)
            if self.inject == "duplicate" and index == 5:
                layer.self_attn.o_proj(signal)
        if not torch.is_grad_enabled():
            self.teacher_inputs.append(observed)
            # Detect accidental reuse of a question's mutable cache on its successor.
            cache_layers[0][0].add_(17)
        assert hidden is not None
        logits = hidden[:, -logits_to_keep:].float() @ self.coefficients
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


class ToyRuntime:
    def __init__(self) -> None:
        self.mapper = ToyMapper()
        self.source = torch.nn.Linear(1, 1).eval().requires_grad_(False)
        self.target = ToyReceiver().eval().requires_grad_(False)
        self.target_tokenizer = Tokenizer()
        self.mapper_device = self.target_input_device = torch.device("cpu")

    def target_ids(self, prefix: str) -> torch.Tensor:
        match = re.search(r"The box0 box is (\w+)\.", prefix)
        assert match is not None
        color = match.group(1)
        return torch.tensor([[self.target_tokenizer.colors[color], 3, 4]])

    def capture_source(self, prefix: str, **kwargs: Any) -> Any:
        offset = float(self.target_ids(prefix)[0, 0]) / 100.0
        features = torch.linspace(0.05, 0.4, 8)[None, None].expand(80, 3, 8) + offset
        return SimpleNamespace(features=features, source_tokens=3, target_tokens=3)


@pytest.fixture(autouse=True)
def toy_cache_helpers(monkeypatch):
    def content(cache, _model, device):
        return torch.stack([
            torch.cat((key[0, 0], value[0, 0]), dim=-1).float()
            for key, value in cache_pairs(cache)
        ]).to(device)

    def build(prediction, _model, *, normalize_keys=False):
        assert normalize_keys is False
        return dynamic_cache([
            (layer[:, :4][None, None].to(torch.bfloat16),
             layer[:, 4:][None, None].to(torch.bfloat16))
            for layer in prediction
        ])

    # The local test runtime has torch but no transformers. Limit these doubles
    # to this test; real cache/RoPE/receiver integration remains an 8K GPU smoke.
    prefix = "router.research.real_kv_transfer."
    for name, functions in {
        "cross_family_multigpu": {
            "_capture_content_to_device": content, "build_cache_from_content": build,
        },
        "cross_family_prefill": {"dynamic": dynamic_cache, "pairs": cache_pairs},
        "cross_family_scale_data": {"expand_questions": expand_questions},
    }.items():
        module = ModuleType(prefix + name)
        for key, value in functions.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, prefix + name, module)


def assert_no_hooks(runtime: ToyRuntime) -> None:
    assert all(not layer.self_attn.o_proj._forward_pre_hooks for layer in runtime.target.model.layers)


def test_capture_uses_one_prefix_fresh_caches_and_exact_supervised_positions() -> None:
    runtime = ToyRuntime()
    capture = objective.capture_training_case(runtime, ORIGINAL)
    assert runtime.target.prefix_forwards == 1
    assert runtime.target.suffix_forwards == 8
    assert runtime.target.grad_modes == [False] * 8
    starts = runtime.target.teacher_starts
    assert len({value for value, _ in starts}) == 1
    assert all(pointer != runtime.target.native_pointers[0] for _, pointer in starts)
    questions = expand_questions([ORIGINAL])
    for index, question in enumerate(questions):
        batch = pack_teacher_forcing(runtime.target_tokenizer, [question], "cpu", 2)
        positions = torch.nonzero(batch["labels"][0] != -100).flatten().tolist()
        assert capture["teacher_attention_audit"]["positions"][index] == positions
        for layer, actual in enumerate(capture["teacher_attention"][index]):
            expected = runtime.target.teacher_inputs[index][layer][0, positions].float()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert actual.shape == (2, 4)
            assert actual.dtype == torch.float32 and actual.device.type == "cpu"
            assert actual.requires_grad is False and actual.grad_fn is None
    audit = capture["teacher_attention_audit"]
    assert audit["prefix_forwards"] == 1 and audit["suffix_forwards"] == 8
    assert audit["layer_position_vectors"] == 1280
    assert audit["finite"] and audit["detached"] and not audit["native_cache_retained"]
    assert set(capture) == {
        "source", "target", "case_id", "source_tokens", "target_tokens",
        "teacher_attention", "teacher_attention_audit",
    }
    gc.collect()
    assert all(reference() is None for reference in runtime.target.native_refs)
    assert_no_hooks(runtime)


@pytest.mark.parametrize("mutation,exception,match", [
    ("exception", RuntimeError, "injected receiver failure"),
    ("missing", ValueError, "layer coverage"),
    ("duplicate", ValueError, "more than once"),
    ("shape", ValueError, "input shape"),
    ("nonfinite", FloatingPointError, "nonfinite attention"),
])
def test_capture_cleans_hooks_when_receiver_or_contract_fails(mutation, exception, match) -> None:
    runtime = ToyRuntime()
    runtime.target.inject = mutation
    with pytest.raises(exception, match=match):
        objective.capture_training_case(runtime, ORIGINAL)
    assert_no_hooks(runtime)


def test_capture_refuses_wrong_layer_count_and_teacher_dtype() -> None:
    runtime = ToyRuntime()
    runtime.target.config.num_hidden_layers = 79
    with pytest.raises(ValueError, match="80 receiver layers"):
        objective.capture_training_case(runtime, ORIGINAL)
    assert runtime.target.prefix_forwards == 0
    runtime.target.config.num_hidden_layers = 80
    runtime.target.dtype = torch.float32
    with pytest.raises(ValueError, match="teacher must use BF16"):
        objective.capture_training_case(runtime, ORIGINAL)


def test_positions_rejects_missing_or_wrong_eos_supervision() -> None:
    batch = pack_teacher_forcing(Tokenizer(), [ORIGINAL], "cpu", 2)
    assert objective._positions(batch, 2) == (2, 3)
    batch["labels"][0, -1] = -100
    with pytest.raises(ValueError, match="answer/EOS"):
        objective._positions(batch, 2)
    batch["labels"][0, -1] = 31
    with pytest.raises(ValueError, match="answer/EOS"):
        objective._positions(batch, 2)


def test_cosine_loss_averages_layers_positions_and_detaches_teacher() -> None:
    student = [torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True) for _ in range(80)]
    teacher = [
        torch.tensor([[0.0, 1.0], [0.0, 1.0]], requires_grad=True) if index < 40
        else torch.tensor([[-1.0, 0.0], [0.0, -1.0]], requires_grad=True)
        for index in range(80)
    ]
    loss = objective.attention_response_loss(student, teacher, "cpu")
    assert loss.item() == pytest.approx(1.25)
    loss.backward()
    assert all(value.grad is None for value in teacher)
    assert student[0].grad is not None and student[0].grad[0, 1] != 0
    assert student[0].grad[0, 1].item() == pytest.approx(-1.0 / 160.0)


def update(*, attention_weight: float, old: bool = False):
    runtime = ToyRuntime()
    original = objective.capture_training_case(runtime, ORIGINAL)
    swapped = objective.capture_training_case(runtime, SWAPPED)
    optimizer = torch.optim.SGD([runtime.mapper.down, runtime.mapper.up], lr=0.01)
    args: dict[str, Any] = dict(counterfactual=(SWAPPED, swapped), mse_weight=0.05,
                                margin_weight=0.1, margin=1.0)
    if old:
        metrics = neighbor.train_update(runtime, ORIGINAL, original, optimizer, **args)
    else:
        metrics = objective.train_update(runtime, ORIGINAL, original, optimizer,
                                         attention_weight=attention_weight, **args)
    assert runtime.mapper.down.grad is not None and runtime.mapper.up.grad is not None
    grads = torch.stack([runtime.mapper.down.grad, runtime.mapper.up.grad]).detach().clone()
    parameters = torch.stack([runtime.mapper.down, runtime.mapper.up]).detach().clone()
    assert all(parameter.grad is None for model in (runtime.source, runtime.target)
               for parameter in model.parameters())
    assert runtime.mapper.weight.grad is None and runtime.mapper.bias.grad is None
    assert_no_hooks(runtime)
    return metrics, grads, parameters, runtime


def test_zero_attention_weight_preserves_actual_neighbor_loss_gradient_and_update() -> None:
    old, old_gradient, old_parameters, _ = update(attention_weight=0.0, old=True)
    new, new_gradient, new_parameters, runtime = update(attention_weight=0.0)
    for name in old:
        assert new[name] == pytest.approx(old[name], abs=1e-7)
    torch.testing.assert_close(new_gradient, old_gradient, rtol=0, atol=1e-7)
    torch.testing.assert_close(new_parameters, old_parameters, rtol=0, atol=1e-7)
    assert runtime.target.prefix_forwards == 2
    assert runtime.target.suffix_forwards == 32  # 16 native teacher + 16 existing student.


def test_attention_term_reaches_mapper_and_reports_reconstructable_averages(monkeypatch) -> None:
    baseline, baseline_gradient, _, _ = update(attention_weight=0.0)
    per_question = []
    actual_loss = objective.attention_response_loss

    def record(*args, **kwargs):
        loss = actual_loss(*args, **kwargs)
        per_question.append(float(loss.detach()))
        return loss

    monkeypatch.setattr(objective, "attention_response_loss", record)
    metrics, gradient, _, runtime = update(attention_weight=0.05)
    expected = 0.5 * (sum(per_question[:8]) / 8 + sum(per_question[8:]) / 8)
    assert len(per_question) == 16
    assert metrics["attention_response"] == pytest.approx(expected)
    assert metrics["loss"] == pytest.approx(baseline["loss"] + 0.05 * expected)
    assert not torch.equal(gradient, baseline_gradient)
    assert metrics["attention_supervised_positions"] == 32
    assert metrics["teacher_prefix_forwards"] == 2
    assert metrics["teacher_suffix_forwards"] == 16
    assert metrics["teacher_layer_position_vectors"] == 2560
    assert metrics["teacher_attention_finite"] and metrics["teacher_attention_detached"]
    assert not metrics["native_cache_retained"]
    assert metrics["attention_cosine_eps"] == 1e-8 and metrics["attention_layers"] == 80
    assert runtime.mapper.weight.item() == pytest.approx(0.4)
    assert runtime.mapper.bias.item() == pytest.approx(0.05)


@pytest.mark.parametrize("mutation", ["positions", "case", "detached", "finite", "layer"])
def test_update_refuses_unbound_or_malformed_teacher_capture(mutation) -> None:
    runtime = ToyRuntime()
    original = objective.capture_training_case(runtime, ORIGINAL)
    swapped = objective.capture_training_case(runtime, SWAPPED)
    if mutation == "positions":
        original["teacher_attention_audit"]["positions"][0] = [0, 1]
    elif mutation == "case":
        original["case_id"] = "unrelated"
    elif mutation == "detached":
        original["teacher_attention"][0][0].requires_grad_(True)
    elif mutation == "finite":
        original["teacher_attention"][0][0][0, 0] = float("nan")
    elif mutation == "layer":
        original["teacher_attention"][0].pop()
    optimizer = torch.optim.SGD([runtime.mapper.down, runtime.mapper.up], lr=0.01)
    before = runtime.mapper.down.detach().clone()
    with pytest.raises((ValueError, FloatingPointError), match="teacher attention"):
        objective.train_update(runtime, ORIGINAL, original, optimizer,
                               counterfactual=(SWAPPED, swapped))
    assert torch.equal(runtime.mapper.down, before)
    assert_no_hooks(runtime)


def test_student_failure_removes_hooks_without_optimizer_step() -> None:
    runtime = ToyRuntime()
    original = objective.capture_training_case(runtime, ORIGINAL)
    swapped = objective.capture_training_case(runtime, SWAPPED)
    runtime.target.inject = "exception"
    optimizer = torch.optim.SGD([runtime.mapper.down, runtime.mapper.up], lr=0.01)
    before = runtime.mapper.down.detach().clone()
    with pytest.raises(RuntimeError, match="injected receiver failure"):
        objective.train_update(runtime, ORIGINAL, original, optimizer,
                               counterfactual=(SWAPPED, swapped))
    assert torch.equal(runtime.mapper.down, before)
    assert_no_hooks(runtime)
