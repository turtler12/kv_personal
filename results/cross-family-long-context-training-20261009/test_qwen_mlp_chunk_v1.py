from __future__ import annotations

import copy
import importlib.metadata
from typing import Any

from accelerate.hooks import ModelHook, add_hook_to_module
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP

import qwen_mlp_chunk_v1 as chunking


def _config(*, layers: int = 1) -> Qwen2Config:
    return Qwen2Config(
        vocab_size=97,
        hidden_size=16,
        intermediate_size=28,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        hidden_act="silu",
        tie_word_embeddings=False,
    )


def _mlp() -> Qwen2MLP:
    torch.manual_seed(19)
    return Qwen2MLP(_config())


def _parameter_bytes(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def test_no_grad_long_sequence_preallocated_output_matches_actual_qwen2_mlp() -> None:
    baseline = _mlp().eval()
    installed = copy.deepcopy(baseline)
    x = torch.randn(2, 2053, 16)
    before = _parameter_bytes(installed)
    with torch.no_grad():
        expected = baseline(x)
    policy = chunking.install_qwen_mlp_chunking(installed)
    assert policy == chunking.verify_qwen_mlp_chunking(installed)
    with torch.no_grad():
        actual = installed(x)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
    assert actual.shape == (2, 2053, 16)
    assert _parameter_bytes(installed).keys() == before.keys()
    assert all(torch.equal(value, before[name]) for name, value in installed.state_dict().items())
    counters = chunking.qwen_mlp_chunk_counters(installed)
    assert counters == {
        "calls": 1,
        "delegated_short_calls": 0,
        "chunked_no_grad_calls": 1,
        "chunked_grad_calls": 0,
        "original_forward_calls": 3,
        "tokens": 2053,
        "max_sequence_tokens": 2053,
    }
    assert policy["no_grad_long_sequence_mode"].startswith("one full output preallocated")
    assert policy["parameters_unchanged"] is True


def test_gradient_long_sequence_cat_preserves_inputs_and_parameter_gradients() -> None:
    baseline = _mlp()
    installed = copy.deepcopy(baseline)
    x_expected = torch.randn(1, 1025, 16, requires_grad=True)
    x_actual = x_expected.detach().clone().requires_grad_(True)
    expected = baseline(x_expected)
    expected.square().mean().backward()
    chunking.install_qwen_mlp_chunking(installed)
    actual = installed(x_actual)
    actual.square().mean().backward()
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
    torch.testing.assert_close(x_actual.grad, x_expected.grad, rtol=3e-6, atol=3e-7)
    for expected_parameter, actual_parameter in zip(
        baseline.parameters(), installed.parameters(), strict=True
    ):
        torch.testing.assert_close(
            actual_parameter.grad, expected_parameter.grad, rtol=3e-6, atol=3e-7
        )
    counters = chunking.qwen_mlp_chunk_counters(installed)
    assert counters["chunked_grad_calls"] == 1
    assert counters["original_forward_calls"] == 2


@pytest.mark.parametrize("tokens", [1, 1023, 1024])
def test_short_question_paths_delegate_one_unchanged_forward(tokens: int) -> None:
    baseline = _mlp().eval()
    installed = copy.deepcopy(baseline)
    x = torch.randn(1, tokens, 16)
    with torch.no_grad():
        expected = baseline(x)
    chunking.install_qwen_mlp_chunking(installed)
    with torch.no_grad():
        actual = installed(x)
    assert torch.equal(actual, expected)
    counters = chunking.qwen_mlp_chunk_counters(installed)
    assert counters["delegated_short_calls"] == 1
    assert counters["original_forward_calls"] == 1
    assert counters["chunked_no_grad_calls"] == 0


class CountingHook(ModelHook):
    def __init__(self) -> None:
        self.pre = 0
        self.post = 0

    def pre_forward(self, module: torch.nn.Module, *args: Any, **kwargs: Any):
        self.pre += 1
        return args, kwargs

    def post_forward(self, module: torch.nn.Module, output: Any):
        self.post += 1
        return output


def test_accelerate_dispatcher_is_preserved_and_runs_once_around_chunks() -> None:
    module = _mlp().eval()
    hook = CountingHook()
    add_hook_to_module(module, hook)
    dispatcher = module.forward
    old_forward = module._old_forward
    policy = chunking.install_qwen_mlp_chunking(module)
    assert module.forward is dispatcher
    assert module._old_forward is not old_forward
    with torch.no_grad():
        result = module(torch.randn(1, 2053, 16))
    assert result.shape == (1, 2053, 16)
    assert (hook.pre, hook.post) == (1, 1)
    assert policy["hooked_modules"] == 1
    assert chunking.qwen_mlp_chunk_counters(module)["original_forward_calls"] == 3
    removed = chunking.remove_qwen_mlp_chunking(module)
    assert module.forward is dispatcher
    assert module._old_forward is old_forward
    assert removed["hooked_modules"] == 1


def test_reset_counters_and_reversible_nonhook_installation() -> None:
    module = _mlp().eval()
    original = module.forward
    chunking.install_qwen_mlp_chunking(module)
    with torch.no_grad():
        module(torch.randn(1, 1025, 16))
    assert chunking.qwen_mlp_chunk_counters(module)["calls"] == 1
    chunking.reset_qwen_mlp_chunk_counters(module)
    assert chunking.qwen_mlp_chunk_counters(module) == {
        "calls": 0,
        "delegated_short_calls": 0,
        "chunked_no_grad_calls": 0,
        "chunked_grad_calls": 0,
        "original_forward_calls": 0,
        "tokens": 0,
        "max_sequence_tokens": 0,
    }
    chunking.remove_qwen_mlp_chunking(module)
    assert module.forward.__func__ is original.__func__
    assert module.forward.__self__ is original.__self__
    with pytest.raises(ValueError, match="not installed"):
        chunking.verify_qwen_mlp_chunking(module)


def test_repeat_and_mixed_installations_are_rejected_on_tiny_qwen2() -> None:
    model = Qwen2ForCausalLM(_config(layers=2))
    modules = [module for module in model.modules() if type(module) is Qwen2MLP]
    assert len(modules) == 2
    chunking.install_qwen_mlp_chunking(modules[0])
    with pytest.raises(ValueError, match="mixed"):
        chunking.install_qwen_mlp_chunking(model)
    with pytest.raises(ValueError, match="already installed"):
        chunking.install_qwen_mlp_chunking(modules[0])


def test_actual_tiny_qwen2_forward_cache_and_logits_are_preserved() -> None:
    torch.manual_seed(31)
    baseline = Qwen2ForCausalLM(_config(layers=1)).eval()
    installed = copy.deepcopy(baseline)
    input_ids = torch.randint(0, 97, (1, 1025))
    with torch.no_grad():
        expected = baseline(input_ids=input_ids, use_cache=True)
    proof = chunking.install_qwen_mlp_chunking(installed)
    with torch.no_grad():
        actual = installed(input_ids=input_ids, use_cache=True)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=3e-5, atol=3e-6)
    assert actual.past_key_values.get_seq_length() == expected.past_key_values.get_seq_length() == 1025
    assert proof["modules"] == 1
    assert chunking.qwen_mlp_chunk_counters(installed)["chunked_no_grad_calls"] == 1


def test_version_method_shape_and_input_mutations_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _mlp()
    actual_version = importlib.metadata.version
    monkeypatch.setattr(
        chunking.importlib.metadata,
        "version",
        lambda name: "4.58.0" if name == "transformers" else actual_version(name),
    )
    with pytest.raises(ValueError, match="4.57.3 exactly"):
        chunking.install_qwen_mlp_chunking(module)
    monkeypatch.undo()

    chunking.install_qwen_mlp_chunking(module)
    module.hidden_size += 1
    with pytest.raises(ValueError, match="shape differs"):
        chunking.verify_qwen_mlp_chunking(module)
    module.hidden_size -= 1
    module.forward = lambda x: x
    with pytest.raises(ValueError, match="wrapper was replaced"):
        chunking.verify_qwen_mlp_chunking(module)

    clean = _mlp()
    chunking.install_qwen_mlp_chunking(clean)
    with pytest.raises(ValueError, match="nonempty"):
        clean(torch.randn(3, 16))


def test_no_global_class_patch_and_strict_chunk_size() -> None:
    class_forward = Qwen2MLP.forward
    module = _mlp()
    with pytest.raises(ValueError, match="exactly 1024"):
        chunking.install_qwen_mlp_chunking(module, chunk_tokens=512)
    proof = chunking.install_qwen_mlp_chunking(module)
    assert Qwen2MLP.forward is class_forward
    assert proof["class_patch_used"] is False
    assert proof["core_forward_sha256"] == chunking.CORE_FORWARD_SHA256
