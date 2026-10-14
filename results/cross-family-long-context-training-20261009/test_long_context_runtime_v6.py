"""Focused CPU contracts for the placement-only runtime-v6 successor."""

from __future__ import annotations

import inspect
from types import MethodType, SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn
import transformers
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP

import long_context_runtime_v3
import long_context_runtime_v6 as runtime


@pytest.fixture(autouse=True)
def default_bf16_reduction_policy():
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    yield
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


def test_fixed_map_has_exact_counts_coverage_and_contiguous_boundaries() -> None:
    mapping = runtime.contiguous_rebalanced_qwen_device_map(80)
    layers = [mapping[f"model.layers.{index}"] for index in range(80)]
    assert mapping["model.embed_tokens"] == 1
    assert mapping["model.norm"] == mapping["lm_head"] == 7
    assert [layers.count(device) for device in range(1, 8)] == [10, 12, 12, 12, 12, 11, 11]
    assert layers == [
        device
        for device, count in zip(range(1, 8), runtime.QWEN_LAYER_COUNTS, strict=True)
        for _ in range(count)
    ]
    assert set(mapping) == {
        "model.embed_tokens",
        "model.norm",
        "lm_head",
        *(f"model.layers.{index}" for index in range(80)),
    }
    for invalid in (0, 79, 81, True):
        with pytest.raises(ValueError, match="exactly 80"):
            runtime.contiguous_rebalanced_qwen_device_map(invalid)


def test_all_nonplacement_operations_are_identical_v3_exports() -> None:
    for name in (
        "build_mapped_cache_chunked",
        "capture_cache_content_cpu",
        "capture_training_pair_cpu",
        "hardest_color_hinge",
        "prefill_content_cpu",
        "qwen_yarn_config",
        "streamed_four_context_update",
        "token_overlap_plan",
    ):
        assert getattr(runtime, name) is getattr(long_context_runtime_v3, name)


class FakeModel:
    def __init__(self, config: Any, device_map: dict[str, int]) -> None:
        self.config = config
        self.hf_device_map = device_map

    def eval(self) -> "FakeModel":
        return self

    def requires_grad_(self, value: bool) -> "FakeModel":
        assert value is False
        return self


class FakeMapper:
    def to(self, device: str) -> "FakeMapper":
        assert device == "cuda:0"
        return self


@pytest.mark.parametrize("cuda_initialized", [False, True])
def test_mock_loader_uses_exact_v3_kwargs_with_only_new_target_map(
    monkeypatch: pytest.MonkeyPatch, cuda_initialized: bool
) -> None:
    base = SimpleNamespace(
        model_type="qwen2", max_position_embeddings=32768, num_hidden_layers=80
    )
    calls: list[tuple[str, dict[str, Any]]] = []

    def config_load(path: str, **kwargs: Any) -> Any:
        assert path == "target"
        assert kwargs == {"trust_remote_code": False, "local_files_only": True}
        return base

    def model_load(path: str, **kwargs: Any) -> FakeModel:
        calls.append((path, kwargs))
        if path == "source":
            config = SimpleNamespace(
                num_key_value_heads=2,
                hidden_size=16,
                num_attention_heads=2,
                num_hidden_layers=32,
                _attn_implementation="sdpa",
            )
        else:
            config = kwargs["config"]
            config.num_key_value_heads = 2
            config.hidden_size = 16
            config.num_attention_heads = 2
            config._attn_implementation = runtime.ATTENTION_ALIAS
        return FakeModel(config, kwargs["device_map"])

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", config_load)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", model_load)
    monkeypatch.setattr(runtime, "register_attention_recompute", lambda: {"registered": True})
    monkeypatch.setattr(
        runtime.predecessor,
        "attention_recompute_registration",
        lambda: {"registered": True, "mask_is_sdpa_mask": True},
    )
    monkeypatch.setattr(runtime.predecessor, "configure_residual_only", lambda mapper: None)
    monkeypatch.setattr(runtime.predecessor, "CacheTranslator", lambda *args: FakeMapper())
    monkeypatch.setattr(runtime.torch.cuda, "is_initialized", lambda: cuda_initialized)
    loaded = runtime.LongContextRuntime.from_pretrained("source", "target")
    assert loaded.target_device_map == runtime.contiguous_rebalanced_qwen_device_map(80)
    assert len(calls) == 2
    source_call, target_call = calls
    assert source_call[0] == "source"
    assert source_call[1] == {
        "torch_dtype": torch.bfloat16,
        "device_map": {"": 0},
        "trust_remote_code": False,
        "local_files_only": True,
        "attn_implementation": "sdpa",
    }
    assert target_call[0] == "target"
    assert target_call[1]["torch_dtype"] == torch.bfloat16
    assert target_call[1]["device_map"] == runtime.contiguous_rebalanced_qwen_device_map(80)
    assert target_call[1]["trust_remote_code"] is False
    assert target_call[1]["local_files_only"] is True
    assert target_call[1]["attn_implementation"] == runtime.ATTENTION_ALIAS
    assert target_call[1]["config"].rope_scaling == {
        "rope_type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 32768,
    }


def test_loader_refuses_changed_bf16_policy_before_any_model_or_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: pytest.fail("model config read before policy admission"),
    )
    with pytest.raises(ValueError, match="default BF16 reduction policy"):
        runtime.LongContextRuntime.from_pretrained("source", "target")


def _hooked_target() -> Any:
    config = Qwen2Config(hidden_size=8, intermediate_size=16)
    layers = nn.ModuleList()
    counts = runtime.QWEN_LAYER_COUNTS
    devices = [device for device, count in zip(range(1, 8), counts, strict=True) for _ in range(count)]
    for device in devices:
        mlp = Qwen2MLP(config)
        mlp_any: Any = mlp
        mlp_any._old_forward = mlp.forward
        mlp_any._hf_hook = SimpleNamespace(execution_device=device)

        def dispatched(self: Any, x: torch.Tensor) -> torch.Tensor:
            return self._old_forward(x)

        mlp_any.forward = MethodType(dispatched, mlp)
        layer = nn.Module()
        layer.add_module("mlp", mlp)
        layers.append(layer)
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


def test_original_qwen_mlp_and_hook_proof_rejects_chunk_or_missing_hook() -> None:
    target = _hooked_target()
    proof = runtime._verify_original_qwen_mlps(target)
    assert proof["layers"] == 80
    assert proof["chunk_wrapper_installed"] is False
    assert len(proof["hooked_original_forward_layers"]) == 80
    target.model.layers[0].mlp._qwen_mlp_chunk_v1 = {}
    with pytest.raises(ValueError, match="original/hook"):
        runtime._verify_original_qwen_mlps(target)
    del target.model.layers[0].mlp._qwen_mlp_chunk_v1
    del target.model.layers[0].mlp._hf_hook
    with pytest.raises(ValueError, match="original/hook"):
        runtime._verify_original_qwen_mlps(target)


def test_verifier_rejects_stale_source_hf_map_when_parameters_moved() -> None:
    source = SimpleNamespace(
        hf_device_map={"": 0},
        parameters=lambda: iter([SimpleNamespace(device=torch.device("cuda:1"))]),
    )
    target = SimpleNamespace(
        config=SimpleNamespace(
            max_position_embeddings=65536,
            rope_scaling={
                "rope_type": "yarn",
                "factor": 2.0,
                "original_max_position_embeddings": 32768,
            },
        )
    )
    candidate = cast(
        runtime.LongContextRuntime,
        SimpleNamespace(
            source=source,
            target=target,
            target_device_map=runtime.contiguous_rebalanced_qwen_device_map(80),
        ),
    )
    with pytest.raises(ValueError, match="model/configuration binding differs"):
        runtime.verify_rebalanced_runtime(
            candidate,
            {"target_runtime_config": runtime.EXPECTED_TARGET_RUNTIME},
        )


def test_loader_source_explicitly_preserves_attention_and_yarn_contract() -> None:
    source = inspect.getsource(runtime.LongContextRuntime.from_pretrained)
    assert 'attn_implementation="sdpa"' in source
    assert "attn_implementation=ATTENTION_ALIAS" in source
    assert "qwen_yarn_config(target_base)" in source
    assert "contiguous_rebalanced_qwen_device_map(80)" in source
    assert "allow_bf16_reduced_precision_reduction" not in source


def test_live_attention_counters_are_observations_not_method_identity() -> None:
    original = {"registered": True, "mask_is_sdpa_mask": True,
                "attention_callable": "sdpa_recompute_kv_forward", "version": 1,
                "counters": {"wrapper_calls": 0, "native_calls": 0}}
    after_capture = {**original, "counters": {"wrapper_calls": 80, "native_calls": 80}}
    runtime._verify_attention_provenance(original, after_capture)
    after_backward = {**original, "counters": {"wrapper_calls": 2880, "recompute_calls": 2560}}
    runtime._verify_attention_provenance(original, after_backward)


@pytest.mark.parametrize("changed", [
    {"registered": False}, {"mask_is_sdpa_mask": False},
    {"attention_callable": "different_forward"}, {"version": 2},
    {"unexpected_policy": True},
])
def test_counter_fix_still_rejects_changed_attention_identity(changed: dict[str, Any]) -> None:
    original = {"registered": True, "mask_is_sdpa_mask": True,
                "attention_callable": "sdpa_recompute_kv_forward", "version": 1,
                "counters": {"wrapper_calls": 0}}
    with pytest.raises(ValueError, match="provenance differs"):
        runtime._verify_attention_provenance(original, {**original, **changed})
