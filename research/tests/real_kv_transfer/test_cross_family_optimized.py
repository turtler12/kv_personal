# pyright: reportMissingImports=false
"""Focused CPU tests for separable serial prefill optimizations."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import research.router.research.real_kv_transfer.cross_family_optimized as optimized  # noqa: E402

from transformers import (  # noqa: E402
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from research.router.research.real_kv_transfer.cross_family_multigpu import (  # noqa: E402
    CrossFamilyMultiGpuRuntime,
    build_cache_from_content,
)
from research.router.research.real_kv_transfer.cross_family_optimized import (  # noqa: E402
    SERIAL_VARIANTS,
    FoldedCacheTranslator,
    OptimizedSerialRuntime,
    SerialOptimizationConfig,
    build_cache_batched,
    make_serial_variant,
    mapper_precision,
)
from research.router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402
    CacheTranslator,
    pairs,
)


class _SpanTokenizer:
    def __init__(self, width: int) -> None:
        self.width = width

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
    ) -> dict[str, object]:
        assert not add_special_tokens
        assert return_offsets_mapping
        offsets = [
            (start, min(len(text), start + self.width))
            for start in range(0, len(text), self.width)
        ]
        return {
            "input_ids": [3 + index for index in range(len(offsets))],
            "offset_mapping": offsets,
        }

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [
            3 + index
            for index, _ in enumerate(range(0, len(text), self.width))
        ]


def _tiny_llama() -> LlamaForCausalLM:
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _tiny_qwen() -> Qwen3ForCausalLM:
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            rope_theta=1_000_000.0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _runtime() -> CrossFamilyMultiGpuRuntime:
    return CrossFamilyMultiGpuRuntime(
        _tiny_llama(),
        _tiny_qwen(),
        _SpanTokenizer(2),
        _SpanTokenizer(3),
        source_device="cpu",
        mapper_device="cpu",
        rank=4,
    )


def _randomize_mapper(mapper: CacheTranslator) -> None:
    with torch.no_grad():
        mapper.x_mean.normal_(0, 0.2)
        mapper.x_scale.uniform_(0.5, 1.5)
        mapper.y_mean.normal_(0, 0.2)
        mapper.y_scale.uniform_(0.5, 1.5)
        mapper.weight.normal_(0, 0.1)
        mapper.bias.normal_(0, 0.1)
        mapper.down.normal_(0, 0.1)
        mapper.up.normal_(0, 0.1)


def test_folded_fp32_mapper_matches_reference_with_nontrivial_normalization() -> None:
    torch.manual_seed(201)
    mapper = CacheTranslator(2, 16, 3, 32, rank=4)
    _randomize_mapper(mapper)
    aligned = torch.randn(2, 5, 16)
    expected = mapper(aligned)
    folded = FoldedCacheTranslator(mapper, torch.float32)(aligned)
    torch.testing.assert_close(folded, expected, rtol=2e-5, atol=2e-6)


def test_folded_bf16_mapper_is_finite_close_and_does_not_mutate_checkpoint() -> None:
    torch.manual_seed(203)
    mapper = CacheTranslator(2, 16, 3, 32, rank=4)
    _randomize_mapper(mapper)
    state = {name: value.detach().clone() for name, value in mapper.state_dict().items()}
    aligned = torch.randn(2, 5, 16)
    expected = mapper(aligned)
    folded = FoldedCacheTranslator(mapper, torch.bfloat16)(aligned)
    assert folded.dtype == torch.bfloat16
    assert torch.isfinite(folded).all()
    torch.testing.assert_close(folded.float(), expected, rtol=0.025, atol=0.025)
    for name, value in mapper.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_folded_mapper_chunking_matches_full_with_partial_last_chunk(dtype) -> None:
    torch.manual_seed(204)
    mapper = CacheTranslator(3, 16, 5, 32, rank=4)
    _randomize_mapper(mapper)
    aligned = torch.randn(3, 7, 16)
    full = FoldedCacheTranslator(mapper, dtype)(aligned)
    chunked = FoldedCacheTranslator(
        mapper, dtype, layer_chunk_size=2
    )(aligned)
    assert chunked.shape == (5, 7, 32)
    assert chunked.dtype == dtype
    torch.testing.assert_close(chunked, full, rtol=0, atol=0)


def test_batched_cache_matches_reference_and_preserves_prediction_gradient() -> None:
    torch.manual_seed(205)
    target = _tiny_qwen().requires_grad_(False)
    reference_prediction = torch.randn(3, 5, 32, requires_grad=True)
    batched_prediction = reference_prediction.detach().clone().requires_grad_(True)
    chunked_prediction = reference_prediction.detach().clone().requires_grad_(True)
    reference = build_cache_from_content(reference_prediction, target)
    batched = build_cache_batched(batched_prediction, target)
    chunked = build_cache_batched(
        chunked_prediction, target, layer_chunk_size=2
    )
    for (expected_key, expected_value), (key, value) in zip(
        pairs(reference), pairs(batched), strict=True
    ):
        torch.testing.assert_close(key, expected_key, rtol=0, atol=0)
        torch.testing.assert_close(value, expected_value, rtol=0, atol=0)
    for (expected_key, expected_value), (key, value) in zip(
        pairs(batched), pairs(chunked), strict=True
    ):
        assert key.dtype == expected_key.dtype
        assert value.dtype == expected_value.dtype
        assert key.shape == expected_key.shape
        assert value.shape == expected_value.shape
        torch.testing.assert_close(key, expected_key, rtol=0, atol=0)
        torch.testing.assert_close(value, expected_value, rtol=0, atol=0)
    reference_loss = torch.stack(
        [key.square().sum() + value.square().sum() for key, value in pairs(reference)]
    ).sum()
    batched_loss = torch.stack(
        [key.square().sum() + value.square().sum() for key, value in pairs(batched)]
    ).sum()
    chunked_loss = torch.stack(
        [key.square().sum() + value.square().sum() for key, value in pairs(chunked)]
    ).sum()
    reference_loss.backward()
    batched_loss.backward()
    chunked_loss.backward()
    torch.testing.assert_close(
        batched_prediction.grad, reference_prediction.grad, rtol=1e-6, atol=1e-7
    )
    torch.testing.assert_close(
        chunked_prediction.grad, batched_prediction.grad, rtol=1e-6, atol=1e-7
    )


def test_chunked_cache_preserves_device_groups_and_reuses_rotary(monkeypatch) -> None:
    target = _tiny_qwen().requires_grad_(False)
    prediction = torch.randn(3, 5, 32)
    devices = (torch.device("cpu:0"), torch.device("cpu:1"), torch.device("cpu:1"))
    calls: list[Any] = []
    original_rotary = optimized._rotary_cos_sin

    monkeypatch.setattr(
        optimized,
        "_target_layer_device",
        lambda model, index: devices[index],
    )

    def recorded_rotary(model, length, *, output_device):
        calls.append(output_device)
        return original_rotary(model, length, output_device=torch.device("cpu"))

    monkeypatch.setattr(optimized, "_rotary_cos_sin", recorded_rotary)
    cache = build_cache_batched(prediction, target, layer_chunk_size=1)
    assert len(pairs(cache)) == 3
    assert calls == [torch.device("cpu:0"), torch.device("cpu:1")]


def test_metadata_overlap_capture_matches_reference_on_unseen_prefix() -> None:
    torch.manual_seed(207)
    runtime = _runtime()
    expected = runtime.capture_source("abcdefghijkl")
    with OptimizedSerialRuntime(
        runtime,
        SerialOptimizationConfig(metadata_overlap=True),
        source_fingerprint="source-test-v1",
        target_fingerprint="target-test-v1",
        renderer_version="test-v1",
    ) as optimized:
        actual = optimized.capture_source("abcdefghijkl")
        torch.testing.assert_close(actual.features, expected.features, rtol=0, atol=0)
        assert actual.source_tokens == expected.source_tokens
        assert actual.target_tokens == expected.target_tokens
        assert optimized.preprocessor is not None
        assert optimized.preprocessor.stats["misses"] == 1


def test_sparse_capture_matches_dense_and_repeated_prefix_remains_cold() -> None:
    torch.manual_seed(208)
    runtime = _runtime()
    expected = runtime.capture_source("abcdefghijkl")
    with OptimizedSerialRuntime(
        runtime, SerialOptimizationConfig(metadata_overlap=True, alignment_mode="sparse")
    ) as optimized:
        for _ in range(2):
            actual = optimized.capture_source("abcdefghijkl")
            torch.testing.assert_close(actual.features, expected.features, rtol=2e-6, atol=1e-7)
        assert optimized.preprocessor is not None
        assert optimized.preprocessor.stats["misses"] == 2
        assert optimized.preprocessor.stats["hits"] == 0


def test_reference_wrapper_matches_base_suffix_logits_and_source_zero_control() -> None:
    torch.manual_seed(209)
    runtime = _runtime()
    _randomize_mapper(runtime.mapper)
    prefix, suffix = "abcdefghijkl", "xyz"
    capture = runtime.capture_source(prefix)
    expected_cache = runtime.build_cache(capture.features)
    expected = runtime.target(
        input_ids=runtime.target_ids(suffix),
        past_key_values=expected_cache,
        use_cache=True,
        logits_to_keep=1,
    ).logits
    optimized = make_serial_variant(runtime, "reference_fp32")
    actual = optimized.mapped_forward(prefix, suffix).output.logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    zero = optimized.predict_content(capture.features, source_zero=True)
    direct = runtime.mapper(torch.zeros_like(capture.features))
    torch.testing.assert_close(zero, direct, rtol=0, atol=0)


def test_tf32_precision_scope_restores_process_settings(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    original_precision = torch.get_float32_matmul_precision()
    original_allow = torch.backends.cuda.matmul.allow_tf32
    with mapper_precision("tf32"):
        assert torch.get_float32_matmul_precision() == "high"
        assert torch.backends.cuda.matmul.allow_tf32 is True
    assert torch.get_float32_matmul_precision() == original_precision
    assert torch.backends.cuda.matmul.allow_tf32 is original_allow


def test_named_variants_are_separable_and_invalid_controls_fail() -> None:
    assert SERIAL_VARIANTS["reference_fp32"] == SerialOptimizationConfig()
    assert SERIAL_VARIANTS["tf32_mapper"].precision == "tf32"
    assert SERIAL_VARIANTS["bf16_folded_mapper"].precision == "bf16_folded"
    assert SERIAL_VARIANTS["overlap_fp32"].metadata_overlap is True
    assert SERIAL_VARIANTS["batched_cache_fp32"].cache_builder == "batched"
    assert SERIAL_VARIANTS["optimized_sparse_bf16"] == SerialOptimizationConfig(
        precision="bf16_folded",
        metadata_overlap=True,
        cache_builder="batched",
        alignment_mode="sparse",
    )
    assert SERIAL_VARIANTS["optimized_bf16_chunk8"].layer_chunk_size == 8
    assert (
        SERIAL_VARIANTS["optimized_sparse_bf16_chunk8"].layer_chunk_size == 8
    )
    with pytest.raises(ValueError, match="unknown serial variant"):
        make_serial_variant(_runtime(), "unknown")
    with pytest.raises(ValueError, match="unknown mapper precision"):
        SerialOptimizationConfig(precision="fp16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nonnegative"):
        SerialOptimizationConfig(layer_chunk_size=-1)
    with pytest.raises(ValueError, match="folded BF16"):
        SerialOptimizationConfig(layer_chunk_size=8)
