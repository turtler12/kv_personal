# pyright: reportMissingImports=false, reportInvalidTypeForm=false
"""Parity tests for grouped manual Llama/Qwen decoder execution."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import (  # noqa: E402
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from research.router.research.real_kv_transfer.cross_family_layer_pipeline import (  # noqa: E402
    CrossFamilyLayerPipeline,
    LayerGroup,
)
import research.router.research.real_kv_transfer.cross_family_layer_pipeline as pipeline_module  # noqa: E402
from research.router.research.real_kv_transfer.cross_family_multigpu import (  # noqa: E402
    CrossFamilyMultiGpuRuntime,
)
from research.router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402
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


def _runtime() -> CrossFamilyMultiGpuRuntime:
    source = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()
    target = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=5,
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
    runtime = CrossFamilyMultiGpuRuntime(
        source,
        target,
        _SpanTokenizer(2),
        _SpanTokenizer(3),
        source_device="cpu",
        mapper_device="cpu",
        rank=4,
    )
    with torch.no_grad():
        runtime.mapper.weight.normal_(0, 0.03)
        runtime.mapper.bias.normal_(0, 0.03)
        runtime.mapper.up.normal_(0, 0.03)
    return runtime


def test_groups_include_source_zero_and_cover_target_in_order() -> None:
    pipeline = CrossFamilyLayerPipeline(_runtime(), group_size=2)
    assert pipeline.groups() == (
        LayerGroup((0, 1), (0, 1)),
        LayerGroup((2, 3), (0, 2)),
        LayerGroup((4,), (0, 3)),
    )


def test_lookahead_queues_next_source_before_current_target() -> None:
    assert pipeline_module._lookahead_steps(0) == ()
    assert pipeline_module._lookahead_steps(3) == (
        ("source", 0),
        ("transfer", 0),
        ("source", 1),
        ("target", 0),
        ("transfer", 1),
        ("source", 2),
        ("target", 1),
        ("transfer", 2),
        ("target", 2),
    )


def test_rejects_nonmonotone_or_normalized_mapper() -> None:
    bad = SimpleNamespace(
        mapper=SimpleNamespace(selected=torch.tensor([0, 2, 1])),
        source=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=3)),
        target=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=3)),
        normalize_target_keys=False,
    )
    with pytest.raises(ValueError, match="monotone"):
        CrossFamilyLayerPipeline(bad)
    runtime = _runtime()
    runtime.normalize_target_keys = True
    with pytest.raises(ValueError, match="unnormalized"):
        CrossFamilyLayerPipeline(runtime)
    with pytest.raises(ValueError, match="mapper_precision"):
        CrossFamilyLayerPipeline(_runtime(), mapper_precision="bf16")


def test_tf32_scope_is_confined_to_mapper_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _runtime()
    active = False
    modes: list[str] = []
    cache_builder_calls = 0

    @contextlib.contextmanager
    def precision(mode: str):
        nonlocal active
        assert not active
        modes.append(mode)
        active = True
        try:
            yield
        finally:
            active = False

    monkeypatch.setattr(pipeline_module, "scoped_mapper_precision", precision)
    original_cache_builder = pipeline_module.build_cache_from_content

    def build_cache(*args: Any, **kwargs: Any) -> Any:
        nonlocal cache_builder_calls
        assert not active, "cache RoPE ran inside mapper scope"
        cache_builder_calls += 1
        return original_cache_builder(*args, **kwargs)

    monkeypatch.setattr(pipeline_module, "build_cache_from_content", build_cache)

    def assert_mapper_scope_closed(_module: object, _args: object) -> None:
        assert not active, "LM ran inside mapper scope"

    handles = [
        layer.register_forward_pre_hook(assert_mapper_scope_closed)
        for layer in runtime.target.model.layers
    ]
    try:
        pipeline = CrossFamilyLayerPipeline(
            runtime, group_size=2, mapper_precision="tf32"
        )
        pipeline.first_forward_sync("abcdefghijkl", "xyz")
        pipeline.first_forward_hf(
            "abcdefghijkl", "xyz", mapper_precision="tf32"
        )
    finally:
        for handle in handles:
            handle.remove()
    assert modes == ["tf32", "tf32", "tf32", "tf32"]
    assert cache_builder_calls == 1


def test_materialized_chunks_are_dynamic_cache_stored_allocations() -> None:
    runtime = _runtime()
    pipeline = CrossFamilyLayerPipeline(runtime, group_size=2)

    class AllocatingCache:
        def __init__(self) -> None:
            self.stored: list[tuple[torch.Tensor, torch.Tensor]] = []

        def update(
            self, key: torch.Tensor, value: torch.Tensor, layer_index: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del layer_index
            # Mirror HF DynamicLayer.update's fresh torch.cat allocations.
            stored = (
                torch.cat((key[..., :0, :], key), dim=-2),
                torch.cat((value[..., :0, :], value), dim=-2),
            )
            self.stored.append(stored)
            return stored

    cache = AllocatingCache()
    prediction = torch.randn(2, 4, 32)
    chunks = pipeline._materialize_prefix_group(
        prediction, (0, 1), cache, 4, {}
    )
    expected = tuple(tensor for pair in cache.stored for tensor in pair)
    assert len(chunks) == 4
    assert all(actual is stored for actual, stored in zip(chunks, expected, strict=True))


def test_release_completed_only_drops_finished_side_stream_buffers() -> None:
    pipeline = CrossFamilyLayerPipeline(_runtime(), group_size=2)

    class Event:
        def __init__(self, complete: bool) -> None:
            self.complete = complete

        def query(self) -> bool:
            return self.complete

    pending = Event(False)
    pipeline._inflight = [
        (Event(True), (torch.ones(1),)),
        (pending, (torch.ones(1),)),
    ]
    assert pipeline.release_completed() == 1
    assert len(pipeline._inflight) == 1
    assert pipeline._inflight[0][0] is pending
    pending.complete = True
    assert pipeline.release_completed() == 1
    assert pipeline._inflight == []


def test_manual_source_loop_matches_hf_hidden_state_and_cache() -> None:
    torch.manual_seed(301)
    runtime = _runtime()
    pipeline = CrossFamilyLayerPipeline(runtime, group_size=2)
    ids = runtime.source_ids("abcdefghijkl")
    with torch.no_grad():
        expected = runtime.source.model(input_ids=ids, use_cache=True)
        actual = pipeline.source_layer_capture("abcdefghijkl")
    torch.testing.assert_close(
        actual["last_hidden_state"], expected.last_hidden_state, rtol=0, atol=0
    )
    for (expected_key, expected_value), (key, value) in zip(
        pairs(expected.past_key_values),
        pairs(actual["past_key_values"]),
        strict=True,
    ):
        torch.testing.assert_close(key, expected_key, rtol=0, atol=0)
        torch.testing.assert_close(value, expected_value, rtol=0, atol=0)


@pytest.mark.parametrize("group_size", [2, 8])
@pytest.mark.parametrize("source_zero", [False, True])
def test_grouped_first_forward_matches_serial_hf_logits_and_full_cache(
    group_size: int, source_zero: bool
) -> None:
    torch.manual_seed(303)
    runtime = _runtime()
    pipeline = CrossFamilyLayerPipeline(runtime, group_size=group_size)
    reference = pipeline.first_forward_hf(
        "abcdefghijkl", "xyz", source_zero=source_zero
    )
    actual = pipeline.first_forward(
        "abcdefghijkl", "xyz", source_zero=source_zero
    )
    torch.testing.assert_close(actual.logits, reference.logits, rtol=1e-5, atol=1e-6)
    for (expected_key, expected_value), (key, value) in zip(
        pairs(reference.past_key_values), pairs(actual.past_key_values), strict=True
    ):
        torch.testing.assert_close(key, expected_key, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(value, expected_value, rtol=1e-5, atol=1e-6)
    assert len(pairs(actual.past_key_values)) == runtime.target.config.num_hidden_layers
    assert all(key.shape[-2] == 5 for key, _ in pairs(actual.past_key_values))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires two CUDA devices",
)
def test_async_repeated_requests_survive_allocator_pressure() -> None:
    torch.manual_seed(307)
    runtime = _runtime()
    runtime.source.to("cuda:0")
    runtime.target.to("cuda:1")
    runtime.mapper.to("cuda:0")
    runtime.source_device = torch.device("cuda:0")
    runtime.mapper_device = torch.device("cuda:0")
    runtime.target_input_device = torch.device("cuda:1")
    pipeline = CrossFamilyLayerPipeline(runtime, group_size=2)
    assert pipeline.execution_mode == "cuda_async"

    expected = pipeline.first_forward_hf("abcdefghijkl", "xyz")
    runtime.sync()
    expected_logits = expected.logits.detach().cpu()
    expected_cache = [
        (key.detach().cpu(), value.detach().cpu())
        for key, value in pairs(expected.past_key_values)
    ]
    del expected

    for _ in range(12):
        actual = pipeline.first_forward("abcdefghijkl", "xyz")
        # Encourage allocator reuse on both devices before synchronizing the
        # returned values.  The pipeline owns all in-flight source buffers.
        pressure0 = torch.empty(2**20, device="cuda:0", dtype=torch.bfloat16)
        pressure1 = torch.empty(2**20, device="cuda:1", dtype=torch.bfloat16)
        runtime.sync()
        torch.testing.assert_close(
            actual.logits.cpu(), expected_logits, rtol=1e-4, atol=1e-4
        )
        for (key, value), (expected_key, expected_value) in zip(
            pairs(actual.past_key_values), expected_cache, strict=True
        ):
            torch.testing.assert_close(
                key.cpu(), expected_key, rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                value.cpu(), expected_value, rtol=1e-4, atol=1e-4
            )
        del actual, pressure0, pressure1
