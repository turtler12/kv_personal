from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(CAMPAIGN))

from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM  # noqa: E402
from transformers.integrations.sdpa_attention import (  # noqa: E402
    sdpa_attention_forward,
)
from transformers.masking_utils import AttentionMaskInterface  # noqa: E402
from transformers.modeling_utils import AttentionInterface  # noqa: E402

from router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402
    CacheTranslator,
    pairs,
)

from attention_recompute_v1 import (  # noqa: E402
    ATTENTION_ALIAS,
    attention_recompute_counters,
    attention_recompute_registration,
    register_attention_recompute,
    reset_attention_recompute_counters,
    sdpa_recompute_kv_forward,
)
from canonical_mapper import configure_residual_only, detached_cpu_bf16_capture  # noqa: E402
from long_context_runtime_v3 import build_mapped_cache_chunked  # noqa: E402


def _qwen_config(attention: str) -> Qwen2Config:
    config = Qwen2Config(
        vocab_size=37,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        attention_dropout=0.0,
    )
    config._attn_implementation = attention
    return config


def _qwen_pair() -> tuple[Qwen2ForCausalLM, Qwen2ForCausalLM]:
    register_attention_recompute()
    torch.manual_seed(822)
    original = Qwen2ForCausalLM(_qwen_config("sdpa")).eval().requires_grad_(False)
    recompute = (
        Qwen2ForCausalLM(_qwen_config(ATTENTION_ALIAS)).eval().requires_grad_(False)
    )
    recompute.load_state_dict(original.state_dict())
    return original, recompute


def _mapper() -> CacheTranslator:
    torch.manual_seed(823)
    mapper = CacheTranslator(2, 4, 2, 8, rank=3)
    with torch.no_grad():
        mapper.x_mean.normal_(std=0.1)
        mapper.x_scale.uniform_(0.7, 1.3)
        mapper.y_mean.normal_(std=0.1)
        mapper.y_scale.uniform_(0.7, 1.3)
        mapper.weight.normal_(std=0.15)
        mapper.bias.normal_(std=0.1)
        mapper.down.normal_(std=0.1)
        mapper.up.normal_(std=0.1)
    configure_residual_only(mapper)
    return mapper


class CountingDynamicCache(DynamicCache):
    def __init__(self, data) -> None:
        super().__init__(ddp_cache_data=data)
        self.update_calls = 0

    def update(self, *args, **kwargs):
        self.update_calls += 1
        return super().update(*args, **kwargs)


def test_registration_binds_exact_sdpa_mask_and_exposes_fixed_policy() -> None:
    first = register_attention_recompute()
    second = register_attention_recompute()
    assert first["registered"] and second["registered"]
    assert first["alias"] == ATTENTION_ALIAS
    assert first["transformers_version"] == "4.57.3"
    assert first["checkpoint_boundary"] == "attention-interface-after-cache-update"
    assert first["checkpoint_use_reentrant"] is False
    assert first["dropout"] == 0.0 and first["scope"] == "qwen-target-only"
    assert len(first["kernel_source_sha256"]) == 64
    assert len(first["module_source_sha256"]) == 64
    assert AttentionInterface._global_mapping[ATTENTION_ALIAS] is sdpa_recompute_kv_forward
    assert (
        AttentionMaskInterface._global_mapping[ATTENTION_ALIAS]
        is AttentionMaskInterface._global_mapping["sdpa"]
    )


def test_no_grad_delegates_exact_original_sdpa_and_dropout_fails_closed() -> None:
    module = SimpleNamespace(is_causal=True)
    generator = torch.Generator().manual_seed(824)
    query = torch.randn(1, 2, 3, 4, generator=generator)
    key = torch.randn(1, 2, 3, 4, generator=generator)
    value = torch.randn(1, 2, 3, 4, generator=generator)
    mask = torch.tensor(
        [[[[True, False, False], [True, True, False], [True, True, True]]]]
    )

    reset_attention_recompute_counters()
    with torch.no_grad():
        expected = sdpa_attention_forward(module, query, key, value, mask)[0]
        actual = sdpa_recompute_kv_forward(module, query, key, value, mask)[0]
    assert torch.equal(actual, expected)
    assert attention_recompute_counters() == {
        "wrapper_calls": 1,
        "masked_calls": 1,
        "delegated_calls": 1,
        "checkpointed_calls": 0,
        "kernel_forward_calls": 0,
        "kernel_recompute_calls": 0,
    }
    with pytest.raises(ValueError, match="dropout=0"):
        sdpa_recompute_kv_forward(module, query, key, value, mask, dropout=0.1)


def test_tiny_qwen_masked_outputs_and_cache_lengths_match_under_no_grad() -> None:
    original, recompute = _qwen_pair()
    input_ids = torch.tensor([[2, 3, 4, 5]])
    attention_mask = torch.tensor([[0, 1, 1, 1]])
    reset_attention_recompute_counters()

    with torch.no_grad():
        expected = original(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=True
        )
        actual = recompute(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=True
        )

    assert torch.equal(actual.logits, expected.logits)
    assert actual.past_key_values.get_seq_length() == 4
    assert expected.past_key_values.get_seq_length() == 4
    counters = attention_recompute_counters()
    assert counters["wrapper_calls"] == 2
    assert counters["masked_calls"] == 2
    assert counters["delegated_calls"] == 2
    assert counters["checkpointed_calls"] == 0


def test_tiny_qwen_mapper_gradients_match_and_cache_update_is_not_replayed() -> None:
    original, recompute = _qwen_pair()
    reference_mapper = _mapper()
    checkpointed_mapper = copy.deepcopy(reference_mapper)
    source = detached_cpu_bf16_capture(
        torch.randn(2, 5, 4), torch.zeros(2, 5, 8)
    )["source"]

    reference_cache = build_mapped_cache_chunked(
        reference_mapper,
        source,
        original,
        token_chunk_size=3,
        use_checkpoint=False,
    )
    checkpointed_cache = build_mapped_cache_chunked(
        checkpointed_mapper,
        source,
        recompute,
        token_chunk_size=3,
        use_checkpoint=False,
    )
    reference_cache = CountingDynamicCache(pairs(reference_cache))
    checkpointed_cache = CountingDynamicCache(pairs(checkpointed_cache))
    suffix = torch.tensor([[7, 8]])
    attention_mask = torch.ones((1, 7), dtype=torch.long)
    reset_attention_recompute_counters()

    expected = original(
        input_ids=suffix,
        attention_mask=attention_mask,
        past_key_values=reference_cache,
        use_cache=False,
        logits_to_keep=2,
    ).logits.float()
    actual = recompute(
        input_ids=suffix,
        attention_mask=attention_mask,
        past_key_values=checkpointed_cache,
        use_cache=False,
        logits_to_keep=2,
    ).logits.float()
    assert torch.equal(actual, expected)
    assert reference_cache.get_seq_length() == checkpointed_cache.get_seq_length() == 7
    assert reference_cache.update_calls == checkpointed_cache.update_calls == 2

    expected.square().mean().backward()
    actual.square().mean().backward()
    # Two target layers mutate their caches once in forward.  Backward replays
    # SDPA only, so the count must remain unchanged.
    assert reference_cache.update_calls == checkpointed_cache.update_calls == 2
    counters = attention_recompute_counters()
    assert counters["checkpointed_calls"] == 2
    assert counters["kernel_forward_calls"] == 2
    assert counters["kernel_recompute_calls"] == 2
    for name in ("down", "up"):
        torch.testing.assert_close(
            getattr(checkpointed_mapper, name).grad,
            getattr(reference_mapper, name).grad,
            rtol=0,
            atol=0,
        )


def test_registration_inspection_includes_current_counter_snapshot() -> None:
    register_attention_recompute()
    reset_attention_recompute_counters()
    registration = attention_recompute_registration()
    assert registration["registered"]
    assert registration["mask_is_sdpa_mask"]
    assert registration["counters"] == attention_recompute_counters()
