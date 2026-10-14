from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(CAMPAIGN))

from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402
    CacheTranslator,
)

import canonical_mapper  # noqa: E402
import long_context_runtime_v2  # noqa: E402
import long_context_runtime_v3  # noqa: E402
from attention_recompute_v1 import (  # noqa: E402
    ATTENTION_ALIAS,
    register_attention_recompute,
)


def _config(attention: str) -> Qwen2Config:
    config = Qwen2Config(
        vocab_size=31,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_dropout=0.0,
    )
    config._attn_implementation = attention
    return config


def test_runtime_v3_preserves_v2_public_kernels_and_canonical_mapper() -> None:
    assert long_context_runtime_v3.iter_layer_chunks is canonical_mapper.iter_layer_chunks
    assert (
        long_context_runtime_v3.backward_global_cache_mse
        is canonical_mapper.backward_global_cache_mse
    )
    for name in (
        "build_mapped_cache_chunked",
        "streamed_four_context_update",
        "capture_cache_content_cpu",
    ):
        assert inspect.signature(getattr(long_context_runtime_v3, name)) == inspect.signature(
            getattr(long_context_runtime_v2, name)
        )


def test_runtime_requires_standard_source_and_registered_target_alias() -> None:
    register_attention_recompute()
    source = Qwen2ForCausalLM(_config("sdpa"))
    target = Qwen2ForCausalLM(_config(ATTENTION_ALIAS))
    mapper = CacheTranslator(2, 8, 2, 8, rank=3)
    runtime = long_context_runtime_v3.LongContextRuntime(source, target, mapper)
    assert not any(parameter.requires_grad for parameter in runtime.source.parameters())
    assert not any(parameter.requires_grad for parameter in runtime.target.parameters())
    assert runtime.source.config._attn_implementation == "sdpa"
    assert runtime.target.config._attn_implementation == ATTENTION_ALIAS
    assert runtime.attention_recompute_provenance["registered"]
    assert runtime.attention_recompute_provenance["scope"] == "qwen-target-only"
    assert mapper.down.requires_grad and mapper.up.requires_grad

    wrong_target = Qwen2ForCausalLM(_config("sdpa"))
    with pytest.raises(ValueError, match="target must use"):
        long_context_runtime_v3.LongContextRuntime(
            Qwen2ForCausalLM(_config("sdpa")), wrong_target, CacheTranslator(2, 8, 2, 8, 3)
        )


def test_runtime_v3_source_text_binds_loader_implementations_explicitly() -> None:
    source = inspect.getsource(long_context_runtime_v3.LongContextRuntime.from_pretrained)
    assert 'attn_implementation="sdpa"' in source
    assert "attn_implementation=ATTENTION_ALIAS" in source
    assert source.index("register_attention_recompute()") < source.index(
        "AutoModelForCausalLM.from_pretrained"
    )
