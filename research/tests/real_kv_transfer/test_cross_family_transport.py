# pyright: reportMissingImports=false
"""Tests for independent cross-family cache file transport."""

from __future__ import annotations

import torch
import pytest
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from router.research.real_kv_transfer.cross_family_transport import (
    export_cache,
    import_cache,
)


def _tiny_qwen3() -> Qwen3ForCausalLM:
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=47,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _pairs(cache) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if hasattr(cache, "to_legacy_cache"):
        return tuple(cache.to_legacy_cache())
    return tuple((layer.keys, layer.values) for layer in cache.layers)


def test_tiny_qwen3_file_round_trip_preserves_cache_and_continuation(tmp_path) -> None:
    torch.manual_seed(31)
    model = _tiny_qwen3()
    prefix_ids = torch.tensor([[1, 5, 7, 9]])
    suffix_ids = torch.tensor([[11, 13]])
    with torch.no_grad():
        prefix_output = model(input_ids=prefix_ids, use_cache=True)
    path = export_cache(
        prefix_output.past_key_values,
        tmp_path / "prefix-cache.pt",
        "tiny-qwen3-target",
        prefix_tokens=4,
        metadata={"case": "round-trip", "source": "tiny-llama"},
    )
    loaded = import_cache(
        path,
        "tiny-qwen3-target",
        "cpu",
        torch.float32,
        expected_geometry=(2, 2, 8),
    )
    for (expected_key, expected_value), (key, value) in zip(
        _pairs(prefix_output.past_key_values), _pairs(loaded), strict=True
    ):
        torch.testing.assert_close(key, expected_key, rtol=0, atol=0)
        torch.testing.assert_close(value, expected_value, rtol=0, atol=0)

    with torch.no_grad():
        loaded_result = model(
            input_ids=suffix_ids, past_key_values=loaded, use_cache=True
        )
        fresh_prefix = model(input_ids=prefix_ids, use_cache=True).past_key_values
        memory_result = model(
            input_ids=suffix_ids, past_key_values=fresh_prefix, use_cache=True
        )
    torch.testing.assert_close(loaded_result.logits, memory_result.logits, rtol=0, atol=0)


def _cache_with(key: torch.Tensor, value: torch.Tensor) -> DynamicCache:
    cache = DynamicCache()
    cache.update(key, value, 0)
    return cache


def test_export_rejects_nonfinite_or_malformed_geometry(tmp_path) -> None:
    key = torch.zeros(1, 2, 4, 8)
    value = key.clone()
    key[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        export_cache(_cache_with(key, value), tmp_path / "nan.pt", "target", 4)

    with pytest.raises(ValueError, match="key/value shapes differ"):
        export_cache(
            _cache_with(torch.zeros(1, 2, 4, 8), torch.zeros(1, 2, 3, 8)),
            tmp_path / "shape.pt",
            "target",
            4,
        )


def test_import_rejects_wrong_target_geometry_dtype_and_schema(tmp_path) -> None:
    cache = _cache_with(torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8))
    path = export_cache(cache, tmp_path / "cache.pt", "right-target", 4)
    with pytest.raises(ValueError, match="identity"):
        import_cache(
            path,
            "wrong-target",
            "cpu",
            torch.float32,
            expected_geometry=(1, 2, 8),
        )
    with pytest.raises(ValueError, match="geometry"):
        import_cache(
            path,
            "right-target",
            "cpu",
            torch.float32,
            expected_geometry=(2, 2, 8),
        )
    with pytest.raises(ValueError, match="silent casts"):
        import_cache(
            path,
            "right-target",
            "cpu",
            torch.float16,
            expected_geometry=(1, 2, 8),
        )

    malformed = tmp_path / "malformed.pt"
    torch.save({"schema_version": "wrong"}, malformed)
    with pytest.raises(ValueError, match="fixed schema"):
        import_cache(
            malformed,
            "right-target",
            "cpu",
            torch.float32,
            expected_geometry=(1, 2, 8),
        )
