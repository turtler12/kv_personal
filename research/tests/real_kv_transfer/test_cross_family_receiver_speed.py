"""CPU tests for receiver-only cache latency experiments."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM  # type: ignore

from router.research.real_kv_transfer.cross_family_receiver_speed import (
    dynamic_to_static,
    refill_static,
    receiver_microbenchmark,
)


class _Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [int(value) for value in text.split()]


def _model() -> LlamaForCausalLM:
    torch.manual_seed(7)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(config).eval()


def test_dynamic_to_static_preserves_suffix_logits() -> None:
    model = _model()
    prefix = torch.tensor([[1, 2, 3]])
    suffix = torch.tensor([[4, 5]])
    with torch.inference_mode():
        dynamic_prefix = model(input_ids=prefix, use_cache=True)
        static_prefix = model(input_ids=prefix, use_cache=True)
        dynamic = model(
            input_ids=suffix,
            past_key_values=dynamic_prefix.past_key_values,
            use_cache=True,
        )
        static_cache = dynamic_to_static(
            static_prefix.past_key_values, model, max_cache_len=8
        )
        static = model(
            input_ids=suffix,
            past_key_values=static_cache,
            cache_position=torch.arange(3, 5),
            use_cache=True,
        )
    torch.testing.assert_close(static.logits, dynamic.logits)


def test_reused_static_cache_keeps_storage_and_does_not_leak_prior_prefix() -> None:
    model = _model()
    prefix_a = torch.tensor([[1, 2, 3]])
    prefix_b = torch.tensor([[9, 8, 7]])
    suffix = torch.tensor([[4, 5]])
    with torch.inference_mode():
        initial = model(input_ids=prefix_a, use_cache=True).past_key_values
        reused = dynamic_to_static(initial, model, max_cache_len=8)
        pointers = tuple(
            (layer.keys.data_ptr(), layer.values.data_ptr()) for layer in reused.layers
        )

        fresh_b = model(input_ids=prefix_b, use_cache=True).past_key_values
        expected_b = model(
            input_ids=suffix,
            past_key_values=fresh_b,
            use_cache=True,
        )
        refill_b = model(input_ids=prefix_b, use_cache=True).past_key_values
        refill_static(reused, refill_b)
        actual_b = model(
            input_ids=suffix,
            past_key_values=reused,
            cache_position=torch.arange(3, 5),
            use_cache=True,
        )
        pointers_after = tuple(
            (layer.keys.data_ptr(), layer.values.data_ptr()) for layer in reused.layers
        )
    assert pointers_after == pointers
    torch.testing.assert_close(actual_b.logits, expected_b.logits)


def test_receiver_benchmark_keeps_suffix_and_end_to_end_separate(
    tmp_path: Path,
) -> None:
    summary = receiver_microbenchmark(
        _model(),
        _Tokenizer(),
        [{"id": "case", "prefix": "1 2 3 ", "suffix": "4 5"}],
        tmp_path / "rows.jsonl",
        repeats=1,
        warmups=0,
    )
    rows = [
        json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()
    ]
    successful = [row for row in rows if row.get("status") != "failed"]
    assert {(row["method"], row["measurement"]) for row in successful} == {
        ("dynamic", "suffix_only"),
        ("dynamic", "end_to_end"),
        ("static", "suffix_only"),
        ("static", "end_to_end"),
        ("static_reuse", "suffix_only"),
        ("static_reuse", "end_to_end"),
        ("full_native", "end_to_end"),
    }
    assert summary["all_receiver_variants_token_exact"] is True
    assert summary["all_receiver_variants_logits_close"] is True
    assert summary["all_static_reuse_storage_stable"] is True
    assert summary["failures"] == {}
    assert all("compile_counters_before" in row for row in successful)


def test_receiver_benchmark_can_select_one_cache_method(tmp_path: Path) -> None:
    summary = receiver_microbenchmark(
        _model(),
        _Tokenizer(),
        [{"id": "case", "prefix": "1 2 3 ", "suffix": "4 5"}],
        tmp_path / "rows.jsonl",
        repeats=1,
        warmups=0,
        methods=("static_reuse",),
    )
    rows = [
        json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()
    ]
    assert summary["methods"] == ["static_reuse"]
    assert {row["method"] for row in rows} == {"static_reuse", "full_native"}


def test_receiver_benchmark_rejects_unstable_token_boundary(tmp_path: Path) -> None:
    class UnstableTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [1] if text == "prefixsuffix" else [1, 2]

    with pytest.raises(ValueError, match="not stable"):
        receiver_microbenchmark(
            _model(),
            UnstableTokenizer(),
            [{"id": "case", "prefix": "prefix", "suffix": "suffix"}],
            tmp_path / "rows.jsonl",
            repeats=1,
            warmups=0,
        )
