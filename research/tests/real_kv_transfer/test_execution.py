# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportPrivateUsage=false
"""Integration-oriented tests for the public real-model execution boundary."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest
from router.research.real_kv_transfer.cache_adapter import to_legacy_cache
from router.research.real_kv_transfer.execution import (
    _attention_cosines_by_layer,
    _boundary_variants,
    _rollout_metrics,
    _rollout_quality,
    _wikitext_chunks,
)
from router.research.real_kv_transfer.mapper import CacheLayer
from router.research.real_kv_transfer.pipeline import _smoke_token_batches

torch = pytest.importorskip("torch")


def test_wikitext_chunks_start_at_configured_fresh_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_datasets = SimpleNamespace(load_dataset=lambda *_args, **_kwargs: [{"text": "tokens"}])
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    pipeline = SimpleNamespace(
        data=SimpleNamespace(
            wikitext=SimpleNamespace(
                dataset_id="wikitext",
                name="raw",
                split="test",
                revision="a" * 40,
                text_key="text",
            ),
            wikitext_prefix_length=2,
            wikitext_continuation_length=2,
            wikitext_chunk_offset=2,
            next_token_prompts=2,
            rollout_prompts=2,
        ),
        config=SimpleNamespace(counts=SimpleNamespace(eval_prompts=2)),
    )
    tokenizer = SimpleNamespace(encode=lambda *_args, **_kwargs: list(range(20)))

    chunks, identities = _wikitext_chunks(cast(Any, pipeline), tokenizer)

    assert chunks == [[8, 9, 10, 11], [12, 13, 14, 15]]
    assert [item["token_offset"] for item in identities] == [8, 12]


def test_attention_cosine_uses_float64_accumulation(monkeypatch: pytest.MonkeyPatch) -> None:
    observed_dtypes: list[Any] = []

    def cosine_similarity(reference: Any, candidate: Any, *, dim: int) -> Any:
        assert dim == -1
        assert candidate.dtype == reference.dtype
        observed_dtypes.append(reference.dtype)
        return torch.ones(reference.shape[:-1], dtype=reference.dtype)

    monkeypatch.setattr(torch.nn.functional, "cosine_similarity", cosine_similarity)
    vector = torch.ones((1, 8192), dtype=torch.float32)
    assert _attention_cosines_by_layer([vector], [vector]) == [pytest.approx(1.0)]
    assert observed_dtypes == [torch.float64]


class _FakeModel(torch.nn.Module):
    def __init__(self, *, oracle_width: int | None = None) -> None:
        super().__init__()
        attention = SimpleNamespace(o_proj=torch.nn.Identity())
        self.model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)])
        self.oracle_width = oracle_width

    def forward(
        self,
        *,
        input_ids: Any,
        past_key_values: Any | None = None,
        **_kwargs: Any,
    ) -> Any:
        # Exercise the same o_proj pre-hook used by the real evaluation.
        hidden = input_ids.float().unsqueeze(-1).repeat(1, 1, 2)
        self.model.layers[0].self_attn.o_proj(hidden)

        prefix_length = 0
        if past_key_values is not None:
            prefix_length = int(to_legacy_cache(past_key_values)[0][0].shape[2])
        total_length = prefix_length + int(input_ids.shape[1])
        key = torch.zeros((1, 1, total_length, 1))
        value = torch.zeros_like(key)

        is_full_oracle = (
            past_key_values is None
            and self.oracle_width is not None
            and input_ids.shape[1] == self.oracle_width
        )
        logit_value = 30.0 if is_full_oracle else 20.0
        logits = torch.full((1, input_ids.shape[1], 3), logit_value)
        return SimpleNamespace(logits=logits, past_key_values=((key, value),))


def test_boundary_oracle_is_full_prefill_not_target_cache_reinjection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt = torch.tensor([[1, 2, 3]])
    source = _FakeModel()
    target = _FakeModel(oracle_width=prompt.shape[1])

    def identity_mapper(cache: Any, *_args: Any, **_kwargs: Any) -> tuple[CacheLayer, ...]:
        return tuple(CacheLayer(keys=key, values=value) for key, value in to_legacy_cache(cache))

    monkeypatch.setattr(
        "router.research.real_kv_transfer.execution.map_source_cache_to_target_cache",
        identity_mapper,
    )

    variants = _boundary_variants(
        source,
        target,
        mapper=SimpleNamespace(layer_maps=[object()]),  # type: ignore[arg-type]
        prompt_tokens=prompt,
        source_rope=object(),  # type: ignore[arg-type]
        target_rope=object(),  # type: ignore[arg-type]
    )

    assert torch.all(variants.logits["oracle"] == 30.0)
    assert torch.all(variants.logits["reinjection"] == 20.0)
    assert variants.caches["oracle"][0][0].shape[2] == prompt.shape[1]
    assert set(variants.logits) == {"oracle", "reinjection", "direct", "mapped"}


def test_smoke_tokens_expand_to_the_full_latency_length() -> None:
    class CharacterTokenizer:
        @staticmethod
        def encode(text: str, *, add_special_tokens: bool = False) -> list[int]:
            assert not add_special_tokens
            return [ord(character) for character in text]

    batches = _smoke_token_batches(CharacterTokenizer(), length=8192, count=1)

    assert len(batches) == 1
    assert len(batches[0]) == 8192


def test_rollout_quality_does_not_label_repetitive_oracle_as_degenerate() -> None:
    tokens = [1, 2] * 64
    rows = [
        {
            "common_prefix_tokens": 128,
            "token_agreement": 1.0,
            "repetition_rate": 1.0 - 2.0 / 128.0,
            "collapsed": False,
            "oracle_token_ids": tokens,
            "candidate_token_ids": tokens,
        }
    ]

    legacy = _rollout_metrics(rows, 128)
    quality = _rollout_quality(rows)

    assert legacy is not None
    assert legacy.collapse_rate == 0.0
    assert quality is not None
    assert quality.fidelity["mean_common_prefix"] == 128.0
    assert quality.fidelity["token_agreement"] == 1.0
    assert all(
        metrics["excess_repeated_ngram_rate"] == 0.0
        for metrics in quality.ngram_diagnostics.values()
    )
