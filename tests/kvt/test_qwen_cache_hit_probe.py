from __future__ import annotations

import argparse

import pytest

from kvt.qwen_cache_hit_probe import (
    _cache_mode,
    _normalize_token_ids,
    _qwen35_decode_from_mapped,
    _validate_args,
    build_parser,
    cache_fingerprint,
    cache_nbytes,
    caches_equal,
)


def test_parser_defaults_to_production_two_gpu_protocol(tmp_path) -> None:
    args = build_parser().parse_args([
        "--mapper", "mapper.safetensors",
        "--output", str(tmp_path / "probe.json"),
    ])

    assert args.source == "1.7B"
    assert args.target == "8B"
    assert args.cache_mode == "auto"
    assert args.source_device == "cuda:0"
    assert args.target_device == "cuda:1"
    assert args.continuation_tokens == 32
    assert args.warmups == 10
    assert args.repetitions == 30
    assert args.fused_map is True
    assert args.local_files_only is True


def test_validate_args_requires_split_devices_and_fixed_continuation() -> None:
    valid = argparse.Namespace(
        source_device="cuda:0",
        target_device="cuda:1",
        warmups=0,
        repetitions=1,
        continuation_tokens=32,
        cache_mode="auto",
    )
    _validate_args(valid)

    with pytest.raises(ValueError, match="distinct"):
        _validate_args(argparse.Namespace(**{**vars(valid), "target_device": "cuda:0"}))
    with pytest.raises(ValueError, match="exactly 32"):
        _validate_args(argparse.Namespace(**{**vars(valid), "continuation_tokens": 31}))
    with pytest.raises(ValueError, match="warmups"):
        _validate_args(argparse.Namespace(**{**vars(valid), "warmups": -1}))
    with pytest.raises(ValueError, match="repetitions"):
        _validate_args(argparse.Namespace(**{**vars(valid), "repetitions": 0}))


def test_normalize_token_ids_accepts_transformers_return_conventions() -> None:
    torch = pytest.importorskip("torch")

    assert _normalize_token_ids([1, 2, 3]) == [1, 2, 3]
    assert _normalize_token_ids({"input_ids": [4, 5]}) == [4, 5]
    assert _normalize_token_ids({"input_ids": torch.tensor([[6, 7]])}) == [6, 7]

    with pytest.raises(RuntimeError, match="omitted input_ids"):
        _normalize_token_ids({"attention_mask": [1, 1]})
    with pytest.raises(RuntimeError, match="invalid token IDs"):
        _normalize_token_ids({"input_ids": ["6", "7"]})


def test_cache_mode_auto_selects_only_the_exact_qwen35_pair() -> None:
    assert _cache_mode(argparse.Namespace(
        cache_mode="auto", source="qwen35-9B", target="qwen38-27B"
    )) == "qwen35"
    assert _cache_mode(argparse.Namespace(
        cache_mode="auto", source="1.7B", target="8B"
    )) == "generic"
    assert _cache_mode(argparse.Namespace(
        cache_mode="generic", source="qwen35-9B", target="qwen38-27B"
    )) == "generic"


def test_validate_args_rejects_qwen35_mode_for_other_models() -> None:
    args = argparse.Namespace(
        source_device="cuda:0",
        target_device="cuda:1",
        warmups=0,
        repetitions=1,
        continuation_tokens=32,
        cache_mode="qwen35",
        source="1.7B",
        target="8B",
    )
    with pytest.raises(ValueError, match="qwen35-9B"):
        _validate_args(args)


def test_cache_helpers_are_exact_and_include_metadata() -> None:
    torch = pytest.importorskip("torch")
    cache = ((torch.tensor([[[[1.0, 2.0]]]], dtype=torch.float32),
              torch.tensor([[[[3.0, 4.0]]]], dtype=torch.float32)),)
    same = tuple((key.clone(), value.clone()) for key, value in cache)
    changed = tuple((key.clone(), value.clone()) for key, value in cache)
    changed[0][1][0, 0, 0, 1] = 5.0

    assert cache_nbytes(cache) == 16
    assert caches_equal(cache, same)
    assert not caches_equal(cache, changed)
    assert cache_fingerprint(cache) == cache_fingerprint(same)
    assert cache_fingerprint(cache) != cache_fingerprint(changed)


def test_cache_equality_rejects_shape_and_dtype_changes() -> None:
    torch = pytest.importorskip("torch")
    cache = ((torch.ones((1, 1, 2, 2)), torch.zeros((1, 1, 2, 2))),)
    different_shape = ((torch.ones((1, 1, 1, 4)), torch.zeros((1, 1, 2, 2))),)
    different_dtype = ((torch.ones((1, 1, 2, 2), dtype=torch.float64),
                        torch.zeros((1, 1, 2, 2))),)

    assert not caches_equal(cache, different_shape)
    assert not caches_equal(cache, different_dtype)


def test_typed_qwen35_cache_helpers_cover_attention_and_linear_state() -> None:
    torch = pytest.importorskip("torch")
    from kvt.qwen35 import FullAttentionState, LinearAttentionState, Qwen35Cache

    cache = Qwen35Cache((
        FullAttentionState(
            torch.arange(6, dtype=torch.float32).reshape(1, 1, 3, 2),
            torch.arange(6, 12, dtype=torch.float32).reshape(1, 1, 3, 2),
            True,
        ),
        LinearAttentionState(
            torch.ones((1, 4, 2), dtype=torch.float32),
            torch.ones((1, 2, 2), dtype=torch.float32),
            True,
            True,
            True,
        ),
    ), sequence_length=3)
    same = Qwen35Cache((
        FullAttentionState(cache[0].keys.clone(), cache[0].values.clone(), True),
        LinearAttentionState(
            cache[1].conv_state.clone(), cache[1].recurrent_state.clone(), True, True, True
        ),
    ), sequence_length=3)
    changed_metadata = Qwen35Cache((
        same[0],
        LinearAttentionState(
            same[1].conv_state, same[1].recurrent_state, True, True, False
        ),
    ), sequence_length=3)

    assert cache_nbytes(cache) == (6 + 6 + 8 + 4) * 4
    assert caches_equal(cache, same)
    assert cache_fingerprint(cache) == cache_fingerprint(same)
    assert not caches_equal(cache, changed_metadata)
    assert cache_fingerprint(cache) != cache_fingerprint(changed_metadata)


def test_qwen35_continuation_uses_typed_prefill_for_boundary_and_each_step(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    calls: list[tuple[object, list[int], object]] = []

    def prefill(model, ids, cache):
        calls.append((model, ids.flatten().tolist(), cache))
        next_token = len(calls)
        logits = torch.full((1, 40), -1.0)
        logits[0, next_token] = 1.0
        return logits, f"cache-{next_token}"

    monkeypatch.setattr("kvt.qwen35.prefill", prefill)
    first, continuation = _qwen35_decode_from_mapped(
        torch,
        "target",
        torch.tensor([[7]]),
        "mapped-parent",
        continuation_tokens=4,
    )

    assert first == 1
    assert continuation == [1, 2, 3, 4]
    assert calls == [
        ("target", [7], "mapped-parent"),
        ("target", [1], "cache-1"),
        ("target", [2], "cache-2"),
        ("target", [3], "cache-3"),
    ]
