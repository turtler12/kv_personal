from __future__ import annotations

import argparse

import pytest

from kvt.qwen_cache_hit_probe import (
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
