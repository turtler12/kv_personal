from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

import router.research.real_kv_transfer as public_api
from router.research.real_kv_transfer.artifacts import (
    verify_checksum_manifest,
    write_checksum_manifest,
)
from router.research.real_kv_transfer.cache_capture import (
    CacheLayer,
    CaptureSpec,
    load_cache_safetensors,
    shard_cache_safetensors,
)


def two_layer_cache() -> tuple[CacheLayer, ...]:
    return tuple(
        CacheLayer(
            keys=torch.full((1, 2, 3, 4), float(index)),
            values=torch.full((1, 2, 3, 4), float(index + 10)),
        )
        for index in range(2)
    )


def test_public_cache_transport_round_trip_and_integrity(tmp_path) -> None:
    cache_dir = tmp_path / "transport"
    spec = CaptureSpec(
        model_id="pinned/source",
        revision="deadbeef",
        sample_ids=("sample-1",),
        stride=1,
        rope_stripped=True,
    )
    manifest = shard_cache_safetensors(
        two_layer_cache(),
        output_dir=cache_dir,
        spec=spec,
        tensors_per_shard=2,
    )
    checksum_path = cache_dir / "checksums.json"
    write_checksum_manifest(
        base_dir=cache_dir,
        paths=[cache_dir / shard for shard in manifest.shards],
        manifest_path=checksum_path,
    )

    verified = verify_checksum_manifest(checksum_path)
    loaded = load_cache_safetensors(cache_dir, expected_layers=2)

    assert len(verified.entries) == len(manifest.shards) == 2
    assert manifest.tensor_count == 4
    for expected, actual in zip(two_layer_cache(), loaded, strict=True):
        torch.testing.assert_close(actual.keys, expected.keys)
        torch.testing.assert_close(actual.values, expected.values)


def test_transport_rejects_corruption_missing_geometry_and_duplicates(tmp_path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    first = cache_dir / "cache-00000.safetensors"
    save_file(
        {
            "layers.0.keys": torch.zeros(1, 2, 3, 4),
            "layers.0.values": torch.zeros(1, 2, 3, 4),
        },
        first,
    )
    checksum_path = cache_dir / "checksums.json"
    write_checksum_manifest(
        base_dir=cache_dir,
        paths=[first],
        manifest_path=checksum_path,
    )
    data = bytearray(first.read_bytes())
    data[-1] ^= 1
    first.write_bytes(data)
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_checksum_manifest(checksum_path)

    with pytest.raises(ValueError, match="must contain 2 layers"):
        load_cache_safetensors(cache_dir, expected_layers=2)

    save_file(
        {
            "layers.0.keys": torch.ones(1, 2, 3, 4),
            "layers.0.values": torch.ones(1, 2, 3, 4),
        },
        cache_dir / "cache-00001.safetensors",
    )
    with pytest.raises(ValueError, match="duplicate cache tensor"):
        load_cache_safetensors(cache_dir)


def test_transport_rejects_missing_values_noncontiguous_layers_and_traversal(tmp_path) -> None:
    missing = tmp_path / "missing"
    missing.mkdir()
    save_file(
        {"layers.0.keys": torch.zeros(1, 2, 3, 4)},
        missing / "cache-00000.safetensors",
    )
    with pytest.raises(ValueError, match="missing keys or values"):
        load_cache_safetensors(missing)

    gap = tmp_path / "gap"
    gap.mkdir()
    save_file(
        {
            "layers.1.keys": torch.zeros(1, 2, 3, 4),
            "layers.1.values": torch.zeros(1, 2, 3, 4),
        },
        gap / "cache-00000.safetensors",
    )
    with pytest.raises(ValueError, match="not contiguous"):
        load_cache_safetensors(gap)

    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"private")
    malicious = tmp_path / "malicious.json"
    malicious.write_text(
        json.dumps(
            {
                "algorithm": "sha256",
                "entries": [
                    {"path": "../outside.bin", "sha256": "0" * 64, "size_bytes": 7}
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="escapes base directory"):
        verify_checksum_manifest(malicious, base_dir=tmp_path / "base")


def test_package_exports_integrated_ultravox_workflow() -> None:
    expected = {
        "audio_prefill",
        "load_cache_safetensors",
        "load_mapper_artifact",
        "convert_to_target_cache",
        "greedy_rollout",
        "verify_checksum_manifest",
    }
    assert expected <= set(public_api.__all__)
    assert all(callable(getattr(public_api, name)) for name in expected)
