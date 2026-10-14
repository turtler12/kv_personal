"""Exercise integrity, request binding, and actual noncontiguous paged writes."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cache_exchange import (
    IDENTITY,
    _tokens,
    entry_path,
    load_layer,
    publish_cache,
    read_manifest,
    scatter_layer,
    validate_target_config,
)
from profiles import get_profile


@pytest.fixture
def exported(tmp_path):
    identity = {**IDENTITY, "layers": 2, "kv_heads": 4, "head_dim": 8}
    pairs = tuple(
        (torch.randn(1, 4, 35, 8).bfloat16(), torch.randn(1, 4, 35, 8).bfloat16())
        for _ in range(2)
    )
    manifest = publish_cache(tmp_path, list(range(35)), pairs, identity=identity)
    return tmp_path, identity, pairs, manifest


def test_export_is_bound_to_full_context_and_truncates_only_partial_block(exported):
    root, identity, pairs, manifest = exported
    result = read_manifest(
        root, manifest["cache_id"], prompt_ids=list(range(36)), identity=identity
    )
    assert result["prefix_length"] == 32
    for index in range(2):
        key, value = load_layer(root, result, index)
        assert torch.equal(key, pairs[index][0][0, :, :32])
        assert torch.equal(value, pairs[index][1][0, :, :32])
    with pytest.raises(ValueError, match="token prefix"):
        read_manifest(
            root,
            manifest["cache_id"],
            prompt_ids=list(range(34)) + [77, 99],
            identity=identity,
        )
    with pytest.raises(ValueError, match="token prefix"):
        read_manifest(
            root, manifest["cache_id"], prompt_ids=list(range(35)), identity=identity
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_revision", "wrong"),
        ("mapper_sha256", "0" * 64),
        ("prefix_length", 31),
        ("block_size", 32),
    ],
)
def test_identity_and_geometry_rejection(exported, field, value):
    root, identity, _, manifest = exported
    manifest[field] = value
    (root / manifest["cache_id"] / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        read_manifest(root, manifest["cache_id"], identity=identity)


def test_corrupt_payload_and_missing_layer_rejected(exported):
    root, identity, _, manifest = exported
    path = root / manifest["cache_id"] / "layer_000.safetensors"
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="checksum"):
        load_layer(root, manifest, 0)
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        read_manifest(root, manifest["cache_id"], identity=identity)


@pytest.mark.parametrize("cache_id", ["../secret", "/tmp/path", "a" * 31, "G" * 32])
def test_caller_cannot_select_paths(tmp_path, cache_id):
    with pytest.raises(ValueError):
        entry_path(tmp_path, cache_id)


def test_symlink_entry_rejected(tmp_path):
    cache_id = "a" * 32
    (tmp_path / cache_id).symlink_to(Path("/tmp"), target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        entry_path(tmp_path, cache_id)


def test_incomplete_publish_is_not_visible(tmp_path):
    identity = {**IDENTITY, "layers": 1, "kv_heads": 4, "head_dim": 8}
    pairs = [(torch.zeros(1, 4, 32, 8), torch.zeros(1, 4, 32, 8))]
    with pytest.raises(ValueError, match="BF16"):
        publish_cache(tmp_path, list(range(32)), pairs, identity=identity)
    assert not list(tmp_path.iterdir())


def test_tokens_use_trusted_profile_vocabulary_and_context_limit():
    profile = get_profile("llama8b-to-qwen72b")
    assert _tokens([152000], profile.identity) == [152000]
    with pytest.raises(ValueError, match="target token"):
        _tokens([profile.vocab_size], profile.identity)
    with pytest.raises(ValueError, match="context token"):
        _tokens([1] * (profile.max_context_tokens + 1), profile.identity)
    with pytest.raises(ValueError, match="unsupported cache identity"):
        _tokens([1], {**profile.identity, "mapper_sha256": "0" * 64})


def test_filesystem_accepts_tp_consumer_count_without_changing_payload(exported):
    root, identity, pairs, _ = exported
    manifest = publish_cache(
        root / "tp", list(range(35)), pairs, identity=identity, consumer_count=2
    )
    assert "tp_size" not in manifest and "ipc_ranks" not in manifest
    assert len(manifest["files"]) == identity["layers"]


def test_target_config_validation_uses_selected_profile_rope_contract():
    profile = get_profile("llama8b-to-qwen72b")
    config = SimpleNamespace(
        rope_parameters={"rope_type": "default", "rope_theta": profile.rope_theta},
        rope_scaling=None,
        partial_rotary_factor=1.0,
        max_position_embeddings=profile.max_position_embeddings,
        use_sliding_window=False,
        layer_types=["full_attention"] * profile.layers,
    )
    validate_target_config(config, profile=profile)
    config.max_position_embeddings += 1
    with pytest.raises(ValueError, match="configuration"):
        validate_target_config(config, profile=profile)


@pytest.mark.parametrize("rank", [0, 1])
def test_scatter_uses_strided_view_shuffled_blocks_and_correct_tp_head_slice(rank):
    key = torch.arange(4 * 32 * 8).reshape(4, 32, 8).bfloat16()
    value = -key
    # A real logical BHNC view need not have contiguous backing memory.
    backing = torch.full((5, 16, 2, 16), 17, dtype=torch.bfloat16)
    destination = backing.transpose(1, 2)
    scatter_layer(
        destination, key, value, [3, 1, 4], block_size=16, tp_rank=rank, tp_size=2
    )
    for token in range(32):
        actual = destination[[3, 1][token // 16], :, token % 16]
        assert torch.equal(actual[:, :8], key[rank * 2 : rank * 2 + 2, token])
        assert torch.equal(actual[:, 8:], value[rank * 2 : rank * 2 + 2, token])
    assert torch.all(destination[[0, 2, 4]] == 17)


@pytest.mark.parametrize("blocks", [[1], [1, 1], [-1, 2], [1, 9]])
def test_scatter_rejects_invalid_allocations(blocks):
    destination = torch.zeros(5, 4, 16, 16, dtype=torch.bfloat16)
    key = torch.zeros(4, 32, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="allocation"):
        scatter_layer(destination, key, key, blocks, block_size=16)


def test_scatter_rejects_wrong_backend_layout():
    key = torch.zeros(4, 32, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="layout"):
        scatter_layer(
            torch.zeros(2, 5, 16, 4, 8).bfloat16(), key, key, [1, 2], block_size=16
        )
