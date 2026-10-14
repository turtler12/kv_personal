"""CPU tests for opt-in, request binding, one-shot use and safe GPU ownership."""

import base64
import json
import math
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from cache_exchange import (
    IDENTITY,
    ipc_released,
    load_ipc_cache,
    publish_cache,
    read_manifest,
)
from cuda_ipc import validate_descriptor
from service import PrefillService
from test_service import FakeWorker, PAYLOAD, response


def descriptor(shape):
    handle = base64.b64encode(bytes(64)).decode()
    return {
        "producer_torch": "2.7.0",
        "shape": list(shape),
        "consumer_count": 1,
        "shared": [
            0,
            base64.b64encode(bytes(66)).decode(),
            math.prod(shape) * 2,
            0,
            base64.b64encode(b"/test-counter").decode(),
            0,
            handle,
            False,
        ],
    }


@pytest.fixture
def published(tmp_path):
    identity = {**IDENTITY, "layers": 2, "kv_heads": 4, "head_dim": 8}
    pairs = [
        (torch.randn(1, 4, 35, 8).bfloat16(), torch.randn(1, 4, 35, 8).bfloat16())
        for _ in range(2)
    ]
    owners = {}
    with patch(
        "cuda_ipc.export_tensor", side_effect=lambda tensor: descriptor(tensor.shape)
    ):
        manifest = publish_cache(
            tmp_path, list(range(35)), pairs, identity=identity, ipc_owners=owners
        )
    return tmp_path, identity, pairs, owners, manifest


def test_packed_cache_is_exact_and_receiver_requires_explicit_opt_in(published):
    root, identity, pairs, owners, manifest = published
    packed = owners[manifest["cache_id"]]
    for index, (key, value) in enumerate(pairs):
        assert torch.equal(packed[index, ..., :8], key[0, :, :32])
        assert torch.equal(packed[index, ..., 8:], value[0, :, :32])
    with pytest.raises(ValueError, match="not enabled"):
        read_manifest(root, manifest["cache_id"], identity=identity)
    read_manifest(
        root,
        manifest["cache_id"],
        identity=identity,
        allow_cuda_ipc=True,
        prompt_ids=list(range(36)),
    )
    with pytest.raises(ValueError, match="token prefix"):
        read_manifest(
            root,
            manifest["cache_id"],
            identity=identity,
            allow_cuda_ipc=True,
            prompt_ids=[77] * 36,
        )


def test_one_shot_import_acknowledges_only_after_copy(published):
    root, _, _, owners, manifest = published
    cache_id = manifest["cache_id"]
    assert not ipc_released(root, cache_id)
    with patch("cuda_ipc.copy_tensor", return_value=owners[cache_id].clone()):
        imported = load_ipc_cache(root, manifest)
        assert torch.equal(imported, owners[cache_id])
        assert ipc_released(root, cache_id)
        with pytest.raises(FileExistsError):
            load_ipc_cache(root, manifest)


def test_copy_failure_never_acknowledges_release(published):
    root, _, _, _, manifest = published
    with patch("cuda_ipc.copy_tensor", side_effect=RuntimeError("CUDA failure")):
        with pytest.raises(RuntimeError):
            load_ipc_cache(root, manifest)
    assert not ipc_released(root, manifest["cache_id"])


def test_receiver_rejects_nonfinite_values_after_releasing_shared_allocation(published):
    root, _, _, owners, manifest = published
    corrupted = owners[manifest["cache_id"]].clone()
    corrupted[0, 0, 0, 0] = float("nan")
    with patch("cuda_ipc.copy_tensor", return_value=corrupted):
        with pytest.raises(ValueError, match="non-finite"):
            load_ipc_cache(root, manifest)
    assert ipc_released(root, manifest["cache_id"])


@pytest.mark.parametrize("mutation", ["shape", "size", "handle", "count", "offset"])
def test_corrupt_descriptors_rejected_before_cuda_open(mutation):
    shape = (2, 4, 32, 16)
    data = descriptor(shape)
    if mutation == "shape":
        data["shape"][0] += 1
    elif mutation == "size":
        data["shared"][2] -= 2
    elif mutation == "handle":
        data["shared"][1] = "!invalid!"
    elif mutation == "count":
        data["consumer_count"] = 2
    else:
        data["shared"][3] = -2
    with pytest.raises(ValueError):
        validate_descriptor(data, shape)


def test_aging_does_not_release_live_gpu_ownership(tmp_path):
    cache_id = "a" * 32
    entry = tmp_path / cache_id
    entry.mkdir()
    worker = FakeWorker()
    owner = object()
    worker.ipc_owners = {cache_id: owner}
    service = PrefillService(worker, tmp_path, "http://127.0.0.1:8791")
    os.utime(entry, (time.time() - 7200, time.time() - 7200))
    service.cleanup_expired()
    assert entry.exists() and worker.ipc_owners[cache_id] is owner
    (entry / "ipc-consumer.released").write_text(cache_id)
    service.cleanup_expired()
    assert not worker.ipc_owners


def test_http_success_without_gpu_release_is_rejected_and_keeps_owner(tmp_path):
    worker = FakeWorker()
    worker.ipc_owners = {"a" * 32: object()}
    service = PrefillService(worker, tmp_path, "http://127.0.0.1:8791")
    service._decoder = lambda *args: response()
    with pytest.raises(RuntimeError, match="without releasing"):
        service.complete(PAYLOAD)
    assert worker.ipc_owners and (tmp_path / ("a" * 32)).exists()


def test_manifest_does_not_accept_mixed_payloads(published):
    root, identity, _, _, manifest = published
    manifest["files"] = [{}]
    (root / manifest["cache_id"] / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="mixed payloads"):
        read_manifest(
            root, manifest["cache_id"], identity=identity, allow_cuda_ipc=True
        )


@pytest.fixture
def published_tp2(tmp_path):
    identity = {**IDENTITY, "layers": 2, "kv_heads": 4, "head_dim": 8}
    pairs = [
        (
            torch.arange(4 * 35 * 8).reshape(1, 4, 35, 8).bfloat16() + layer,
            -torch.arange(4 * 35 * 8).reshape(1, 4, 35, 8).bfloat16() - layer,
        )
        for layer in range(2)
    ]
    owners = {}
    exported = []

    def export(tensor):
        rank_descriptor = descriptor(tensor.shape)
        rank_descriptor["shared"][4] = base64.b64encode(
            f"/rank-{len(exported)}".encode()
        ).decode()
        exported.append(tensor.clone())
        return rank_descriptor

    with patch("cuda_ipc.export_tensor", side_effect=export):
        manifest = publish_cache(
            tmp_path,
            list(range(35)),
            pairs,
            identity=identity,
            ipc_owners=owners,
            consumer_count=2,
        )
    return tmp_path, identity, pairs, owners, manifest, exported


def test_tp2_publish_uses_distinct_rank_local_allocations_and_bound_manifest(
    published_tp2,
):
    root, identity, pairs, owners, manifest, exported = published_tp2
    cache_id = manifest["cache_id"]
    assert manifest["tp_size"] == 2 and "ipc" not in manifest
    assert len(manifest["ipc_ranks"]) == len(exported) == 2
    assert isinstance(owners[cache_id], tuple) and len(owners[cache_id]) == 2
    for rank, allocation in enumerate(exported):
        item = manifest["ipc_ranks"][rank]
        assert item["tp_rank"] == rank and item["tp_size"] == 2
        assert (item["head_start"], item["head_stop"]) == (rank * 2, rank * 2 + 2)
        for layer, (key, value) in enumerate(pairs):
            assert torch.equal(
                allocation[layer, ..., :8], key[0, rank * 2 : rank * 2 + 2, :32]
            )
            assert torch.equal(
                allocation[layer, ..., 8:], value[0, rank * 2 : rank * 2 + 2, :32]
            )
    read_manifest(root, cache_id, identity=identity, allow_cuda_ipc=True)


def test_tp4_manifest_has_one_single_consumer_descriptor_per_rank(tmp_path):
    identity = {**IDENTITY, "layers": 1, "kv_heads": 8, "head_dim": 8}
    pairs = [(torch.ones(1, 8, 32, 8).bfloat16(), torch.zeros(1, 8, 32, 8).bfloat16())]
    owners = {}
    with patch(
        "cuda_ipc.export_tensor", side_effect=lambda tensor: descriptor(tensor.shape)
    ):
        manifest = publish_cache(
            tmp_path,
            list(range(32)),
            pairs,
            identity=identity,
            ipc_owners=owners,
            consumer_count=4,
        )
    assert manifest["tp_size"] == 4
    assert [item["head_start"] for item in manifest["ipc_ranks"]] == [0, 2, 4, 6]
    assert [item["head_stop"] for item in manifest["ipc_ranks"]] == [2, 4, 6, 8]
    assert all(item["descriptor"]["consumer_count"] == 1 for item in manifest["ipc_ranks"])
    assert len(owners[manifest["cache_id"]]) == 4
    read_manifest(
        tmp_path, manifest["cache_id"], identity=identity, allow_cuda_ipc=True
    )


def test_tp_rank_import_is_one_shot_and_release_waits_for_all_ranks(published_tp2):
    root, _, _, owners, manifest, _ = published_tp2
    cache_id = manifest["cache_id"]
    rank0, rank1 = owners[cache_id]
    with patch("cuda_ipc.copy_tensor", return_value=rank0.clone()):
        assert torch.equal(load_ipc_cache(root, manifest, tp_rank=0, tp_size=2), rank0)
    assert not ipc_released(root, cache_id)
    with patch("cuda_ipc.copy_tensor", return_value=rank0.clone()):
        with pytest.raises(FileExistsError):
            load_ipc_cache(root, manifest, tp_rank=0, tp_size=2)
    with patch("cuda_ipc.copy_tensor", return_value=rank1.clone()):
        assert torch.equal(load_ipc_cache(root, manifest, tp_rank=1, tp_size=2), rank1)
    assert ipc_released(root, cache_id)


@pytest.mark.parametrize(("rank", "size"), [(0, 1), (0, 4), (2, 2), (-1, 2)])
def test_tp_import_rejects_wrong_decoder_topology(published_tp2, rank, size):
    root, _, _, _, manifest, _ = published_tp2
    with pytest.raises(ValueError, match="tensor-parallel rank"):
        load_ipc_cache(root, manifest, tp_rank=rank, tp_size=size)


def test_tp_rank_binding_tampering_is_rejected(published_tp2):
    root, identity, _, _, manifest, _ = published_tp2
    manifest["ipc_ranks"][1]["head_start"] = 1
    path = root / manifest["cache_id"] / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="rank binding"):
        read_manifest(root, manifest["cache_id"], identity=identity, allow_cuda_ipc=True)
    with pytest.raises(ValueError, match="rank binding"):
        load_ipc_cache(root, manifest, tp_rank=1, tp_size=2)


def test_tp_publish_failure_cancels_every_exported_handle(tmp_path):
    identity = {**IDENTITY, "layers": 1, "kv_heads": 4, "head_dim": 8}
    pairs = [(torch.ones(1, 4, 32, 8).bfloat16(), torch.ones(1, 4, 32, 8).bfloat16())]
    owners = {}
    cancelled = []
    with (
        patch("cuda_ipc.export_tensor", side_effect=lambda tensor: descriptor(tensor.shape)),
        patch("cuda_ipc.cancel_unpublished", side_effect=cancelled.append),
        patch.object(Path, "write_text", side_effect=OSError("disk failure")),
    ):
        with pytest.raises(OSError, match="disk failure"):
            publish_cache(
                tmp_path,
                list(range(32)),
                pairs,
                identity=identity,
                ipc_owners=owners,
                consumer_count=2,
            )
    assert len(cancelled) == 2
    assert owners == {}
    assert list(tmp_path.iterdir()) == []


def test_unknown_post_rename_failure_retains_rank_owners_and_handles(tmp_path):
    identity = {**IDENTITY, "layers": 1, "kv_heads": 4, "head_dim": 8}
    pairs = [(torch.ones(1, 4, 32, 8).bfloat16(), torch.ones(1, 4, 32, 8).bfloat16())]
    owners = {}
    cancelled = []
    original_rename = Path.rename

    def rename_then_fail(path, target):
        original_rename(path, target)
        raise OSError("uncertain rename result")

    with (
        patch("cuda_ipc.export_tensor", side_effect=lambda tensor: descriptor(tensor.shape)),
        patch("cuda_ipc.cancel_unpublished", side_effect=cancelled.append),
        patch.object(Path, "rename", rename_then_fail),
    ):
        with pytest.raises(OSError, match="uncertain rename"):
            publish_cache(
                tmp_path,
                list(range(32)),
                pairs,
                identity=identity,
                ipc_owners=owners,
                consumer_count=2,
            )
    assert len(owners) == 1 and isinstance(next(iter(owners.values())), tuple)
    assert cancelled == []
    assert len([path for path in tmp_path.iterdir() if not path.name.startswith(".pending")]) == 1
