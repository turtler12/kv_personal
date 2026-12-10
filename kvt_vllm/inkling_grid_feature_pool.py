"""Exact CPU compact-grid features and request-bound handoff envelopes."""

import hashlib
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import group_indices, token_features
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


def tensor_sha256(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def feature_pool(projected, anchors, head):
    """[mean projected64 per group, projected64 at anchor]; CPU reference order."""
    _require(projected.device.type == anchors.device.type == "cpu", "exact pool requires CPU inputs")
    _require(projected.ndim == 2 and projected.shape[1] == 64, "expected projected Mini64")
    result = token_features(projected, anchors, group_indices(len(projected), head, anchors))
    _require(result.dtype == torch.float32 and torch.isfinite(result).all().item(), "invalid feature pool")
    return result.contiguous()


def save_pool(path, projected, anchors, head, *, nonce, prefix_sha256, weights_index_sha256):
    path = Path(path)
    _require(not path.exists() and nonce and prefix_sha256 and weights_index_sha256, "fresh request identity required")
    phi = feature_pool(projected, anchors, head)
    metadata = dict(
        format="inkling-grid-feature-pool-v1",
        nonce=nonce,
        original_prefix_sha256=prefix_sha256,
        original_prefix_tokens=len(projected),
        compact_tokens=len(anchors),
        head_tokens=head,
        anchors_sha256=digest(anchors.tolist()),
        weights_index_sha256=weights_index_sha256,
        feature_sha256=tensor_sha256(phi),
        feature_layout="mean-projected-mini64,anchor-projected-mini64",
        dtype="float32",
    )
    atomic_write(path, dict(metadata=metadata, features=phi, anchors=anchors), tensor=True)
    return {**metadata, "file_sha256": file_digest(path)}


def load_pool(path, receipt, *, nonce, prefix_sha256, weights_index_sha256):
    _require(file_digest(path) == receipt["file_sha256"], "feature envelope file changed")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    meta, phi, anchors = obj["metadata"], obj["features"], obj["anchors"]
    _require(meta == {k: v for k, v in receipt.items() if k != "file_sha256"}, "feature receipt differs")
    _require(meta["format"] == "inkling-grid-feature-pool-v1", "feature format differs")
    _require(meta["nonce"] == nonce and meta["original_prefix_sha256"] == prefix_sha256, "feature request differs")
    _require(meta["weights_index_sha256"] == weights_index_sha256, "feature checkpoint differs")
    _require(phi.dtype == torch.float32 and phi.shape == (meta["compact_tokens"], 128), "feature shape differs")
    _require(tensor_sha256(phi) == meta["feature_sha256"], "feature tensor changed")
    _require(digest(anchors.tolist()) == meta["anchors_sha256"], "feature anchor order differs")
    _require(torch.isfinite(phi).all().item(), "nonfinite feature tensor")
    return phi, meta
