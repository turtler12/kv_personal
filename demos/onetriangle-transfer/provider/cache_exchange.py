"""Request-scoped, non-pickle KV exchange for the vLLM reference integration.

The initial transport is a private shared filesystem. It proves the real decoder
import boundary; it is deliberately not a high-performance network transport.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Sequence

import torch
from safetensors.torch import load_file, save_file

from profiles import get_profile, profile_for_identity

SOURCE_MODEL = "Qwen/Qwen3-8B"
SOURCE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_MODEL = "Qwen/Qwen3-32B"
TARGET_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
MAPPER_SHA256 = "f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c"
SCHEMA = "onetriangle.mapped-kv.v1"
IDENTITY = {
    "source_model": SOURCE_MODEL,
    "source_revision": SOURCE_REVISION,
    "target_model": TARGET_MODEL,
    "target_revision": TARGET_REVISION,
    "mapper_sha256": MAPPER_SHA256,
    "prompt_profile": "v4_context_query",
    "dtype": "bfloat16",
    "layers": 64,
    "kv_heads": 8,
    "head_dim": 128,
}


def validate_target_config(config: Any, profile: Any | None = None) -> None:
    """Bind post-RoPE mapped keys to the exact supported rotary convention."""
    profile = get_profile() if profile is None else profile
    parameters = getattr(config, "rope_parameters", None)
    if parameters is None:
        parameters = {
            "rope_type": "default",
            "rope_theta": getattr(config, "rope_theta", None),
        }
    if (
        parameters
        != {"rope_type": "default", "rope_theta": profile.rope_theta}
        or getattr(config, "rope_scaling", None) not in (None, parameters)
        or getattr(config, "partial_rotary_factor", 1.0) not in (None, 1.0)
        or config.max_position_embeddings != profile.max_position_embeddings
        or getattr(config, "use_sliding_window", False)
        or any(
            kind != "full_attention"
            for kind in getattr(config, "layer_types", []) or []
        )
    ):
        raise ValueError(
            "target RoPE or attention configuration differs from the pinned mapper"
        )


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def entry_path(root: Path, cache_id: str) -> Path:
    if not isinstance(cache_id, str) or not re.fullmatch(r"[0-9a-f]{32}", cache_id):
        raise ValueError("cache_id must be a generated 32-character hex identifier")
    root = root.resolve()
    path = root / cache_id
    if path.is_symlink() or path.resolve().parent != root:
        raise ValueError("cache entry escapes the configured exchange directory")
    return path


def _token_limits(identity: dict[str, Any]) -> tuple[int, int]:
    """Resolve limits from trusted profile identity, retaining small test fixtures."""
    try:
        profile = profile_for_identity(identity)
    except ValueError:
        # Unit fixtures vary cache geometry while retaining the complete default
        # model/checkpoint identity. They exercise serialization without claiming
        # another deployable profile.
        stable = {key: value for key, value in identity.items() if key not in {
            "layers", "kv_heads", "head_dim"
        }}
        default = get_profile()
        default_stable = {
            key: value for key, value in default.identity.items() if key not in {
                "layers", "kv_heads", "head_dim"
            }
        }
        if stable != default_stable:
            raise ValueError("unsupported cache identity") from None
        profile = default
    return profile.vocab_size, profile.max_context_tokens


def _tokens(values: Any, identity: dict[str, Any]) -> list[int]:
    vocab_size, max_context_tokens = _token_limits(identity)
    if not isinstance(values, list) or not 1 <= len(values) <= max_context_tokens:
        raise ValueError("invalid context token list")
    if any(type(value) is not int or not 0 <= value < vocab_size for value in values):
        raise ValueError("invalid target token ID")
    return values


def _validate_consumer_count(value: int, identity: dict[str, Any]) -> int:
    if type(value) is not int or value not in {1, 2, 4}:
        raise ValueError("consumer_count must be one of 1, 2, or 4")
    if identity["kv_heads"] % value:
        raise ValueError("consumer_count must divide the target KV-head count")
    return value


def publish_cache(
    root: Path,
    context_ids: Sequence[int],
    pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    block_size: int = 16,
    identity: dict[str, Any] | None = None,
    ipc_owners: dict[str, Any] | None = None,
    consumer_count: int = 1,
) -> dict[str, Any]:
    """Publish all layers atomically; receivers cannot observe partial entries."""
    identity = dict(IDENTITY if identity is None else identity)
    tokens = _tokens(list(context_ids), identity)
    consumer_count = _validate_consumer_count(consumer_count, identity)
    if type(block_size) is not int or block_size not in {16, 32, 64}:
        raise ValueError("unsupported block size")
    prefix_length = len(tokens) // block_size * block_size
    if not prefix_length:
        raise ValueError("context is shorter than one cache block")
    if len(pairs) != identity["layers"]:
        raise ValueError("mapped cache has the wrong number of layers")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    cache_id = uuid.uuid4().hex
    pending = root / (".pending-" + cache_id)
    pending.mkdir(mode=0o700)
    manifest = {
        **identity,
        "schema": SCHEMA,
        "cache_id": cache_id,
        "block_size": block_size,
        "context_token_ids": tokens,
        "prefix_length": prefix_length,
        "files": [],
    }
    published = False
    descriptors: list[dict[str, Any]] = []
    try:
        packed: list[torch.Tensor] | None = None
        if ipc_owners is not None:
            local_heads = identity["kv_heads"] // consumer_count
            packed = [
                torch.empty(
                    (
                        identity["layers"],
                        local_heads,
                        prefix_length,
                        2 * identity["head_dim"],
                    ),
                    dtype=torch.bfloat16,
                    device=pairs[0][0].device,
                )
                for _ in range(consumer_count)
            ]
        for index, (key, value) in enumerate(pairs):
            expected = (1, identity["kv_heads"], len(tokens), identity["head_dim"])
            if tuple(key.shape) != expected or tuple(value.shape) != expected:
                raise ValueError(f"mapped cache geometry mismatch at layer {index}")
            if key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
                raise ValueError("only BF16 caches are supported")
            if packed is not None:
                local_heads = identity["kv_heads"] // consumer_count
                for rank, allocation in enumerate(packed):
                    start = rank * local_heads
                    stop = start + local_heads
                    allocation[index, :, :, : identity["head_dim"]].copy_(
                        key[0, start:stop, :prefix_length]
                    )
                    allocation[index, :, :, identity["head_dim"] :].copy_(
                        value[0, start:stop, :prefix_length]
                    )
                continue
            filename = f"layer_{index:03d}.safetensors"
            destination = pending / filename
            save_file(
                {
                    "key": key[0, :, :prefix_length].contiguous().cpu(),
                    "value": value[0, :, :prefix_length].contiguous().cpu(),
                },
                str(destination),
            )
            destination.chmod(0o600)
            manifest["files"].append(
                {
                    "name": filename,
                    "sha256": digest_file(destination),
                    "bytes": destination.stat().st_size,
                }
            )
        if packed is not None:
            from cuda_ipc import export_tensor

            if not all(bool(torch.isfinite(allocation).all()) for allocation in packed):
                raise ValueError("non-finite cache values")
            manifest["transport"] = "cuda-ipc"
            if consumer_count == 1:
                descriptor = export_tensor(packed[0])
                descriptors.append(descriptor)
                manifest["ipc"] = descriptor
            else:
                local_heads = identity["kv_heads"] // consumer_count
                for rank, allocation in enumerate(packed):
                    descriptor = export_tensor(allocation)
                    descriptors.append(descriptor)
                    start = rank * local_heads
                    manifest.setdefault("ipc_ranks", []).append(
                        {
                            "tp_rank": rank,
                            "tp_size": consumer_count,
                            "head_start": start,
                            "head_stop": start + local_heads,
                            "descriptor": descriptor,
                        }
                    )
                manifest["tp_size"] = consumer_count
            # Ownership precedes publication and survives uncertain HTTP failures.
            ipc_owners[cache_id] = packed[0] if consumer_count == 1 else tuple(packed)
        (pending / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (pending / "manifest.json").chmod(0o600)
        pending.rename(entry_path(root, cache_id))
        published = True
    except BaseException:
        final = entry_path(root, cache_id)
        uncertainly_published = final.exists() and not pending.exists()
        if pending.exists():
            shutil.rmtree(pending)
        if descriptors and not uncertainly_published:
            from cuda_ipc import cancel_unpublished

            for descriptor in descriptors:
                cancel_unpublished(descriptor)
        if ipc_owners is not None and not uncertainly_published:
            ipc_owners.pop(cache_id, None)
        raise
    if not published:
        raise AssertionError("cache publication did not complete")
    return manifest


def read_manifest(
    root: Path,
    cache_id: str,
    *,
    prompt_ids: Sequence[int] | None = None,
    block_size: int = 16,
    identity: dict[str, Any] | None = None,
    allow_cuda_ipc: bool = False,
) -> dict[str, Any]:
    entry = entry_path(root, cache_id)
    manifest_path = entry / "manifest.json"
    if manifest_path.is_symlink() or manifest_path.stat().st_size > 262144:
        raise ValueError("invalid cache manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = IDENTITY if identity is None else identity
    if not isinstance(manifest, dict):
        raise ValueError("cache manifest must be an object")
    for key, value in {**expected, "schema": SCHEMA, "cache_id": cache_id}.items():
        if manifest.get(key) != value:
            raise ValueError(f"cache identity mismatch: {key}")
    tokens = _tokens(manifest.get("context_token_ids"), expected)
    prefix = manifest.get("prefix_length")
    if (
        type(prefix) is not int
        or prefix <= 0
        or prefix != len(tokens) // block_size * block_size
        or manifest.get("block_size") != block_size
    ):
        raise ValueError("cache prefix/block geometry mismatch")
    if prompt_ids is not None:
        if len(prompt_ids) <= len(tokens) or list(prompt_ids[: len(tokens)]) != tokens:
            raise ValueError("cache context does not match this request's token prefix")
    files = manifest.get("files")
    if manifest.get("transport") == "cuda-ipc":
        if not allow_cuda_ipc or files != []:
            raise ValueError("CUDA IPC transport is not enabled or has mixed payloads")
        from cuda_ipc import validate_descriptor

        if "ipc" in manifest:
            if "ipc_ranks" in manifest or "tp_size" in manifest:
                raise ValueError("mixed legacy and tensor-parallel IPC metadata")
            validate_descriptor(
                manifest["ipc"],
                (
                    expected["layers"],
                    expected["kv_heads"],
                    prefix,
                    2 * expected["head_dim"],
                ),
            )
        else:
            tp_size = manifest.get("tp_size")
            ranks = manifest.get("ipc_ranks")
            _validate_consumer_count(tp_size, expected)
            if tp_size == 1 or not isinstance(ranks, list) or len(ranks) != tp_size:
                raise ValueError("invalid tensor-parallel IPC manifest")
            local_heads = expected["kv_heads"] // tp_size
            for rank, item in enumerate(ranks):
                start = rank * local_heads
                if not isinstance(item, dict) or set(item) != {
                    "tp_rank", "tp_size", "head_start", "head_stop", "descriptor"
                } or item != {
                    "tp_rank": rank,
                    "tp_size": tp_size,
                    "head_start": start,
                    "head_stop": start + local_heads,
                    "descriptor": item.get("descriptor"),
                }:
                    raise ValueError("invalid tensor-parallel IPC rank binding")
                validate_descriptor(
                    item["descriptor"],
                    (
                        expected["layers"],
                        local_heads,
                        prefix,
                        2 * expected["head_dim"],
                    ),
                )
        return manifest
    if manifest.get("transport", "filesystem") != "filesystem":
        raise ValueError("unsupported cache transport")
    if not isinstance(files, list) or len(files) != expected["layers"]:
        raise ValueError("incomplete cache layer manifest")
    for index, item in enumerate(files):
        if (
            not isinstance(item, dict)
            or item.get("name") != f"layer_{index:03d}.safetensors"
        ):
            raise ValueError("invalid cache layer filename")
        path = entry / item["name"]
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != item.get("bytes")
        ):
            raise ValueError("cache layer missing or incomplete")
        if not re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", ""))):
            raise ValueError("invalid cache layer checksum")
    return manifest


def load_layer(
    root: Path, manifest: dict[str, Any], index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    item = manifest["files"][index]
    path = entry_path(root, manifest["cache_id"]) / item["name"]
    if path.is_symlink() or digest_file(path) != item["sha256"]:
        raise ValueError(f"cache payload checksum mismatch at layer {index}")
    payload = load_file(str(path))
    if set(payload) != {"key", "value"}:
        raise ValueError("unexpected tensors in cache layer")
    key, value = payload["key"], payload["value"]
    shape = (manifest["kv_heads"], manifest["prefix_length"], manifest["head_dim"])
    if any(
        tuple(tensor.shape) != shape or tensor.dtype != torch.bfloat16
        for tensor in (key, value)
    ):
        raise ValueError("cache tensor geometry or dtype mismatch")
    if not bool(torch.isfinite(key).all() and torch.isfinite(value).all()):
        raise ValueError("non-finite cache values")
    return key, value


def load_ipc_cache(
    root: Path,
    manifest: dict[str, Any],
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> torch.Tensor:
    """Consume once; acknowledge only after the shared allocation is released."""
    from cuda_ipc import copy_tensor

    entry = entry_path(root, manifest["cache_id"])
    if "ipc" in manifest:
        if tp_rank != 0 or tp_size != 1:
            raise ValueError("legacy IPC cache requires tp_rank=0 and tp_size=1")
        descriptor = manifest["ipc"]
        local_heads = manifest["kv_heads"]
        claim = entry / "ipc-consumer.claim"
        released = entry / "ipc-consumer.released"
    else:
        expected_size = manifest.get("tp_size")
        if (
            type(tp_size) is not int
            or tp_size != expected_size
            or type(tp_rank) is not int
            or not 0 <= tp_rank < tp_size
        ):
            raise ValueError("decoder tensor-parallel rank does not match manifest")
        ranks = manifest.get("ipc_ranks")
        if not isinstance(ranks, list) or len(ranks) != tp_size:
            raise ValueError("invalid tensor-parallel IPC manifest")
        item = ranks[tp_rank]
        local_heads = manifest["kv_heads"] // tp_size
        start = tp_rank * local_heads
        if not isinstance(item, dict) or item.get("tp_rank") != tp_rank or item.get(
            "tp_size"
        ) != tp_size or item.get("head_start") != start or item.get(
            "head_stop"
        ) != start + local_heads:
            raise ValueError("decoder tensor-parallel rank binding mismatch")
        descriptor = item["descriptor"]
        claim = entry / f"ipc-consumer-rank-{tp_rank:03d}.claim"
        released = entry / f"ipc-consumer-rank-{tp_rank:03d}.released"
    # O_EXCL prevents replaying a one-consumer CUDA IPC reference counter.
    with claim.open("x") as stream:
        stream.write(manifest["cache_id"])
    shape = (
        manifest["layers"],
        local_heads,
        manifest["prefix_length"],
        2 * manifest["head_dim"],
    )
    local = copy_tensor(descriptor, shape)
    released.write_text(manifest["cache_id"])
    # Reduce one layer at a time to avoid multi-GiB temporary boolean buffers
    # beside the target weights, allocated KV pages and imported full cache.
    if not bool(torch.stack([torch.isfinite(layer).all() for layer in local]).all()):
        raise ValueError("non-finite cache values")
    return local


def ipc_released(root: Path, cache_id: str) -> bool:
    entry = entry_path(root, cache_id)
    legacy = entry / "ipc-consumer.released"
    if _release_marker(legacy, cache_id):
        return True
    manifest_path = entry / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        return False
    tp_size = manifest.get("tp_size")
    if type(tp_size) is not int or tp_size not in {2, 4}:
        return False
    return all(
        _release_marker(entry / f"ipc-consumer-rank-{rank:03d}.released", cache_id)
        for rank in range(tp_size)
    )


def _release_marker(path: Path, cache_id: str) -> bool:
    return (
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == 32
        and path.read_text() == cache_id
    )


def remove_cache(root: Path, cache_id: str) -> None:
    shutil.rmtree(entry_path(root, cache_id))


def scatter_layer(
    destination: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_ids: Sequence[int],
    *,
    block_size: int,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> None:
    """Import HF HND into vLLM 0.31 FlashAttention BHN(2D), including TP.

    Index the logical strided view; decoder block IDs need not be contiguous.
    This path intentionally rejects cache quantization and KV-head replication.
    """
    if key.ndim != 3 or key.shape != value.shape:
        raise ValueError("expected matching HND key/value tensors")
    heads, length, dim = key.shape
    if tp_size not in {1, 2, 4, 8} or heads % tp_size or not 0 <= tp_rank < tp_size:
        raise ValueError("unsupported tensor-parallel partition")
    local_heads = heads // tp_size
    if (
        destination.ndim != 4
        or tuple(destination.shape[1:]) != (local_heads, block_size, 2 * dim)
        or destination.dtype != torch.bfloat16
        or key.dtype != destination.dtype
        or value.dtype != destination.dtype
    ):
        raise ValueError("unsupported decoder cache layout or dtype")
    if length <= 0 or length % block_size:
        raise ValueError("import length must contain complete blocks")
    selected = list(block_ids[: length // block_size])
    if (
        len(selected) != length // block_size
        or len(set(selected)) != len(selected)
        or any(
            type(block) is not int or not 0 <= block < destination.shape[0]
            for block in selected
        )
    ):
        raise ValueError("invalid decoder block allocation")
    begin = tp_rank * local_heads
    packed = torch.cat(
        (key[begin : begin + local_heads], value[begin : begin + local_heads]), dim=-1
    )
    packed = packed.permute(1, 0, 2).to(destination.device)
    blocks = torch.tensor(selected, dtype=torch.long, device=destination.device)
    offsets = torch.arange(length, device=destination.device)
    destination[blocks[offsets // block_size], :, offsets % block_size] = packed
