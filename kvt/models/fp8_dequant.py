"""Streaming checkpoint reader for GQA checkpoints whose keys or dtypes do not match the text model: the weight
key-prefix remap (``ModelSpec.weight_key_remap``), skipped modules (``ModelSpec.skip_modules``: the vision tower of a
Mistral3 checkpoint) and FP8 -> bf16 dequantization at load (Mistral-Medium-3.5: FP8 e4m3 with a per-tensor
``weight_scale_inv``). Ported from the old ``kvt/mistral3.py`` (``remap_key``, ``dequantize_fp8``, ``load_weights``).

Tensors are read one at a time through ``safe_open`` (mmap), so peak host memory is about one tensor; each lands on
the device its module is placed on and is dequantized there. Dequantization is the transformers 5.x convention
(``integrations/finegrained_fp8.py``): ``w = w_fp8.to(scale.dtype) * weight_scale_inv``, then cast to the load dtype.
The static ``activation_scale`` is dropped: the model computes in bf16 (and can be back-propagated through).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

INDEX_FILE = "model.safetensors.index.json"
SINGLE_FILE = "model.safetensors"
SCALE_SUFFIX = "_scale_inv"                                  # "<x>.weight" -> "<x>.weight_scale_inv"
DROPPED_SUFFIXES = (SCALE_SUFFIX, ".activation_scale")    # consumed scales / unused static activation scales
WEIGHT_PATTERNS = ("config.json", INDEX_FILE, "model-*.safetensors", "model.safetensors-*.safetensors",
                   SINGLE_FILE)   # never consolidated*.safetensors; "model.safetensors-0000k-of-0000n": Qwen3.5


def is_fp8(t: Tensor) -> bool:
    return t.dtype in {getattr(torch, n) for n in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, n)}


def block_of(weight_shape: tuple[int, ...], scale: Tensor) -> tuple[int, int] | None:
    """The dequant block of a scale tensor: None for a per-tensor scale (one element), else (rows, cols) per block
    (``weight_block_size``) derived from the scale grid, which must tile the weight exactly."""
    if scale.numel() == 1:
        return None
    rows, cols = weight_shape[-2:]
    sr, sc = scale.shape[-2:]
    if rows % sr or cols % sc:
        raise ValueError(f"scale grid {tuple(scale.shape)} does not tile weight {tuple(weight_shape)}")
    return rows // sr, cols // sc


def dequantize(weight: Tensor, scale: Tensor, *, block: tuple[int, int] | None,
               dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """``dtype`` weight from an FP8 tensor and its ``weight_scale_inv``: ``weight.to(scale.dtype) * scale`` per block
    (``block`` None = per-tensor scale, one element), then cast to ``dtype`` (old ``mistral3.dequantize_fp8``)."""
    rows, cols = weight.shape[-2:]
    if block is None:
        if scale.numel() != 1:
            raise ValueError(f"per-tensor dequant needs a one-element scale, got {tuple(scale.shape)}")
        bm, bn = rows, cols
    else:
        bm, bn = block
        if rows % bm or cols % bn or scale.numel() * bm * bn != weight.numel():
            raise ValueError(f"block {block} / scale {tuple(scale.shape)} do not tile weight {tuple(weight.shape)}")
    q = weight.to(scale.dtype)
    reshaped = q.reshape(-1, rows // bm, bm, cols // bn, bn)
    expanded = scale.reshape(-1, rows // bm, cols // bn).unsqueeze(-1).unsqueeze(2)
    return (reshaped * expanded).reshape(q.shape).to(dtype)


# ------------------------------------------------------------------------------------------------- checkpoint files
@dataclass(frozen=True)
class CheckpointIndex:
    """A safetensors checkpoint directory: ``weight_map`` = tensor key -> shard file name (from
    ``model.safetensors.index.json``, or every key of a single ``model.safetensors``)."""

    root: Path
    weight_map: Mapping[str, str]

    @classmethod
    def of(cls, root: Path | str) -> CheckpointIndex:
        root = Path(root)
        index = root / INDEX_FILE
        if index.exists():
            return cls(root=root, weight_map=dict(json.loads(index.read_text())["weight_map"]))
        single = root / SINGLE_FILE
        if not single.exists():
            raise FileNotFoundError(f"{root}: neither {INDEX_FILE} nor {SINGLE_FILE}")
        from safetensors import safe_open

        with safe_open(str(single), framework="pt", device="cpu") as f:
            return cls(root=root, weight_map={k: SINGLE_FILE for k in f.keys()})


def checkpoint_dir(model_id: str, revision: str, *, cache_dir: str | Path | None, local_only: bool = False) -> Path:
    """The checkpoint directory of ``model_id``: a LOCAL directory as given (no revision check), else the pinned hub
    snapshot of the HF-format weights in ``cache_dir`` (configs + ``model-*.safetensors``; never the duplicate
    Mistral-format ``consolidated*.safetensors``). ``local_only``: the cached snapshot only, no Hub request (raises
    when the revision is not cached; the files themselves are not checked here)."""
    local = Path(model_id)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model_id, revision=revision, cache_dir=None if cache_dir is None
                                  else str(cache_dir), allow_patterns=list(WEIGHT_PATTERNS),
                                  local_files_only=local_only))


# ------------------------------------------------------------------------------------------------- key remap
def remap_key(key: str, remap: Mapping[str, str], skip: tuple[str, ...]) -> str | None:
    """Checkpoint key -> model key: None for a tensor of a skipped module (``skip`` names a path segment, e.g.
    ``vision_tower``) or a dropped scale; else the LONGEST matching ``remap`` prefix replaced. With a non-empty
    ``remap``, a key that matches no prefix is an error (an unknown tensor is never silently dropped); with an empty
    ``remap`` keys pass through unchanged."""
    if any(f".{m}." in f".{key}" for m in skip) or key.endswith(DROPPED_SUFFIXES):
        return None
    if not remap:
        return key
    hits = [old for old in remap if key.startswith(old)]
    if not hits:
        raise KeyError(f"checkpoint tensor {key!r} matches no weight_key_remap prefix {sorted(remap)}")
    old = max(hits, key=len)
    return remap[old] + key[len(old):]


def stream_state_dict(index: CheckpointIndex, remap: Mapping[str, str], skip: tuple[str, ...], *,
                      device_of: Callable[[str], torch.device | str] | None = None,
                      dtype: torch.dtype = torch.bfloat16,
                      cut_of: Callable[[str], tuple[int, slice] | None] | None = None) -> Iterator[tuple[str, Tensor]]:
    """(model key, tensor) for every kept checkpoint tensor, shard by shard, one tensor at a time: remapped
    (:func:`remap_key`), moved to ``device_of(model key)`` (default CPU) and cast to ``dtype``; FP8 tensors are
    dequantized ON that device with their ``<key>_scale_inv`` (looked up across shards).

    ``cut_of(model key)`` (a tensor-parallel rank's ``(dim, slice)``, :class:`kvt.dist.shard.ShardPlan` ``cuts``):
    the tensor is yielded as that slice only, read as the slice (``safe_open.get_slice``) when exact, i.e. always for
    bf16 / fp32 tensors and per-tensor-scaled FP8 (dequant is elementwise), so a rank never reads or dequantizes the
    other ranks' rows (Mistral-128B TP4 load 24-32 s -> ~9 s per rank); a block-scaled FP8 tensor is read whole,
    dequantized, then cut (contiguous, as ``ShardPlan.take``)."""
    wanted: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key, shard in index.weight_map.items():
        name = remap_key(key, remap, skip)
        if name is not None:
            wanted[shard].append((key, name))
    from safetensors import safe_open

    with ExitStack() as stack:
        handles: dict[str, object] = {}

        def handle(shard: str):  # noqa: ANN202 - a safetensors safe_open handle
            if shard not in handles:
                handles[shard] = stack.enter_context(safe_open(str(index.root / shard), framework="pt", device="cpu"))
            return handles[shard]

        for shard in sorted(wanted):
            f = handle(shard)
            for key, name in wanted[shard]:
                dev = torch.device("cpu" if device_of is None else device_of(name))
                cut = None if cut_of is None else cut_of(name)
                skey = key + SCALE_SUFFIX
                scale = handle(index.weight_map[skey]).get_tensor(skey) if skey in index.weight_map else None
                sliced = cut is not None and (scale is None or scale.numel() == 1)
                if sliced:
                    dim, s = cut
                    t = f.get_slice(key)[(slice(None),) * dim + (slice(s.start, s.stop),)]
                else:
                    t = f.get_tensor(key)
                if is_fp8(t):
                    if scale is None:
                        raise KeyError(f"{key} is FP8 but {skey} is missing")
                    scale = scale.to(dev)
                    t = dequantize(t.to(dev), scale, block=block_of(tuple(t.shape), scale), dtype=dtype)
                else:
                    t = t.to(device=dev, dtype=dtype)
                if cut is not None and not sliced:   # its own copy: the slice never pins the whole tensor
                    dim, s = cut
                    t = t.narrow(dim, s.start, s.stop - s.start).clone(memory_format=torch.contiguous_format)
                yield name, t if cut is None else t.contiguous()
