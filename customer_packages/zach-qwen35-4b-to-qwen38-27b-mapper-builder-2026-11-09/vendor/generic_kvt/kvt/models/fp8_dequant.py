"""Streaming checkpoint reader for GQA checkpoints whose keys or dtypes do not match the text model: key-prefix
remap (``ModelSpec.weight_key_remap``), skipped modules (``skip_modules``) and FP8 -> bf16 dequantization at load.
Tensors are read one at a time (peak host memory ~ one tensor) and dequantized on their target device, transformers
5.x convention: ``w = w_fp8.to(scale.dtype) * weight_scale_inv``, then cast."""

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
                   SINGLE_FILE)   # never consolidated*.safetensors


def is_fp8(t: Tensor) -> bool:
    return t.dtype in {getattr(torch, n) for n in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, n)}


def block_of(weight_shape: tuple[int, ...], scale: Tensor) -> tuple[int, int] | None:
    """The dequant block (rows, cols) implied by a scale grid (must tile the weight), or None for a per-tensor scale."""
    if scale.numel() == 1:
        return None
    rows, cols = weight_shape[-2:]
    sr, sc = scale.shape[-2:]
    if rows % sr or cols % sc:
        raise ValueError(f"scale grid {tuple(scale.shape)} does not tile weight {tuple(weight_shape)}")
    return rows // sr, cols // sc


def dequantize(weight: Tensor, scale: Tensor, *, block: tuple[int, int] | None,
               dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """``dtype`` weight from an FP8 tensor and its ``weight_scale_inv``, per block (``block`` None = per-tensor)."""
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
    """A safetensors checkpoint directory: ``weight_map`` = tensor key -> shard file name."""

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
    """A local directory as given, else the pinned Hub snapshot of the HF-format weights (never ``consolidated*``);
    ``local_only`` = no Hub request."""
    local = Path(model_id)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model_id, revision=revision, cache_dir=None if cache_dir is None
                                  else str(cache_dir), allow_patterns=list(WEIGHT_PATTERNS),
                                  local_files_only=local_only))


# ------------------------------------------------------------------------------------------------- key remap
def remap_key(key: str, remap: Mapping[str, str], skip: tuple[str, ...]) -> str | None:
    """Checkpoint key -> model key (longest ``remap`` prefix replaced); None when skipped or a dropped scale. With a
    non-empty ``remap`` an unmatched key raises."""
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
    """(model key, tensor) for every kept tensor, one at a time: remapped, moved to ``device_of(key)``, FP8 dequantized
    there. ``cut_of`` yields only a TP rank's slice (read as a slice when exact)."""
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
