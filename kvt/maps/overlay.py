"""Experiment-only map overlay (``JobConfig.map_overlay``): fp32 MLP residuals in a safetensors file, attached at
eval time to named (layer, slot) maps of a frozen base map (``L{i}.{slot}.mlp.{up,b1,down}``; metadata ``format``,
``base_digest``, ``activation``). Its key is :func:`overlay_sha`, sha256 of the file bytes (first 16 hex)."""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor

from kvt.maps.artifact import MlpResidual, SlotMap

FORMAT = "kvt-map-overlay-v1"
LABEL_TAG = "+kgmlp@"
"""``map:<name>+kgmlp@<sha8>``: the label of map ``name`` with an overlay (:func:`overlay_label`)."""

_sha_cache: dict[tuple[str, int, int], str] = {}


def overlay_label(label: str, sha: str) -> str:
    return f"{label}{LABEL_TAG}{sha[:8]}"


def overlay_sha(path: str | os.PathLike[str]) -> str:
    """sha256 (first 16 hex) of the overlay file's bytes; cached per (path, size, mtime)."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _sha_cache:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        _sha_cache[key] = h.hexdigest()[:16]
    return _sha_cache[key]


def save_overlay(path: Path, mlps: dict[tuple[int, str], MlpResidual], base_digest: str) -> str:
    """Write ``mlps`` ((layer, slot) -> residual) to ``path``; returns its :func:`overlay_sha`."""
    from safetensors.torch import save_file

    acts = {m.activation for m in mlps.values()}
    if len(acts) != 1:
        raise ValueError(f"overlay: one activation per file, got {sorted(acts)}")
    tensors: dict[str, Tensor] = {}
    for (layer, slot), m in sorted(mlps.items()):
        for name, t in (("up", m.up), ("b1", m.b1), ("down", m.down)):
            tensors[f"L{layer}.{slot}.mlp.{name}"] = t.detach().to("cpu", torch.float32).contiguous()
    tmp = Path(path).with_suffix(".tmp")
    save_file(tensors, str(tmp), metadata={"format": FORMAT, "base_digest": base_digest, "activation": acts.pop()})
    os.replace(tmp, path)
    return overlay_sha(path)


def load_overlay(path: Path) -> tuple[dict[tuple[int, str], MlpResidual], dict[str, str]]:
    """((layer, slot) -> residual, metadata) of an overlay file."""
    from safetensors import safe_open

    out: dict[tuple[int, str], dict[str, Tensor]] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path}: format {meta.get('format')!r} is not {FORMAT!r}")
        for name in f.keys():
            lay, slot, mlp, part = name.split(".")
            if not lay.startswith("L") or mlp != "mlp" or part not in ("up", "b1", "down"):
                raise ValueError(f"{path}: unexpected tensor {name}")
            t = f.get_tensor(name)
            if t.dtype != torch.float32:
                raise ValueError(f"{path}: tensor {name} is {t.dtype}, not fp32")
            out.setdefault((int(lay[1:]), slot), {})[part] = t
    mlps = {}
    for k, parts in out.items():
        if set(parts) != {"up", "b1", "down"}:
            raise ValueError(f"{path}: L{k[0]}.{k[1]} lacks {sorted({'up', 'b1', 'down'} - set(parts))}")
        mlps[k] = MlpResidual(up=parts["up"], b1=parts["b1"], down=parts["down"],
                              activation=meta["activation"])   # type: ignore[arg-type]
    return mlps, meta


def attach(slot_map: SlotMap, mlps: dict[tuple[int, str], MlpResidual], base_digest: str) -> SlotMap:
    """``slot_map`` with ``mlps`` attached to their (layer, slot) maps; the base must be ``base_digest``, carry no
    residual on those maps and centre them on one mean (the residual's input is x - x_mean[0])."""
    got = slot_map.digest()
    if got != base_digest:
        raise ValueError(f"map overlay: base digest {got} != the overlay's {base_digest}")
    layers = list(slot_map.layers)
    seen = set()
    for i, m in enumerate(layers):
        key = (m.target_layer, m.target_slot)
        if key not in mlps:
            continue
        if m.mlp is not None:
            raise ValueError(f"map overlay: L{key[0]}.{key[1]} already has an MLP residual")
        if m.x_mean is not None and m.x_mean.shape[0] > 1:
            raise ValueError(f"map overlay: L{key[0]}.{key[1]} has per-head means")
        layers[i] = replace(m, mlp=mlps[key])   # SlotLayerMap.__post_init__ checks the shapes
        seen.add(key)
    if seen != set(mlps):
        raise ValueError(f"map overlay: no base map for {sorted(set(mlps) - seen)}")
    return replace(slot_map, layers=tuple(layers))


def attach_file(slot_map: SlotMap, path: str | os.PathLike[str], sha: str) -> SlotMap:
    """:func:`attach` of the overlay at ``path``, whose bytes must hash to ``sha``."""
    got = overlay_sha(path)
    if got != sha:
        raise ValueError(f"map overlay {path}: sha {got} != arm's {sha}")
    mlps, meta = load_overlay(Path(path))
    return attach(slot_map, mlps, str(meta.get("base_digest")))
