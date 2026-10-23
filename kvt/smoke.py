"""``kvt smoke``: quick fidelity checks on real (GPU) or tiny (CPU) models, float/GPU-noise tolerance.

* :func:`smoke_model` (S1, every model): the adapter loads (which runs its RoPE self-check), then a random doc of
  ``length`` tokens is prefilled natively; the cache goes through ``to_slots`` -> ``from_slots`` (RoPE stripped in
  fp32 and re-applied) and both caches decode the last token and ``greedy`` more tokens. Pass = next-token KL below
  ``KL_PASS`` and at least ``AGREE_PASS`` of the greedy tokens equal.
* :func:`smoke_pair` (a pair + one of its maps): the receiver decodes over the mapped prefix and over its own prefill
  of the same doc; reports the next-token KL and greedy agreement (a map's quality, not a pass rule) and passes when
  the mapped logits are finite.
"""

from __future__ import annotations

import time
from collections.abc import Mapping

import torch
import torch.nn.functional as F

from kvt.config.schema import ModelSpec, SpeedConfig

KL_PASS = 1e-3
AGREE_PASS = 30 / 32          # PLAN S1: 32-token greedy agreement >= 30


def _load(spec: ModelSpec, devices: tuple[str, ...] | None, length: int):  # noqa: ANN202 - a ModelAdapter
    """``spec`` on ``devices``, else on its layout for ``length`` tokens (CPU without CUDA)."""
    from kvt.models import registry
    from kvt.models.base import Placement
    from kvt.models.placement import step_layout

    if devices is None and not torch.cuda.is_available():
        devices = ("cpu",)
    place = Placement(devices) if devices else step_layout(None, spec, length, train=False).placement("receiver")
    return registry.load(spec, place, speed=SpeedConfig())


@torch.inference_mode()
def _greedy(adapter, cache, last: torch.Tensor, start: int, steps: int) -> tuple[torch.Tensor, list[int]]:  # noqa: ANN001
    """First-step logits [V] (fp32) and ``steps`` greedy tokens decoded on ``cache`` (extended in place)."""
    dev = adapter.input_device
    ids, out, first = last.to(dev), [], None
    for i in range(steps + 1):
        logits = adapter.forward(ids, cache, position_ids=torch.tensor([[start + i]], device=dev)).logits[0, -1].float()
        if first is None:
            first = logits
        tok = int(logits.argmax())
        out.append(tok)
        ids = torch.tensor([[tok]], device=dev)
    return first, out[:steps]   # type: ignore[return-value]


def _compare(a: torch.Tensor, b: torch.Tensor, ga: list[int], gb: list[int]) -> dict[str, float]:
    kl = F.kl_div(F.log_softmax(b, -1), F.log_softmax(a, -1), log_target=True, reduction="sum")
    return {"kl": float(kl), "greedy_agree": sum(x == y for x, y in zip(ga, gb, strict=True)) / max(1, len(ga)),
            "finite": bool(torch.isfinite(b).all())}


def _ids(adapter, length: int, seed: int) -> torch.Tensor:  # noqa: ANN001
    g = torch.Generator().manual_seed(seed)
    hi = min(len(adapter.tok), 100_000)
    return torch.randint(min(1000, hi // 2), hi, (1, length), generator=g)


@torch.inference_mode()
def smoke_model(spec: ModelSpec, *, length: int = 4096, greedy: int = 32, devices: tuple[str, ...] | None = None,
                seed: int = 0) -> Mapping[str, object]:
    """S1 fidelity of one model (module doc)."""
    t0 = time.perf_counter()
    a = _load(spec, devices, length)
    load_s = time.perf_counter() - t0
    ids = _ids(a, length, seed)
    native = a.prefill(ids[:, :-1].to(a.input_device)).cache
    slots = a.to_slots(native)
    trip = a.from_slots(slots, positions=torch.arange(length - 1), dtype=a.dtype, frozen=False)
    la, ga = _greedy(a, native, ids[:, -1:], length - 1, greedy)
    lb, gb = _greedy(a, trip, ids[:, -1:], length - 1, greedy)
    res = _compare(la, lb, ga, gb)
    return {"model": spec.name, "length": length, "load_s": round(load_s, 2), **res,
            "rope": sorted(getattr(a, "rope_provenance", None) or {}),
            "pass": res["kl"] < KL_PASS and res["greedy_agree"] >= AGREE_PASS}


@torch.inference_mode()
def smoke_pair(source: ModelSpec, receiver: ModelSpec, slot_map, *, map_dtype: torch.dtype = torch.bfloat16,  # noqa: ANN001
               length: int = 4096, greedy: int = 32, devices: tuple[str, ...] | None = None,
               seed: int = 0) -> Mapping[str, object]:
    """The receiver over a mapped prefix vs over its own prefill (module doc)."""
    from kvt.maps.bridge import mapped_prefix

    from kvt.maps import tokfeat

    src, tgt = _load(source, devices, length), _load(receiver, devices, length)
    tokfeat.enable(src, tokfeat.map_kind(slot_map))
    from kvt.models.gemma4 import enable_type_bands_for

    enable_type_bands_for(src, {s for lm in slot_map.layers for _, s in lm.inputs})
    ids = _ids(tgt, length, seed)
    native = tgt.prefill(ids[:, :-1].to(tgt.input_device)).cache
    mapped = mapped_prefix(src, tgt, slot_map.to(tgt.input_device), ids[:, :-1], map_dtype=map_dtype)
    la, ga = _greedy(tgt, native, ids[:, -1:], length - 1, greedy)
    lb, gb = _greedy(tgt, mapped, ids[:, -1:], length - 1, greedy)
    res = _compare(la, lb, ga, gb)
    return {"source": source.name, "receiver": receiver.name, "length": length, **res, "pass": res["finite"]}


def smoke_pair_map(pair: str, map_name: str, **kw: object) -> Mapping[str, object]:
    """``kvt smoke --pair P --map M``: the pair's fitted map (recipe ``M``) from the hot tree."""
    from kvt import paths
    from kvt.fit import config_context, fit_inputs
    from kvt.maps.artifact import SlotMap

    ctx = config_context((pair,), maps=(map_name,))
    p = ctx.pairs[pair]
    rel = paths.map_file_rel(pair, fit_inputs(ctx, pair, map_name).run_key)
    return smoke_pair(ctx.models[p.source], ctx.models[p.receiver], SlotMap.load(paths.hot(rel)), **kw)   # type: ignore[arg-type]
