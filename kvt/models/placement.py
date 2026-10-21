"""The one device-placement implementation: a byte-balanced, contiguous-layer device map from a meta-device build of
the model, the ``Placement`` of a pair layout role, and ``sync_all``.

Rule (``balanced_map``, the old GLM ``balanced_device_map`` generalised; it replaces ``glm5.balanced_device_map`` and
the layer-COUNT split of ``mistral3.receiver_device_map``): device i gets a byte budget proportional to its weight
(``placement.first_share`` for device 0 when there are several devices, else 1). The input embedding (and every
parameter-free top-level module, e.g. the rotary embedding) sits on the first device, the final norm and ``lm_head`` on
the last; decoder layers go, in order, to the device whose cumulative budget contains the layer's byte MIDPOINT
(monotone, so every device holds one contiguous block). Byte counts come from :func:`module_bytes` on a meta-device
build (no weights are read): bf16 parameters at 2 bytes, decoder-layer parameters of ``fp8_native`` checkpoints at 1
byte (the embedding / head stay bf16), ``fp8_dequant`` checkpoints at 2 (dequantized at load).

:func:`free_bytes` is the one free-memory probe (GPU or host) behind every ``"auto"`` memory knob.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from kvt.config.schema import ModelSpec, PhaseLayout
from kvt.models.base import Placement

if TYPE_CHECKING:
    import torch
    from torch import nn
    from transformers import PretrainedConfig


def placement_for(layout: PhaseLayout, role: Literal["source", "receiver"], *,
                  device_type: str = "cuda") -> Placement:
    """The ``Placement`` of ``role`` under a pair phase layout (ids relative to the step's GPU allocation, which the
    runner exposes as ``CUDA_VISIBLE_DEVICES``). The receiver's first device takes ``layout.first_share`` (the
    layout allows < 1 only when that device also holds the source); the source always gets equal shares."""
    ids = layout.source if role == "source" else layout.receiver
    share = layout.first_share if role == "receiver" else 1.0
    return Placement(devices=tuple(f"{device_type}:{i}" for i in ids), first_share=share)


# ------------------------------------------------------------------------------------------------- byte map
@dataclass(frozen=True)
class ModuleBytes:
    """Parameter bytes of a causal LM's placeable modules. ``layers_prefix`` = the decoder-layer ModuleList path
    (``model.layers``); ``first`` / ``last`` = the other top-level modules by placement side (name -> bytes)."""

    layers_prefix: str
    layers: tuple[float, ...]
    first: tuple[tuple[str, float], ...]
    last: tuple[tuple[str, float], ...]


_LAST = ("norm", "lm_head")   # module leaf names placed with the last decoder layer


def module_bytes(model: nn.Module, weights: Literal["bf16", "fp8_dequant", "fp8_native"]) -> ModuleBytes:
    """Per-module parameter bytes of ``model`` (typically a meta-device build; tied parameters counted once, on the
    first module that owns them). The decoder layers are the longest ``nn.ModuleList`` whose path ends in
    ``layers``; the other children of its parent and of the root are placed first (embedding, rotary, anything
    parameter-free) or last (``norm``, ``lm_head``). Unknown parameter-carrying modules raise."""
    from torch import nn

    lists = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.ModuleList) and n.split(".")[-1] == "layers"]
    if not lists:
        raise ValueError(f"{type(model).__name__}: no decoder-layer ModuleList named 'layers'")
    prefix, layers = max(lists, key=lambda nm: len(nm[1]))
    seen: set[int] = set()

    def nbytes(mod: nn.Module, per: float) -> float:
        total = 0.0
        for p in mod.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel() * per
        return total

    layer_per = 1.0 if weights == "fp8_native" else 2.0
    first: list[tuple[str, float]] = []
    last: list[tuple[str, float]] = []
    parent = prefix.rpartition(".")[0]
    scopes = [parent] if parent == "" else [parent, ""]
    sized: dict[str, float] = {}
    for scope in scopes:   # the layers' parent first: embeddings are found before a tied lm_head
        root = model.get_submodule(scope) if scope else model
        for name, child in root.named_children():
            path = f"{scope}.{name}" if scope else name
            if path == prefix or prefix.startswith(path + "."):
                continue
            sized[path] = nbytes(child, 2.0)
    layer_bytes = tuple(nbytes(layer, layer_per) for layer in layers)
    for path, b in sized.items():
        leaf = path.split(".")[-1]
        if leaf in _LAST:
            last.append((path, b))
        elif leaf.startswith("embed") or b == 0.0:
            first.append((path, b))
        else:
            raise ValueError(f"{type(model).__name__}: no placement rule for top-level module {path!r} ({b:.0f} B)")
    return ModuleBytes(layers_prefix=prefix, layers=layer_bytes, first=tuple(first), last=tuple(last))


def balanced_map(sizes: Sequence[float], devices: Sequence[str], *, first_share: float = 1.0,
                 first_bytes: float = 0.0, last_bytes: float = 0.0, layers_prefix: str = "model.layers",
                 first_modules: Sequence[str] = ("model.embed_tokens", "model.rotary_emb"),
                 last_modules: Sequence[str] = ("model.norm", "lm_head")) -> dict[str, str]:
    """Module -> device: layer ``j`` (``sizes[j]`` bytes) goes to the first device whose cumulative budget (weights
    ``first_share`` for device 0 when there are several, else 1; total = first + layers + last bytes) is not
    exceeded by the layer's byte midpoint. ``first_modules`` go to devices[0], ``last_modules`` to devices[-1]."""
    if not devices:
        raise ValueError("no devices")
    if not 0 < first_share <= 1:
        raise ValueError(f"first_share must be in (0, 1], got {first_share}")
    n = len(devices)
    weights = [first_share if (i == 0 and n > 1) else 1.0 for i in range(n)]
    total = first_bytes + float(sum(sizes)) + last_bytes
    bounds, acc = [], 0.0
    for w in weights:
        acc += w / sum(weights)
        bounds.append(acc * total)
    dmap = {m: devices[0] for m in first_modules}
    at, dev = first_bytes, 0
    for j, b in enumerate(sizes):
        while dev < n - 1 and at + b / 2 > bounds[dev]:
            dev += 1
        dmap[f"{layers_prefix}.{j}"] = devices[dev]
        at += b
    dmap.update({m: devices[-1] for m in last_modules})
    return dmap


def meta_model(hf_config: PretrainedConfig, spec: ModelSpec) -> nn.Module:
    """``AutoModelForCausalLM.from_config`` of the TEXT config on the meta device (no memory, no weights), with
    ``spec.skip_modules`` absent by construction (multimodal configs build their text model only)."""
    import torch
    from transformers import AutoModelForCausalLM

    cfg = hf_config.get_text_config() if hasattr(hf_config, "get_text_config") else hf_config
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(cfg)


def device_map(spec: ModelSpec, placement: Placement, hf_config: PretrainedConfig) -> dict[str, str]:
    """The byte-balanced contiguous device map of ``spec`` over ``placement`` (every module explicit, also on one
    device), from a meta-device build of ``hf_config``."""
    mb = module_bytes(meta_model(hf_config, spec), spec.weights)
    return balanced_map(mb.layers, placement.devices, first_share=placement.first_share,
                        first_bytes=sum(b for _, b in mb.first), last_bytes=sum(b for _, b in mb.last),
                        layers_prefix=mb.layers_prefix, first_modules=[m for m, _ in mb.first],
                        last_modules=[m for m, _ in mb.last])


def module_device(dmap: dict[str, str], name: str) -> str:
    """Device of parameter / module ``name`` under ``dmap`` (longest matching module prefix; ``""`` matches all)."""
    best: tuple[str, str] | None = None
    for mod, dev in dmap.items():
        if (mod == "" or name == mod or name.startswith(mod + ".")) and (best is None or len(mod) > len(best[0])):
            best = (mod, dev)
    if best is None:
        raise KeyError(f"{name} is not covered by the device map")
    return best[1]


def layer_devices(dmap: dict[str, str], n_layers: int, layers_prefix: str = "model.layers") -> tuple[str, ...]:
    """Device of each decoder layer under ``dmap``."""
    return tuple(module_device(dmap, f"{layers_prefix}.{j}") for j in range(n_layers))


def sync_all(devices: Iterable[str] | None = None) -> None:
    """Synchronise the CUDA ``devices`` (None = every visible GPU) before ``torch.cuda.empty_cache()`` after freeing
    tensors that cross-device copies may still be reading: with expandable segments ``empty_cache`` unmaps freed
    memory, and an in-flight peer copy then faults ("illegal memory access", not reproducible under
    CUDA_LAUNCH_BLOCKING). Non-CUDA devices are skipped."""
    import torch

    if not torch.cuda.is_available():
        return
    if devices is None:
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
        return
    for d in devices:
        dev = torch.device(d)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)


def host_copy(t: torch.Tensor, *, pin: bool, into: torch.Tensor | None = None) -> torch.Tensor:
    """A detached host copy of ``t``, written into ``into`` when given (else a new buffer, page-locked when ``pin``, so
    copies to and from the GPU run at DMA speed)."""
    import torch

    if into is None:
        into = torch.empty(t.shape, dtype=t.dtype, pin_memory=pin)
    return into.copy_(t.detach())


def on_device(t: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    """``t`` on ``device`` without a host wait: a host tensor bound for a GPU is page-locked, then copied
    non-blocking (a pageable ``non_blocking`` copy still syncs); anything else is a plain ``.to``."""
    import torch

    device = torch.device(device)
    if t.device.type == "cpu" and device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def free_bytes(device: str | torch.device) -> int:
    """Free memory on ``device`` right now, the one probe every "auto" memory knob sizes from: a CUDA device's free
    bytes (``torch.cuda.mem_get_info``), the host's ``MemAvailable`` for ``"cpu"`` (``/proc/meminfo``; the
    ``SC_AVPHYS_PAGES`` page count where that file is missing); 0 for a CUDA device when CUDA is unavailable or
    when nothing can be read. Sizing only: never changes a result."""
    import os

    import torch

    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            return 0
        free, _total = torch.cuda.mem_get_info(dev)
        return int(free)
    if dev.type != "cpu":
        raise ValueError(f"free_bytes: unsupported device type {dev.type!r}")
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return 0
