"""The one device-placement implementation: how many GPUs a step needs and where its models sit (:func:`pair_layout`,
from the pod's GPU memory), the byte-balanced contiguous-layer device map of one model over its devices
(:func:`device_map`), and ``sync_all`` / ``free_bytes``.

**Layout rule** (:func:`pair_layout`; directive 5: derived from the device, never a GPU-specific count). With ``M``
= memory per GPU (:class:`Gpus`), each GPU may hold ``(1 - RESERVE) * M`` of weights and working set; the rest is left
to what the runtime memory plans size from free memory (prefill-chunk activations, the paged KV pool, memos, the CUDA
context). A step needs ``total = W_source + W_receiver + work`` bytes: ``W`` = ``ModelSpec.weight_gb`` (the resident
weights as loaded: bf16 2 B per parameter, ``fp8_dequant`` dequantized to bf16, ``fp8_native`` decoder layers 1 B),
``work = tokens * (s + max(s, 3 t))`` for a training step (stats, fit, control: the stage-2 prefix peak of
``kvt.train.batching.Footprint``) or ``tokens * (s + 2 t)`` for an inference step (evals, answers: the source cache,
the receiver cache and one transient copy), at the step's longest sequence (:func:`stage_tokens`; ``s`` / ``t`` =
source / receiver KV bytes per token from ``ModelSpec.geometry``). It takes ``n = ceil(total / ((1 - RESERVE) * M))`` GPUs. On one GPU everything shares it; on
several, the source, the map and the working set sit on GPU 0 with the receiver's first layers, and the receiver's
``first_share`` gives every GPU about ``total / n`` bytes; when the source and working set alone fill GPU 0's share,
the receiver takes GPUs 1..n-1 at equal shares. A single model (natives, answers) is the same rule without a source.
A pod with too few GPUs is a :class:`LayoutError` (a ``--plan`` error).

**Tensor-parallel layout** (:func:`tp_layout`, ``docs/TP.md``; ``SpeedConfig.tensor_parallel``). Instead of the
layer split, the receiver is sharded by heads over ``N`` GPUs (one process each) and the source replicated on every
rank. Per rank: ``W_source + (W_receiver - R) / N + R + tokens * (s + max(s, 3 t_N))`` training, ``tokens * (s + 2
t_N)`` inference, with ``R`` = the replicated receiver bytes (embedding + head) and ``t_N`` = the receiver KV bytes per
token of one rank's ``max(1, n_kv / N)`` KV heads. ``"auto"`` takes the layer-split layout when it needs one GPU (TP 1
= today's path), else the smallest power-of-2 ``N`` dividing the query heads whose per-rank bytes fit
``(1 - RESERVE) * M``; an explicit degree is checked the same way; ``"off"`` = :func:`pair_layout`.

**Byte map** (``balanced_map``, the old GLM ``balanced_device_map`` generalised): device i gets a byte budget
proportional to its weight (``placement.first_share`` for device 0 when there are several devices, else 1). The input
embedding (and every parameter-free top-level module, e.g. the rotary embedding) sits on the first device, the final
norm and ``lm_head`` on the last; decoder layers go, in order, to the device whose cumulative budget contains the
layer's byte MIDPOINT (monotone, so every device holds one contiguous block). Byte counts come from
:func:`module_bytes` on a meta-device build (no weights are read): bf16 parameters at 2 bytes, decoder-layer
parameters of ``fp8_native`` checkpoints at 1 byte (the embedding / head stay bf16), ``fp8_dequant`` checkpoints at 2
(dequantized at load).

:func:`free_bytes` is the one free-memory probe (GPU or host) behind every ``"auto"`` memory knob. The layout code
imports no torch (``kvt run --plan`` stays light) until :meth:`Gpus.detect`.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from kvt.config.schema import GlobalsConfig, MethodConfig, ModelSpec

if TYPE_CHECKING:
    import torch
    from torch import nn
    from transformers import PretrainedConfig

    from kvt.models.base import Placement

log = logging.getLogger(__name__)

GB = 10 ** 9
RESERVE = 0.25
"""Share of each GPU's memory a layout leaves free (module doc). 0.25 reproduces the two layouts proven on H200
(141 GB): the 128B with its source over 3 GPUs, GLM-5.3 (745 GB FP8) with its source over 8."""


# ------------------------------------------------------------------------------------------------- layouts
class LayoutError(ValueError):
    """The models of a step do not fit the pod's GPUs."""


@dataclass(frozen=True)
class Gpus:
    """The GPUs steps are placed on: ``count`` devices of ``mem`` bytes each (the smallest when they differ).
    ``mem`` None = no CUDA on this host: a CPU run, where every local step takes one slot and runs on the CPU."""

    count: int
    mem: int | None

    def __str__(self) -> str:
        if self.mem is None:
            return f"{self.count} slots, no CUDA (CPU run: every local step takes 1 slot)"
        return f"{self.count} x {self.mem / GB:.1f} GB"

    @classmethod
    def parse(cls, text: str) -> Gpus:
        """``"<count>x<GB per GPU>"``, e.g. ``"2x288"``: a description to plan for another pod."""
        m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*(?:GB)?\s*", text, re.IGNORECASE)
        if m is None:
            raise ValueError(f"GPU description {text!r}: expected <count>x<GB per GPU>, e.g. 2x288")
        return cls(count=int(m[1]), mem=int(float(m[2]) * GB))

    @classmethod
    def detect(cls, count: int | Literal["auto"] = "auto") -> Gpus:
        """``count`` GPUs (``"auto"``: every visible CUDA device) with the smallest total memory of the visible ones.
        An explicit count describes the pod and may exceed the devices visible here (plans on a 1-GPU or CPU host); a
        step that needs more devices than it sees fails at run time (:func:`step_layout`). Without CUDA: ``count``
        slots (0 for ``"auto"``) and no memory."""
        import torch

        have = torch.cuda.device_count() if torch.cuda.is_available() else 0
        n = have if count == "auto" else count
        if have == 0:
            return cls(count=n, mem=None)
        return cls(count=n, mem=min(torch.cuda.get_device_properties(i).total_memory for i in range(have)))


@dataclass(frozen=True)
class Layout:
    """Where the models of one step sit, in device ids relative to the step's ``gpus`` contiguous devices
    (``source`` empty for a single-model step); ``note`` = the derivation, printed by ``--plan``. ``tp`` > 1: a
    tensor-parallel step of ``tp`` rank processes (one per GPU), the receiver head-sharded over all of them and the
    source replicated on each (:func:`tp_layout`)."""

    gpus: int
    source: tuple[int, ...]
    receiver: tuple[int, ...]
    first_share: float
    note: str
    tp: int = 1

    def placement(self, role: Literal["source", "receiver"], device_type: str = "cuda") -> Placement:
        """The ``Placement`` of ``role``: the receiver's first device takes ``first_share``; the source equal shares.
        Tensor parallel (inside a rank process): the receiver's ``kvt.dist.shard.tp_placement()``, the source on
        this rank's device."""
        from kvt.models.base import Placement

        if self.tp > 1:
            from kvt.dist import tp
            from kvt.dist.shard import tp_placement

            return tp_placement() if role == "receiver" else Placement(devices=(str(tp.device()),))
        ids = self.source if role == "source" else self.receiver
        return Placement(devices=tuple(f"{device_type}:{i}" for i in ids),
                         first_share=self.first_share if role == "receiver" else 1.0)

    def __str__(self) -> str:
        if self.tp > 1:
            src = "source replicated, " if self.source else ""
            return f"{self.gpus} GPUs: tensor parallel {self.tp}, {src}receiver head-sharded ({self.note})"
        src = f"source {list(self.source)}, " if self.source else ""
        return (f"{self.gpus} GPU{'s' * (self.gpus > 1)}: {src}receiver {list(self.receiver)}, first_share "
                f"{self.first_share:g} ({self.note})")


def kv_bytes_per_token(spec: ModelSpec) -> int:
    """bf16 cache bytes per token over every layer, from ``spec.geometry``: GQA keys + values (on the
    ``attention_layers`` of a hybrid such as Qwen3.5, whose DeltaNet state is fixed per sequence), or MLA latent + rope
    key (+ the indexer keys on its layers)."""
    g = spec.geometry
    if "kv_heads" in g:
        per = g.get("attention_layers", g["layers"]) * 2 * g["kv_heads"] * g["head_dim"]
    else:
        per = g["layers"] * (g["latent"] + g["rope_k"]) + g.get("index_layers", 0) * g.get("index", 0)
    return 2 * per


def stage_tokens(rules: GlobalsConfig, method: MethodConfig | None = None) -> int:
    """The longest sequence a step handles: the eval context cap (every eval sequence and every stage-2 prompt +
    continuation stays within it), or ``method``'s stage-1 documents when longer."""
    return max(rules.evals.context_cap, method.stage1.docs.context_len if method is not None else 0)


def pair_layout(source: ModelSpec | None, receiver: ModelSpec, gpus: Gpus, tokens: int, *, train: bool) -> Layout:
    """The layout of a step holding ``source`` (None: ``receiver`` alone) and ``receiver`` at ``tokens`` tokens on
    ``gpus``, training (stats / fit / control) or not (module doc). Raises :class:`LayoutError` when the pod has too
    few GPUs."""
    if gpus.mem is None:
        return Layout(1, (0,) if source else (), (0,), 1.0, "CPU run")
    ws = source.weight_gb * GB if source else 0.0
    wr = receiver.weight_gb * GB
    s = kv_bytes_per_token(source) if source else 0
    t = kv_bytes_per_token(receiver)
    work = tokens * (s + (max(s, 3 * t) if train else 2 * t))
    cap = (1 - RESERVE) * gpus.mem
    total = ws + wr + work
    who = f"{source.name} -> {receiver.name}" if source else receiver.name
    note = (f"weights {ws / GB:.1f} + {wr / GB:.1f} GB" if source else f"weights {wr / GB:.1f} GB") + (
        f", working set {work / GB:.1f} GB at {tokens} tokens; {cap / GB:.1f} GB usable per GPU")
    if ws + work > cap:
        raise LayoutError(f"{who}: the source weights + working set do not fit one GPU ({note})")
    n = max(1, math.ceil(total / cap))
    r0 = total / n - ws - work                     # receiver bytes on GPU 0 for equal totals
    share = r0 * (n - 1) / (wr - r0) if n > 1 else 1.0
    if n == 1:
        recv = (0,)
    elif share >= 0.01:
        recv, share = tuple(range(n)), round(min(1.0, share), 2)
    else:                                          # the source + working set fill GPU 0's share
        n = max(n, 1 + math.ceil(wr / cap))
        recv, share = tuple(range(1, n)), 1.0
    if n > gpus.count:
        raise LayoutError(f"{who} needs {n} GPUs of {gpus.mem / GB:.1f} GB ({note}); the pod has {gpus.count}")
    return Layout(n, (0,) if source else (), recv, share, note)


def tp_dims(hf_config: PretrainedConfig) -> tuple[int, float]:
    """(query heads, replicated bytes = bf16 embedding + untied head) of a receiver config, for :func:`tp_layout`."""
    get = getattr(hf_config, "get_text_config", None)
    text = get(decoder=True) if get is not None else hf_config
    table = 2 * int(text.vocab_size) * int(text.hidden_size)
    return int(text.num_attention_heads), float(table * (1 if getattr(text, "tie_word_embeddings", False) else 2))


def tp_layout(source: ModelSpec | None, receiver: ModelSpec, gpus: Gpus, tokens: int, *, train: bool, n_q: int,
              replicated_bytes: float = 0.0, degree: int | Literal["auto", "off"] = "auto") -> Layout:
    """The layout of a step under ``SpeedConfig.tensor_parallel`` = ``degree`` (module doc): ``"off"`` = the layer
    split; ``"auto"`` = the layer split when it fits one GPU, else the smallest power-of-2 TP degree dividing ``n_q``
    (the receiver's query heads, :func:`tp_dims`) that fits; an int = that degree (refused when it does not divide
    ``n_q`` or does not fit). Raises :class:`LayoutError` when nothing fits the pod."""
    if degree == "off" or gpus.mem is None:
        return pair_layout(source, receiver, gpus, tokens, train=train)
    if degree == "auto":
        try:
            single = pair_layout(source, receiver, Gpus(1, gpus.mem), tokens, train=train)
        except LayoutError:
            single = None
        if single is not None and single.gpus == 1:
            return single
    n_kv = int(receiver.geometry["kv_heads"])

    def shardable(n: int) -> bool:   # query heads split evenly; KV heads split evenly or replicated
        return not n_q % n and (not n_kv % n or not n % n_kv)

    if degree == "auto":
        candidates = [n for n in (2 ** i for i in range(1, gpus.count.bit_length())) if shardable(n)]
    else:
        if not shardable(degree):
            raise LayoutError(f"{receiver.name}: tensor_parallel {degree} does not shard {n_q} query / {n_kv} KV heads")
        candidates = [degree]
    ws = source.weight_gb * GB if source else 0.0
    wr = receiver.weight_gb * GB
    s = kv_bytes_per_token(source) if source else 0
    cap = (1 - RESERVE) * gpus.mem
    who = f"{source.name} -> {receiver.name}" if source else receiver.name
    tried = []
    for n in candidates:
        t = kv_bytes_per_token(receiver) * max(1, n_kv // n) / n_kv
        work = tokens * (s + (max(s, 3 * t) if train else 2 * t))
        per = ws + (wr - replicated_bytes) / n + replicated_bytes + work
        tried.append(f"TP {n}: {per / GB:.1f} GB per GPU")
        if per <= cap and n <= gpus.count:
            note = (f"per GPU: weights {ws / GB:.1f} + {(per - ws - work) / GB:.1f} GB, working set {work / GB:.1f} GB "
                    f"at {tokens} tokens; {cap / GB:.1f} GB usable")
            ids = tuple(range(n))
            return Layout(n, ids if source else (), ids, 1.0, note, tp=n)
    raise LayoutError(f"{who}: no tensor-parallel degree fits {gpus} ({'; '.join(tried) or 'no candidate degree'}; "
                      f"{cap / GB:.1f} GB usable per GPU, {n_q} query heads)")


def step_layout(source: ModelSpec | None, receiver: ModelSpec, tokens: int, *, train: bool) -> Layout:
    """:func:`pair_layout` on this process's visible GPUs: inside a step they are its allocation (the runner sets
    ``CUDA_VISIBLE_DEVICES``), so this is the layout the plan derived for it. Logged once per call. In a
    tensor-parallel rank process (``kvt.dist.tp`` joined, world > 1): the tensor-parallel layout of the group
    (``Layout.placement``: the receiver head-sharded, the source on this rank's device)."""
    from kvt.dist import tp

    if tp.active:
        ids = tuple(range(tp.world))
        return Layout(tp.world, ids if source else (), ids, 1.0, f"rank {tp.rank} of {tp.world}", tp=tp.world)
    lay = pair_layout(source, receiver, Gpus.detect(), tokens, train=train)
    log.info("layout %s%s: %s", f"{source.name} -> " if source else "", receiver.name, lay)
    return lay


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
