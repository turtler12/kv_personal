"""``kvt-slotmap-v1``: the one map artifact of every pair and method, with one apply formula shared by eval and the
frozen base of training. Owner: phase 1 (interface); bodies: P1-maps.

Per (target layer, target slot) a centered affine map over concatenated source slot features::

    x = cat([src[slot][layer] for (layer, slot) in inputs], -1)            # [B, T, d_in]
    y = (x - x_mean[g]) @ W[:, block g] + y_mean[block g]  (+ mlp(x - x_mean[0]))

``heads`` = output head blocks (GQA n_kv, MLA 1); block g = columns [g*hd, (g+1)*hd), hd = d_out / heads. ``x_mean`` is
[G, d_in] with G = 1 (broadcast to every block) or G = heads (rwridge: per-head weighted means).

Why centered (not a folded bias): bf16 apply then reproduces the old eval arithmetic (``mapper.py:975-985`` casts W,
x_mean, y_mean to the runtime dtype) and avoids bf16 cancellation between x W and x_mean W. With one shared mean
(G = 1, or uncentered) ``apply`` is ONE GEMM ``(x - x_mean) @ W`` over every head block (block g of the product is
exactly head g's map; only the GEMM tiling differs from the old per-head einsum, float noise); per-head means
(G = heads, rwridge) keep the old per-head layout (``mapper.py:1273-1306``)::

    Wh = W.view(d_in, heads, hd).permute(1, 0, 2)                       # [H, d_in, hd]
    out = einsum("bhsf,hfd->bhsd", x.unsqueeze(1) - x_mean[None, :, None, :], Wh) + y_mean.view(H, hd)[None, :, None, :]
    y = out.permute(0, 2, 1, 3).reshape(B, T, H * hd)

Converted legacy formats (``kvt/migrate``): per-head ``LinearHeadMap`` -> heads concatenated along out (G = heads only
when per-head x_means differ); uncentered KVLingo -> x_mean / y_mean None, W byte-identical; Recolor + calibration ->
``coef (I + B G)``, ``y_mean (I + B G)``; ``Glm5Map`` -> slots rope_k / latent / index (+ index intercept in y_mean).

Tensor parallelism (``docs/TP.md``): a rank of a head-sharded receiver applies only its OUTPUT head blocks
(:meth:`SlotMap.shard`: W / y_mean / ``mlp.down`` columns and per-head x_mean rows of its heads of each target slot,
``kvt.dist.shard_deltanet.slot_plan``; the input side, i.e. the replicated source's features, is whole), so its
output is the LOCAL slots ``from_slots`` of the sharded receiver takes; :func:`gather_heads` is the inverse (every
rank's heads back into the whole map). The artifact, its digest and every key are the whole map's: shard after
checking the digest.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, get_args

import torch
from torch import Tensor
from torch.nn import functional as F

from kvt.config.keys import canonical_json, plain
from kvt.store.atomic import load_safetensors, save_safetensors_atomic

if TYPE_CHECKING:
    from kvt.dist.shard import ShardPlan
    from kvt.models.base import Slots

FORMAT = "kvt-slotmap-v1"
TP_GROUPS = "tp_x_mean_groups"
"""``meta`` key of a :meth:`SlotMap.shard`: ``"<layer>.<slot>"`` -> x_mean groups of the whole map's per-head means
(read back by :func:`gather_heads`)."""
Activation = Literal["gelu_erf"]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _activate(h: Tensor, activation: Activation) -> Tensor:
    if activation == "gelu_erf":
        return F.gelu(h)        # exact erf GELU (the old ``MlpResidual.apply``)
    raise ValueError(f"unknown mlp activation {activation!r}")


def _fp32_bytes(t: Tensor) -> memoryview:
    """Contiguous little-endian fp32 bytes of ``t`` (the digest's tensor encoding)."""
    if sys.byteorder != "little":  # pragma: no cover - x86 / arm hosts only
        raise RuntimeError("SlotMap digests need a little-endian host")
    return memoryview(t.detach().to("cpu", torch.float32).contiguous().numpy()).cast("B")


@dataclass(frozen=True)
class MlpResidual:
    """Non-linear residual of ``AdapterConfig(kind="mlp")``: ``act(x_c @ up + b1) @ down`` with x_c = x - x_mean[0];
    ``up`` [d_in, h], ``b1`` [h], ``down`` [h, d_out], all fp32. ``activation`` is recorded in the artifact."""

    up: Tensor
    b1: Tensor
    down: Tensor
    activation: Activation

    def __post_init__(self) -> None:
        _check(self.activation in get_args(Activation), f"unknown mlp activation {self.activation!r}")
        _check(self.up.ndim == 2 and self.b1.ndim == 1 and self.down.ndim == 2, "mlp: up / b1 / down must be 2-D / 1-D / 2-D")
        _check(self.b1.shape[0] == self.up.shape[1] == self.down.shape[0],
               f"mlp: hidden sizes disagree (up {tuple(self.up.shape)}, b1 {tuple(self.b1.shape)}, "
               f"down {tuple(self.down.shape)})")

    @property
    def hidden(self) -> int:
        return int(self.up.shape[1])

    def __call__(self, x_c: Tensor, dtype: torch.dtype) -> Tensor:
        """``act(x_c @ up + b1) @ down`` in ``dtype`` on x_c's device."""
        up, b1, down = (t.to(x_c.device, dtype) for t in (self.up, self.b1, self.down))
        return _activate(x_c @ up + b1, self.activation) @ down


@dataclass(frozen=True)
class SlotLayerMap:
    """The map of one (target layer, target slot). Tensors are fp32 on save / load.

    ``inputs`` = (source layer, source slot) blocks in concat order (``kvt.models.base.input_order``: slot-major for
    multi-slot routes such as GLM index). ``W`` [d_in, d_out]; ``x_mean`` [G, d_in] or None (uncentered);
    ``y_mean`` [d_out] or None (also the GLM index intercept, with x_mean None)."""

    target_layer: int
    target_slot: str
    inputs: tuple[tuple[int, str], ...]
    heads: int
    W: Tensor
    x_mean: Tensor | None
    y_mean: Tensor | None
    mlp: MlpResidual | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", tuple((int(layer), str(slot)) for layer, slot in self.inputs))
        where = f"L{self.target_layer}.{self.target_slot}"
        _check(len(self.inputs) > 0, f"{where}: no inputs")
        _check(self.W.ndim == 2 and self.W.is_floating_point(), f"{where}: W must be a 2-D float tensor")
        _check(self.heads >= 1 and self.d_out % self.heads == 0, f"{where}: d_out {self.d_out} not split into "
                                                                 f"{self.heads} heads")
        if self.x_mean is not None:
            _check(self.x_mean.ndim == 2 and self.x_mean.shape[1] == self.d_in
                   and self.x_mean.shape[0] in (1, self.heads),
                   f"{where}: x_mean {tuple(self.x_mean.shape)} is not [1 or {self.heads}, {self.d_in}]")
        if self.y_mean is not None:
            _check(tuple(self.y_mean.shape) == (self.d_out,), f"{where}: y_mean {tuple(self.y_mean.shape)} is not "
                                                              f"[{self.d_out}]")
        if self.mlp is not None:
            _check(self.mlp.up.shape[0] == self.d_in and self.mlp.down.shape[1] == self.d_out,
                   f"{where}: mlp shapes do not match W {tuple(self.W.shape)}")

    @property
    def d_in(self) -> int:
        return int(self.W.shape[0])

    @property
    def d_out(self) -> int:
        return int(self.W.shape[1])

    def apply(self, x: Tensor, *, dtype: torch.dtype) -> Tensor:
        """Map concatenated features ``x`` [B, T, d_in] -> [B, T, d_out] computed in ``dtype`` (W, means and MLP cast to
        ``dtype`` on x's device, a no-op for a map already placed by :meth:`SlotMap.to`; one GEMM unless the means are
        per head)."""
        _check(x.ndim == 3 and x.shape[-1] == self.d_in,
               f"L{self.target_layer}.{self.target_slot}: input {tuple(x.shape)} is not [B, T, {self.d_in}]")
        dev = x.device
        x = x.to(dtype)
        W = self.W.to(dev, dtype)
        xm = None if self.x_mean is None else self.x_mean.to(dev, dtype)
        ym = None if self.y_mean is None else self.y_mean.to(dev, dtype)
        H = self.heads
        if xm is None or xm.shape[0] == 1:
            y = (x if xm is None else x - xm[0]) @ W
            if ym is not None:
                y = y + ym
        else:
            # per-head means (module doc): each head block centred on its own mean
            B, T = int(x.shape[0]), int(x.shape[1])
            hd = self.d_out // H
            Wh = W.reshape(self.d_in, H, hd).permute(1, 0, 2)
            out = torch.einsum("bhsf,hfd->bhsd", x.unsqueeze(1) - xm[None, :, None, :], Wh)
            if ym is not None:
                out = out + ym.reshape(H, hd)[None, :, None, :]
            y = out.permute(0, 2, 1, 3).reshape(B, T, self.d_out)
        if self.mlp is not None:
            y = y + self.mlp(x if xm is None else x - xm[0], dtype)
        return y

    def head_block(self, heads: slice) -> SlotLayerMap:
        """This map restricted to output head blocks ``heads`` (of ``self.heads``): the W / y_mean / ``mlp.down``
        columns and the per-head x_mean rows of those heads, as their own tensors (the whole map can be freed); the
        input side (W rows, a shared x_mean, ``mlp.up`` / ``b1``) is unchanged. Its output is exactly those columns
        of :meth:`apply` (every block is its own map). ``self`` for every head."""
        H = self.heads
        _check(0 <= heads.start < heads.stop <= H and heads.step in (None, 1),
               f"L{self.target_layer}.{self.target_slot}: head block {heads} outside its {H} heads")
        if heads.stop - heads.start == H:
            return self
        hd = self.d_out // H
        cols = slice(heads.start * hd, heads.stop * hd)

        def own(t: Tensor) -> Tensor:
            return t.clone(memory_format=torch.contiguous_format)

        xm = self.x_mean
        if xm is not None and xm.shape[0] > 1:
            _check(self.mlp is None or heads.start == 0, f"L{self.target_layer}.{self.target_slot}: an MLP residual "
                   "is centred on head 0's mean; per-head means + MLP cannot be split over heads")
            xm = own(xm[heads])
        mlp = None if self.mlp is None else replace(self.mlp, down=own(self.mlp.down[:, cols]))
        return replace(self, heads=heads.stop - heads.start, W=own(self.W[:, cols]), x_mean=xm,
                       y_mean=None if self.y_mean is None else own(self.y_mean[cols]), mlp=mlp)

    def tensors(self) -> dict[str, Tensor]:
        """The present tensors by file suffix, in digest order (W, x_mean, y_mean, mlp.up, mlp.b1, mlp.down)."""
        out = {"W": self.W, "x_mean": self.x_mean, "y_mean": self.y_mean}
        if self.mlp is not None:
            out.update({"mlp.up": self.mlp.up, "mlp.b1": self.mlp.b1, "mlp.down": self.mlp.down})
        return {k: t for k, t in out.items() if t is not None}

    def structure(self) -> dict[str, object]:
        """The digested structure: target_layer, target_slot, inputs, heads, shapes, which optional tensors exist,
        mlp activation."""
        return {
            "target_layer": int(self.target_layer), "target_slot": self.target_slot,
            "inputs": [[layer, slot] for layer, slot in self.inputs], "heads": int(self.heads),
            "d_in": self.d_in, "d_out": self.d_out,
            "x_mean_groups": None if self.x_mean is None else int(self.x_mean.shape[0]),
            "y_mean": self.y_mean is not None,
            "mlp": None if self.mlp is None else {"hidden": self.mlp.hidden, "activation": self.mlp.activation},
        }


@dataclass(frozen=True)
class SlotMap:
    """A whole map: ``layers`` sorted by (target_layer, target_slot), at most one per pair.

    ``source`` / ``receiver`` = ``ModelSpec.identity()`` of the two models; ``n_target_layers`` = the receiver's layer
    count (length of the output Slots lists). ``meta`` = method, run_key, records, curves, provenance: saved but NOT
    digested (so re-recording provenance never changes the digest and eval rows stay keyed)."""

    format: ClassVar[str] = FORMAT

    source: Mapping[str, object]
    receiver: Mapping[str, object]
    n_target_layers: int
    layers: tuple[SlotLayerMap, ...]
    meta: Mapping[str, object]

    def __post_init__(self) -> None:
        layers = tuple(sorted(self.layers, key=lambda m: (m.target_layer, m.target_slot)))
        object.__setattr__(self, "layers", layers)
        seen: set[tuple[int, str]] = set()
        for m in layers:
            key = (m.target_layer, m.target_slot)
            _check(key not in seen, f"two maps for target layer {key[0]} slot {key[1]!r}")
            _check(0 <= m.target_layer < self.n_target_layers,
                   f"target layer {m.target_layer} outside [0, {self.n_target_layers})")
            seen.add(key)

    def _header(self) -> dict[str, object]:
        return {"source": plain(self.source), "receiver": plain(self.receiver),
                "n_target_layers": int(self.n_target_layers), "layers": [m.structure() for m in self.layers]}

    def digest(self) -> str:
        """sha256 (first 16 hex) over: ``FORMAT``, canonical JSON of {source, receiver, n_target_layers, [structure()
        per layer]}, then each layer's tensors as contiguous little-endian fp32 bytes in the order W, x_mean, y_mean,
        mlp.up, mlp.b1, mlp.down (absent tensors contribute nothing; their absence is in the structure)."""
        h = hashlib.sha256(FORMAT.encode())
        h.update(canonical_json(self._header()).encode())
        for m in self.layers:
            for t in m.tensors().values():
                h.update(_fp32_bytes(t))
        return h.hexdigest()[:16]

    def apply(self, src: Slots, *, dtype: torch.dtype, only: Collection[str] | None = None) -> Slots:
        """Source slots (RoPE-free, per source layer [B, T, w]) -> target slots: for every target slot of the map (of
        ``only`` when given) a list of ``n_target_layers`` entries ([B, T, d_out] in ``dtype``, None for layers
        without a map). Eval: ``dtype`` = ``EvalSpec.map_dtype`` (bf16 default, matching today's eval arithmetic).

        Inputs of one target layer are concatenated on the device of its first input (other inputs are moved there);
        the output stays on that device (the adapter's ``from_slots`` places each layer)."""
        out: Slots = {s: [None] * self.n_target_layers for s in self.target_slots() if only is None or s in only}
        for m in self.layers:
            if m.target_slot not in out:
                continue
            pieces = []
            for layer, slot in m.inputs:
                per_layer = src.get(slot)
                t = None if per_layer is None or layer >= len(per_layer) else per_layer[layer]
                if t is None:
                    raise KeyError(f"map L{m.target_layer}.{m.target_slot} needs source slot {slot!r} of layer {layer}, "
                                   "which the source slots lack")
                pieces.append(t)
            dev = pieces[0].device
            x = torch.cat([t.to(dev) for t in pieces], dim=-1) if len(pieces) > 1 else pieces[0]
            out[m.target_slot][m.target_layer] = m.apply(x, dtype=dtype)
        return out

    def target_slots(self) -> tuple[str, ...]:
        """Target slots present, in first-appearance order."""
        return tuple(dict.fromkeys(m.target_slot for m in self.layers))

    def layer(self, target_layer: int, target_slot: str) -> SlotLayerMap:
        for m in self.layers:
            if m.target_layer == target_layer and m.target_slot == target_slot:
                return m
        raise KeyError(f"no map for target layer {target_layer} slot {target_slot!r}")

    def with_meta(self, **meta: object) -> SlotMap:
        """A copy with ``meta`` updated (digest unchanged)."""
        return replace(self, meta={**self.meta, **meta})

    def shard(self, plan: ShardPlan | None) -> SlotMap:
        """This tensor-parallel rank's map (module doc): every layer map over its target slot's global heads narrowed
        to the rank's heads (:meth:`SlotLayerMap.head_block`), so it outputs the LOCAL slots of the head-sharded
        receiver; ``meta[TP_GROUPS]`` records which maps had per-head means. A slot's heads are those of
        :func:`kvt.dist.shard_deltanet.slot_plan` (GQA: the KV heads; Qwen3.5: the DeltaNet key / value heads per
        slot; MLA: one latent head on every rank, kept whole); a layer map of a replicated slot, or already holding the
        rank's heads (idempotent), passes unchanged; another head count is refused. ``self`` when ``plan`` is None (an
        unsharded receiver) or nothing changed. Check the digest first: a shard's is not the artifact's."""
        if plan is None:
            return self
        from kvt.dist.shard_deltanet import slot_plan

        layers, changed = [], False
        groups: dict[str, int] = dict(self.meta.get(TP_GROUPS, {}))   # type: ignore[call-overload]
        for m in self.layers:
            sub = slot_plan(plan, m.target_slot)
            if sub is None or m.heads == sub.n_kv_local:
                layers.append(m)
                continue
            _check(m.heads == sub.n_kv, f"L{m.target_layer}.{m.target_slot}: {m.heads} head blocks; tensor "
                                        f"parallelism shards this slot over the receiver's {sub.n_kv} heads only")
            layers.append(m.head_block(sub.kv))
            if m.x_mean is not None and m.x_mean.shape[0] > 1:   # per-head means: one row left on a 1-head rank
                groups[f"{m.target_layer}.{m.target_slot}"] = int(m.x_mean.shape[0])
            changed = True
        if not changed:
            return self
        return replace(self, layers=tuple(layers), meta={**self.meta, TP_GROUPS: groups})

    def to(self, device: str | torch.device | Callable[[SlotLayerMap], str | torch.device],
           dtype: torch.dtype | None = None) -> SlotMap:
        """A copy with every tensor on ``device`` (or ``device(layer map)`` per layer: multi-device sources) in
        ``dtype`` (None keeps fp32). An eval places its map once on the devices and at the dtype ``apply`` runs at, so
        no apply re-uploads or re-casts W (the same cast, done once). A cast copy's ``digest()`` is not the
        artifact's: check the digest before casting."""

        def place(m: SlotLayerMap) -> SlotLayerMap:
            dev = device(m) if callable(device) else device

            def mv(t: Tensor | None) -> Tensor | None:
                return None if t is None else t.to(dev, dtype)

            mlp = None if m.mlp is None else replace(m.mlp, up=mv(m.mlp.up), b1=mv(m.mlp.b1), down=mv(m.mlp.down))
            return replace(m, W=mv(m.W), x_mean=mv(m.x_mean), y_mean=mv(m.y_mean), mlp=mlp)

        return replace(self, layers=tuple(place(m) for m in self.layers))

    def save(self, path: Path) -> None:
        """Atomic safetensors write (``kvt.store.atomic``). Tensor names ``L{t}.{slot}.W`` / ``.x_mean`` / ``.y_mean`` /
        ``.mlp.up`` / ``.mlp.b1`` / ``.mlp.down``; ``__metadata__`` = {"format": FORMAT, "digest": digest(),
        "artifact_json": canonical JSON of {source, receiver, n_target_layers, layers: [structure()], meta}}
        (SCHEMAS.md "SlotMap safetensors")."""
        tensors = {f"L{m.target_layer}.{m.target_slot}.{name}": t.detach().to("cpu", torch.float32)
                   for m in self.layers for name, t in m.tensors().items()}
        artifact = {**self._header(), "meta": plain(self.meta)}
        save_safetensors_atomic(Path(path), tensors, {"format": FORMAT, "digest": self.digest(),
                                                      "artifact_json": canonical_json(artifact)})

    @staticmethod
    def load(path: Path, device: str | torch.device = "cpu") -> SlotMap:
        """Read (geesefs-robust, no long mmap), rebuild, and verify the recorded digest; mismatch raises."""
        tensors, metadata = load_safetensors(Path(path), device=device)
        _check(metadata.get("format") == FORMAT, f"{path}: format {metadata.get('format')!r} is not {FORMAT!r}")
        _check("artifact_json" in metadata and "digest" in metadata, f"{path}: missing artifact_json / digest metadata")
        art = json.loads(metadata["artifact_json"])
        used: set[str] = set()

        def take(name: str) -> Tensor:
            _check(name in tensors, f"{path}: tensor {name} missing")
            _check(tensors[name].dtype == torch.float32, f"{path}: tensor {name} is {tensors[name].dtype}, not fp32")
            used.add(name)
            return tensors[name]

        layers = []
        for st in art["layers"]:
            base = f"L{st['target_layer']}.{st['target_slot']}"
            mlp = None
            if st["mlp"] is not None:
                mlp = MlpResidual(up=take(f"{base}.mlp.up"), b1=take(f"{base}.mlp.b1"), down=take(f"{base}.mlp.down"),
                                  activation=st["mlp"]["activation"])
            m = SlotLayerMap(target_layer=int(st["target_layer"]), target_slot=st["target_slot"],
                             inputs=tuple((int(a), str(b)) for a, b in st["inputs"]), heads=int(st["heads"]),
                             W=take(f"{base}.W"),
                             x_mean=None if st["x_mean_groups"] is None else take(f"{base}.x_mean"),
                             y_mean=take(f"{base}.y_mean") if st["y_mean"] else None, mlp=mlp)
            _check(m.structure() == st, f"{path}: {base} tensors do not match the recorded structure")
            layers.append(m)
        _check(used == set(tensors), f"{path}: unexpected tensors {sorted(set(tensors) - used)}")
        out = SlotMap(source=art["source"], receiver=art["receiver"], n_target_layers=int(art["n_target_layers"]),
                      layers=tuple(layers), meta=art["meta"])
        got = out.digest()
        _check(got == metadata["digest"], f"{path}: digest {got} != recorded {metadata['digest']}")
        return out


def gather_heads(local: SlotMap, plan: ShardPlan | None) -> SlotMap:
    """The whole map from every tensor-parallel rank's :meth:`SlotMap.shard` (collective: every rank calls it, with
    maps of one structure): each layer map's head columns / per-head x_mean rows all-gathered in rank order over its
    target slot's heads (:func:`kvt.dist.shard_deltanet.slot_plan`), a head replicated over several ranks (world >
    heads) taken from its first rank. Layer maps over every head (or of a replicated slot) pass unchanged; ``local``
    itself when ``plan`` is None. Tensors come back on ``local``'s devices (fp32 on the CPU after
    ``TrainableMap.fold``); they travel on this rank's device under NCCL."""
    if plan is None:
        return local
    from kvt.dist import tp
    from kvt.dist.shard import kv_slice
    from kvt.dist.shard_deltanet import slot_plan

    comm = tp.device() if tp.backend == "nccl" else torch.device("cpu")
    groups = dict(local.meta.get(TP_GROUPS, {}))   # type: ignore[call-overload]

    def gather(t: Tensor, dim: int, per_block: int, sub: ShardPlan) -> Tensor:
        starts = [kv_slice(sub.n_kv, sub.world, r).start for r in range(sub.world)]
        blocks = [starts[r] + j for r in range(sub.world) for j in range(sub.n_kv_local)]   # global head per block
        first = [blocks.index(h) for h in range(sub.n_kv)]                                  # its first gathered block
        got = tp.all_gather(t.to(comm), dim=dim)
        idx = torch.cat([torch.arange(b * per_block, (b + 1) * per_block) for b in first]).to(got.device)
        return got.index_select(dim, idx).to(t.device)

    layers = []
    for m in local.layers:
        sub = slot_plan(plan, m.target_slot)
        if sub is None or m.heads == sub.n_kv:
            layers.append(m)
            continue
        _check(m.heads == sub.n_kv_local, f"L{m.target_layer}.{m.target_slot}: {m.heads} head blocks is not this "
                                          f"rank's {sub.n_kv_local}")
        hd = m.d_out // m.heads
        xm = m.x_mean
        if xm is not None and f"{m.target_layer}.{m.target_slot}" in groups:
            xm = gather(xm, 0, 1, sub)
        mlp = None if m.mlp is None else replace(m.mlp, down=gather(m.mlp.down, 1, hd, sub))
        layers.append(replace(m, heads=sub.n_kv, W=gather(m.W, 1, hd, sub), x_mean=xm,
                              y_mean=None if m.y_mean is None else gather(m.y_mean, 0, hd, sub), mlp=mlp))
    return replace(local, layers=tuple(layers), meta={k: v for k, v in local.meta.items() if k != TP_GROUPS})
