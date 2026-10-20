"""Legacy maps -> read-only ``kvt-slotmap-v1`` maps under ``maps/legacy/<pair>/<id>/`` (SCHEMAS.md sections 1, 6, 7):
``map.safetensors``, ``record.json`` and a ``LEGACY.md`` listing how the recipe differs from the clean code (SPEC
section 10), with the arithmetic kept.

* **TransferMapArtifact** (Qwen / Mistral / ERNIE; ridge, HeteroFold, rwridge, KVLingo): per target layer and kind
  (key -> slot ``k``, value -> slot ``v``) the per-head maps are concatenated along the output (head h = columns
  ``[h*hd, (h+1)*hd)``); ``inputs`` = the layer's source layers in their stored order (one block per source layer of
  the same slot, head-major as the old ``_flatten_heads``). ``x_mean`` is ``[1, d_in]`` when every head has the same
  mean, ``[heads, d_in]`` otherwise (rwridge's per-head weighted means); an uncentered map (every x_mean and y_mean
  exactly zero: the KVLingo base) gets neither, which subtracts / adds nothing either way. W is copied byte for byte
  (fp32 stored maps; another stored dtype is upcast exactly and noted). The MLP residual (``adapter = "mlp"``) keeps
  its tensors and the erf GELU; it is centered by head 0's mean, as before.
* **Glm5Map** (GLM-4.7-Flash -> GLM-5.3): ``"<t>.key"`` -> slot ``rope_k`` reading the band's ``rope_k``,
  ``"<t>.value"`` -> ``latent`` reading the band's ``latent``, ``"<t>.index"`` -> ``index`` reading all band ``rope_k``
  blocks then all band ``latent`` blocks (``input_order``; critic #1), ``"<t>.index_bias"`` -> the index slot's
  ``y_mean`` (``x_mean`` None). One head per slot.

The new ``SlotMap.apply`` is the old per-head einsum (heads > 1) and plain ``x @ W`` (one head), so a converted map
applied in bf16 reproduces the old eval bridge's arithmetic; :func:`legacy_apply` re-implements the old formulas for
the float-tolerance verification (old ``mapper._apply_head_maps`` / ``_apply_mlp_residual``, ``glm5_map.map_cache``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from kvt.config.keys import plain
from kvt.config.schema import MapEntry
from kvt.maps.artifact import MlpResidual, SlotLayerMap, SlotMap
from kvt.migrate.legacy import LegacyGlm5Map, LegacyHeadMap, LegacyMlp, LegacyTransferMap
from kvt.models.base import Slots, input_order
from kvt.store.atomic import write_json_atomic, write_text_atomic

RECORD_FORMAT = "kvt-map-record-v1"
CONVERTER = "kvt.migrate.maps"
GQA_SLOTS = {"key": "k", "value": "v"}
GLM_SLOTS = {"key": "rope_k", "value": "latent", "index": "index"}


class MapConversionError(ValueError):
    """A legacy map does not fit the receiver geometry or the SlotMap invariants."""


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise MapConversionError(msg)


def _f32(t: Tensor, notes: list[str]) -> Tensor:
    if t.dtype != torch.float32:
        note = f"stored {t.dtype} tensors upcast to float32 (exact)"
        if note not in notes:
            notes.append(note)
    return t.detach().to("cpu", torch.float32).contiguous()


# ------------------------------------------------------------------------------------------------- TransferMap
def _head_block(heads: Sequence[LegacyHeadMap], slot: str, t: int, inputs: tuple[tuple[int, str], ...],
                mlp: LegacyMlp | None, notes: list[str]) -> SlotLayerMap:
    _check([h.head for h in heads] == list(range(len(heads))), f"L{t}.{slot}: heads {[h.head for h in heads]} are "
           "not 0..H-1 in order")
    W = torch.cat([_f32(h.weights, notes) for h in heads], dim=1)
    xm = torch.stack([_f32(h.x_mean, notes) for h in heads])
    ym = torch.cat([_f32(h.y_mean, notes) for h in heads])
    if not bool(xm.any()) and not bool(ym.any()):
        x_mean, y_mean = None, None
    else:
        x_mean = xm[:1].clone() if bool((xm == xm[:1]).all()) else xm
        y_mean = ym
    res = None
    if mlp is not None:
        res = MlpResidual(up=_f32(mlp.up, notes), b1=_f32(mlp.bias, notes),
                          down=_f32(mlp.down, notes), activation="gelu_erf")
    return SlotLayerMap(target_layer=t, target_slot=slot, inputs=inputs, heads=len(heads), W=W, x_mean=x_mean,
                        y_mean=y_mean, mlp=res)


def transfer_layers(legacy: LegacyTransferMap, *, n_target_layers: int, target_width: int | None,
                    notes: list[str]) -> tuple[SlotLayerMap, ...]:
    """The SlotLayerMaps of a TransferMapArtifact (module doc). ``target_width`` = the receiver's k / v slot width
    (n_kv * head_dim; checked when given)."""
    d_src = legacy.source_kv_heads * legacy.head_dim
    out = []
    for lm in legacy.layers:
        _check(0 <= lm.target_layer < n_target_layers, f"target layer {lm.target_layer} outside the receiver's "
               f"{n_target_layers} layers")
        d_in = len(lm.source_layers) * d_src
        for kind, heads, mlp in (("key", lm.key_heads, lm.key_mlp), ("value", lm.value_heads, lm.value_mlp)):
            slot = GQA_SLOTS[kind]
            for h in heads:
                _check(tuple(h.weights.shape)[0] == d_in, f"L{lm.target_layer}.{slot} head {h.head}: weights "
                       f"{tuple(h.weights.shape)} do not read {len(lm.source_layers)} source layers x {d_src}")
            m = _head_block(heads, slot, lm.target_layer, tuple((s, slot) for s in lm.source_layers), mlp, notes)
            if target_width is not None:
                _check(m.d_out == target_width, f"L{lm.target_layer}.{slot}: {m.d_out} outputs, receiver slot "
                       f"width {target_width}")
            out.append(m)
    return tuple(out)


# ------------------------------------------------------------------------------------------------- Glm5Map
def glm5_layers(legacy: LegacyGlm5Map, *, widths: Mapping[str, int] | None, notes: list[str]) -> tuple[SlotLayerMap, ...]:
    """The SlotLayerMaps of a Glm5Map (module doc); ``widths`` = the slot widths (rope_k 64, latent 512, index 128)
    to check against, when known."""
    out = []
    used: set[str] = set()
    for t, band in enumerate(legacy.source_layers):
        band = tuple(int(s) for s in band)
        for kind in ("key", "value", "index"):
            name = f"{t}.{kind}"
            if name not in legacy.weights:
                _check(kind == "index", f"Glm5Map: {name} missing")
                continue
            used.add(name)
            slot = GLM_SLOTS[kind]
            inputs = input_order(("rope_k", "latent"), band) if kind == "index" else input_order((slot,), band)
            bias = None
            if kind == "index" and f"{t}.index_bias" in legacy.weights:
                used.add(f"{t}.index_bias")
                bias = _f32(legacy.weights[f"{t}.index_bias"], notes).reshape(-1)
            m = SlotLayerMap(target_layer=t, target_slot=slot, inputs=inputs, heads=1,
                             W=_f32(legacy.weights[name], notes), x_mean=None, y_mean=bias)
            if widths is not None and slot in widths:
                _check(m.d_out == widths[slot], f"L{t}.{slot}: {m.d_out} outputs, receiver width {widths[slot]}")
            out.append(m)
    _check(used == set(legacy.weights), f"Glm5Map: unconverted tensors {sorted(set(legacy.weights) - used)[:5]}")
    return tuple(out)


# ------------------------------------------------------------------------------------------------- the artifact
def convert(legacy: LegacyTransferMap | LegacyGlm5Map, *, source: Mapping[str, object], receiver: Mapping[str, object],
            n_target_layers: int, widths: Mapping[str, int] | None, meta: Mapping[str, object],
            notes: list[str]) -> SlotMap:
    """The SlotMap of a legacy map. ``source`` / ``receiver`` = the identities it was trained with (today's, unless the
    manifest overrides fields); ``widths`` = the receiver's slot widths (checked when given)."""
    if isinstance(legacy, LegacyGlm5Map):
        layers = glm5_layers(legacy, widths=widths, notes=notes)
        _check(len(legacy.source_layers) == n_target_layers, f"Glm5Map covers {len(legacy.source_layers)} target "
               f"layers, the receiver has {n_target_layers}")
    else:
        w = None if widths is None else widths.get("k")
        layers = transfer_layers(legacy, n_target_layers=n_target_layers, target_width=w, notes=notes)
    return SlotMap(source=dict(source), receiver=dict(receiver), n_target_layers=n_target_layers, layers=layers,
                   meta=dict(meta))


# ------------------------------------------------------------------------------------------------- old apply
def legacy_apply(legacy: LegacyTransferMap | LegacyGlm5Map, src: Slots, *, dtype: torch.dtype) -> Slots:
    """The OLD map arithmetic on RoPE-free source slots (new slot names; [B, T, w] per layer) in ``dtype``: per head
    ``einsum("bhsf,hfd->bhsd", x - x_mean_h, W_h) + y_mean_h`` (+ the MLP residual on x - x_mean_0), heads flattened
    head-major (old ``mapper._apply_head_maps``); GLM ``x @ W`` (+ index bias) per slot (``glm5_map.map_cache``)."""
    out: Slots = {}
    if isinstance(legacy, LegacyGlm5Map):
        n = len(legacy.source_layers)
        for t, band in enumerate(legacy.source_layers):
            xk = torch.cat([src["rope_k"][s] for s in band], -1).to(dtype)  # type: ignore[union-attr]
            xv = torch.cat([src["latent"][s] for s in band], -1).to(dtype)  # type: ignore[union-attr]
            w = {k: v.to(xk.device, dtype) for k, v in legacy.weights.items() if k.startswith(f"{t}.")}
            out.setdefault("rope_k", [None] * n)[t] = xk @ w[f"{t}.key"]
            out.setdefault("latent", [None] * n)[t] = xv @ w[f"{t}.value"]
            if f"{t}.index" in w:
                ix = torch.cat([xk, xv], -1) @ w[f"{t}.index"]
                if f"{t}.index_bias" in w:
                    ix = ix + w[f"{t}.index_bias"]
                out.setdefault("index", [None] * n)[t] = ix
        return out
    n = max(lm.target_layer for lm in legacy.layers) + 1
    for lm in legacy.layers:
        for kind, heads, mlp in (("key", lm.key_heads, lm.key_mlp), ("value", lm.value_heads, lm.value_mlp)):
            slot = GQA_SLOTS[kind]
            x = torch.cat([src[slot][s] for s in lm.source_layers], -1).to(dtype)  # type: ignore[union-attr]
            dev = x.device
            W = torch.stack([h.weights.to(dev, dtype) for h in heads])
            xm = torch.stack([h.x_mean.to(dev, dtype) for h in heads])
            ym = torch.stack([h.y_mean.to(dev, dtype) for h in heads])
            y = torch.einsum("bhsf,hfd->bhsd", x.unsqueeze(1) - xm[None, :, None, :], W) + ym[None, :, None, :]
            B, H, T, hd = y.shape
            if mlp is not None:
                xc = x - heads[0].x_mean.to(dev, dtype)
                up, b, down = (t_.to(dev, dtype) for t_ in (mlp.up, mlp.bias, mlp.down))
                res = torch.nn.functional.gelu(xc @ up + b) @ down
                y = y + res.view(B, T, H, hd).permute(0, 2, 1, 3)
            out.setdefault(slot, [None] * n)[lm.target_layer] = y.permute(0, 2, 1, 3).reshape(B, T, H * hd)
    return out


@dataclass(frozen=True)
class ApplyCheck:
    """Worst relative error (max |new - old| / max |old| per slot output) over random inputs, per dtype."""

    rel: Mapping[str, float]
    tol: Mapping[str, float]

    @property
    def ok(self) -> bool:
        return all(self.rel[k] <= self.tol[k] for k in self.rel)


def random_slots(slotmap: SlotMap, *, tokens: int = 7, seed: int = 0, scale: float = 1.0) -> Slots:
    """Random fp32 source slots covering every input of ``slotmap`` (batch 1)."""
    g = torch.Generator().manual_seed(seed)
    widths: dict[tuple[int, str], int] = {}
    for m in slotmap.layers:   # single-slot routes size their blocks; multi-slot routes (GLM index) reuse them
        if all(s == m.inputs[0][1] for _, s in m.inputs):
            for layer, slot in m.inputs:
                widths[(layer, slot)] = m.d_in // len(m.inputs)
    for m in slotmap.layers:
        for layer, slot in m.inputs:
            if (layer, slot) not in widths:
                raise MapConversionError(f"cannot size source slot {slot} of layer {layer}")
    n_src = max(layer for layer, _ in widths) + 1
    out: Slots = {}
    for (layer, slot), w in sorted(widths.items()):
        out.setdefault(slot, [None] * n_src)[layer] = scale * torch.randn(1, tokens, w, generator=g)
    return out


def verify_apply(legacy: LegacyTransferMap | LegacyGlm5Map, slotmap: SlotMap, *, seed: int = 0,
                 tol: Mapping[str, float] | None = None) -> ApplyCheck:
    """``SlotMap.apply`` vs :func:`legacy_apply` on random inputs: fp64 (the math; ~1e-12) and bf16 (the eval
    arithmetic: identical up to float noise of equal-order operations)."""
    tol = dict(tol or {"fp64": 1e-10, "bf16": 2e-2})
    src = random_slots(slotmap, seed=seed)
    rel = {}
    for name, dt in (("fp64", torch.float64), ("bf16", torch.bfloat16)):
        new = slotmap.apply(src, dtype=dt)
        old = legacy_apply(legacy, src, dtype=dt)
        worst = 0.0
        for slot, per in old.items():
            for t, o in enumerate(per):
                if o is None:
                    continue
                n_ = new[slot][t]
                _check(n_ is not None, f"converted map lacks L{t}.{slot}")
                d = (n_.double() - o.double()).abs().max().item()  # type: ignore[union-attr]
                worst = max(worst, d / max(o.double().abs().max().item(), 1e-30))
        rel[name] = worst
    return ApplyCheck(rel=rel, tol=tol)


# ------------------------------------------------------------------------------------------------- record
def legacy_summary(legacy: LegacyTransferMap | LegacyGlm5Map) -> dict[str, object]:
    """What the legacy file says about its fit (metadata, kept verbatim for the record)."""
    if isinstance(legacy, LegacyGlm5Map):
        return {"format": "glm5-mla-v1", "ids": list(legacy.ids), "metadata": dict(legacy.metadata),
                "bands": [list(b) for b in legacy.source_layers]}
    d = legacy.description
    return {"format": d["format_version"], "ids": [d["source_model_id"], d["source_revision"], d["target_model_id"],
                                                   d["target_revision"]],
            "metadata": legacy.metadata, "bands": [list(lm.source_layers) for lm in legacy.layers]}


def map_record(*, legacy_run_key: str, slotmap: SlotMap, pair: str, map_name: str, entry: MapEntry,
               answers_key: str | None, legacy: LegacyTransferMap | LegacyGlm5Map, legacy_path: str,
               selection: Mapping[str, object] | None, notes: Sequence[str]) -> dict[str, object]:
    """``record.json`` of a migrated read-only map (``maps/legacy/<pair>/<legacy_run_key>/``; SCHEMAS.md section 7):
    the recipe the pair config gives it (what the clean code would reproduce), the identities it is filed under (the
    SlotMap's: the trained ones), the answer set it trained on, the legacy fit's own records and ``migrated_from``."""
    summary = legacy_summary(legacy)
    meta = summary["metadata"]
    return {"format": RECORD_FORMAT, "run_key": legacy_run_key, "legacy_run_key": legacy_run_key,
            "digest": slotmap.digest(), "pair": pair, "map_name": map_name, "preset": entry.preset, "task": entry.task,
            "override": plain(entry.override), "method": plain(entry.method), "source": plain(slotmap.source),
            "receiver": plain(slotmap.receiver), "answers_key": answers_key,
            "stage1": {"legacy": summary, "selection": plain(selection) if selection is not None else None},
            "provenance": {"code_commit": meta.get("git_commit") or meta.get("code_commit"),  # type: ignore[union-attr]
                           "gpu": meta.get("gpu"), "tf": meta.get("transformers"),  # type: ignore[union-attr]
                           "torch": meta.get("torch")},  # type: ignore[union-attr]
            "migrated_from": {"path": legacy_path, "legacy_digest": legacy.digest(), "converter": CONVERTER,
                              "notes": list(notes)}}


def legacy_md(record: Mapping[str, Any]) -> str:
    """``LEGACY.md``: what the map is and every way its recipe differs from the clean code (the record's notes)."""
    mf = record["migrated_from"]
    lines = [f"# Legacy map {record['legacy_run_key']} ({record['pair']} / {record['map_name']})", "",
             "Read-only: converted from the old code's artifact, never fitted or re-keyed by the clean code "
             "(SPEC section 10).", "",
             f"- legacy file: `{mf['path']}` (old digest `{mf['legacy_digest']}`)",
             f"- SlotMap digest: `{record['digest']}`",
             f"- recipe of record: preset `{record['preset']}`" + (f", task `{record['task']}`" if record["task"] else "")
             + (f", override `{json.dumps(record['override'], sort_keys=True)}`" if record["override"] else ""),
             f"- answer set: `{record['answers_key']}`" if record["answers_key"] else "- answer set: none",
             "", "## How its recipe differs from the clean code", ""]
    return "\n".join(lines + [f"- {n}" for n in mf["notes"]]) + "\n"


def write_map(out_dir: Path, slotmap: SlotMap, record: Mapping[str, Any]) -> None:
    """``map.safetensors``, ``LEGACY.md``, then ``record.json`` (atomic each; the record is the 'done' marker)."""
    out_dir = Path(out_dir)
    slotmap.save(out_dir / "map.safetensors")
    write_text_atomic(out_dir / "LEGACY.md", legacy_md(record))
    write_json_atomic(out_dir / "record.json", dict(record))
