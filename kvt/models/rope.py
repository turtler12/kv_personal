"""RoPE strip / apply for one cache slot without the model: keys move between the rotated cache and RoPE-free content
space (``to_slots`` strips, ``from_slots`` re-applies), plus the load-time :func:`rope_selfcheck` every adapter runs.

Only the ``half`` convention (partial ``rotary_dim`` and yarn ``attention_scaling`` supported); frequencies come from
the model's own rotary class, and only static (sequence-length-independent) rope types are accepted.
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

from kvt.models.base import RopeSpec

if TYPE_CHECKING:
    from torch import nn
    from transformers import PretrainedConfig

    from kvt.models.base import ModelAdapter

STATIC_ROPE_TYPES: tuple[str, ...] = ("default", "linear", "yarn", "llama3", "proportional", "ntk_alpha")
"""HF rope types whose inverse frequencies do not depend on the sequence length (the codec's allowlist); ``ntk_alpha``
= HunYuan's "dynamic" with a fixed ``alpha`` (base stretched once, as its rotary module relabels it)."""

_LENGTH_DEPENDENT = {
    "dynamic": "dynamic NTK regrows inv_freq once a position passes max_position_embeddings (and a chunked prefill "
               "mixes frequencies inside one cache)",
    "longrope": "longrope switches to its long factors once a forward's max position passes "
                "original_max_position_embeddings",
}

ROPE_PARAMETER_KEYS: frozenset[str] = frozenset({
    "rope_theta", "rope_type", "type", "factor", "original_max_position_embeddings", "max_position_embeddings",
    "attention_factor", "beta_fast", "beta_slow", "mscale", "mscale_all_dim", "truncate", "low_freq_factor",
    "high_freq_factor", "partial_rotary_factor", "llama_4_scaling_beta", "alpha"})
"""``rope_parameters`` keys the codec understands (``type`` = the legacy alias of ``rope_type``; the Llama-4 query
scale ``llama_4_scaling_beta`` touches queries only, never the cached keys)."""

SELFCHECK_TOKENS = 8
"""Tokens of each self-check prefill (rope_audit section 4: two 8-token forwards)."""

SELFCHECK_TOL: Mapping[str, Mapping[str, float]] = {
    "shift": {"low": 2e-2, "fp32": 1e-5},
    "round_trip": {"low": 1e-2, "fp32": 1e-5},
}
"""Relative max-abs tolerances of the self-check (rope_audit section 4), for 16-bit ("low") and float32 caches."""


class RopeConfigError(ValueError):
    """The model's RoPE configuration is one the codec cannot strip exactly."""


class RopeSelfCheckError(RuntimeError):
    """The load-time RoPE self-check failed: the codec does not invert what the loaded model writes."""


# -- config checks
def _text_config(hf_config: PretrainedConfig) -> PretrainedConfig:
    get = getattr(hf_config, "get_text_config", None)
    return get(decoder=True) if callable(get) else hf_config


def check_rope_config(hf_config: PretrainedConfig) -> tuple[dict[str, object], str]:
    """(``rope_parameters`` dict, rope type) of a standardized text config; :class:`RopeConfigError` names any
    unsupported feature."""
    cfg = _text_config(hf_config)
    name = type(cfg).__name__
    _check_nope(cfg, name)
    params = dict(getattr(cfg, "rope_parameters", None) or {})
    nested = sorted(k for k, v in params.items() if isinstance(v, Mapping))
    if nested:
        raise RopeConfigError(f"{name}: per-layer-type rope_parameters {nested} (one RopeSpec per slot cannot hold "
                              "them) are not supported")
    return check_rope_params(params, name)


def _check_nope(cfg: PretrainedConfig, name: str) -> None:
    nope = getattr(cfg, "no_rope_layers", None)
    if nope:
        raise RopeConfigError(f"{name}: no_rope_layers {list(nope)!r} (per-layer NoPE) is not supported")
    if getattr(cfg, "no_rope_layer_interval", None):
        raise RopeConfigError(f"{name}: no_rope_layer_interval {cfg.no_rope_layer_interval!r} is not supported")


def check_rope_params(params: dict[str, object], name: str) -> tuple[dict[str, object], str]:
    """(``params``, rope type) of one flat ``rope_parameters`` dict, refusing mrope, length-dependent or unknown types,
    unknown keys and a missing theta."""
    if any(k.startswith("mrope") for k in params):
        raise RopeConfigError(f"{name}: multimodal rope (mrope) {sorted(k for k in params if k.startswith('mrope'))} "
                              "is not supported")
    declared = str(params.get("rope_type", params.get("type", "default")))
    rope_type = "ntk_alpha" if declared == "dynamic" and params.get("alpha") else declared
    if rope_type in _LENGTH_DEPENDENT:
        raise RopeConfigError(f"{name}: rope_type {rope_type!r} is not static ({_LENGTH_DEPENDENT[rope_type]}); "
                              "RotaryCodec cannot strip it")
    if rope_type not in STATIC_ROPE_TYPES:
        raise RopeConfigError(f"{name}: rope_type {rope_type!r} is not one of {STATIC_ROPE_TYPES}")
    if "type" in params and str(params["type"]) != declared:
        raise RopeConfigError(f"{name}: rope_parameters type {params['type']!r} != rope_type {rope_type!r}")
    unknown = sorted(set(params) - ROPE_PARAMETER_KEYS)
    if unknown:
        raise RopeConfigError(f"{name}: unknown rope_parameters keys {unknown}")
    if "rope_theta" not in params:
        raise RopeConfigError(f"{name}: no rope_parameters['rope_theta']")
    return params, rope_type


def model_rotary(hf_config: PretrainedConfig) -> nn.Module:
    """The model's own ``*RotaryEmbedding`` module (the single one in its HF modeling file), built on CPU from its
    text config."""
    cfg = _text_config(hf_config)
    mt = str(cfg.model_type)
    mod = importlib.import_module(f"transformers.models.{mt}.modeling_{mt}")
    found = {id(c): c for n in dir(mod) if n.endswith("RotaryEmbedding") and not n.startswith("_")
             and isinstance(c := getattr(mod, n), type)}
    if len(found) != 1:
        raise RopeConfigError(f"{mt}: expected one *RotaryEmbedding class in {mod.__name__}, found "
                              f"{sorted(c.__name__ for c in found.values())}")
    return next(iter(found.values()))(config=cfg)


def rope_spec(convention: Literal["half"], hf_config: PretrainedConfig, *,
              rotary_dim: int | None = None, rotary: nn.Module | None = None,
              rope_interleave: bool = False) -> RopeSpec:
    """The :class:`RopeSpec` of one slot: convention and ``rope_interleave`` from the adapter, ``inv_freq`` /
    ``attention_scaling`` from ``rotary`` (default :func:`model_rotary`); ``rotary_dim`` must be 2 * len(inv_freq)."""
    params, rope_type = check_rope_config(hf_config)
    cfg = _text_config(hf_config)
    rot = model_rotary(hf_config) if rotary is None else rotary
    module_type = str(getattr(rot, "rope_type", rope_type))
    if module_type != rope_type:
        raise RopeConfigError(f"{type(cfg).__name__}: rotary module type {module_type!r} != config {rope_type!r}")
    if rot.inv_freq.dtype != torch.float32:
        raise RopeConfigError(f"{type(cfg).__name__}: rotary inv_freq is {rot.inv_freq.dtype}, not float32")
    freq = rot.inv_freq.detach().to("cpu", torch.float32)
    width = 2 * int(freq.numel())
    if rotary_dim is not None and int(rotary_dim) != width:
        raise RopeConfigError(f"{type(cfg).__name__}: the adapter expects rotary_dim {rotary_dim}, the rotary module "
                              f"rotates {width} dims (2 * len(inv_freq))")
    theta = float(params.pop("rope_theta"))
    params.pop("partial_rotary_factor", None)
    if rope_type != "default" and "max_position_embeddings" not in params:
        params["max_position_embeddings"] = int(cfg.max_position_embeddings)
    return RopeSpec(convention=convention, rotary_dim=width, theta=theta,
                    scaling=None if rope_type == "default" else params,
                    attention_scaling=float(rot.attention_scaling), inv_freq=tuple(float(x) for x in freq.tolist()),
                    rope_interleave=bool(rope_interleave))


def layer_type_rope_spec(convention: Literal["half", "interleaved"], hf_config: PretrainedConfig, layer_type: str,
                         *, rotary: nn.Module, rotary_dim: int | None = None) -> RopeSpec:
    """The :class:`RopeSpec` of one layer type of a model with per-layer-type ``rope_parameters`` (Gemma-4), from the
    live module's ``<layer_type>_inv_freq``. HF ``proportional`` zero-frequency pairs pass through unchanged."""
    cfg = _text_config(hf_config)
    name = f"{type(cfg).__name__}[{layer_type}]"
    _check_nope(cfg, type(cfg).__name__)
    nested = dict(getattr(cfg, "rope_parameters", None) or {})
    sub = nested.get(layer_type)
    if not isinstance(sub, Mapping):
        raise RopeConfigError(f"{name}: rope_parameters has no per-layer-type entry {layer_type!r} "
                              f"(keys {sorted(nested)})")
    params, rope_type = check_rope_params(dict(sub), name)
    types = getattr(rotary, "rope_type", None)
    module_type = str(types.get(layer_type)) if isinstance(types, Mapping) else str(types)
    if module_type != rope_type:
        raise RopeConfigError(f"{name}: rotary module type {module_type!r} != config {rope_type!r}")
    live = getattr(rotary, f"{layer_type}_inv_freq", None)
    if not isinstance(live, Tensor):
        raise RopeConfigError(f"{name}: the rotary module has no {layer_type}_inv_freq buffer")
    if live.dtype != torch.float32:
        raise RopeConfigError(f"{name}: rotary inv_freq is {live.dtype}, not float32")
    freq = live.detach().to("cpu", torch.float32)
    width = 2 * int(freq.numel())
    if rotary_dim is not None and int(rotary_dim) != width:
        raise RopeConfigError(f"{name}: the adapter expects rotary_dim {rotary_dim}, the rotary module rotates "
                              f"{width} dims (2 * len(inv_freq))")
    theta = float(params.pop("rope_theta"))
    params.pop("partial_rotary_factor", None)
    if rope_type != "default" and "max_position_embeddings" not in params:
        params["max_position_embeddings"] = int(cfg.max_position_embeddings)
    scale = float(getattr(rotary, f"{layer_type}_attention_scaling", 1.0))
    return RopeSpec(convention=convention, rotary_dim=width, theta=theta,
                    scaling=None if rope_type == "default" else params, attention_scaling=scale,
                    inv_freq=tuple(float(x) for x in freq.tolist()))


def inv_freq(rope: RopeSpec) -> tuple[Tensor, float]:
    """(float32 inverse frequencies [rotary_dim / 2], attention scaling) of ``rope``; a spec without stored
    ``inv_freq`` must be default RoPE."""
    d = int(rope.rotary_dim)
    if d <= 0 or d % 2:
        raise ValueError(f"rotary_dim must be positive and even, got {d}")
    if rope.inv_freq is not None:
        if 2 * len(rope.inv_freq) != d:
            raise ValueError(f"rotary_dim {d} != 2 * len(inv_freq) {2 * len(rope.inv_freq)}")
        return torch.tensor(rope.inv_freq, dtype=torch.float32), float(rope.attention_scaling)
    if rope.scaling is not None:
        raise ValueError("a non-default RopeSpec needs inv_freq from the model's rotary class (rope_spec)")
    if rope.attention_scaling != 1.0:
        raise ValueError(f"default RoPE has attention_scaling 1.0, got {rope.attention_scaling}")
    return 1.0 / (rope.theta ** (torch.arange(0, d, 2, dtype=torch.int64).to(torch.float) / d)), 1.0


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RotaryCodec:
    """Strip / re-apply one slot's RoPE on ``[..., T, head_dim]`` at absolute positions (``[T]`` or ``[B, T]``).
    ``strip`` exactly inverts the model's rotation (scaling included); ``*_slot`` take ``[B, T, heads * head_dim]``."""

    def __init__(self, rope: RopeSpec, head_dim: int, *, device: torch.device | str = "cpu") -> None:
        if rope.convention != "half":
            raise ValueError(f"unknown RoPE convention {rope.convention!r} (only 'half'; the even/odd 'interleaved' "
                             "convention was removed 2026-10-23, docs/MIGRATION.md)")
        if rope.rotary_dim > head_dim:
            raise ValueError(f"rotary_dim {rope.rotary_dim} > head_dim {head_dim}")
        self.rope = rope
        self.head_dim = int(head_dim)
        freq, _ = inv_freq(rope)
        self.inv_freq = freq.to(device)
        self._freq: dict[torch.device, Tensor] = {}       # per-device cache: no host copy (and sync) per call

    @property
    def scaling(self) -> float:
        return float(self.rope.attention_scaling)

    def angles(self, positions: Tensor, *, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor]:
        """(cos, sin) ``[T, rotary_dim]`` or ``[B, T, rotary_dim]``: the HF rotary module's output, in ``dtype``."""
        pos = torch.as_tensor(positions, device=device).long()
        if pos.ndim not in (1, 2):
            raise ValueError(f"positions must be [T] or [B, T], got shape {tuple(pos.shape)}")
        freq = self._freq.get(pos.device)
        if freq is None:
            freq = self._freq[pos.device] = self.inv_freq.to(device=pos.device, dtype=torch.float)
        freqs = pos[..., None].float() * freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * self.scaling).to(dtype), (emb.sin() * self.scaling).to(dtype)

    def _angles_for(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Angles broadcast against ``x`` [..., T, d] in x.dtype (half-split)."""
        cos, sin = self.angles(positions, dtype=x.dtype, device=x.device)
        if cos.shape[-2] != x.shape[-2]:
            raise ValueError(f"{cos.shape[-2]} positions for {x.shape[-2]} tokens")
        if cos.ndim == 3:   # [B, T, d] -> [B, 1.., T, d]
            if x.ndim < 3 or cos.shape[0] not in (1, x.shape[0]):
                raise ValueError(f"positions batch {cos.shape[0]} does not match x {tuple(x.shape)}")
            shape = (cos.shape[0],) + (1,) * (x.ndim - 3) + tuple(cos.shape[1:])
            cos, sin = cos.reshape(shape), sin.reshape(shape)
        return cos, sin

    def _rotate(self, x: Tensor, positions: Tensor, inverse: bool) -> Tensor:
        if not torch.is_floating_point(x):
            raise TypeError("RoPE needs a floating-point tensor")
        if x.shape[-1] != self.head_dim:
            raise ValueError(f"last dim {x.shape[-1]} != head_dim {self.head_dim}")
        rd = self.rope.rotary_dim
        part = x if rd == self.head_dim else x[..., :rd]
        cos, sin = self._angles_for(part, positions)
        s = self.scaling
        if inverse:
            out = (part * cos) + (_rotate_half(part) * -sin)
            if s != 1.0:
                out = out / (s * s)
        else:
            out = (part * cos) + (_rotate_half(part) * sin)
        return out if rd == self.head_dim else torch.cat([out, x[..., rd:]], dim=-1)

    def strip(self, x: Tensor, positions: Tensor) -> Tensor:
        """Rotated cache keys [..., T, head_dim] -> RoPE-free content (same dtype)."""
        return self._rotate(x, positions, inverse=True)

    def apply(self, x: Tensor, positions: Tensor) -> Tensor:
        """RoPE-free content [..., T, head_dim] -> the model's rotated keys at ``positions`` (same dtype)."""
        return self._rotate(x, positions, inverse=False)

    def _slot(self, x: Tensor, positions: Tensor, inverse: bool) -> Tensor:
        if x.ndim != 3 or x.shape[-1] % self.head_dim:
            raise ValueError(f"slot tensors are [B, T, heads * {self.head_dim}], got {tuple(x.shape)}")
        b, t, w = x.shape
        heads = x.reshape(b, t, w // self.head_dim, self.head_dim).transpose(1, 2)
        return self._rotate(heads, positions, inverse).transpose(1, 2).reshape(b, t, w)

    def strip_slot(self, x: Tensor, positions: Tensor) -> Tensor:
        """:meth:`strip` on a slot tensor [B, T, heads * head_dim]."""
        return self._slot(x, positions, inverse=True)

    def apply_slot(self, x: Tensor, positions: Tensor) -> Tensor:
        """:meth:`apply` on a slot tensor [B, T, heads * head_dim]."""
        return self._slot(x, positions, inverse=False)


def inv_freq_sha(rope: RopeSpec) -> str:
    """sha256 (12 hex) of the float32 inverse frequencies' bytes (rope provenance in records)."""
    freq, _ = inv_freq(rope)
    return hashlib.sha256(freq.contiguous().numpy().tobytes()).hexdigest()[:12]


def describe(rope: RopeSpec) -> Mapping[str, object]:
    """JSON-able form of a RopeSpec (frequencies represented by :func:`inv_freq_sha`)."""
    return {"convention": rope.convention, "rotary_dim": rope.rotary_dim, "theta": rope.theta,
            "scaling": None if rope.scaling is None else dict(rope.scaling),
            "attention_scaling": rope.attention_scaling, "rope_interleave": rope.rope_interleave,
            "inv_freq_sha": inv_freq_sha(rope)}


# -- self-check
def live_rotary(model: nn.Module) -> nn.Module | None:
    """The loaded model's text ``*RotaryEmbedding`` module (outside any vision tower), or None (fakes)."""
    found = [m for n, m in model.named_modules() if type(m).__name__.endswith("RotaryEmbedding") and "vision" not in n]
    if len(found) > 1:
        raise RopeSelfCheckError(f"{type(model).__name__}: several rotary modules {[type(m).__name__ for m in found]}")
    return found[0] if found else None


def _selfcheck_ids(adapter: ModelAdapter, n: int) -> list[int]:
    """The first ``n`` non-special ids of the adapter's tokenizer (from the middle of the vocabulary without one)."""
    vocab = int(adapter.model.get_input_embeddings().num_embeddings)
    tok = getattr(adapter, "tok", None)
    special = set(tok.all_special_ids) if tok is not None else set()
    start = 0 if tok is not None else vocab // 2
    ids = [i for i in range(start, vocab) if i not in special][:n]
    if len(ids) < n:
        raise RopeSelfCheckError(f"{adapter.spec.name}: fewer than {n} non-special token ids")
    return ids


def selfcheck_position(adapter: ModelAdapter, n: int = SELFCHECK_TOKENS) -> int:
    """P of the position-shift check, chosen past every rope threshold the model may cross."""
    cfg = _text_config(adapter.model.config)
    orig = (getattr(cfg, "rope_parameters", None) or {}).get("original_max_position_embeddings") or 0
    return max(int(orig), int(adapter.spec.context_max) - n, n)


def _rel(a: Tensor, b: Tensor) -> float:
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    return float((a - b).abs().max() / a.abs().max().clamp_min(1e-12))


def rope_selfcheck(adapter: ModelAdapter, *, ids: Sequence[int] | None = None, position: int | None = None,
                   static: bool = True) -> dict[str, object]:
    """Check every RoPE slot of a loaded adapter: codec == live rotary module (``static``), the same tokens at
    positions 0 and P strip to the same content, and a slot round trip; raises :class:`RopeSelfCheckError`."""
    slots = [s for s in adapter.cache.slots if s.rope is not None]
    if not slots:
        return {"position": None, "slots": {}}
    codecs = {s.name: RotaryCodec(s.rope, s.head_dim) for s in slots}
    live_rope = getattr(adapter, "live_rope", None) if static else None
    rot = live_rotary(adapter.model) if static and live_rope is None else None
    if static and live_rope is None and rot is None:
        raise RopeSelfCheckError(f"{adapter.spec.name}: no rotary module to check the codecs against")
    for name, codec in codecs.items() if static else ():
        what = f"{adapter.spec.name} slot {name} ({dict(describe(codec.rope))})"
        if live_rope is not None:     # per-layer-type rotary module (Gemma-4)
            live, scaling, rtype = live_rope(name)
        else:
            assert rot is not None
            live, scaling, rtype = rot.inv_freq, rot.attention_scaling, getattr(rot, "rope_type", "default")
        live = live.detach()
        if live.dtype != torch.float32:
            raise RopeSelfCheckError(f"{what}: live inv_freq is {live.dtype}, not float32")
        if not torch.equal(codec.inv_freq.cpu(), live.cpu()):
            raise RopeSelfCheckError(f"{what}: codec inv_freq != the live rotary module's")
        if abs(codec.scaling - float(scaling)) > 1e-6:
            raise RopeSelfCheckError(f"{what}: attention_scaling {codec.scaling} != live {scaling}")
        if str(rtype) not in STATIC_ROPE_TYPES:
            raise RopeSelfCheckError(f"{what}: live rope type {rtype!r} is not static")
        if codec.rope.rotary_dim != 2 * live.numel():
            raise RopeSelfCheckError(f"{what}: rotary_dim {codec.rope.rotary_dim} != 2 * {live.numel()}")
    n = SELFCHECK_TOKENS
    p = selfcheck_position(adapter, n) if position is None else int(position)
    dev = adapter.input_device
    x = torch.tensor([list(ids) if ids is not None else _selfcheck_ids(adapter, n)], dtype=torch.long, device=dev)
    if x.shape[1] != n:
        raise ValueError(f"rope_selfcheck takes {n} token ids, got {x.shape[1]}")
    pos0 = torch.arange(n, device=dev)[None]
    pos_p = pos0 + p
    low = adapter.dtype in (torch.bfloat16, torch.float16)
    # fp32: cos / sin error grows ~P * 2^-24 with the angle, so the shift tolerance scales with P; a wrong rope is O(1)
    tol_shift = SELFCHECK_TOL["shift"]["low"] if low else max(SELFCHECK_TOL["shift"]["fp32"], 4e-9 * p)
    tol_rt = SELFCHECK_TOL["round_trip"]["low" if low else "fp32"]
    with torch.no_grad():
        s0 = adapter.to_slots(adapter.prefill(x, position_ids=pos0).cache, positions=pos0)
        s_p = adapter.to_slots(adapter.prefill(x, position_ids=pos_p).cache, positions=pos_p)
        back = adapter.to_slots(adapter.from_slots(s0, positions=pos0[0], dtype=adapter.dtype, frozen=False))
    report: dict[str, object] = {}
    for s in slots:
        layer = s.layers[0]
        a, b, r = s0[s.name][layer], s_p[s.name][layer], back[s.name][layer]
        # a slot kept only on a tail of positions by from_slots (short sliding window) round-trips that tail
        shift, rt = _rel(a, b), _rel(a[:, -int(r.shape[1]):], r)
        what = f"{adapter.spec.name} slot {s.name} ({dict(describe(s.rope))})"
        if not shift <= tol_shift:     # NaN fails too
            raise RopeSelfCheckError(f"{what}: layer-{layer} content at positions 0 vs {p} differs by {shift:.3e} "
                                     f"(> {tol_shift:g})")
        if not rt <= tol_rt:
            raise RopeSelfCheckError(f"{what}: layer-{layer} slot round trip error {rt:.3e} (> {tol_rt:g})")
        report[s.name] = {"rope": describe(s.rope), "shift_err": shift, "round_trip_err": rt}
    return {"position": p, "slots": report}
