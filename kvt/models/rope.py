"""RoPE strip / apply for one cache slot, without the model: the slot's keys move between the model's rotated cache
and RoPE-free "content" space (``to_slots`` strips, ``from_slots`` re-applies, possibly at the other model's theta).

Conventions (``RopeSpec.convention``, explicit per slot in ``ModelSpec.rope``):

* ``half`` -- half-split pairs ``(i, i + d/2)`` (Qwen3, Ministral3 / Mistral-Medium-3.5, GLM). The angles are cast to
  the key dtype and the rotation runs in the key dtype, exactly as the models' own ``apply_rotary_pos_emb`` (and the
  old ``kvt.rope.apply_rope``) compute it. GLM writes its interleaved RoPE de-interleaved,
  ``cat(x_even*cos - x_odd*sin, x_odd*cos + x_even*sin)``, which IS the half-split rotation of the de-interleaved
  content, so ``half`` strips / re-applies GLM's ``rope_k`` and ``index`` slots exactly (``glm5_map.py:5-9``).
* ``interleaved`` -- pairs ``(2i, 2i + 1)`` (ERNIE-4.5): float32 angles (ERNIE's rotary module keeps full precision),
  float32 math, result cast back to the key dtype (``modeling_ernie4_5.apply_rotary_pos_emb``).
* partial -- ``rotary_dim`` < head width: the convention acts on ``x[..., :rotary_dim]``, the rest passes through
  (GLM-5.3 ``index``: 64 of 128).
* ``attention_scaling`` (yarn's cos/sin factor ``s``; Mistral-Medium-3.5: 1.416) -- the forward rotation is ``s * R``,
  so the strip is ``R^T / s`` = ``(x cos' - rot(x) sin') / s^2`` with the scaled angles ``cos' = s cos`` (the division
  happens only when ``s != 1``, in the math dtype of the convention).

Angles are those of the HF rotary modules: ``inv_freq`` from ``theta`` / ``rotary_dim`` (``scaling`` = the non-default
HF ``rope_parameters``, computed by ``transformers.modeling_rope_utils.ROPE_INIT_FUNCTIONS``), ``freqs = pos * inv_freq``
in float32, ``cos = cos(cat(freqs, freqs)) * s``. The numerics equal the old ``kvt.modeling.QwenRotaryAdapter``
``strip_keys`` / ``apply_keys`` on the model's own rotary module (``tests/models/test_rope.py`` against goldens
dumped from ``~/kvt_ref``).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

from kvt.models.base import RopeSpec

if TYPE_CHECKING:
    from transformers import PretrainedConfig


def inv_freq(rope: RopeSpec) -> tuple[Tensor, float]:
    """(float32 inverse frequencies [rotary_dim / 2], attention scaling) of ``rope``, as the HF rotary module
    computes them. Default RoPE: ``1 / theta ** (arange(0, d, 2) / d)``; other types (``scaling["rope_type"]``, e.g.
    ``yarn``): ``ROPE_INIT_FUNCTIONS`` on a config holding exactly ``rope``'s fields."""
    d = int(rope.rotary_dim)
    if d <= 0 or d % 2:
        raise ValueError(f"rotary_dim must be positive and even, got {d}")
    rope_type = "default" if rope.scaling is None else str(rope.scaling.get("rope_type", "default"))
    if rope_type == "default":
        return 1.0 / (rope.theta ** (torch.arange(0, d, 2, dtype=torch.int64).to(torch.float) / d)), 1.0
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    if rope_type not in ROPE_INIT_FUNCTIONS:
        raise ValueError(f"unsupported rope_type {rope_type!r}")
    params = {k: v for k, v in rope.scaling.items() if k != "partial_rotary_factor"}
    params.update(rope_theta=rope.theta, rope_type=rope_type)
    cfg = SimpleNamespace(rope_parameters=params, head_dim=d, hidden_size=d, num_attention_heads=1,
                          max_position_embeddings=int(params.get("max_position_embeddings", 0) or 0),
                          standardize_rope_params=lambda: None)
    freq, scaling = ROPE_INIT_FUNCTIONS[rope_type](cfg, None)
    return freq.to(torch.float), float(scaling)


def rope_spec(convention: Literal["half", "interleaved"], hf_config: PretrainedConfig, *, rotary_dim: int) -> RopeSpec:
    """The :class:`RopeSpec` of one slot from a (tf5, standardized) HF config: theta and scaling from
    ``hf_config.rope_parameters``, ``attention_scaling`` as the model's rotary module derives it. The convention and
    ``rotary_dim`` come from the adapter (``ModelSpec.rope`` / the slot geometry), never from the config."""
    params = dict(getattr(hf_config, "rope_parameters", None) or {})
    if "rope_theta" not in params:
        raise ValueError(f"{type(hf_config).__name__}: no rope_parameters['rope_theta']")
    theta = float(params.pop("rope_theta"))
    params.pop("partial_rotary_factor", None)
    rope_type = str(params.get("rope_type", "default"))
    if rope_type != "default" and "max_position_embeddings" not in params:
        params["max_position_embeddings"] = int(hf_config.max_position_embeddings)
    scaling = None if rope_type == "default" else params
    spec = RopeSpec(convention=convention, rotary_dim=int(rotary_dim), theta=theta, scaling=scaling)
    _, s = inv_freq(spec)
    return RopeSpec(convention=convention, rotary_dim=int(rotary_dim), theta=theta, scaling=scaling,
                    attention_scaling=s)


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rotate_interleaved(x: Tensor) -> Tensor:
    return torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)


class RotaryCodec:
    """Strip / re-apply one slot's RoPE on ``[..., T, head_dim]`` tensors at absolute positions (``[T]`` shared by
    the batch, or ``[B, T]`` with ``B = x.shape[0]``). ``strip`` is the exact inverse of the model's forward rotation
    (``attention_scaling`` included); ``apply`` reproduces it. :meth:`strip_slot` / :meth:`apply_slot` take slot
    tensors ``[B, T, heads * head_dim]`` (head-major width)."""

    def __init__(self, rope: RopeSpec, head_dim: int, *, device: torch.device | str = "cpu") -> None:
        if rope.convention not in ("half", "interleaved"):
            raise ValueError(f"unknown RoPE convention {rope.convention!r}")
        if rope.rotary_dim > head_dim:
            raise ValueError(f"rotary_dim {rope.rotary_dim} > head_dim {head_dim}")
        self.rope = rope
        self.head_dim = int(head_dim)
        freq, scaling = inv_freq(rope)
        if abs(scaling - rope.attention_scaling) > 1e-6 * max(1.0, scaling):
            raise ValueError(f"RopeSpec.attention_scaling {rope.attention_scaling} != {scaling} derived from scaling")
        self.inv_freq = freq.to(device)

    @property
    def scaling(self) -> float:
        return float(self.rope.attention_scaling)

    def angles(self, positions: Tensor, *, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor]:
        """(cos, sin) ``[T, rotary_dim]`` or ``[B, T, rotary_dim]``: the HF rotary module's output, in ``dtype``."""
        pos = torch.as_tensor(positions, device=device).long()
        if pos.ndim not in (1, 2):
            raise ValueError(f"positions must be [T] or [B, T], got shape {tuple(pos.shape)}")
        freqs = pos[..., None].float() * self.inv_freq.to(device=device, dtype=torch.float)
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * self.scaling).to(dtype), (emb.sin() * self.scaling).to(dtype)

    def _angles_for(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Angles broadcast against ``x`` [..., T, d] (float32 for interleaved, x.dtype for half)."""
        dtype = torch.float32 if self.rope.convention == "interleaved" else x.dtype
        cos, sin = self.angles(positions, dtype=dtype, device=x.device)
        if cos.shape[-2] != x.shape[-2]:
            raise ValueError(f"{cos.shape[-2]} positions for {x.shape[-2]} tokens")
        if cos.ndim == 3:   # [B, T, d] -> [B, 1.., T, d]
            if x.ndim < 3 or cos.shape[0] not in (1, x.shape[0]):
                raise ValueError(f"positions batch {cos.shape[0]} does not match x {tuple(x.shape)}")
            shape = (cos.shape[0],) + (1,) * (x.ndim - 3) + tuple(cos.shape[1:])
            cos, sin = cos.reshape(shape), sin.reshape(shape)
        if self.rope.convention == "interleaved":
            half = cos.shape[-1] // 2
            cos = cos[..., :half].repeat_interleave(2, dim=-1)
            sin = sin[..., :half].repeat_interleave(2, dim=-1)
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
        if self.rope.convention == "half":
            if inverse:
                out = (part * cos) + (_rotate_half(part) * -sin)
                if s != 1.0:
                    out = out / (s * s)
            else:
                out = (part * cos) + (_rotate_half(part) * sin)
        else:
            f = part.float()
            if inverse:
                out = (f * cos) - (_rotate_interleaved(f) * sin)
                if s != 1.0:
                    out = out / (s ** 2)
            else:
                out = (f * cos) + (_rotate_interleaved(f) * sin)
            out = out.to(part.dtype)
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


def describe(rope: RopeSpec) -> Mapping[str, object]:
    """Plain JSON-able form of a RopeSpec (records, goldens)."""
    return {"convention": rope.convention, "rotary_dim": rope.rotary_dim, "theta": rope.theta,
            "scaling": None if rope.scaling is None else dict(rope.scaling),
            "attention_scaling": rope.attention_scaling}
