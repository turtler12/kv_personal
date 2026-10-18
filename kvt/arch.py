# pyright: reportMissingImports=false
"""Per-family KV geometry and rotary (RoPE) convention.

Every cache operation in kvt works in a model's RoPE-free "content" space: keys are stripped of the model's own
rotation after capture and re-rotated with the receiver's rotation before decoding. The rotation convention is a
property of the model family, dispatched on ``config.model_type``:

* ``half_split`` (Llama / Qwen, every model_type not listed below): pairs ``(i, i + d/2)``; the original
  :mod:`kvt.rope` helpers, applied in the cache dtype (unchanged, bitwise, for every Qwen3 path).
* ``interleaved`` (ERNIE 4.5 dense ``ernie4_5`` and MoE ``ernie4_5_moe``; transformers
  ``models/ernie4_5/modeling_ernie4_5.py`` ``apply_rotary_pos_emb``): pairs ``(2i, 2i + 1)``; the first half of the
  rotary module's ``cos`` / ``sin`` ``repeat_interleave(2)``-ed, ``rotate_half(x) = stack((-x[..., 1::2],
  x[..., 0::2]), -1).flatten(-2)``, computed in float32 and cast back to the key dtype -- exactly the model's own
  arithmetic, so :func:`apply_rope_interleaved` reproduces the cached keys from the pre-RoPE keys.
* GLM (1018 GLM pair; transformers ``models/glm4`` / ``models/glm4_moe`` ``apply_rotary_pos_emb``): PARTIAL rotary
  (``partial_rotary_factor`` 0.5: only dims ``[0, rotary_dim)`` = [0, 64) of 128 rotate, the rest pass through; the
  rotary module's ``cos`` / ``sin`` are ``rotary_dim`` wide, and the models take ``rotary_dim = cos.shape[-1]``).
  ``glm4`` (GLM-4-9B-0414) rotates those dims INTERLEAVED in the key dtype (no float32 upcast: :data:`NATIVE_DTYPE_MATH`);
  ``glm4_moe`` (GLM-4.5 / 4.6 / 4.7) rotates them HALF-SPLIT (pairs ``(i, i + rotary_dim/2)``, the :mod:`kvt.rope` math).
  :class:`kvt.modeling.QwenRotaryAdapter` applies the family convention to the first ``rotary_dim`` dims and keeps the
  rest (:func:`rotary_dim`); a full-width model (every other family) takes the unchanged code path.

The rotary module's ``cos`` / ``sin`` already carry ``attention_scaling`` (s; 1.0 for default RoPE): the forward
rotation is ``s * R``, so its exact inverse is ``R^T / s`` = ``(x cos - rot(x) sin) / s^2``. The division happens only
when ``s != 1`` (the default-RoPE path is untouched).

Geometry (:func:`kv_geometry`): layers / KV heads / head_dim (``head_dim`` falls back to ``hidden_size //
num_attention_heads`` when the config omits it, as ERNIE-4.5-21B-A3B's does) / RoPE convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

HALF_SPLIT = "half_split"
INTERLEAVED = "interleaved"

# model_type -> rotary convention for every family that is NOT the Llama/Qwen half-split default
_ROPE_BY_MODEL_TYPE: dict[str, str] = {
    "ernie4_5": INTERLEAVED,
    "ernie4_5_moe": INTERLEAVED,
    # explicit for documentation (= the default): Mistral / Ministral-3 (kvt/mistral3.py builds them as 4.57
    # MistralForCausalLM; yarn RoPE with attention_scaling 1.416 on the 128B, inverted exactly by the strip)
    "mistral": HALF_SPLIT,
    "ministral3": HALF_SPLIT,
    # GLM (1018): both partial (rotary_dim 64 of head_dim 128); the 9B dense model interleaved, the MoE models half-split
    "glm4": INTERLEAVED,
    "glm4_moe": HALF_SPLIT,
}
# interleaved families whose model rotates in the KEY dtype (cos / sin cast to it; ERNIE upcasts to float32)
NATIVE_DTYPE_MATH: frozenset[str] = frozenset({"glm4"})


def rope_convention(config: Any) -> str:
    """``"interleaved"`` for the families in ``_ROPE_BY_MODEL_TYPE``, else ``"half_split"`` (Qwen / Llama)."""
    return _ROPE_BY_MODEL_TYPE.get(str(getattr(config, "model_type", "") or ""), HALF_SPLIT)


def rotary_dim(config: Any, head_dim: int) -> int:
    """Rotated dims per head: ``int(head_dim * partial_rotary_factor)`` (transformers' default RoPE init; 1.0 when the
    config has no factor) -- GLM: 64 of 128; every other family: ``head_dim``."""
    factor = getattr(config, "partial_rotary_factor", None)
    return int(head_dim * float(1.0 if factor is None else factor))


@dataclass(frozen=True, slots=True)
class KVGeometry:
    model_type: str
    layers: int
    kv_heads: int
    head_dim: int
    rope: str
    rotary_dim: int | None = None  # rotated dims per head (None = head_dim; GLM: 64)


def kv_geometry(config: Any) -> KVGeometry:
    """KV-cache geometry of a Transformers config (see the module docstring)."""
    from .modeling import infer_model_shape

    shape = infer_model_shape(config)
    return KVGeometry(model_type=str(getattr(config, "model_type", "") or ""), layers=shape.layers,
                      kv_heads=shape.kv_heads, head_dim=shape.head_dim, rope=rope_convention(config),
                      rotary_dim=rotary_dim(config, shape.head_dim))


def check_same_head_dim(source_dim: int, target_dim: int, *, where: str) -> None:
    """kvt maps between models of EQUAL head_dim (KV head counts may differ: the artifact's single ``head_dim``
    describes both sides)."""
    if int(source_dim) != int(target_dim):
        raise ValueError(f"{where}: source head_dim {int(source_dim)} != target head_dim {int(target_dim)}; kvt "
                         f"supports differing KV head counts but not differing head dims")


def _interleaved_angles(angles: Any, values: Any) -> Any:
    """Model-rotary ``cos``/``sin`` (``[batch, seq, d]``, ``[seq, d]`` or ``[batch, 1, seq, d]``; the usual
    ``cat(freqs, freqs)`` layout) -> float32 ``[batch|1, 1, seq, d]`` with the first half repeat-interleaved."""
    import torch

    dim, seq = int(values.shape[-1]), int(values.shape[-2])
    a = angles.to(device=values.device, dtype=torch.float32)
    if a.shape[-1] != dim:
        raise ValueError(f"rotary angles last dimension must be {dim}; got {a.shape[-1]}")
    if a.ndim == 2:
        a = a.unsqueeze(0)
    if a.ndim == 3:
        a = a.unsqueeze(1)
    if a.ndim != 4 or a.shape[-2] != seq:
        raise ValueError(f"rotary angles of shape {tuple(angles.shape)} do not match keys {tuple(values.shape)}")
    return a[..., : dim // 2].repeat_interleave(2, dim=-1)


def _rotate_interleaved(x: Any) -> Any:
    import torch

    return torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)


def apply_rope_interleaved(values: Any, cos: Any, sin: Any, *, inverse: bool = False, scaling: float = 1.0,
                           native_dtype: bool = False) -> Any:
    """ERNIE-4.5 interleaved RoPE on ``[batch, heads, seq, d]`` (float32 math, cast back to ``values.dtype``);
    ``inverse=True`` is the exact inverse of the forward rotation (incl. ``attention_scaling``). ``native_dtype``
    (GLM-4 ``glm4``): the FORWARD rotation in ``values.dtype`` with ``cos`` / ``sin`` cast to it, as that model computes
    it (bitwise in bf16 too); the inverse stays in float32."""
    import torch

    if values.ndim != 4:
        raise ValueError("values must be shaped [batch, heads, seq, dim]")
    if values.shape[-1] % 2 != 0:
        raise ValueError("RoPE requires an even last dimension")
    if not torch.is_floating_point(values):
        raise TypeError("values must be a floating-point tensor")
    c = _interleaved_angles(cos, values)
    s = _interleaved_angles(sin, values)
    if native_dtype and not inverse:
        c, s = c.to(values.dtype), s.to(values.dtype)
        return (values * c) + (_rotate_interleaved(values) * s)
    x = values.float()
    if not inverse:
        return ((x * c) + (_rotate_interleaved(x) * s)).to(values.dtype)
    out = (x * c) - (_rotate_interleaved(x) * s)
    if float(scaling) != 1.0:
        out = out / (float(scaling) ** 2)
    return out.to(values.dtype)


def has_k_norm(model: Any) -> bool:
    """Whether the model's attention normalises keys per head (Qwen3 ``self_attn.k_norm``; ERNIE 4.5 has none)."""
    layers = getattr(getattr(model, "model", None), "layers", None)
    return bool(layers) and getattr(layers[0].self_attn, "k_norm", None) is not None


def require_k_norm(model: Any, where: str) -> None:
    if not has_k_norm(model):
        model_type = getattr(getattr(model, "config", None), "model_type", "?")
        raise ValueError(f"{where} re-imposes the receiver's per-head key RMSNorm (self_attn.k_norm), which "
                         f"{model_type} does not have; turn key_renorm off")
