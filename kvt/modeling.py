# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportOptionalCall=false
"""Pinned model loading helpers for the Qwen3 real-checkpoint KV-transfer POC.

The default TrustRouter install must not import heavyweight research dependencies.
This module therefore imports Transformers and PyTorch only inside functions that
actually load checkpoints.
"""

# Transformers and Torch are optional and imported only by the isolated POC.
# pyright: reportGeneralTypeIssues=false

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .rope import apply_rope, invert_rope

QWEN3_SOURCE_MODEL_ID = "Qwen/Qwen3-0.6B"
QWEN3_SOURCE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
QWEN3_TARGET_MODEL_ID = "Qwen/Qwen3-1.7B"
QWEN3_TARGET_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


@dataclass(frozen=True, slots=True)
class PinnedCheckpoint:
    """A Hugging Face checkpoint that must always be loaded at an immutable revision."""

    model_id: str
    revision: str
    expected_layers: int | None = None
    expected_kv_heads: int | None = None
    expected_head_dim: int | None = None
    expected_rope_theta: float | None = None
    expected_max_position_embeddings: int | None = None

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("model_id is required")
        if not self.revision or len(self.revision) < 12:
            raise ValueError("revision must be an immutable commit hash")


QWEN3_0P6B = PinnedCheckpoint(
    model_id=QWEN3_SOURCE_MODEL_ID,
    revision=QWEN3_SOURCE_REVISION,
    expected_layers=28,
    expected_kv_heads=8,
    expected_head_dim=128,
    expected_rope_theta=1_000_000.0,
    expected_max_position_embeddings=40_960,
)
QWEN3_1P7B = PinnedCheckpoint(
    model_id=QWEN3_TARGET_MODEL_ID,
    revision=QWEN3_TARGET_REVISION,
    expected_layers=28,
    expected_kv_heads=8,
    expected_head_dim=128,
    expected_rope_theta=1_000_000.0,
    expected_max_position_embeddings=40_960,
)


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    """Loaded model bundle returned by :func:`load_pinned_checkpoint`."""

    spec: PinnedCheckpoint
    tokenizer: Any
    model: Any
    config: Any
    model_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ModelShape:
    """Subset of decoder geometry required for KV-transfer compatibility checks."""

    layers: int
    kv_heads: int
    head_dim: int
    rope_theta: float | None
    max_position_embeddings: int | None
    sliding_window: int | None


@dataclass(frozen=True, slots=True)
class QwenRotaryAdapter:
    """Expose a loaded model's exact rotary embedding as cache operations.

    Historical name (``kvt.map_fused`` dispatches on it): the convention follows the model's family
    (:func:`kvt.arch.rope_convention` on ``model.config.model_type``) -- Qwen/Llama half-split (the original
    :mod:`kvt.rope` path, unchanged) or ERNIE-4.5 interleaved (:func:`kvt.arch.apply_rope_interleaved`). Strip is the
    exact inverse of the model's forward rotation, incl. a non-unit ``rotary_emb.attention_scaling``. PARTIAL rotary
    (GLM: the rotary module's angles are narrower than the head, ``rotary_dim = cos.shape[-1]`` as the model takes it):
    the convention is applied to ``keys[..., :rotary_dim]`` and the remaining dims pass through unchanged."""

    model: Any

    def strip_keys(self, keys: Any, positions: Any, layer_index: int | None = None) -> Any:
        """Remove the model's RoPE rotation from post-RoPE cache keys."""

        del layer_index
        cos, sin = self._cos_sin(keys, positions)
        return self._partial(keys, cos, sin, self._strip)

    def apply_keys(self, keys: Any, positions: Any, layer_index: int | None = None) -> Any:
        """Apply the model's RoPE rotation to content-space cache keys."""

        del layer_index
        cos, sin = self._cos_sin(keys, positions)
        return self._partial(keys, cos, sin, self._apply)

    @staticmethod
    def _partial(keys: Any, cos: Any, sin: Any, fn: Any) -> Any:
        """``fn`` on the whole head (full-width angles: every family but GLM, the unchanged path) or on the first
        ``cos.shape[-1]`` dims with the rest passed through (partial rotary)."""
        rd = int(cos.shape[-1])
        if rd == int(keys.shape[-1]):
            return fn(keys, cos, sin)
        if rd > int(keys.shape[-1]) or rd % 2:
            raise ValueError(f"rotary angles of width {rd} do not fit keys of head_dim {int(keys.shape[-1])}")
        import torch

        return torch.cat([fn(keys[..., :rd], cos, sin), keys[..., rd:]], dim=-1)

    def _strip(self, keys: Any, cos: Any, sin: Any) -> Any:
        if self.interleaved:
            from .arch import apply_rope_interleaved

            return apply_rope_interleaved(keys, cos, sin, inverse=True, scaling=self.attention_scaling)
        out = invert_rope(keys, cos, sin)
        scaling = self.attention_scaling
        if scaling != 1.0:  # cos/sin carry the scaling s: forward = s*R, so the inverse is R^T / s = (.)/s^2
            out = out / (scaling * scaling)
        return out

    def _apply(self, keys: Any, cos: Any, sin: Any) -> Any:
        if self.interleaved:
            from .arch import NATIVE_DTYPE_MATH, apply_rope_interleaved

            native = str(getattr(getattr(self.model, "config", None), "model_type", "") or "") in NATIVE_DTYPE_MATH
            return apply_rope_interleaved(keys, cos, sin, native_dtype=native)
        return apply_rope(keys, cos, sin)

    @property
    def partial(self) -> bool:
        """The model rotates only part of each head (GLM ``partial_rotary_factor`` < 1)."""
        from .arch import rotary_dim

        config = getattr(self.model, "config", None)
        head_dim = getattr(config, "head_dim", None) or 0
        return bool(head_dim) and rotary_dim(config, int(head_dim)) < int(head_dim)

    @property
    def rope_convention(self) -> str:
        from .arch import rope_convention

        return rope_convention(getattr(self.model, "config", None))

    @property
    def interleaved(self) -> bool:
        from .arch import INTERLEAVED

        return self.rope_convention == INTERLEAVED

    @property
    def attention_scaling(self) -> float:
        rotary = getattr(getattr(self.model, "model", None), "rotary_emb", None)
        return float(getattr(rotary, "attention_scaling", 1.0) or 1.0)

    def require_half_split(self, where: str) -> None:
        """Raise for a model whose RoPE is not the FULL-WIDTH half-split convention (code paths that apply
        ``kvt.rope.apply_rope`` to precomputed ``_cos_sin`` angles directly: on partial-rotary angles that would
        silently rotate the whole head)."""
        if self.interleaved:
            raise NotImplementedError(f"{where} applies Qwen/Llama half-split RoPE to precomputed angles; "
                                      f"{getattr(self.model.config, 'model_type', '?')} uses interleaved RoPE")
        if self.partial:
            raise NotImplementedError(f"{where} applies full-width half-split RoPE to precomputed angles; "
                                      f"{getattr(self.model.config, 'model_type', '?')} rotates only part of each head "
                                      "(partial_rotary_factor < 1)")

    def _cos_sin(self, keys: Any, positions: Any) -> tuple[Any, Any]:
        import torch

        base_model = getattr(self.model, "model", None)
        rotary = getattr(base_model, "rotary_emb", None)
        if rotary is None or not callable(rotary):
            raise TypeError("loaded model does not expose model.rotary_emb")
        position_ids = torch.as_tensor(positions, device=keys.device, dtype=torch.long)
        if position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)
        if position_ids.ndim != 2:
            raise ValueError("positions must have shape [sequence] or [batch, sequence]")
        if position_ids.shape[0] == 1 and keys.shape[0] > 1:
            position_ids = position_ids.expand(keys.shape[0], -1)
        if position_ids.shape != (keys.shape[0], keys.shape[2]):
            raise ValueError("positions do not match cache batch and sequence dimensions")
        reference = torch.zeros(
            (keys.shape[0], keys.shape[2], 1), device=keys.device, dtype=keys.dtype
        )
        cos, sin = rotary(reference, position_ids)
        return cos, sin


def qwen3_poc_pair() -> tuple[PinnedCheckpoint, PinnedCheckpoint]:
    """Return the exact checkpoint pair specified by the POC plan."""

    return QWEN3_0P6B, QWEN3_1P7B


def load_pinned_checkpoint(
    spec: PinnedCheckpoint,
    *,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
    torch_dtype: str | Any = "auto",
    device_map: str | dict[str, Any] | None = "auto",
    local_files_only: bool = False,
    model_factory: Any | None = None,
    tokenizer_factory: Any | None = None,
    config_factory: Any | None = None,
    extra_model_kwargs: dict[str, Any] | None = None,
) -> LoadedCheckpoint:
    """Load a causal LM and tokenizer at a pinned revision.

    The factory arguments make unit and smoke tests independent of network access.
    When factories are omitted, ``transformers`` and ``torch`` are imported lazily.
    """

    if not spec.revision:
        raise ValueError("refusing to load an unpinned checkpoint")

    # Passing a Hub repo ID to recent Transformers versions can still trigger a
    # tokenizer metadata request even with ``local_files_only=True``. Resolve the
    # immutable snapshot first so every loader sees a real local directory.
    pretrained_path = spec.model_id
    if local_files_only and all(
        factory is None
        for factory in (model_factory, tokenizer_factory, config_factory)
    ):
        from huggingface_hub import snapshot_download

        pretrained_path = snapshot_download(
            repo_id=spec.model_id,
            revision=spec.revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            local_files_only=True,
        )

    if model_factory is None or tokenizer_factory is None or config_factory is None:
        # AutoAWQ 0.2.9 imports a historical Transformers activation alias.
        # Install the behaviorally identical name only for AWQ checkpoints and
        # before from_pretrained lazily imports the quantization integration.
        if spec.model_id.upper().endswith("-AWQ"):
            import transformers.activations as activations  # type: ignore

            if not hasattr(activations, "PytorchGELUTanh"):
                setattr(activations, "PytorchGELUTanh", activations.GELUTanh)
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore

        model_factory = model_factory or AutoModelForCausalLM.from_pretrained
        tokenizer_factory = tokenizer_factory or AutoTokenizer.from_pretrained
        config_factory = config_factory or AutoConfig.from_pretrained

    resolved_dtype = torch_dtype
    if isinstance(torch_dtype, str) and torch_dtype not in {"auto", "float32", "fp32"}:
        import torch  # type: ignore

        aliases = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        resolved_dtype = aliases.get(torch_dtype, torch_dtype)

    common_kwargs = {
        "revision": spec.revision,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "token": token,
        "local_files_only": local_files_only,
        "trust_remote_code": False,
    }
    common_kwargs = {key: value for key, value in common_kwargs.items() if value is not None}

    config = config_factory(pretrained_path, **common_kwargs)
    tokenizer = tokenizer_factory(pretrained_path, **common_kwargs)

    model_kwargs: dict[str, Any] = {
        **common_kwargs,
        "dtype": resolved_dtype,
    }
    if device_map is not None:
        model_kwargs["device_map"] = device_map
    if extra_model_kwargs:
        model_kwargs.update(extra_model_kwargs)
    model = model_factory(pretrained_path, **model_kwargs)

    shape = infer_model_shape(config)
    assert_expected_shape(spec, shape)
    return LoadedCheckpoint(
        spec=spec,
        tokenizer=tokenizer,
        model=model,
        config=config,
        model_kwargs=model_kwargs,
    )


def infer_model_shape(config: Any) -> ModelShape:
    """Extract Qwen-style KV geometry from a Transformers config-like object (a multimodal config's ``text_config``
    when the top level has no decoder geometry, e.g. Mistral3)."""

    text = getattr(config, "text_config", None)
    if text is not None and getattr(config, "num_hidden_layers", None) is None:
        config = text
    hidden_size = _get_int(config, "hidden_size")
    attention_heads = _get_int(config, "num_attention_heads")
    head_dim = _get_optional_int(config, "head_dim")
    if head_dim is None:
        if hidden_size is None or attention_heads is None or attention_heads == 0:
            raise ValueError("config must expose head_dim or hidden_size/num_attention_heads")
        head_dim = hidden_size // attention_heads

    layers = _get_int(config, "num_hidden_layers")
    kv_heads = _get_int(config, "num_key_value_heads")
    if layers is None or kv_heads is None:
        raise ValueError("config must expose num_hidden_layers and num_key_value_heads")

    rope_theta = _get_optional_float(config, "rope_theta")
    if rope_theta is None:
        rope_parameters = getattr(config, "rope_parameters", None)
        if isinstance(rope_parameters, dict) and rope_parameters.get("rope_theta") is not None:
            rope_theta = float(rope_parameters["rope_theta"])

    return ModelShape(
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rope_theta=rope_theta,
        max_position_embeddings=_get_optional_int(config, "max_position_embeddings"),
        sliding_window=_get_optional_int(config, "sliding_window"),
    )


def assert_expected_shape(spec: PinnedCheckpoint, shape: ModelShape) -> None:
    """Fail fast when a pinned checkpoint no longer matches the POC assumptions."""

    checks = {
        "layers": (shape.layers, spec.expected_layers),
        "kv_heads": (shape.kv_heads, spec.expected_kv_heads),
        "head_dim": (shape.head_dim, spec.expected_head_dim),
        "max_position_embeddings": (
            shape.max_position_embeddings,
            spec.expected_max_position_embeddings,
        ),
    }
    for name, (actual, expected) in checks.items():
        if expected is not None and actual != expected:
            raise ValueError(f"{spec.model_id} {name} mismatch: expected {expected}, got {actual}")
    if spec.expected_rope_theta is not None and shape.rope_theta != spec.expected_rope_theta:
        raise ValueError(
            f"{spec.model_id} rope_theta mismatch: "
            f"expected {spec.expected_rope_theta}, got {shape.rope_theta}"
        )
    if shape.sliding_window not in {None, 0}:
        raise ValueError(
            f"{spec.model_id} exposes sliding-window attention: {shape.sliding_window}"
        )


def _get_int(obj: Any, name: str) -> int | None:
    value = getattr(obj, name, None)
    return int(value) if value is not None else None


def _get_optional_int(obj: Any, name: str) -> int | None:
    return _get_int(obj, name)


def _get_optional_float(obj: Any, name: str) -> float | None:
    value = getattr(obj, name, None)
    return float(value) if value is not None else None
