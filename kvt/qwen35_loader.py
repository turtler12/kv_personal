"""Text-only loading and fail-closed geometry checks for Qwen3.5-9B -> Qwen3.8-27B.

The official repositories are multimodal ``Qwen3_5ForConditionalGeneration`` checkpoints. Transformers 5.8 and
5.17 can extract their ``text_config`` for ``Qwen3_5ForCausalLM``, but using the concrete class here avoids the
composite AutoModel dtype propagation regressions seen in some 5.x releases and guarantees that no vision tower is
materialized. Both source and receiver intentionally use the pinned Qwen3.8 receiver tokenizer and chat template.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from typing import Any, Callable

from .modeling import LoadedCheckpoint, PinnedCheckpoint, assert_expected_shape, infer_model_shape

MIN_TRANSFORMERS = (5, 8)
TOKENIZER_MODEL_ID = "Qwen/Qwen3.8-27B"
TOKENIZER_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
QWEN35_TEXT_MODEL_TYPE = "qwen3_5_text"


@dataclass(frozen=True, slots=True)
class Qwen35Geometry:
    layers: int
    hidden_size: int
    attention_heads: int
    kv_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    max_position_embeddings: int
    vocab_size: int
    rope_theta: float
    rotary_dim: int

    @property
    def full_attention_layers(self) -> int:
        return self.layers // 4

    @property
    def linear_attention_layers(self) -> int:
        return self.layers - self.full_attention_layers


EXPECTED_GEOMETRIES: dict[tuple[str, str], Qwen35Geometry] = {
    (
        "Qwen/Qwen3.5-9B",
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    ): Qwen35Geometry(
        layers=32,
        hidden_size=4096,
        attention_heads=16,
        kv_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        max_position_embeddings=262_144,
        vocab_size=248_320,
        rope_theta=10_000_000.0,
        rotary_dim=64,
    ),
    (
        "Qwen/Qwen3.8-27B",
        "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    ): Qwen35Geometry(
        layers=64,
        hidden_size=5120,
        attention_heads=24,
        kv_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        max_position_embeddings=262_144,
        vocab_size=248_320,
        rope_theta=10_000_000.0,
        rotary_dim=64,
    ),
    # 1025 specdec drafts (campaign/SPECDEC_QWEN38_27B_TO_QWEN35_0P8B_SWEEP.md). Geometry from the pinned
    # HF configs: 24 layers (18 DeltaNet + 6 full attention), 2 KV heads, 16 DeltaNet value heads.
    (
        "Qwen/Qwen3.5-0.8B",
        "2fc06364715b967f1860aea9cf38778875588b17",
    ): Qwen35Geometry(
        layers=24,
        hidden_size=1024,
        attention_heads=8,
        kv_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        max_position_embeddings=262_144,
        vocab_size=248_320,
        rope_theta=10_000_000.0,
        rotary_dim=64,
    ),
    (
        "Qwen/Qwen3.5-2B",
        "15852e8c16360a2fea060d615a32b45270f8a8fc",
    ): Qwen35Geometry(
        layers=24,
        hidden_size=2048,
        attention_heads=8,
        kv_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        max_position_embeddings=262_144,
        vocab_size=248_320,
        rope_theta=10_000_000.0,
        rotary_dim=64,
    ),
}


def require_transformers() -> None:
    """Require the first Transformers release line with native Qwen3.5 text support."""
    import transformers

    numbers = tuple(int(part) for part in re.findall(r"\d+", transformers.__version__)[:2])
    if numbers < MIN_TRANSFORMERS:
        need = ".".join(map(str, MIN_TRANSFORMERS))
        raise RuntimeError(
            f"Qwen3.5/Qwen3.8 text loading needs transformers >= {need} "
            f"(found {transformers.__version__})"
        )


def _text_config(config: Any) -> Any:
    if str(getattr(config, "model_type", "") or "") == QWEN35_TEXT_MODEL_TYPE:
        return config
    text = getattr(config, "text_config", None)
    if text is None:
        raise ValueError("Qwen3.5 checkpoint config must expose text_config")
    return text


def _required_int(config: Any, name: str) -> int:
    value = getattr(config, name, None)
    if value is None:
        raise ValueError(f"Qwen3.5 text config must expose {name}")
    return int(value)


def _rope_parameters(config: Any) -> dict[str, Any]:
    value = getattr(config, "rope_parameters", None)
    if not isinstance(value, dict):
        raise ValueError("Qwen3.5 text config must expose rope_parameters")
    return value


def expected_geometry(spec: PinnedCheckpoint) -> Qwen35Geometry:
    try:
        return EXPECTED_GEOMETRIES[(spec.model_id, spec.revision)]
    except KeyError:
        raise ValueError(f"no registered Qwen3.5 hybrid geometry for {spec.model_id}@{spec.revision}") from None


def validate_geometry(config: Any, spec: PinnedCheckpoint) -> Qwen35Geometry:
    """Validate full-attention and DeltaNet geometry before any checkpoint weights are loaded."""
    text = _text_config(config)
    if str(getattr(text, "model_type", "") or "") != QWEN35_TEXT_MODEL_TYPE:
        raise ValueError(f"{spec.model_id} text model_type must be {QWEN35_TEXT_MODEL_TYPE!r}")

    expected = expected_geometry(spec)
    assert_expected_shape(spec, infer_model_shape(text))
    rope = _rope_parameters(text)
    partial = float(rope.get("partial_rotary_factor", getattr(text, "partial_rotary_factor", 1.0)))
    actual: dict[str, int | float] = {
        "layers": _required_int(text, "num_hidden_layers"),
        "hidden_size": _required_int(text, "hidden_size"),
        "attention_heads": _required_int(text, "num_attention_heads"),
        "kv_heads": _required_int(text, "num_key_value_heads"),
        "head_dim": _required_int(text, "head_dim"),
        "linear_num_key_heads": _required_int(text, "linear_num_key_heads"),
        "linear_num_value_heads": _required_int(text, "linear_num_value_heads"),
        "linear_key_head_dim": _required_int(text, "linear_key_head_dim"),
        "linear_value_head_dim": _required_int(text, "linear_value_head_dim"),
        "linear_conv_kernel_dim": _required_int(text, "linear_conv_kernel_dim"),
        "max_position_embeddings": _required_int(text, "max_position_embeddings"),
        "vocab_size": _required_int(text, "vocab_size"),
        "rope_theta": float(rope.get("rope_theta", 0.0)),
        "rotary_dim": int(_required_int(text, "head_dim") * partial),
    }
    for field in fields(expected):
        name = field.name
        want = getattr(expected, name)
        got = actual[name]
        if got != want:
            raise ValueError(f"{spec.model_id} {name} mismatch: expected {want}, got {got}")

    layer_types = tuple(getattr(text, "layer_types", ()) or ())
    want_types = tuple(
        "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
        for index in range(expected.layers)
    )
    if layer_types != want_types:
        raise ValueError(
            f"{spec.model_id} layer_types must be the registered 3 linear-attention + 1 full-attention pattern"
        )
    if layer_types.count("full_attention") != expected.full_attention_layers:
        raise ValueError(f"{spec.model_id} full-attention layer count mismatch")
    if layer_types.count("linear_attention") != expected.linear_attention_layers:
        raise ValueError(f"{spec.model_id} linear-attention layer count mismatch")
    return expected


def _resolved_dtype(dtype: Any) -> Any:
    if not isinstance(dtype, str) or dtype in {"auto", "float32", "fp32"}:
        return dtype
    import torch

    return {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }.get(dtype, dtype)


def load_tokenizer(
    *,
    local_files_only: bool = False,
    tokenizer_factory: Callable[..., Any] | None = None,
) -> Any:
    """Load the pinned Qwen3.8 receiver tokenizer used by both transfer arms."""
    if tokenizer_factory is None:
        require_transformers()
        from transformers import AutoTokenizer

        tokenizer_factory = AutoTokenizer.from_pretrained
    return tokenizer_factory(
        TOKENIZER_MODEL_ID,
        revision=TOKENIZER_REVISION,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )


def load_qwen35_text(
    spec: PinnedCheckpoint,
    *,
    device: str = "cuda:0",
    dtype: Any = "bfloat16",
    local_files_only: bool = False,
    config_factory: Callable[..., Any] | None = None,
    model_factory: Callable[..., Any] | None = None,
    tokenizer_factory: Callable[..., Any] | None = None,
) -> LoadedCheckpoint:
    """Load only the Qwen3.5-family language model, never the checkpoint's vision tower."""
    if config_factory is None or model_factory is None or tokenizer_factory is None:
        require_transformers()
        from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

        config_factory = config_factory or AutoConfig.from_pretrained
        model_factory = model_factory or Qwen3_5ForCausalLM.from_pretrained
        tokenizer_factory = tokenizer_factory or AutoTokenizer.from_pretrained

    common = {
        "revision": spec.revision,
        "local_files_only": local_files_only,
        "trust_remote_code": False,
    }
    parent_config = config_factory(spec.model_id, **common)
    text_config = _text_config(parent_config)
    validate_geometry(text_config, spec)
    tokenizer = load_tokenizer(local_files_only=local_files_only, tokenizer_factory=tokenizer_factory)
    model_kwargs: dict[str, Any] = {
        **common,
        "dtype": _resolved_dtype(dtype),
        "device_map": {"": device},
    }
    model = model_factory(spec.model_id, config=text_config, **model_kwargs)
    return LoadedCheckpoint(
        spec=spec,
        tokenizer=tokenizer,
        model=model,
        config=text_config,
        model_kwargs=model_kwargs,
    )
