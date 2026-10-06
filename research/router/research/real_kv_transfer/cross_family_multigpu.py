# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Multi-GPU runtime for source-only cross-family KV translation.

The runtime keeps the frozen source on one device, the trainable
``CacheTranslator`` on another, and permits Accelerate to shard the frozen
receiver by decoder layer.  It intentionally owns model placement and cache
construction only; campaign data, objectives, optimization, and evaluation
remain caller concerns.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from .cross_family_alignment_fast import token_overlap_plan
from .cross_family_prefill import CacheTranslator, dynamic, pairs, rotate_half


@dataclass(frozen=True)
class FeatureCapture:
    """Source content aligned to receiver token positions."""

    features: torch.Tensor
    source_tokens: int
    target_tokens: int
    stage_ms: Mapping[str, float] | None = None


@dataclass(frozen=True)
class MappedPrefill:
    """A translated cache and the token counts that define its geometry."""

    cache: Any
    source_tokens: int
    target_tokens: int
    stage_ms: Mapping[str, float] | None = None


def _head_dim(config: Any) -> int:
    return int(
        getattr(
            config,
            "head_dim",
            int(config.hidden_size) // int(config.num_attention_heads),
        )
    )


def _as_device(value: Any) -> torch.device:
    if isinstance(value, int):
        return torch.device(f"cuda:{value}")
    return torch.device(value)


def _module_device(module: Any, fallback: torch.device) -> torch.device:
    for tensor in tuple(module.parameters(recurse=False)) + tuple(
        module.buffers(recurse=False)
    ):
        if tensor.device.type != "meta":
            return tensor.device
    return fallback


def _model_input_device(model: Any) -> torch.device:
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, Mapping):
        for key in ("model.embed_tokens", "model.model.embed_tokens", ""):
            if key in device_map:
                return _as_device(device_map[key])
    embeddings = model.get_input_embeddings()
    return next(embeddings.parameters()).device


def _target_layer_device(model: Any, layer_index: int) -> torch.device:
    layers = model.model.layers
    layer = layers[layer_index]
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, Mapping):
        suffix = f"layers.{layer_index}"
        matches = [
            value
            for key, value in device_map.items()
            if key == suffix or key.endswith(f".{suffix}")
        ]
        distinct = {str(value) for value in matches}
        if len(distinct) > 1:
            raise ValueError(
                f"ambiguous receiver device map for layer {layer_index}: {matches}"
            )
        if matches:
            return _as_device(matches[0])
        if "" in device_map:
            return _as_device(device_map[""])
    return next(layer.parameters()).device


def _rotary_cos_sin(
    model: Any,
    length: int,
    *,
    output_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate this model's own RoPE buffers, then route to one cache device."""

    rotary = model.model.rotary_emb
    rotary_device = _module_device(rotary, output_device)
    positions = torch.arange(length, device=rotary_device, dtype=torch.long)[None]
    dummy = torch.zeros(1, length, 1, device=rotary_device, dtype=torch.float32)
    cos, sin = rotary(dummy, positions)
    return (
        cos[:, None].to(device=output_device, dtype=torch.float32),
        sin[:, None].to(device=output_device, dtype=torch.float32),
    )


def _content_layer(
    key: torch.Tensor,
    value: torch.Tensor,
    model: Any,
    *,
    cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    cos, sin = cos_sin or _rotary_cos_sin(
        model, int(key.shape[-2]), output_device=key.device
    )
    key_float = key.float()
    if key_float.shape[-1] != cos.shape[-1]:
        raise ValueError("partial rotary embeddings are not supported")
    unrotated = (key_float * cos - rotate_half(key_float) * sin) / (
        cos.square() + sin.square()
    )
    return torch.cat(
        (
            unrotated[0].transpose(0, 1).flatten(1),
            value[0].float().transpose(0, 1).flatten(1),
        ),
        dim=-1,
    )


def _capture_content_to_device(
    cache: Any, model: Any, output_device: torch.device
) -> torch.Tensor:
    """Strip per-model RoPE layerwise before stacking sharded cache content."""

    rotary_by_geometry: dict[
        tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]
    ] = {}
    content = []
    for key, value in pairs(cache):
        geometry = (key.device, int(key.shape[-2]))
        cos_sin = rotary_by_geometry.get(geometry)
        if cos_sin is None:
            cos_sin = _rotary_cos_sin(
                model, geometry[1], output_device=geometry[0]
            )
            rotary_by_geometry[geometry] = cos_sin
        content.append(
            _content_layer(key, value, model, cos_sin=cos_sin).to(output_device)
        )
    return torch.stack(content)


def build_cache_from_content(
    prediction: torch.Tensor,
    model: Any,
    normalize_keys: bool = False,
    batch_size: int = 1,
) -> Any:
    """Build a differentiable receiver cache beside each sharded attention layer."""

    if prediction.ndim != 3:
        raise ValueError("prediction must have shape [layers, tokens, width]")
    layer_count, length, doubled_width = prediction.shape
    config = model.config
    heads = int(config.num_key_value_heads)
    dim = _head_dim(config)
    if layer_count != int(config.num_hidden_layers):
        raise ValueError("translated cache layer count does not match receiver")
    if doubled_width != 2 * heads * dim:
        raise ValueError("translated cache width does not match receiver")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    result: list[tuple[torch.Tensor, torch.Tensor]] = []
    rotary_by_geometry: dict[
        tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]
    ] = {}
    target_dtype = getattr(model, "dtype", prediction.dtype)
    for layer_index, layer_prediction in enumerate(prediction):
        device = _target_layer_device(model, layer_index)
        layer_prediction = layer_prediction.to(device=device, dtype=torch.float32)
        key, value = layer_prediction.chunk(2, dim=-1)
        key = key.reshape(length, heads, dim).transpose(0, 1)[None]
        value = value.reshape(length, heads, dim).transpose(0, 1)[None]
        if normalize_keys:
            norm = getattr(model.model.layers[layer_index].self_attn, "k_norm", None)
            if norm is None:
                raise ValueError(
                    "key normalization requires a receiver with explicit k_norm"
                )
            weight = norm.weight.to(device=device, dtype=torch.float32)
            if bool((weight.abs() < 1e-6).any()):
                raise ValueError("receiver k_norm has a near-zero weight")
            normalized = key / weight
            key = key * torch.rsqrt(
                normalized.square().mean(-1, keepdim=True).clamp_min(1e-8)
            )
        geometry = (device, length)
        cos_sin = rotary_by_geometry.get(geometry)
        if cos_sin is None:
            cos_sin = _rotary_cos_sin(model, length, output_device=device)
            rotary_by_geometry[geometry] = cos_sin
        cos, sin = cos_sin
        key = key * cos + rotate_half(key) * sin
        result.append(
            (
                key.to(dtype=target_dtype).expand(batch_size, -1, -1, -1),
                value.to(dtype=target_dtype).expand(batch_size, -1, -1, -1),
            )
        )
    return dynamic(result)


def _reject_offload(model: Any, name: str) -> None:
    device_map = getattr(model, "hf_device_map", None)
    if not isinstance(device_map, Mapping):
        return
    offloaded = {
        key: value
        for key, value in device_map.items()
        if str(value).lower() in {"cpu", "disk"}
    }
    if offloaded:
        raise ValueError(
            f"{name} CPU/disk offload is forbidden for honest timing: {offloaded}"
        )


def _validate_target_cache_layout(model: Any) -> None:
    """Accept only full-attention Qwen caches with full-head rotary keys."""

    config = model.config
    model_type = getattr(config, "model_type", None)
    if model_type not in {"qwen2", "qwen3"}:
        raise ValueError("receiver must use the Qwen2 or Qwen3 architecture")

    if bool(getattr(config, "use_sliding_window", False)):
        raise ValueError("receiver sliding-window attention is not supported")

    layer_types = getattr(config, "layer_types", None)
    if layer_types is not None:
        expected_layers = int(config.num_hidden_layers)
        if len(layer_types) != expected_layers:
            raise ValueError("receiver layer_types length does not match layer count")
        if any(layer_type != "full_attention" for layer_type in layer_types):
            raise ValueError("receiver hybrid attention cache layouts are not supported")

    sliding_layers = [
        index
        for index, layer in enumerate(model.model.layers)
        if getattr(layer.self_attn, "sliding_window", None) not in {None, 0}
    ]
    if sliding_layers:
        raise ValueError(
            "receiver sliding-window attention is not supported: "
            f"layers {sliding_layers}"
        )

    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    if partial_rotary_factor is not None and float(partial_rotary_factor) != 1.0:
        raise ValueError("receiver partial rotary embeddings are not supported")

    rotary = model.model.rotary_emb
    inv_freq = getattr(rotary, "inv_freq", None)
    if inv_freq is not None and 2 * int(inv_freq.numel()) != _head_dim(config):
        raise ValueError("receiver partial rotary embeddings are not supported")


class CrossFamilyMultiGpuRuntime:
    """Frozen Llama sender, trainable cache mapper, and sharded Qwen receiver."""

    def __init__(
        self,
        source: Any,
        target: Any,
        source_tokenizer: Any,
        target_tokenizer: Any,
        *,
        source_device: torch.device | str,
        mapper_device: torch.device | str,
        mapper: CacheTranslator | None = None,
        rank: int = 64,
        normalize_target_keys: bool = False,
    ) -> None:
        self.source = source.eval().requires_grad_(False)
        self.target = target.eval().requires_grad_(False)
        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer
        self.source_device = torch.device(source_device)
        self.mapper_device = torch.device(mapper_device)
        self.target_input_device = _model_input_device(target)
        self.normalize_target_keys = bool(normalize_target_keys)

        actual_source_device = _model_input_device(source)
        if actual_source_device != self.source_device:
            raise ValueError(
                "source model input device does not match configured source_device: "
                f"{actual_source_device} != {self.source_device}"
            )

        if getattr(source.config, "model_type", None) != "llama":
            raise ValueError("source must use the Llama architecture")
        _validate_target_cache_layout(target)

        source_width = 2 * int(source.config.num_key_value_heads) * _head_dim(
            source.config
        )
        target_width = 2 * int(target.config.num_key_value_heads) * _head_dim(
            target.config
        )
        self.mapper = mapper or CacheTranslator(
            int(source.config.num_hidden_layers),
            source_width,
            int(target.config.num_hidden_layers),
            target_width,
            rank,
        )
        self.mapper.to(self.mapper_device)

    @classmethod
    def from_pretrained(
        cls,
        source_path: str,
        target_path: str,
        *,
        source_device: str = "cuda:0",
        mapper_device: str = "cuda:0",
        target_device_map: Any = "auto",
        target_max_memory: Mapping[Any, Any] | None = None,
        attention: str = "sdpa",
        target_dtype: torch.dtype = torch.bfloat16,
        rank: int = 64,
        normalize_target_keys: bool = False,
        local_files_only: bool = True,
    ) -> "CrossFamilyMultiGpuRuntime":
        """Load pinned local model paths; revisions are the caller's responsibility."""

        if attention not in {"eager", "sdpa"}:
            raise ValueError("attention must be 'eager' or 'sdpa'")
        if target_dtype not in {torch.bfloat16, torch.float32}:
            raise ValueError("target_dtype must be torch.bfloat16 or torch.float32")
        if torch.device(source_device).type != "cuda":
            raise ValueError("from_pretrained requires a CUDA source_device")
        if torch.device(mapper_device).type != "cuda":
            raise ValueError("from_pretrained requires a CUDA mapper_device")

        from transformers import AutoModelForCausalLM, AutoTokenizer

        source_tokenizer = AutoTokenizer.from_pretrained(
            source_path,
            use_fast=True,
            trust_remote_code=False,
            local_files_only=local_files_only,
        )
        target_tokenizer = AutoTokenizer.from_pretrained(
            target_path,
            use_fast=True,
            trust_remote_code=False,
            local_files_only=local_files_only,
        )
        source = AutoModelForCausalLM.from_pretrained(
            source_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attention,
            device_map={"": source_device},
            trust_remote_code=False,
            local_files_only=local_files_only,
        )
        target_kwargs: dict[str, Any] = {
            "torch_dtype": target_dtype,
            "attn_implementation": attention,
            "device_map": target_device_map,
            "trust_remote_code": False,
            "local_files_only": local_files_only,
        }
        if target_max_memory is not None:
            target_kwargs["max_memory"] = dict(target_max_memory)
        target = AutoModelForCausalLM.from_pretrained(target_path, **target_kwargs)
        _reject_offload(source, "source")
        _reject_offload(target, "receiver")
        return cls(
            source,
            target,
            source_tokenizer,
            target_tokenizer,
            source_device=source_device,
            mapper_device=mapper_device,
            rank=rank,
            normalize_target_keys=normalize_target_keys,
        )

    def participating_cuda_devices(self) -> tuple[torch.device, ...]:
        devices = {self.source_device, self.mapper_device, self.target_input_device}
        devices.update(
            _target_layer_device(self.target, layer_index)
            for layer_index in range(int(self.target.config.num_hidden_layers))
        )
        return tuple(
            sorted(
                (device for device in devices if device.type == "cuda"),
                key=lambda device: int(device.index or 0),
            )
        )

    def sync(self) -> None:
        for device in self.participating_cuda_devices():
            torch.cuda.synchronize(device)

    def source_ids(self, text: str) -> torch.Tensor:
        ids = self.source_tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor([ids], dtype=torch.long, device=self.source_device)

    def target_ids(self, text: str) -> torch.Tensor:
        ids = self.target_tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor([ids], dtype=torch.long, device=self.target_input_device)

    @torch.no_grad()
    def capture_source(
        self, prefix: str, *, instrument: bool = False
    ) -> FeatureCapture:
        """Prefill only the sender and align its content to receiver token spans."""

        stages: dict[str, float] | None = {} if instrument else None

        def boundary(name: str, started: float) -> float:
            if not instrument:
                return time.perf_counter()
            self.sync()
            now = time.perf_counter()
            assert stages is not None
            stages[name] = (now - started) * 1000.0
            return now

        if instrument:
            self.sync()
        started = time.perf_counter()
        source_encoding = self.source_tokenizer(
            prefix, add_special_tokens=False, return_offsets_mapping=True
        )
        target_encoding = self.target_tokenizer(
            prefix, add_special_tokens=False, return_offsets_mapping=True
        )
        # Construct nonzero interval edges in linear time, then materialize once
        # on the sender GPU so the exact historical overlap rule still uses a
        # fast dense GEMM over all layers and feature channels.
        weights = token_overlap_plan(
            source_encoding["offset_mapping"],
            target_encoding["offset_mapping"],
            text_length=len(prefix),
        ).to(self.source_device).to_dense()
        checkpoint = boundary("tokenize_alignment", started)

        ids = torch.tensor(
            [source_encoding["input_ids"]],
            dtype=torch.long,
            device=self.source_device,
        )
        output = self.source(input_ids=ids, use_cache=True, logits_to_keep=1)
        checkpoint = boundary("source_prefill", checkpoint)

        content = _capture_content_to_device(
            output.past_key_values, self.source, self.source_device
        )
        aligned = torch.matmul(weights, content)
        checkpoint = boundary("inverse_rope_pool", checkpoint)

        aligned = aligned.to(self.mapper_device)
        boundary("source_to_mapper", checkpoint)
        return FeatureCapture(
            features=aligned,
            source_tokens=len(source_encoding["input_ids"]),
            target_tokens=len(target_encoding["input_ids"]),
            stage_ms=stages,
        )

    @torch.no_grad()
    def capture_target(self, prefix: str) -> torch.Tensor:
        """Capture native receiver content on the mapper device for supervision."""

        output = self.target(
            input_ids=self.target_ids(prefix), use_cache=True, logits_to_keep=1
        )
        return _capture_content_to_device(
            output.past_key_values, self.target, self.mapper_device
        )

    def predict_content(
        self, features: torch.Tensor, *, source_zero: bool = False
    ) -> torch.Tensor:
        """Translate aligned features; the zero control is applied before mapping."""

        features = features.to(self.mapper_device)
        if source_zero:
            features = torch.zeros_like(features)
        return self.mapper(features)

    def build_cache(
        self,
        features: torch.Tensor,
        *,
        source_zero: bool = False,
        batch_size: int = 1,
    ) -> Any:
        prediction = self.predict_content(features, source_zero=source_zero)
        return build_cache_from_content(
            prediction,
            self.target,
            normalize_keys=self.normalize_target_keys and not source_zero,
            batch_size=batch_size,
        )

    def mapped_prefill(
        self,
        prefix: str,
        *,
        source_zero: bool = False,
        instrument: bool = False,
        batch_size: int = 1,
    ) -> MappedPrefill:
        capture = self.capture_source(prefix, instrument=instrument)
        cache = self.build_cache(
            capture.features, source_zero=source_zero, batch_size=batch_size
        )
        return MappedPrefill(
            cache=cache,
            source_tokens=capture.source_tokens,
            target_tokens=capture.target_tokens,
            stage_ms=capture.stage_ms,
        )


def load_cross_family_runtime(
    source_path: str, target_path: str, **kwargs: Any
) -> CrossFamilyMultiGpuRuntime:
    """Small campaign-facing loader for supported Qwen2/Qwen3 receivers."""

    return CrossFamilyMultiGpuRuntime.from_pretrained(
        source_path, target_path, **kwargs
    )
