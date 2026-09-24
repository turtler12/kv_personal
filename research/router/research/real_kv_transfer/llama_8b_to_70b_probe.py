# pyright: reportMissingImports=false
"""Causal-ceiling probe for Llama-3.1-8B -> Llama-3.3-70B KV reuse.

The default mode uses normalized-depth cache copying.  An optional trained
``TransferMapArtifact`` maps source content-space K/V into target content space
before target RoPE and sharded target-layer routing are applied.

The source is loaded first, its caches are detached to CPU, and it is then
destroyed before the sharded BF16 target is loaded.  A repair length ``W`` means
that ``W`` prompt tokens, plus the final boundary token used to obtain logits,
are evaluated exactly by the target over the mapped prefix.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .artifacts import sha256_file, write_json_atomic
from .cache_adapter import create_dynamic_cache, to_legacy_cache
from .mapper import (
    TransferMapArtifact,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
)
from .modeling import QwenRotaryAdapter

SOURCE_MODEL_ID = "NousResearch/Meta-Llama-3.1-8B-Instruct"
SOURCE_REVISION = "d10aef7999a2b5ba950ab3974312feeedbfe0b77"
TARGET_MODEL_ID = "mlx-community/Llama-3.3-70B-Instruct-bf16"
TARGET_REVISION = "7ced2d99aa416177f4a9b582bb1d7f6f45457e44"
SCHEMA_VERSION = "llama-8b-to-70b-probe/v2"


def normalized_nearest_layer_indices(
    source_layers: int, target_layers: int
) -> tuple[int, ...]:
    """Map every target layer to the nearest normalized-depth source layer."""

    if source_layers <= 0 or target_layers <= 0:
        raise ValueError("layer counts must be positive")
    if target_layers == 1:
        return (0,)
    if source_layers == 1:
        return (0,) * target_layers
    scale = (source_layers - 1) / (target_layers - 1)
    return tuple(min(source_layers - 1, int(index * scale + 0.5)) for index in range(target_layers))


def target_layer_device(model: Any, layer_index: int) -> Any:
    """Resolve one decoder layer's device from an Accelerate device map."""

    device_map = getattr(model, "hf_device_map", None)
    if not isinstance(device_map, dict):
        return next(model.parameters()).device
    suffix = f"layers.{layer_index}"
    matches = [value for key, value in device_map.items() if key == suffix or key.endswith(f".{suffix}")]
    if len(matches) > 1 and len({str(value) for value in matches}) > 1:
        raise ValueError(f"ambiguous device map for target layer {layer_index}: {matches}")
    device = matches[0] if matches else device_map.get("")
    if device is None:
        raise ValueError(f"hf_device_map has no entry for target layer {layer_index}")
    if device == "disk":
        raise ValueError("disk-offloaded target layers cannot receive an in-memory KV cache")
    if isinstance(device, int):
        return f"cuda:{device}"
    return device


def route_mapped_cache(
    source_cache: object,
    target_model: Any,
    *,
    target_layers: int,
    dtype: Any | None = None,
) -> tuple[tuple[Any, Any], ...]:
    """Depth-expand a CPU source cache and place each layer beside its target layer."""

    source = to_legacy_cache(source_cache)
    indices = normalized_nearest_layer_indices(len(source), target_layers)
    routed = []
    for target_index, source_index in enumerate(indices):
        key, value = source[source_index]
        device = target_layer_device(target_model, target_index)
        kwargs = {"device": device}
        if dtype is not None:
            kwargs["dtype"] = dtype
        routed.append((key.to(**kwargs), value.to(**kwargs)))
    return tuple(routed)


def route_trained_cache(
    mapped_cache: Sequence[Any],
    target_model: Any,
    *,
    target_layers: int,
    dtype: Any | None = None,
) -> tuple[tuple[Any, Any], ...]:
    """Place one already-mapped cache layer beside each sharded target layer."""

    if len(mapped_cache) != target_layers:
        raise ValueError(
            f"trained mapper produced {len(mapped_cache)} layers; expected {target_layers}"
        )
    routed = []
    for target_index, layer in enumerate(mapped_cache):
        key = getattr(layer, "keys", layer[0] if isinstance(layer, tuple) else None)
        value = getattr(layer, "values", layer[1] if isinstance(layer, tuple) else None)
        if key is None or value is None:
            raise TypeError(f"unsupported mapped cache layer: {type(layer)!r}")
        device = target_layer_device(target_model, target_index)
        kwargs = {"device": device}
        if dtype is not None:
            kwargs["dtype"] = dtype
        routed.append((key.to(**kwargs), value.to(**kwargs)))
    return tuple(routed)


def split_tail(input_ids: Any, repair_length: int) -> tuple[Any, Any, Any]:
    """Return mapped prefix, exact repair tail, and the final boundary token."""

    token_count = int(input_ids.shape[-1])
    if repair_length < 0:
        raise ValueError("repair_length must be non-negative")
    if repair_length + 1 >= token_count:
        raise ValueError("repair_length must leave at least one mapped prefix token")
    boundary_index = token_count - 1
    repair_start = boundary_index - repair_length
    return (
        input_ids[..., :repair_start],
        input_ids[..., repair_start:boundary_index],
        input_ids[..., boundary_index:],
    )


def first_token_metrics(native_logits: Any, candidate_logits: Any) -> dict[str, float | bool]:
    """Return forward KL(native || candidate) and greedy top-1 agreement."""

    import torch

    native = native_logits.detach().float()
    candidate = candidate_logits.detach().float().to(native.device)
    native_log_probs = torch.log_softmax(native, dim=-1)
    candidate_log_probs = torch.log_softmax(candidate, dim=-1)
    native_probs = torch.exp(native_log_probs)
    kl = torch.sum(native_probs * (native_log_probs - candidate_log_probs), dim=-1).mean()
    return {
        "kl_native_candidate": float(kl.item()),
        "top1_agreement": bool(torch.equal(torch.argmax(native, dim=-1), torch.argmax(candidate, dim=-1))),
    }


def forced_token_agreement(native_top1: Sequence[int], candidate_top1: Sequence[int]) -> float:
    """Fraction of teacher-forced steps whose greedy predictions agree."""

    if len(native_top1) != len(candidate_top1) or not native_top1:
        raise ValueError("prediction sequences must have equal non-zero length")
    return sum(left == right for left, right in zip(native_top1, candidate_top1, strict=True)) / len(native_top1)


def greedy_common_prefix(native_tokens: Sequence[int], candidate_tokens: Sequence[int]) -> int:
    """Count identical leading tokens from two independent greedy rollouts."""

    count = 0
    for left, right in zip(native_tokens, candidate_tokens):
        if left != right:
            break
        count += 1
    return count


def _positions(torch: Any, start: int, length: int, device: Any) -> tuple[Any, Any]:
    cache_position = torch.arange(start, start + length, dtype=torch.long, device=device)
    return cache_position, cache_position.unsqueeze(0)


def _model_input_device(model: Any) -> Any:
    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, dict):
        for key in ("model.embed_tokens", "model.model.embed_tokens", ""):
            if key in device_map:
                device = device_map[key]
                return f"cuda:{device}" if isinstance(device, int) else device
    return next(model.parameters()).device


def _forward(model: Any, ids: Any, cache: object | None, *, position: int) -> Any:
    import torch

    device = _model_input_device(model)
    ids = ids.to(device)
    cache_position, position_ids = _positions(torch, position, int(ids.shape[-1]), device)
    with torch.inference_mode():
        return model(
            input_ids=ids,
            past_key_values=cache,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=True,
            return_dict=True,
        )


def _cpu_cache(cache: object) -> tuple[tuple[Any, Any], ...]:
    return tuple(
        (key.detach().to("cpu"), value.detach().to("cpu"))
        for key, value in to_legacy_cache(cache)
    )


def _cpu_content_cache(
    cache: object, rotary: Any, positions: Any
) -> tuple[tuple[Any, Any], ...]:
    """Strip source RoPE while the source model is resident, then detach to CPU."""

    result = []
    for layer_index, (key, value) in enumerate(to_legacy_cache(cache)):
        content_key = rotary.strip_keys(key, positions, layer_index)
        result.append((content_key.detach().to("cpu"), value.detach().to("cpu")))
    return tuple(result)


def _slice_cache(cache: object, length: int) -> tuple[tuple[Any, Any], ...]:
    return tuple((key[..., :length, :], value[..., :length, :]) for key, value in to_legacy_cache(cache))


def _synchronize(torch: Any) -> None:
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            try:
                torch.cuda.synchronize(index)
            except RuntimeError:
                continue


def _peak_gpu_bytes(torch: Any) -> int:
    if not torch.cuda.is_available():
        return 0
    total = 0
    for index in range(torch.cuda.device_count()):
        try:
            total += torch.cuda.max_memory_allocated(f"cuda:{index}")
        except RuntimeError:
            # Some PyTorch builds reject accounting calls before a device has
            # created its first CUDA context.
            continue
    return total


def _reset_peak(torch: Any) -> None:
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            try:
                torch.cuda.reset_peak_memory_stats(f"cuda:{index}")
            except RuntimeError:
                continue


def _timed(torch: Any, operation: Any) -> tuple[Any, float]:
    _synchronize(torch)
    started = time.perf_counter()
    result = operation()
    _synchronize(torch)
    return result, (time.perf_counter() - started) * 1000.0


def _teacher_forced_against_fresh_native(
    model: Any,
    ids: Any,
    candidate_logits: Any,
    candidate_cache: object,
    *,
    start_position: int,
    steps: int,
) -> tuple[float, list[int]]:
    """Compare against a new native cache because rollout mutates caches in place."""

    native_logits, native_cache = _native_state(model, ids)
    return _teacher_forced_metrics(
        model,
        native_logits,
        native_cache,
        candidate_logits,
        candidate_cache,
        start_position=start_position,
        steps=steps,
    )


def _capture_source(
    model: Any,
    token_rows: Sequence[Any],
    *,
    content_space: bool = False,
) -> tuple[list[tuple[tuple[Any, Any], ...]], list[float]]:
    import torch

    caches = []
    timings = []
    for ids in token_rows:
        prefix = ids[..., :-1]
        output, elapsed = _timed(torch, lambda: _forward(model, prefix, None, position=0))
        if content_space:
            positions = torch.arange(
                int(prefix.shape[-1]),
                dtype=torch.long,
                device=_model_input_device(model),
            )
            caches.append(
                _cpu_content_cache(
                    output.past_key_values, QwenRotaryAdapter(model), positions
                )
            )
        else:
            caches.append(_cpu_cache(output.past_key_values))
        timings.append(elapsed)
    return caches, timings


def _advance(model: Any, ids: Any, cache: object, position: int) -> tuple[Any, object]:
    output = _forward(model, ids, cache, position=position)
    return output.logits[:, -1, :], output.past_key_values


def _native_state(model: Any, ids: Any) -> tuple[Any, object]:
    prefix, _, boundary = split_tail(ids, 0)
    prefix_output = _forward(model, prefix, None, position=0)
    return _advance(model, boundary, prefix_output.past_key_values, int(prefix.shape[-1]))


def _mapped_state(
    model: Any,
    ids: Any,
    source_cache: object,
    *,
    repair_length: int,
    target_layers: int,
    dtype: Any,
) -> tuple[Any, object, float]:
    import torch

    prefix, repair, boundary = split_tail(ids, repair_length)
    prefix_length = int(prefix.shape[-1])

    def map_and_transfer() -> object:
        sliced = _slice_cache(source_cache, prefix_length)
        return create_dynamic_cache(
            route_mapped_cache(sliced, model, target_layers=target_layers, dtype=dtype)
        )

    cache, mapping_ms = _timed(torch, map_and_transfer)
    if int(repair.shape[-1]):
        repair_output = _forward(model, repair, cache, position=prefix_length)
        cache = repair_output.past_key_values
    logits, cache = _advance(model, boundary, cache, int(ids.shape[-1]) - 1)
    return logits, cache, mapping_ms


def _rotary_device(model: Any) -> Any:
    """Return the device holding the target rotary module's state."""

    rotary = getattr(getattr(model, "model", None), "rotary_emb", None)
    if rotary is None:
        raise TypeError("target model does not expose model.rotary_emb")
    for tensor in (*rotary.parameters(), *rotary.buffers()):
        return tensor.device
    return target_layer_device(model, 0)


def _cache_to_device(
    cache: object, *, device: Any, dtype: Any
) -> tuple[tuple[Any, Any], ...]:
    return tuple(
        (
            key.to(device=device, dtype=dtype),
            value.to(device=device, dtype=dtype),
        )
        for key, value in to_legacy_cache(cache)
    )


def _validate_mapper(mapper: TransferMapArtifact, *, target_layers: int) -> None:
    if mapper.source_model_id != SOURCE_MODEL_ID:
        raise ValueError(f"mapper source model mismatch: {mapper.source_model_id}")
    if mapper.source_revision != SOURCE_REVISION:
        raise ValueError(f"mapper source revision mismatch: {mapper.source_revision}")
    if mapper.target_model_id != TARGET_MODEL_ID:
        raise ValueError(f"mapper target model mismatch: {mapper.target_model_id}")
    if mapper.target_revision != TARGET_REVISION:
        raise ValueError(f"mapper target revision mismatch: {mapper.target_revision}")
    targets = sorted(layer.target_layer for layer in mapper.layer_maps)
    if targets != list(range(target_layers)):
        raise ValueError("mapper must provide exactly one map for every target layer")


def _trained_mapped_state(
    model: Any,
    ids: Any,
    source_content_cache: object,
    mapper: TransferMapArtifact,
    *,
    repair_length: int,
    target_layers: int,
    dtype: Any,
) -> tuple[Any, object, float]:
    """Map content-space source K/V, apply target RoPE, and route sharded K/V."""

    import torch

    prefix, repair, boundary = split_tail(ids, repair_length)
    prefix_length = int(prefix.shape[-1])
    mapping_device = _rotary_device(model)

    def map_and_transfer() -> object:
        source = _cache_to_device(
            _slice_cache(source_content_cache, prefix_length),
            device=mapping_device,
            dtype=dtype,
        )
        positions = torch.arange(
            prefix_length, dtype=torch.long, device=mapping_device
        )
        target_rope = QwenRotaryAdapter(model)
        routed = []
        # Map and route one target layer at a time. Holding all 80 mapped layers
        # on the rotary device would duplicate the long-context target cache
        # before it can be distributed across the sharded model.
        for layer_map in sorted(mapper.layer_maps, key=lambda item: item.target_layer):
            single_layer_mapper = replace(mapper, layer_maps=(layer_map,))
            mapped_layer = map_source_cache_to_target_cache(
                source,
                single_layer_mapper,
                positions=positions,
                source_rope=None,
                target_rope=target_rope,
            )[0]
            device = target_layer_device(model, layer_map.target_layer)
            routed.append(
                (
                    mapped_layer.keys.to(device=device, dtype=dtype),
                    mapped_layer.values.to(device=device, dtype=dtype),
                )
            )
        if len(routed) != target_layers:
            raise RuntimeError("trained mapper did not route every target layer")
        return create_dynamic_cache(tuple(routed))

    cache, mapping_ms = _timed(torch, map_and_transfer)
    if int(repair.shape[-1]):
        repair_output = _forward(model, repair, cache, position=prefix_length)
        cache = repair_output.past_key_values
    logits, cache = _advance(model, boundary, cache, int(ids.shape[-1]) - 1)
    return logits, cache, mapping_ms


def _teacher_forced_metrics(
    model: Any,
    native_logits: Any,
    native_cache: object,
    candidate_logits: Any,
    candidate_cache: object,
    *,
    start_position: int,
    steps: int,
) -> tuple[float, list[int]]:
    import torch

    native_predictions: list[int] = []
    candidate_predictions: list[int] = []
    forced_tokens: list[int] = []
    for offset in range(steps):
        native_token = int(torch.argmax(native_logits, dim=-1).item())
        candidate_token = int(torch.argmax(candidate_logits, dim=-1).item())
        native_predictions.append(native_token)
        candidate_predictions.append(candidate_token)
        forced_tokens.append(native_token)
        token = torch.tensor([[native_token]], dtype=torch.long)
        native_logits, native_cache = _advance(
            model, token, native_cache, start_position + offset
        )
        candidate_logits, candidate_cache = _advance(
            model, token, candidate_cache, start_position + offset
        )
    return forced_token_agreement(native_predictions, candidate_predictions), forced_tokens


def _greedy_rollout(
    model: Any, logits: Any, cache: object, *, start_position: int, steps: int
) -> list[int]:
    import torch

    tokens = []
    for offset in range(steps):
        token_id = int(torch.argmax(logits, dim=-1).item())
        tokens.append(token_id)
        token = torch.tensor([[token_id]], dtype=torch.long)
        logits, cache = _advance(model, token, cache, start_position + offset)
    return tokens


def target_loader_kwargs(
    torch: Any,
    *,
    load_in_4bit: bool,
    max_memory: Mapping[Any, Any] | None,
    quantization_config_factory: Any | None = None,
) -> dict[str, Any]:
    """Build target-only loader kwargs without importing bitsandbytes eagerly."""

    kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "attn_implementation": "sdpa",
    }
    if max_memory is not None:
        kwargs["max_memory"] = dict(max_memory)
    if load_in_4bit:
        factory: Any = quantization_config_factory
        if factory is None:
            from transformers import BitsAndBytesConfig

            factory = BitsAndBytesConfig
        kwargs["quantization_config"] = factory(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    return kwargs


def _load_model(
    model_id: str,
    revision: str,
    *,
    device_map: Any,
    load_in_4bit: bool = False,
    max_memory: Mapping[Any, Any] | None = None,
) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    if load_in_4bit:
        kwargs = target_loader_kwargs(
            torch, load_in_4bit=True, max_memory=max_memory
        )
    else:
        kwargs = {
            "torch_dtype": torch.bfloat16,
            "device_map": device_map,
            "attn_implementation": "sdpa",
        }
        if max_memory is not None:
            kwargs["max_memory"] = dict(max_memory)
    return AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, local_files_only=True, **kwargs
    ).eval()


def run_probe(
    prompts: Sequence[str],
    *,
    repair_lengths: Sequence[int] = (0, 8, 32),
    rollout_tokens: int = 8,
    max_prompt_tokens: int = 4096,
    target_load_in_4bit: bool = False,
    target_max_memory: Mapping[Any, Any] | None = None,
    mapper_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the sequential-load direct or trained-map probe."""

    import torch
    from transformers import AutoTokenizer

    if not prompts:
        raise ValueError("at least one prompt is required")
    tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, local_files_only=True
    )
    token_rows = [
        tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens)[
            "input_ids"
        ]
        for prompt in prompts
    ]
    if any(int(ids.shape[-1]) < max(repair_lengths, default=0) + 2 for ids in token_rows):
        raise ValueError("a tokenized prompt is too short for the requested repair lengths")

    _reset_peak(torch)
    source = _load_model(SOURCE_MODEL_ID, SOURCE_REVISION, device_map={"": "cuda:0"})
    source_caches, source_times = _capture_source(
        source, token_rows, content_space=mapper_path is not None
    )
    source_peak = _peak_gpu_bytes(torch)
    del source
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    target_tokenizer = AutoTokenizer.from_pretrained(
        TARGET_MODEL_ID, revision=TARGET_REVISION, local_files_only=True
    )
    target_rows = [
        target_tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens
        )["input_ids"]
        for prompt in prompts
    ]
    for source_ids, target_ids in zip(token_rows, target_rows, strict=True):
        if not torch.equal(source_ids, target_ids):
            raise ValueError("source and target tokenizers produced different token IDs")

    _reset_peak(torch)
    target = _load_model(
        TARGET_MODEL_ID,
        TARGET_REVISION,
        device_map="auto",
        load_in_4bit=target_load_in_4bit,
        max_memory=target_max_memory,
    )
    target_layers = int(target.config.num_hidden_layers)
    mapper = None
    mapper_digest = None
    if mapper_path is not None:
        # Mapper parameters are model state, not per-request data. Keep a BF16
        # copy resident beside the target rotary module so request latency does
        # not include repeatedly streaming the artifact over PCIe.
        mapper = load_mapper_artifact(
            mapper_path,
            device=str(_rotary_device(target)),
            dtype=torch.bfloat16,
        )
        _validate_mapper(mapper, target_layers=target_layers)
        mapper_digest = sha256_file(mapper_path)
    rows = []
    for prompt_index, (ids, source_cache, source_ms) in enumerate(
        zip(token_rows, source_caches, source_times, strict=True)
    ):
        native_pair, native_ms = _timed(torch, lambda: _native_state(target, ids))
        native_logits, _native_cache = native_pair
        del _native_cache
        for repair_length in repair_lengths:
            state_function = _mapped_state if mapper is None else _trained_mapped_state
            state_kwargs = {
                "repair_length": repair_length,
                "target_layers": target_layers,
                "dtype": torch.bfloat16,
            }
            if mapper is not None:
                state_kwargs["mapper"] = mapper
            mapped_pair, mapped_eval_ms = _timed(
                torch,
                lambda: state_function(target, ids, source_cache, **state_kwargs),
            )
            candidate_logits, candidate_cache, mapping_ms = mapped_pair
            local = first_token_metrics(native_logits, candidate_logits)
            agreement, _ = _teacher_forced_against_fresh_native(
                target,
                ids,
                candidate_logits,
                candidate_cache,
                start_position=int(ids.shape[-1]),
                steps=rollout_tokens,
            )
            # Recreate both boundary states because DynamicCache updates in place.
            native_greedy_logits, native_greedy_cache = _native_state(target, ids)
            candidate_greedy_logits, candidate_greedy_cache, _ = state_function(
                target, ids, source_cache, **state_kwargs
            )
            native_tokens = _greedy_rollout(
                target,
                native_greedy_logits,
                native_greedy_cache,
                start_position=int(ids.shape[-1]),
                steps=rollout_tokens,
            )
            candidate_tokens = _greedy_rollout(
                target,
                candidate_greedy_logits,
                candidate_greedy_cache,
                start_position=int(ids.shape[-1]),
                steps=rollout_tokens,
            )
            rows.append(
                {
                    "prompt_index": prompt_index,
                    "prompt_tokens": int(ids.shape[-1]),
                    "repair_length": repair_length,
                    "exact_target_prompt_tokens": repair_length + 1,
                    "source_prefill_ms": source_ms,
                    "native_target_prefill_ms": native_ms,
                    "mapping_transfer_ms": mapping_ms,
                    "mapped_boundary_total_ms": mapped_eval_ms,
                    **local,
                    "forced_token_agreement": agreement,
                    "greedy_common_prefix": greedy_common_prefix(
                        native_tokens, candidate_tokens
                    ),
                    "rollout_tokens": rollout_tokens,
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "source": {"model_id": SOURCE_MODEL_ID, "revision": SOURCE_REVISION},
        "target": {"model_id": TARGET_MODEL_ID, "revision": TARGET_REVISION},
        "local_files_only": True,
        "target_load_in_4bit": target_load_in_4bit,
        "target_max_memory": dict(target_max_memory) if target_max_memory else None,
        "mapping": {
            "mode": "trained" if mapper is not None else "direct",
            "path": str(mapper_path) if mapper_path is not None else None,
            "digest": mapper_digest,
        },
        "layer_mapping": (
            None
            if mapper is not None
            else list(normalized_nearest_layer_indices(32, 80))
        ),
        "source_peak_gpu_bytes": source_peak,
        "target_peak_gpu_bytes": _peak_gpu_bytes(torch),
        "rows": rows,
    }


def _parse_repairs(value: str) -> tuple[int, ...]:
    repairs = tuple(int(item) for item in value.split(",") if item.strip())
    if not repairs or any(item < 0 for item in repairs):
        raise argparse.ArgumentTypeError("repair lengths must be comma-separated non-negative integers")
    return repairs


def _parse_max_memory(value: str) -> dict[Any, Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError("target max memory must be a JSON object") from error
    if not isinstance(parsed, dict) or not parsed:
        raise argparse.ArgumentTypeError("target max memory must be a non-empty JSON object")
    normalized: dict[Any, Any] = {}
    for key, limit in parsed.items():
        normalized[int(key) if str(key).isdigit() else key] = limit
    return normalized


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repair-lengths", type=_parse_repairs, default=(0, 8, 32))
    parser.add_argument("--rollout-tokens", type=int, default=8)
    parser.add_argument("--max-prompt-tokens", type=int, default=4096)
    parser.add_argument("--target-load-in-4bit", action="store_true")
    parser.add_argument(
        "--mapper",
        type=Path,
        help="optional trained TransferMapArtifact safetensors path",
    )
    parser.add_argument(
        "--target-max-memory",
        type=_parse_max_memory,
        help='JSON device limits, for example {"0":"40GiB","1":"40GiB","cpu":"128GiB"}',
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.rollout_tokens <= 0 or args.max_prompt_tokens <= 1:
        raise SystemExit("rollout-tokens must be positive and max-prompt-tokens must exceed one")
    payload = run_probe(
        args.prompt,
        repair_lengths=args.repair_lengths,
        rollout_tokens=args.rollout_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        target_load_in_4bit=args.target_load_in_4bit,
        target_max_memory=args.target_max_memory,
        mapper_path=args.mapper,
    )
    write_json_atomic(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
