"""Forward-only HF Inkling 2 native cache handoff, not a vLLM/TP adapter.

Reference: huggingface/transformers commit
4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0 (5.28.0.dev0), cache_utils.py and
models/{inkling2,inkling2_loop}/{configuration,modeling}_*.py.
https://github.com/huggingface/transformers/tree/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0

Use export_state(cache, model.config, attention_mask=prefix_mask), torch.save,
torch.load(..., weights_only=True), restore_state(snapshot, model.config).
Pass the returned native DynamicCache as ``cache=`` to the same model, with
the complete prefix+continuation attention mask. Preserve absolute positions.
This does not translate Mini state into Small state or authenticate model weights.

The native convolution buffers are chronological [batch, channels, kernel_size]
histories, not circular arrays needing a write pointer. Sliding KV stores W-1
tokens but its cumulative_length tracks the complete prefix for masking.
Mini's repeated visits use appended cache slots, not execution-order slots.
Snapshots require the same runtime source and exact text config on restore.
Only completed, nonempty forwards with native non-offloaded DynamicCache are
supported. Recording is deliberately explicit and retains the full prefix;
bound capture length before using it on real checkpoints.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json
from pathlib import Path

import torch

FORMAT = "inkling-hf-state-v1"
STATE_NAMES = ("cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp")


class UnsupportedRuntime(RuntimeError):
    """The installed backend cannot provide the real native bridge."""


def _backend(config):
    config = config.get_text_config()
    if config.model_type not in ("inkling2_text", "inkling2_loop_text"):
        raise ValueError("expected an Inkling 2 text config")
    family = "inkling2_loop" if config.model_type == "inkling2_loop_text" else "inkling2"
    try:
        cache_module = importlib.import_module("transformers.cache_utils")
        model_module = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
        cache_cls = cache_module.DynamicCache
        if not all(hasattr(cache_cls, name) for name in
                   ("get_conv_state", "update_conv_state", "get_query_offset", "activate_past_recording")):
            raise ImportError("DynamicCache lacks hybrid convolution/mask APIs")
    except ImportError as exc:
        raise UnsupportedRuntime(
            "Install an upstream Transformers runtime with Inkling2 and Inkling2Loop; "
            "CPU-tested reference commit: 4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0. "
            f"Native import failed: {exc}"
        ) from exc
    modules = (cache_module, model_module, importlib.import_module(type(config).__module__))
    source = {module.__name__: hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
              for module in modules}
    return config, cache_cls, source


def logical_visits(config):
    """Return execution-order (physical layer, native cache slot) pairs."""
    config = config.get_text_config()
    n = config.num_hidden_layers
    if config.model_type == "inkling2_text":
        return [(i, i) for i in range(n)]
    if config.model_type != "inkling2_loop_text":
        raise ValueError("expected an Inkling 2 text config")
    start, end, passes = config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes
    if not 0 < start < end <= n or passes < 1:
        raise ValueError("invalid loop visit configuration")
    visits = [(i, i) for i in range(end)]
    for repeat in range(passes - 1):
        visits += [(i, n + repeat * (end - start) + i - start) for i in range(start, end)]
    return visits + [(i, i) for i in range(end, n)]


def _config_digest(config):
    # Runtime dispatch fields are not cache geometry and can differ after model construction.
    data = config.to_dict()
    for key in ("transformers_version", "_name_or_path", "_attn_implementation_internal"):
        data.pop(key, None)
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def _copy(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device).clone()
    if isinstance(value, dict):
        return {key: _copy(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy(item, device) for item in value]
    if isinstance(value, torch.device):
        return torch.device(device)
    if value is None or isinstance(value, (bool, int, float, str, torch.dtype)):
        return value
    raise UnsupportedRuntime(f"unsupported native metadata type: {type(value).__name__}")


def _validate(cache, config, cache_cls):
    if type(cache) is not cache_cls or cache.offloading:
        raise ValueError("requires native non-offloaded DynamicCache")
    visits = logical_visits(config)
    if len(cache.layers) != len(visits):
        raise ValueError("cache must contain every completed logical visit")
    lengths = {int(cache.get_seq_length(slot)) for _, slot in visits}
    if len(lengths) != 1 or next(iter(lengths)) <= 0:
        raise ValueError("cache requires a completed nonempty forward at every visit")
    length = next(iter(lengths))
    for physical, slot in visits:
        layer = cache.layers[slot]
        kind = config.layer_types[physical]
        expected = {"hybrid": "LinearAttentionAndFullAttentionLayer",
                    "hybrid_sliding": "LinearAttentionAndSlidingWindowAttentionLayer"}.get(kind)
        if type(layer).__module__ != "transformers.cache_utils" or type(layer).__name__ != expected:
            raise UnsupportedRuntime(f"unsupported native cache layer at slot {slot}")
        if (layer.number_of_states != 4 or set(layer.conv_states) != set(range(4))
                or not all(layer.has_previous_state.values())
                or not all(layer.is_conv_states_initialized.values()) or not layer.is_initialized):
            raise ValueError("all four convolution histories are required")
        if any(layer.is_recurrent_states_initialized.values()):
            raise ValueError("unexpected recurrent state")
        if int(layer.cumulative_length_linear) != length:
            raise ValueError("convolution and KV position counters disagree")
        if layer.keys.ndim != 4 or layer.keys.shape != layer.values.shape:
            raise ValueError("invalid native KV shape")
        retained = length if layer.record_past or kind == "hybrid" else min(length, config.sliding_window - 1)
        if layer.keys.shape[-2] != retained:
            raise ValueError("KV length disagrees with native eviction metadata")
        for idx, state in layer.conv_states.items():
            expected_length = length if layer.record_past else layer.conv_kernel_size[idx]
            if state is None or state.ndim != 3 or state.shape[-1] != expected_length:
                raise ValueError("invalid convolution history length")
    return length


def export_state(cache, config, *, attention_mask=None):
    """Clone native state to CPU; no alias with mutable inference buffers remains."""
    config, cache_cls, source = _backend(config)
    length = _validate(cache, config, cache_cls)
    batch = cache.layers[0].keys.shape[0]
    if attention_mask is None:
        attention_mask = torch.ones(batch, length, dtype=torch.long)
    if attention_mask.shape != (batch, length) or not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("attention_mask must be the complete binary prefix mask")
    return {"format": FORMAT, "source": source, "config_sha256": _config_digest(config),
            "prefix_length": length, "attention_mask": _copy(attention_mask, "cpu"),
            "visits": [list(visit) for visit in logical_visits(config)],
            "layers": [{"class": type(layer).__name__, "attributes": _copy(vars(layer), "cpu")}
                       for layer in cache.layers]}


def restore_state(snapshot, config, *, device="cpu"):
    """Restore a native cache without re-running any prefix tokens.

    Same-model self-handoff is the verified scope. The caller owns model-weight
    identity, precision, complete attention mask, and continuation position IDs.
    """
    config, cache_cls, source = _backend(config)
    if snapshot["format"] != FORMAT or snapshot["source"] != source:
        raise ValueError("snapshot format/runtime source mismatch")
    if snapshot["config_sha256"] != _config_digest(config):
        raise ValueError("snapshot text config mismatch")
    if snapshot["visits"] != [list(visit) for visit in logical_visits(config)]:
        raise ValueError("snapshot logical visit mapping mismatch")
    cache = cache_cls(config=config)
    if config.model_type == "inkling2_loop_text":
        core = cache.layers[config.loop_layer_index_start:config.loop_layer_index_end]
        cache.layers += [copy.deepcopy(layer) for layer in core * (config.loop_num_passes - 1)]
    if len(snapshot["layers"]) != len(cache.layers):
        raise ValueError("snapshot layer count mismatch")
    for layer, saved in zip(cache.layers, snapshot["layers"], strict=True):
        if type(layer).__name__ != saved["class"]:
            raise ValueError("snapshot native layer type mismatch")
        layer.__dict__.clear()
        layer.__dict__.update(_copy(saved["attributes"], device))
    if _validate(cache, config, cache_cls) != snapshot["prefix_length"]:
        raise ValueError("snapshot prefix length mismatch")
    mask = snapshot["attention_mask"]
    if (mask.shape != (cache.layers[0].keys.shape[0], snapshot["prefix_length"])
            or not torch.all((mask == 0) | (mask == 1))):
        raise ValueError("snapshot attention mask must be the complete binary prefix mask")
    return cache


def start_recording(cache):
    """Enable upstream full-history recording BEFORE the first forward."""
    if any(int(cache.get_seq_length(i)) for i in range(len(cache.layers))):
        raise ValueError("recording must start before the first token; evicted states cannot be recovered")
    if not hasattr(cache, "activate_past_recording"):
        raise UnsupportedRuntime("native full-history recording is unavailable")
    cache.activate_past_recording()


def recorded_states(cache, config):
    """Yield (logical_visit, physical_layer, state_name, [B,T,C]) CPU clones.

    KV is post-convolution/clipping; conv_* is the PRE-convolution input history,
    with channels flattened over KV heads. These are rows for the ridge fitter,
    not chronological taps flattened into one vector. Embeddings/token alignment
    and paired source/target manifests belong to the feature-capture caller.
    """
    config, cache_cls, _ = _backend(config)
    _validate(cache, config, cache_cls)
    if not all(layer.record_past for layer in cache.layers):
        raise ValueError("full-prefix recording was not enabled")
    for visit, (physical, slot) in enumerate(logical_visits(config)):
        layer = cache.layers[slot]
        tensors = [tensor.transpose(1, 2).flatten(2) for tensor in (layer.keys, layer.values)]
        tensors += [layer.conv_states[i].transpose(1, 2) for i in range(4)]
        for name, tensor in zip(STATE_NAMES, tensors, strict=True):
            yield visit, physical, name, _copy(tensor, "cpu")


def finish_recording(cache):
    """Evict upstream recording history back to native decode working state."""
    if not all(layer.record_past for layer in cache.layers):
        raise ValueError("full-prefix recording was not enabled")
    cache.crop(0)
    for layer in cache.layers:
        # Recording omits prefill left padding. crop(0) slices but does not pad
        # short histories; fused single-token decode requires the full width.
        for idx, state in layer.conv_states.items():
            missing = layer.conv_kernel_size[idx] - state.shape[-1]
            if missing > 0:
                layer.conv_states[idx] = torch.nn.functional.pad(state, (missing, 0))
        layer.record_past = False
