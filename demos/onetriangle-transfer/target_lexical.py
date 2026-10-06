"""Exact target layer-0 lexical K/V features without running a decoder block."""

from __future__ import annotations

from typing import Any

import torch


def _module_device(module: torch.nn.Module) -> torch.device:
    parameter = next(module.parameters(), None)
    if parameter is None:
        raise ValueError("receiver module has no parameters")
    return parameter.device


def target_layer0_lexical_features(
    receiver: Any, prefix_input_ids: torch.Tensor
) -> torch.Tensor:
    """Project exact prefix IDs into unrotated layer-0 post-k_norm K plus V.

    This performs target embedding, the first decoder input RMSNorm, K/V
    projections, and Qwen's K norm. It intentionally performs no RoPE,
    attention, output projection, MLP, or later-layer computation. The returned
    FP32 tensor uses the repository cache-content layout
    ``[tokens, 2 * num_key_value_heads * head_dim]`` with flattened K first.
    """
    config = getattr(receiver, "config", None)
    model = getattr(receiver, "model", None)
    if config is None or getattr(config, "model_type", None) != "qwen3":
        raise ValueError("receiver must be a Qwen3 causal language model")
    if model is None or not getattr(model, "layers", None):
        raise ValueError("receiver must expose Qwen3 decoder layers")
    if receiver.training:
        raise ValueError("receiver must be in eval mode")
    if any(parameter.requires_grad for parameter in receiver.parameters()):
        raise ValueError("receiver must be frozen")
    if (
        not isinstance(prefix_input_ids, torch.Tensor)
        or prefix_input_ids.dtype != torch.long
        or prefix_input_ids.ndim != 2
        or prefix_input_ids.shape[0] != 1
        or prefix_input_ids.shape[1] == 0
    ):
        raise ValueError("prefix_input_ids must be nonempty torch.long [1, tokens]")

    layer = model.layers[0]
    attention = layer.self_attn
    required = ("k_proj", "v_proj", "k_norm")
    if any(not hasattr(attention, name) for name in required):
        raise ValueError("receiver layer 0 lacks Qwen3 K/V projection or K norm")
    heads = int(config.num_key_value_heads)
    head_dim = int(
        getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    )
    tokens = int(prefix_input_ids.shape[1])

    with torch.inference_mode():
        ids = prefix_input_ids.to(_module_device(model.embed_tokens))
        hidden = model.embed_tokens(ids)
        hidden = hidden.to(_module_device(layer.input_layernorm))
        normalized = layer.input_layernorm(hidden)
        key = attention.k_proj(normalized).reshape(1, tokens, heads, head_dim)
        key = attention.k_norm(key)
        value = attention.v_proj(normalized).reshape(1, tokens, heads, head_dim)
        return torch.cat(
            (key[0].flatten(1).float(), value[0].flatten(1).float()), dim=-1
        )
