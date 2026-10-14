"""Paper-faithful HeteroFold reproduction for Qwen3-4B -> Ministral-3-14B.

This runner implements arXiv:2609.32259v2, equations (1)--(9): shared
character-end token alignment, three-layer proportional depth alignment,
scalar-RMS Recolor, rank-16 receiver-aware correction, and affine folding.

The input JSONL contains ``id``, ``text``, ``question``, ``split``, and
``dataset``.  ``text`` is transferred as a KV cache.  ``question`` (prefixed
by ``--separator``) is tokenized separately and processed natively by the
receiver. Gold answers are never used during fitting, calibration, or evaluation.

The default configuration is the paper configuration.  Smaller sizes, fewer
epochs, or ``--token-sample-cap`` are recorded as explicit deviations in every
artifact. Recolor and calibration checkpoint after each receiver layer, so a
long run can resume with ``--layer-start/end``.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


PAPER_TRAIN_SIZE = 1600
PAPER_HELDOUT_SIZE = 400
PAPER_EPOCHS = 4
PAPER_RANK = 16
PAPER_LR = 3e-4
PAPER_WEIGHT_DECAY = 1e-4
PAPER_GRAD_CLIP = 1.0
PAPER_OFFSETS = (-4, 0, 4)


def depth_neighbors(source_layers: int, receiver_layers: int,
                    offsets: Sequence[int] = PAPER_OFFSETS) -> list[list[int]]:
    """Equation (1), converted from the paper's one-based indices."""
    if source_layers < 1 or receiver_layers < 1:
        raise ValueError("models must have at least one layer")
    result = []
    for layer in range(receiver_layers):
        center = round(layer * (source_layers - 1) / max(receiver_layers - 1, 1))
        result.append([min(source_layers - 1, max(0, center + offset))
                       for offset in offsets])
    return result


class OffsetAlignmentError(ValueError):
    """A tokenizer could not prove a lossless character alignment."""


def encode_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Losslessly encode text using HF offsets or MistralCommon Tekken bytes."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    except (TypeError, ValueError, NotImplementedError, AttributeError) as fast_error:
        try:
            raw = tokenizer.tokenizer.instruct_tokenizer.tokenizer
        except AttributeError:
            raise OffsetAlignmentError("tokenizer has neither offsets nor Tekken bytes") from fast_error
        if not callable(getattr(raw, "id_to_byte_piece", None)):
            raise OffsetAlignmentError("unsupported tokenizer backend") from fast_error
        try:
            ids = [int(x) for x in raw.encode(text, bos=False, eos=False)]
            pieces = [raw.id_to_byte_piece(x) for x in ids]
        except Exception as exc:
            raise OffsetAlignmentError("Tekken lossless encoding failed") from exc
        if any(not isinstance(piece, bytes) for piece in pieces):
            raise OffsetAlignmentError("Tekken byte pieces must be bytes")
        expected = text.encode("utf-8")
        if b"".join(pieces) != expected:
            raise OffsetAlignmentError("Tekken pieces do not reproduce input bytes")
        character_byte_ends: list[int] = []
        byte_end = 0
        for character in text:
            byte_end += len(character.encode("utf-8"))
            character_byte_ends.append(byte_end)
        offsets, cursor = [], 0
        for piece in pieces:
            start_byte, cursor = cursor, cursor + len(piece)
            # A token may split a UTF-8 code point. Project byte boundaries to
            # the number of complete preceding characters; partial bytes form
            # a zero-width character span until the code point is complete.
            start = bisect_right(character_byte_ends, start_byte)
            end = bisect_right(character_byte_ends, cursor)
            offsets.append((start, end))
        return ids, offsets
    try:
        ids = [int(x) for x in encoded["input_ids"]]
        offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise OffsetAlignmentError("malformed offset mapping") from exc
    if len(ids) != len(offsets):
        raise OffsetAlignmentError("token and offset lengths differ")
    previous = 0
    for start, end in offsets:
        if not 0 <= start <= end <= len(text) or end < previous:
            raise OffsetAlignmentError("offsets are invalid or non-monotone")
        previous = end
    try:
        decoded = tokenizer.decode(ids, skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False)
    except (TypeError, ValueError, AttributeError) as exc:
        raise OffsetAlignmentError("cannot verify tokenizer round trip") from exc
    if decoded != text:
        raise OffsetAlignmentError("token ids do not reproduce input exactly")
    return ids, offsets


@dataclass(frozen=True)
class ChatFraming:
    """Tokenizer-derived control IDs surrounding one open user message."""

    front: tuple[int, ...]
    back: tuple[int, ...]

    @classmethod
    def build(cls, tokenizer: Any, *, plain_text: bool = False) -> "ChatFraming":
        if plain_text:
            return cls((), ())
        sentinel = "HETEROFOLD_SENTINEL_9f4e2b7c"
        kwargs = {"tokenize": True, "add_generation_prompt": True,
                  "return_dict": False}
        messages = [{"role": "user", "content": sentinel}]
        try:
            framed = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except (TypeError, ValueError) as exc:
            if not any(term in str(exc) for term in ("enable_thinking", "Kwargs", "keyword")):
                raise
            framed = tokenizer.apply_chat_template(messages, **kwargs)
        if isinstance(framed, Mapping):
            framed = framed["input_ids"]
        if framed and isinstance(framed[0], list):
            framed = framed[0]
        full = [int(token) for token in framed]
        plain, _ = encode_with_offsets(tokenizer, sentinel)
        starts = [index for index in range(len(full) - len(plain) + 1)
                  if full[index:index + len(plain)] == plain]
        if len(starts) != 1:
            raise OffsetAlignmentError("chat template does not expose one lossless content span")
        start = starts[0]
        return cls(tuple(full[:start]), tuple(full[start + len(plain):]))


def shared_boundary_alignment(source_offsets: Sequence[tuple[int, int]],
                              receiver_offsets: Sequence[tuple[int, int]]) -> list[int]:
    """Map receiver tokens to the latest preceding shared sender end boundary."""
    if receiver_offsets and not source_offsets:
        raise OffsetAlignmentError("cannot align to an empty sender tokenization")
    source_at_end = {int(end): index for index, (_start, end) in enumerate(source_offsets)}
    receiver_ends = [int(end) for _start, end in receiver_offsets]
    shared = sorted(set(source_at_end).intersection(receiver_ends))
    result = []
    for end in receiver_ends:
        position = bisect_right(shared, end) - 1
        result.append(source_at_end[shared[position]] if position >= 0 else 0)
    return result


class StreamingMoments:
    """Weighted sufficient statistics without retaining token feature rows."""

    def __init__(self, x_width: int, y_width: int, *, dtype: torch.dtype = torch.float64,
                 device: str | torch.device = "cpu"):
        if x_width < 1 or y_width < 1:
            raise ValueError("moment widths must be positive")
        self.x_width, self.y_width, self.dtype = x_width, y_width, dtype
        self.weight = 0.0
        self.x_sum = torch.zeros(x_width, dtype=dtype, device=device)
        self.y_sum = torch.zeros(y_width, dtype=dtype, device=device)
        self.xx_sum = torch.zeros(x_width, x_width, dtype=dtype, device=device)
        self.yy_sum = torch.zeros(y_width, y_width, dtype=dtype, device=device)
        self.xy_sum = torch.zeros(x_width, y_width, dtype=dtype, device=device)

    @torch.no_grad()
    def update(self, x: Tensor, y: Tensor, weight: float | Tensor = 1.0) -> None:
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError("moments require paired rank-two matrices")
        if x.shape[1] != self.x_width or y.shape[1] != self.y_width:
            raise ValueError("moment feature width mismatch")
        device = self.x_sum.device
        x, y = x.detach().to(device, self.dtype), y.detach().to(device, self.dtype)
        weights = torch.as_tensor(weight, dtype=self.dtype, device=device).flatten()
        if weights.numel() == 1:
            weights = weights.expand(x.shape[0])
        if weights.numel() != x.shape[0] or (weights < 0).any():
            raise ValueError("weights must be nonnegative and match rows")
        batch_weight = float(weights.sum())
        if batch_weight == 0:
            return
        wx, wy = x * weights[:, None], y * weights[:, None]
        self.weight += batch_weight
        self.x_sum.add_(wx.sum(0))
        self.y_sum.add_(wy.sum(0))
        self.xx_sum.add_(x.T @ wx)
        self.yy_sum.add_(y.T @ wy)
        self.xy_sum.add_(x.T @ wy)

    def state_dict(self) -> dict[str, Any]:
        return {"x_width": self.x_width, "y_width": self.y_width,
                "dtype": str(self.dtype), "weight": self.weight,
                "x_sum": self.x_sum, "y_sum": self.y_sum,
                "xx_sum": self.xx_sum, "yy_sum": self.yy_sum,
                "xy_sum": self.xy_sum}

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "StreamingMoments":
        result = cls(int(state["x_width"]), int(state["y_width"]),
                     dtype=state["x_sum"].dtype, device=state["x_sum"].device)
        result.weight = float(state["weight"])
        for name in ("x_sum", "y_sum", "xx_sum", "yy_sum", "xy_sum"):
            setattr(result, name, state[name].clone())
        return result


def _symmetric_power(matrix: Tensor, power: float, epsilon: float) -> Tensor:
    matrix = (matrix + matrix.T) * 0.5
    values, vectors = torch.linalg.eigh(matrix)
    values = values.clamp_min(epsilon).pow(power)
    return (vectors * values) @ vectors.T


@torch.no_grad()
def recolor_from_moments(moments: StreamingMoments, *, epsilon: float = 1e-6
                         ) -> tuple[Tensor, Tensor, Tensor, dict[str, float]]:
    """Equations (3)--(5): scalar RMS, whitened Procrustes, and recoloring."""
    if moments.weight <= 0:
        raise ValueError("cannot fit Recolor from empty moments")
    w = moments.weight
    mu_x, mu_y = moments.x_sum / w, moments.y_sum / w
    cov_x = moments.xx_sum / w - torch.outer(mu_x, mu_x)
    cov_y = moments.yy_sum / w - torch.outer(mu_y, mu_y)
    cov_xy = moments.xy_sum / w - torch.outer(mu_x, mu_y)
    rms = torch.sqrt((moments.xx_sum.diagonal().sum() / (w * moments.x_width)).clamp_min(epsilon))
    mu_z, cov_z, cov_zy = mu_x / rms, cov_x / rms.square(), cov_xy / rms
    z_inv = _symmetric_power(cov_z, -0.5, epsilon)
    y_inv = _symmetric_power(cov_y, -0.5, epsilon)
    y_sqrt = _symmetric_power(cov_y, 0.5, epsilon)
    u, _singular, vh = torch.linalg.svd(z_inv @ cov_zy @ y_inv, full_matrices=False)
    rotation = u @ vh
    affine = z_inv @ rotation @ y_sqrt
    bias = mu_y - mu_z @ affine
    predicted_cov = affine.T @ cov_z @ affine
    metrics = {
        "rows_weight": float(w), "scalar_rms": float(rms),
        "mean_error": float((mu_z @ affine + bias - mu_y).norm()),
        "covariance_relative_error": float((predicted_cov - cov_y).norm() / cov_y.norm().clamp_min(epsilon)),
    }
    return rms.float(), affine.float(), bias.float(), metrics


class AffineCorrection(nn.Module):
    """One Recolor map plus equation (7)'s foldable low-rank correction."""

    def __init__(self, in_width: int, out_width: int, rank: int = PAPER_RANK):
        super().__init__()
        self.in_width, self.out_width, self.rank = in_width, out_width, rank
        self.register_buffer("rms", torch.ones(()))
        self.register_buffer("affine", torch.zeros(in_width, out_width))
        self.register_buffer("bias", torch.zeros(out_width))
        self.left = nn.Parameter(torch.empty(out_width, rank))
        self.right = nn.Parameter(torch.zeros(rank, out_width))
        nn.init.normal_(self.left, mean=0.0, std=0.02)

    def initialize_recolor(self, rms: Tensor, affine: Tensor, bias: Tensor) -> None:
        if affine.shape != self.affine.shape or bias.shape != self.bias.shape:
            raise ValueError("Recolor geometry does not match map")
        with torch.no_grad():
            self.rms.copy_(rms)
            self.affine.copy_(affine)
            self.bias.copy_(bias)
            nn.init.normal_(self.left, mean=0.0, std=0.02)
            self.right.zero_()

    def base(self, x: Tensor) -> Tensor:
        return (x.float() / self.rms) @ self.affine + self.bias

    def forward(self, x: Tensor) -> Tensor:
        y0 = self.base(x)
        return y0 + (y0 @ self.left) @ self.right

    @torch.no_grad()
    def folded(self) -> tuple[Tensor, Tensor]:
        transform = torch.eye(self.out_width, device=self.affine.device,
                              dtype=self.affine.dtype) + self.left @ self.right
        return self.affine @ transform, self.bias @ transform

    def folded_forward(self, x: Tensor) -> Tensor:
        affine, bias = self.folded()
        return (x.float() / self.rms) @ affine + bias


class HeteroFoldMapper(nn.Module):
    """Separate per-layer K/V HeteroFold maps with cross-head mixing."""

    def __init__(self, source_layers: int, receiver_layers: int,
                 source_width: int, receiver_width: int, rank: int = PAPER_RANK):
        super().__init__()
        self.neighbors = depth_neighbors(source_layers, receiver_layers)
        input_width = len(PAPER_OFFSETS) * source_width
        self.k_maps = nn.ModuleList([AffineCorrection(input_width, receiver_width, rank)
                                     for _ in range(receiver_layers)])
        self.v_maps = nn.ModuleList([AffineCorrection(input_width, receiver_width, rank)
                                     for _ in range(receiver_layers)])
        self.geometry = {"source_layers": source_layers, "receiver_layers": receiver_layers,
                         "source_width": source_width, "receiver_width": receiver_width,
                         "rank": rank, "offsets": list(PAPER_OFFSETS)}

    def features(self, raw: Mapping[str, Sequence[Tensor]], kind: str,
                 layer: int, indices: Sequence[int] | Tensor) -> Tensor:
        index = torch.as_tensor(indices, dtype=torch.long, device=raw[kind][0].device)
        return torch.cat([raw[kind][sender_layer].index_select(0, index)
                          for sender_layer in self.neighbors[layer]], dim=-1)

    def translate_layer(self, raw: Mapping[str, Sequence[Tensor]], layer: int,
                        indices: Sequence[int] | Tensor, *, corrected: bool = True
                        ) -> tuple[Tensor, Tensor]:
        outputs = []
        for kind, maps in (("k", self.k_maps), ("v", self.v_maps)):
            x = self.features(raw, kind, layer, indices).to(maps[layer].affine.device)
            outputs.append(maps[layer](x) if corrected else maps[layer].base(x))
        return outputs[0], outputs[1]

    @torch.no_grad()
    def translate(self, raw: Mapping[str, Sequence[Tensor]], indices: Sequence[int] | Tensor,
                  *, folded: bool = True, output_device: str | torch.device = "cpu"
                  ) -> dict[str, list[Tensor]]:
        result: dict[str, list[Tensor]] = {"k": [], "v": []}
        for layer in range(len(self.k_maps)):
            for kind, maps in (("k", self.k_maps), ("v", self.v_maps)):
                x = self.features(raw, kind, layer, indices).to(maps[layer].affine.device)
                y = maps[layer].folded_forward(x) if folded else maps[layer](x)
                result[kind].append(y.to(output_device, torch.bfloat16))
        return result


def rotate_half(x: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class FrozenDecoder:
    """Frozen decoder capture and native receiver-cache reinjection wrapper."""

    def __init__(self, outer_model: nn.Module):
        self.outer = outer_model.eval().requires_grad_(False)
        model = outer_model.model
        self.decoder = model.language_model if hasattr(model, "language_model") else model
        self.head = outer_model.lm_head
        self.layers = self.decoder.layers
        self.config = self.decoder.config
        self.device = next(self.decoder.parameters()).device
        self.dtype = next(self.decoder.parameters()).dtype
        self.kv_heads = int(self.config.num_key_value_heads)
        self.query_heads = int(self.config.num_attention_heads)
        self.head_dim = int(getattr(self.config, "head_dim", 0)
                            or self.config.hidden_size // self.query_heads)
        self.kv_width = self.kv_heads * self.head_dim

    @torch.no_grad()
    def capture(self, ids: Sequence[int], *, layer_indices: Sequence[int] | None = None,
                include_queries: bool = False) -> dict[str, list[Tensor | None]]:
        selected = set(range(len(self.layers)) if layer_indices is None else layer_indices)
        kinds = ("q", "k", "v") if include_queries else ("k", "v")
        values: dict[str, list[Tensor | None]] = {kind: [None] * len(self.layers) for kind in kinds}
        handles = []
        for index, layer in enumerate(self.layers):
            if index not in selected:
                continue
            for kind in kinds:
                projection = getattr(layer.self_attn, f"{kind}_proj")
                def save(_module: nn.Module, _args: tuple[Any, ...], output: Any,
                         i: int = index, c: str = kind) -> None:
                    tensor = output[0] if isinstance(output, tuple) else output
                    values[c][i] = tensor[0].detach().float().cpu()
                handles.append(projection.register_forward_hook(save))
        try:
            tensor_ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)[None]
            self.decoder(input_ids=tensor_ids, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        for kind in kinds:
            if any(values[kind][index] is None for index in selected):
                raise RuntimeError(f"capture missed {kind} projection")
        return values

    def _rope(self, length: int, positions: Tensor) -> tuple[Tensor, Tensor]:
        dummy = torch.zeros(1, length, 1, device=self.device, dtype=self.dtype)
        cos, sin = self.decoder.rotary_emb(dummy, positions[None])
        # Native Ministral/Qwen attention casts rotary values back to the
        # hidden-state dtype before pointwise multiply/add. Preserve those BF16
        # intermediate roundings; calibration promotes the completed tensors.
        return cos.to(self.dtype), sin.to(self.dtype)

    def transform_keys(self, raw: Tensor, layer: int, positions: Tensor) -> Tensor:
        length = raw.shape[0]
        keys = raw.to(self.device, self.dtype).reshape(1, length, self.kv_heads, self.head_dim)
        norm = getattr(self.layers[layer].self_attn, "k_norm", None)
        if norm is not None:
            keys = norm(keys)
        keys = keys.transpose(1, 2)
        cos, sin = self._rope(length, positions.to(self.device))
        return (keys * cos[:, None] + rotate_half(keys) * sin[:, None])[0].transpose(0, 1)

    def transform_queries(self, raw: Tensor, layer: int, positions: Tensor) -> Tensor:
        length = raw.shape[0]
        queries = raw.to(self.device, self.dtype).reshape(1, length, self.query_heads, self.head_dim)
        norm = getattr(self.layers[layer].self_attn, "q_norm", None)
        if norm is not None:
            queries = norm(queries)
        queries = queries.transpose(1, 2)
        cos, sin = self._rope(length, positions.to(self.device))
        queries = queries * cos[:, None] + rotate_half(queries) * sin[:, None]
        # Transformers 5 Ministral applies Llama-4 position scaling after RoPE.
        # In-place multiplication retains the native BF16 destination rounding.
        scale = self.query_position_scale(positions).to(self.device)[None, None, :, None]
        queries.mul_(scale)
        return queries[0].transpose(0, 1)

    def query_position_scale(self, positions: Tensor) -> Tensor:
        """Ministral-3/Llama-4 query-only long-context scaling.

        Transformers 5 applies this outside the rotary embedding. It is one at
        short positions and grows by ``beta * log(1 + floor(position/original))``.
        Keeping it here makes offline calibration queries match native
        Ministral attention beyond the original context length.
        """
        rope = getattr(self.config, "rope_parameters", None) or {}
        beta = float(rope.get("llama_4_scaling_beta", 0.0))
        original = int(rope.get("original_max_position_embeddings", 0) or 0)
        if beta == 0.0 or original <= 0:
            return torch.ones_like(positions, dtype=torch.float32)
        blocks = torch.div(positions, original, rounding_mode="floor").float()
        return 1.0 + beta * torch.log1p(blocks)

    def native_cache(self, raw: Mapping[str, Sequence[Tensor]]) -> Any:
        from transformers import DynamicCache
        length = raw["k"][0].shape[0]
        positions = torch.arange(length, device=self.device)
        cache = DynamicCache(config=self.config)
        for layer in range(len(self.layers)):
            keys = self.transform_keys(raw["k"][layer], layer, positions).transpose(0, 1)[None]
            values = raw["v"][layer].to(self.device, self.dtype).reshape(
                1, length, self.kv_heads, self.head_dim).transpose(1, 2)
            cache.update(keys.to(self.dtype), values, layer)
        return cache

    @torch.no_grad()
    def forward(self, ids: Sequence[int], cache: Any | None = None,
                *, logits_last: int | None = None) -> tuple[Tensor, Any]:
        ids_tensor = torch.as_tensor(ids, dtype=torch.long, device=self.device)[None]
        prefix = 0 if cache is None else int(cache.get_seq_length())
        positions = torch.arange(prefix, prefix + ids_tensor.shape[1], device=self.device)
        output = self.decoder(input_ids=ids_tensor, past_key_values=cache, use_cache=True,
                              position_ids=positions[None], cache_position=positions)
        hidden = output.last_hidden_state
        if logits_last is not None:
            hidden = hidden[:, -logits_last:]
        return self.head(hidden), output.past_key_values


def _repeat_kv(x: Tensor, query_heads: int) -> Tensor:
    if query_heads % x.shape[1]:
        raise ValueError("query heads must be divisible by KV heads")
    return x.repeat_interleave(query_heads // x.shape[1], dim=1)


def attention_calibration_losses(*, queries: Tensor, native_keys: Tensor,
                                 native_values: Tensor, mapped_keys: Tensor,
                                 mapped_values: Tensor, output_weight: Tensor,
                                 query_positions: Tensor, scale: float,
                                 epsilon: float = 1e-8) -> tuple[Tensor, Tensor, dict[str, float]]:
    """Equation (8), including routing KL and post-W_O output errors.

    Shapes are token/head/dimension. ``mapped_*`` contain the mapped context
    followed by native receiver question K/V.  Value attention is detached, so
    the value objective cannot update the key correction.
    """
    # Captures and transferred cache tensors are stored in BF16, while routing
    # KL and normalized output errors are calibration arithmetic. Keep this
    # boundary explicitly FP32; Tensor.float() preserves gradients to mapped
    # K/V and avoids mixed-dtype einsum failures on real BF16 model captures.
    queries = queries.float()
    native_keys = native_keys.float()
    native_values = native_values.float()
    mapped_keys = mapped_keys.float()
    mapped_values = mapped_values.float()
    output_weight = output_weight.float()
    query_heads = queries.shape[1]
    native_k = _repeat_kv(native_keys, query_heads)
    mapped_k = _repeat_kv(mapped_keys, query_heads)
    native_v = _repeat_kv(native_values, query_heads)
    mapped_v = _repeat_kv(mapped_values, query_heads)
    native_logits = torch.einsum("phd,thd->pht", queries, native_k) * scale
    mapped_logits = torch.einsum("phd,thd->pht", queries, mapped_k) * scale
    token_positions = torch.arange(native_keys.shape[0], device=queries.device)
    mask = token_positions[None, None, :] <= query_positions[:, None, None]
    minimum = torch.finfo(native_logits.dtype).min
    native_logp = F.log_softmax(native_logits.masked_fill(~mask, minimum), dim=-1)
    mapped_logp = F.log_softmax(mapped_logits.masked_fill(~mask, minimum), dim=-1)
    native_p, mapped_p = native_logp.exp(), mapped_logp.exp()
    routing_kl = (native_p * (native_logp - mapped_logp)).sum(-1).mean()
    key_context_delta = torch.einsum("pht,thd->phd", mapped_p - native_p, native_v)
    hidden = output_weight.shape[0]
    weight_by_head = output_weight.reshape(hidden, query_heads, queries.shape[-1])
    key_output = torch.einsum("phd,ohd->pho", key_context_delta, weight_by_head)
    key_output_error = key_output.square().sum(-1).div(hidden).mean()
    key_loss = routing_kl + key_output_error
    mapped_context = torch.einsum("pht,thd->phd", mapped_p.detach(), mapped_v)
    native_context = torch.einsum("pht,thd->phd", native_p, native_v)
    mapped_output = F.linear(mapped_context.flatten(1), output_weight)
    native_output = F.linear(native_context.flatten(1), output_weight)
    value_loss = (mapped_output - native_output).square().sum() / native_output.square().sum().clamp_min(epsilon)
    return key_loss, value_loss, {"routing_kl": float(routing_kl.detach()),
                                  "key_output_error": float(key_output_error.detach()),
                                  "value_output_error": float(value_loss.detach())}


def fold_mapper_state(mapper: HeteroFoldMapper) -> dict[str, Any]:
    """Return an inference-only checkpoint containing fixed affine maps."""
    folded: dict[str, list[dict[str, Tensor]]] = {"k": [], "v": []}
    for kind, maps in (("k", mapper.k_maps), ("v", mapper.v_maps)):
        for item in maps:
            affine, bias = item.folded()
            folded[kind].append({"rms": item.rms.detach().cpu(),
                                 "affine": affine.detach().cpu(), "bias": bias.detach().cpu()})
    return {"format": "heterofold-folded-v1", "geometry": mapper.geometry,
            "neighbors": mapper.neighbors, "maps": folded}


def apply_folded_map(entry: Mapping[str, Tensor], x: Tensor) -> Tensor:
    return (x.float() / entry["rms"].to(x.device)) @ entry["affine"].to(x.device) + entry["bias"].to(x.device)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = {"id", "text", "question", "split", "dataset"} - row.keys()
            if missing:
                raise ValueError(f"line {line_number} lacks {sorted(missing)}")
            if not all(isinstance(row[key], str) for key in ("text", "question", "split", "dataset")):
                raise TypeError(f"line {line_number} has non-string fields")
            rows.append(row)
    return rows


def split_rows(rows: Sequence[Mapping[str, Any]], train_size: int, heldout_size: int,
               eval_size: int) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    identifiers = [str(row["id"]) for row in rows]
    duplicate_ids = sorted({identifier for identifier in identifiers
                            if identifiers.count(identifier) > 1})
    if duplicate_ids:
        raise ValueError(f"duplicate example ids: {duplicate_ids[:3]}")
    by_split: dict[str, list[Mapping[str, Any]]] = {"train": [], "heldout": [], "eval": []}
    for row in rows:
        split = row["split"].lower()
        group = ("train" if split == "train" else "heldout"
                 if split in {"dev", "validation", "heldout"} else "eval"
                 if split in {"eval", "test"} else None)
        if group:
            by_split[group].append(row)
    for index, left in enumerate(("train", "heldout", "eval")):
        left_ids = {str(row["id"]) for row in by_split[left]}
        left_text = {(row["text"], row["question"]) for row in by_split[left]}
        for right in ("train", "heldout", "eval")[index + 1:]:
            duplicate_ids = left_ids.intersection(str(row["id"]) for row in by_split[right])
            duplicate_text = left_text.intersection((row["text"], row["question"])
                                                    for row in by_split[right])
            if duplicate_ids or duplicate_text:
                raise ValueError(f"data leakage between {left}/{right}: "
                                 f"ids={sorted(duplicate_ids)[:3]}, text_pairs={len(duplicate_text)}")
    train = [row for row in rows if row["split"].lower() == "train"][:train_size]
    heldout = [row for row in rows if row["split"].lower() in {"dev", "validation", "heldout"}][:heldout_size]
    evaluation = [row for row in rows if row["split"].lower() in {"eval", "test"}][:eval_size]
    if len(train) != train_size or len(heldout) != heldout_size:
        raise ValueError(f"requested {train_size}/{heldout_size} train/heldout, found {len(train)}/{len(heldout)}")
    return train, heldout, evaluation


def _tokenize_example(row: Mapping[str, Any], sender_tokenizer: Any,
                      receiver_tokenizer: Any, separator: str,
                      framing: ChatFraming | None = None) -> dict[str, Any]:
    framing = framing or ChatFraming((), ())
    sender_ids, sender_offsets = encode_with_offsets(sender_tokenizer, row["text"])
    receiver_ids, receiver_offsets = encode_with_offsets(receiver_tokenizer, row["text"])
    question_ids, _ = encode_with_offsets(receiver_tokenizer, separator + row["question"])
    if not sender_ids or not receiver_ids or not question_ids:
        raise ValueError(f"example {row['id']} has an empty token sequence")
    return {"sender_ids": sender_ids, "receiver_ids": receiver_ids,
            "front_ids": list(framing.front), "question_ids": question_ids,
            "back_ids": list(framing.back),
            "alignment": shared_boundary_alignment(sender_offsets, receiver_offsets)}


def _capture_signature(row: Mapping[str, Any], args: argparse.Namespace,
                       framing: ChatFraming, sender: FrozenDecoder,
                       receiver: FrozenDecoder) -> str:
    payload = {"format": "heterofold-capture-v3", "row": dict(row),
               "sender_model": str(Path(args.sender_model).resolve()),
               "receiver_model": str(Path(args.receiver_model).resolve()),
               "sender_identity": {"name": getattr(sender.outer.config, "_name_or_path", None),
                                   "commit": getattr(sender.outer.config, "_commit_hash", None)},
               "receiver_identity": {"name": getattr(receiver.outer.config, "_name_or_path", None),
                                     "commit": getattr(receiver.outer.config, "_commit_hash", None)},
               "weight_identity": ({"sender": args.run_identity["sender"],
                                    "receiver": args.run_identity["receiver"]}
                                   if hasattr(args, "run_identity") else None),
               "separator": args.separator, "front": framing.front, "back": framing.back}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _capture_to_bf16(capture: Mapping[str, Sequence[Tensor | None]]) -> dict[str, list[Tensor | None]]:
    return {kind: [None if value is None else value.to(torch.bfloat16) for value in values]
            for kind, values in capture.items()}


def _prepare_capture_cache(rows: Sequence[Mapping[str, Any]], sender: FrozenDecoder,
                           receiver: FrozenDecoder, sender_tok: Any, receiver_tok: Any,
                           framing: ChatFraming, mapper: HeteroFoldMapper,
                           args: argparse.Namespace) -> dict[str, Path]:
    """Capture each prompt once; immutable BF16 files are reused by all layers/epochs."""
    root = args.capture_cache_dir or (args.output_dir / "captures")
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    prepared = []
    estimated_total = estimated_missing = max_host_peak = max_gpu_working = 0
    max_recolor_host_resident = 0
    for row in rows:
        signature = _capture_signature(row, args, framing, sender, receiver)
        path = root / signature
        metadata_path = path / "metadata.pt"
        tokenized = _tokenize_example(row, sender_tok, receiver_tok, args.separator, framing)
        sender_tokens = len(tokenized["sender_ids"])
        context_tokens = len(tokenized["receiver_ids"])
        question_tokens = len(tokenized["question_ids"])
        front_tokens, back_tokens = len(tokenized["front_ids"]), len(tokenized["back_ids"])
        total_tokens = front_tokens + context_tokens + question_tokens + back_tokens
        per_layer = (2 * context_tokens * mapper.k_maps[0].in_width * 2
                     + 2 * total_tokens * receiver.kv_width * 2
                     + question_tokens * receiver.query_heads * receiver.head_dim * 2)
        estimate = int(1.01 * (len(receiver.layers) * per_layer
                              + len(receiver.layers) * front_tokens * receiver.kv_width * 2 * 2))
        estimated_total += estimate
        exists = metadata_path.exists()
        if not exists:
            estimated_missing += estimate
        float_capture_bytes = (2 * len(sender.layers) * sender_tokens * sender.kv_width * 4
                               + len(receiver.layers) * total_tokens
                                 * (receiver.query_heads * receiver.head_dim
                                    + 2 * receiver.kv_width) * 4)
        # During conversion, FP32 hook captures and their BF16 copies overlap;
        # feature construction adds one receiver-layer record at most.
        host_peak = int(1.5 * float_capture_bytes + per_layer)
        max_host_peak = max(max_host_peak, host_peak)
        max_recolor_host_resident = max(max_recolor_host_resident, int(1.1 * per_layer))
        attention_working = (6 * question_tokens * receiver.query_heads * total_tokens * 4
                             + per_layer)
        max_gpu_working = max(max_gpu_working, attention_working)
        prepared.append((row, signature, path, metadata_path, tokenized, exists))

    free = shutil.disk_usage(root).free
    required_with_headroom = int(estimated_missing * 1.25)
    estimate_report = {"format": "heterofold-capture-cost-v1", "examples": len(rows),
                       "estimated_capture_bytes_total": estimated_total,
                       "estimated_new_capture_bytes": estimated_missing,
                       "required_free_bytes_with_25_percent_headroom": required_with_headroom,
                       "available_free_bytes": free,
                       "maximum_case_host_capture_bytes": max_host_peak,
                       "maximum_recolor_host_resident_bytes": max_recolor_host_resident,
                       "estimated_peak_host_bytes": max(max_host_peak, max_recolor_host_resident),
                       "host_memory_policy": (
                           "capture one example at a time; recolor uses metadata-only counting pass, "
                           "then loads and releases one example/layer shard at a time"),
                       "maximum_case_gpu_calibration_working_bytes_excluding_models": max_gpu_working,
                       "fits_with_headroom": required_with_headroom <= free}
    _atomic_json(estimate_report, args.output_dir / "capture-cost-estimate.json")
    if required_with_headroom > free:
        raise RuntimeError("capture estimate exceeds free disk after required 25% headroom; "
                           "evidence saved to capture-cost-estimate.json")

    for row, signature, path, metadata_path, tokenized, exists in prepared:
        if exists:
            header = torch.load(metadata_path, map_location="cpu", weights_only=False)
            if header.get("signature") != signature:
                raise RuntimeError(f"capture signature mismatch: {metadata_path}")
            paths[str(row["id"])] = path
            continue
        path.mkdir(parents=True, exist_ok=True)
        native_ids = (tokenized["front_ids"] + tokenized["receiver_ids"]
                      + tokenized["question_ids"] + tokenized["back_ids"])
        source = _capture_to_bf16(sender.capture(tokenized["sender_ids"]))
        native = _capture_to_bf16(receiver.capture(native_ids, include_queries=True))
        alignment = torch.tensor(tokenized["alignment"], dtype=torch.long)
        lengths = {"front": len(tokenized["front_ids"]),
                   "context": len(tokenized["receiver_ids"]),
                   "question": len(tokenized["question_ids"]),
                   "back": len(tokenized["back_ids"])}
        question_start = lengths["front"] + lengths["context"]
        question_stop = question_start + lengths["question"]
        for layer in range(len(receiver.layers)):
            features = {kind: torch.cat([source[kind][sender_layer].index_select(0, alignment)
                                         for sender_layer in mapper.neighbors[layer]], dim=-1)
                        for kind in ("k", "v")}
            layer_record = {"features": features, "lengths": lengths,
                            # A tensor slice retains its full backing storage in torch.save.
                            # Clone the short question span so the serialized shard does not
                            # silently contain the full context-length query projection.
                            "native": {"q": native["q"][layer][
                                question_start:question_stop].clone(),
                                       "k": native["k"][layer], "v": native["v"][layer]}}
            _atomic_torch_save(layer_record, path / f"layer-{layer:03d}.pt")
        front_length = len(tokenized["front_ids"])
        metadata = {"format": "heterofold-capture-v3", "signature": signature,
                    "id": row["id"], "dataset": row["dataset"], "tokenized": tokenized,
                    # Clone chat-front slices for the same storage-serialization reason.
                    "native_front": {kind: [tensor[:front_length].clone()
                                             for tensor in native[kind]]
                                     for kind in ("k", "v")}}
        # metadata.pt is the commit marker and is written last. A partial
        # directory from an interrupted capture is safely rebuilt on resume.
        _atomic_torch_save(metadata, metadata_path)
        paths[str(row["id"])] = path
    return paths


def _load_capture(row: Mapping[str, Any], capture_paths: Mapping[str, Path],
                  layer: int | None = None) -> dict[str, Any]:
    root = capture_paths[str(row["id"])]
    if layer is None:
        return torch.load(root / "metadata.pt", map_location="cpu", weights_only=False)
    return torch.load(root / f"layer-{layer:03d}.pt", map_location="cpu", weights_only=False)


def _sample_indices(length: int, cap: int | None, seed: int) -> list[int]:
    if cap is None or length <= cap:
        return list(range(length))
    generator = random.Random(seed)
    return sorted(generator.sample(range(length), cap))


def _atomic_torch_save(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _row_digest(row: Mapping[str, Any]) -> str:
    payload = {key: row[key] for key in ("id", "text", "question", "split", "dataset")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _run_identity(args: argparse.Namespace, rows: Sequence[Mapping[str, Any]],
                  sender: FrozenDecoder, receiver: FrozenDecoder,
                  framing: ChatFraming) -> dict[str, Any]:
    def model_identity(path: str, frozen: FrozenDecoder) -> dict[str, Any]:
        root = Path(path).resolve()
        weight_metadata = []
        if root.is_dir():
            for weight in sorted(root.rglob("*.safetensors")):
                stat = weight.stat()
                weight_metadata.append({"path": str(weight.relative_to(root)),
                                        "bytes": stat.st_size,
                                        "mtime_ns": stat.st_mtime_ns})
        return {"resolved_path": str(Path(path).resolve()),
                "name_or_path": getattr(frozen.outer.config, "_name_or_path", None),
                "commit_hash": getattr(frozen.outer.config, "_commit_hash", None),
                "model_type": getattr(frozen.outer.config, "model_type", None),
                "layers": len(frozen.layers), "kv_width": frozen.kv_width,
                "weight_files": weight_metadata}

    return {"format": "heterofold-run-identity-v3",
            "source_code_sha256": _file_sha256(Path(__file__).resolve()),
            "code_schema": {"capture": "v3", "progress": "v3", "folded": "v1",
                            "protocol": "receiver-chat-framing-v2",
                            "native_cache_preflight": "v2"},
            "data_path": str(args.data.resolve()), "data_sha256": _file_sha256(args.data),
            "cohort": [{"id": str(row["id"]), "split": row["split"],
                        "content_sha256": _row_digest(row)} for row in rows],
            "sender": model_identity(args.sender_model, sender),
            "receiver": model_identity(args.receiver_model, receiver),
            "protocol": {"separator": args.separator, "plain_text": args.plain_text,
                         "front": list(framing.front), "back": list(framing.back)},
            "training": {"seed": args.seed, "rank": args.rank, "epochs": args.epochs,
                         "learning_rate": args.learning_rate,
                         "weight_decay": args.weight_decay, "grad_clip": args.grad_clip,
                         "covariance_epsilon": args.covariance_epsilon,
                         "loss_epsilon": args.loss_epsilon,
                         "token_sample_cap": args.token_sample_cap}}


def _load_models(args: argparse.Namespace) -> tuple[FrozenDecoder, FrozenDecoder, Any, Any]:
    from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText,
                              AutoTokenizer, MistralCommonBackend)
    dtype = torch.bfloat16
    sender_tok = AutoTokenizer.from_pretrained(args.sender_model, local_files_only=True)
    receiver_tok = MistralCommonBackend.from_pretrained(args.receiver_model, local_files_only=True)
    sender_outer = AutoModelForCausalLM.from_pretrained(
        args.sender_model, local_files_only=True, dtype=dtype,
        device_map={"": args.sender_device}, low_cpu_mem_usage=True,
        attn_implementation="sdpa")
    # Ministral-3 is a multimodal outer model in Transformers 5.  Loading it
    # through AutoModelForCausalLM selects the wrong wrapper and is forbidden.
    receiver_outer = AutoModelForImageTextToText.from_pretrained(
        args.receiver_model, local_files_only=True, dtype=dtype,
        device_map={"": args.receiver_device}, low_cpu_mem_usage=True,
        attn_implementation="sdpa")
    if not hasattr(receiver_outer.model, "language_model"):
        raise TypeError("receiver outer model lacks model.language_model")
    return FrozenDecoder(sender_outer), FrozenDecoder(receiver_outer), sender_tok, receiver_tok


def _recolor_one_layer(mapper: HeteroFoldMapper, layer: int,
                       rows: Sequence[Mapping[str, Any]], receiver: FrozenDecoder,
                       capture_paths: Mapping[str, Path],
                       args: argparse.Namespace) -> dict[str, Any]:
    x_width = mapper.k_maps[layer].in_width
    # One layer's statistics occupy roughly 0.3 GiB for the paper geometry.
    # Keeping them on the receiver H100 avoids millions of large CPU GEMMs;
    # only this layer is resident, so memory does not scale with model depth.
    moments = {kind: StreamingMoments(x_width, receiver.kv_width,
                                      device=receiver.device) for kind in ("k", "v")}
    corpus_tokens: dict[str, int] = {}
    # First pass reads only small metadata. It computes the exact corpus token
    # denominators without retaining any layer feature tensor or index list.
    for row in rows:
        metadata = _load_capture(row, capture_paths)
        aligned_tokens = len(metadata["tokenized"]["alignment"])
        sampled_tokens = (aligned_tokens if args.token_sample_cap is None
                          else min(aligned_tokens, args.token_sample_cap))
        corpus_tokens[row["dataset"]] = corpus_tokens.get(row["dataset"], 0) + sampled_tokens
    # Appendix B.2: Open-R1 and HotpotQA receive equal *aligned-token* weight.
    corpus_count = len(corpus_tokens)
    # Second pass loads, accumulates, and releases exactly one layer shard.
    for example_index, row in enumerate(rows):
        capture = _load_capture(row, capture_paths, layer)
        sample = _sample_indices(capture["features"]["k"].shape[0], args.token_sample_cap,
                                 args.seed + example_index)
        target = capture["native"]
        context_indices = torch.tensor(sample)
        receiver_indices = context_indices + capture["lengths"]["front"]
        row_weight = 1.0 / (corpus_count * corpus_tokens[row["dataset"]])
        for kind in ("k", "v"):
            x = capture["features"][kind].index_select(0, context_indices)
            y = target[kind].index_select(0, receiver_indices)
            moments[kind].update(x, y, row_weight)
        del capture, target, x, y
    report = {}
    for kind, maps in (("k", mapper.k_maps), ("v", mapper.v_maps)):
        rms, affine, bias, metrics = recolor_from_moments(moments[kind], epsilon=args.covariance_epsilon)
        maps[layer].initialize_recolor(rms, affine, bias)
        report[kind] = metrics
    return report


def _layer_loss(mapper: HeteroFoldMapper, layer: int, row: Mapping[str, Any],
                receiver: FrozenDecoder, capture_paths: Mapping[str, Path],
                args: argparse.Namespace) -> tuple[Tensor, Tensor, dict[str, float]]:
    capture = _load_capture(row, capture_paths, layer)
    native, lengths = capture["native"], capture["lengths"]
    device = mapper.k_maps[layer].affine.device
    mapped_k = mapper.k_maps[layer](capture["features"]["k"].to(device))
    mapped_v = mapper.v_maps[layer](capture["features"]["v"].to(device))
    context_start = lengths["front"]
    context_end = context_start + lengths["context"]
    question_start = context_end
    question_end = question_start + lengths["question"]
    total_length = question_end + lengths["back"]
    question_slice = slice(question_start, question_end)
    suffix_slice = slice(question_start, total_length)
    native_k_raw = native["k"].to(device)
    native_v = native["v"].to(device).reshape(total_length, receiver.kv_heads, receiver.head_dim)
    mapped_k_full = torch.cat((native_k_raw[:context_start], mapped_k,
                               native_k_raw[suffix_slice]), dim=0)
    mapped_v_full = torch.cat((native["v"].to(device)[:context_start], mapped_v,
                               native["v"].to(device)[suffix_slice]), dim=0)
    positions = torch.arange(total_length, device=receiver.device)
    native_keys = receiver.transform_keys(native_k_raw, layer, positions).to(device)
    mapped_keys = receiver.transform_keys(mapped_k_full, layer, positions).to(device)
    question_q = native["q"]
    queries = receiver.transform_queries(question_q, layer, positions[question_slice]).to(device)
    mapped_values = mapped_v_full.reshape(total_length, receiver.kv_heads, receiver.head_dim)
    output_weight = receiver.layers[layer].self_attn.o_proj.weight.float().to(device)
    scale = float(getattr(receiver.layers[layer].self_attn, "scaling", receiver.head_dim ** -0.5))
    return attention_calibration_losses(
        queries=queries, native_keys=native_keys, native_values=native_v,
        mapped_keys=mapped_keys, mapped_values=mapped_values,
        output_weight=output_weight,
        query_positions=torch.arange(question_start, question_end, device=device),
        scale=scale, epsilon=args.loss_epsilon)


def _factor_state(mapper: HeteroFoldMapper) -> dict[str, list[dict[str, Tensor]]]:
    return {kind: [{"left": item.left.detach().cpu().clone(),
                    "right": item.right.detach().cpu().clone()} for item in maps]
            for kind, maps in (("k", mapper.k_maps), ("v", mapper.v_maps))}


def _load_factor_state(mapper: HeteroFoldMapper,
                       state: Mapping[str, Sequence[Mapping[str, Tensor]]]) -> None:
    with torch.no_grad():
        for kind, maps in (("k", mapper.k_maps), ("v", mapper.v_maps)):
            for item, saved in zip(maps, state[kind], strict=True):
                item.left.copy_(saved["left"].to(item.left.device))
                item.right.copy_(saved["right"].to(item.right.device))


@torch.no_grad()
def _evaluate_joint(mapper: HeteroFoldMapper, rows: Sequence[Mapping[str, Any]],
                    receiver: FrozenDecoder, capture_paths: Mapping[str, Path],
                    args: argparse.Namespace) -> dict[str, float]:
    """Average each example over layers, then average examples (paper Eq. 8)."""
    totals = {"key": 0.0, "value": 0.0, "routing_kl": 0.0,
              "key_output_error": 0.0, "value_output_error": 0.0}
    layer_count = len(mapper.k_maps)
    for row in rows:
        example = {name: 0.0 for name in totals}
        for layer in range(layer_count):
            key, value, metrics = _layer_loss(
                mapper, layer, row, receiver, capture_paths, args)
            example["key"] += float(key) / layer_count
            example["value"] += float(value) / layer_count
            for name, amount in metrics.items():
                example[name] += amount / layer_count
        for name, amount in example.items():
            totals[name] += amount
    return {name: amount / len(rows) for name, amount in totals.items()}


def _calibrate_joint(mapper: HeteroFoldMapper,
                     train_rows: Sequence[Mapping[str, Any]],
                     heldout_rows: Sequence[Mapping[str, Any]],
                     receiver: FrozenDecoder, capture_paths: Mapping[str, Path],
                     args: argparse.Namespace) -> dict[str, Any]:
    """Paper calibration: one optimizer, layer-mean losses, one global checkpoint."""
    maps = [*mapper.k_maps, *mapper.v_maps]
    parameters = [parameter for item in maps for parameter in (item.left, item.right)]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    state_path = args.output_dir / "calibration-progress.pt"
    epoch, next_position, history, step_metrics = 0, 0, [], []
    best_loss, best_factors = math.inf, None
    if args.resume and state_path.exists():
        saved = torch.load(state_path, map_location=receiver.device, weights_only=False)
        if saved["geometry"] != mapper.geometry:
            raise ValueError("calibration resume geometry differs from current run")
        if saved.get("identity") != args.run_identity:
            raise ValueError("calibration resume identity differs in data, models, or protocol")
        _load_factor_state(mapper, saved["factors"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch, next_position = int(saved["epoch"]), int(saved["next_position"])
        history, step_metrics = saved["history"], saved["step_metrics"]
        best_loss, best_factors = float(saved["best_loss"]), saved["best_factors"]

    def save_state(current_epoch: int, position: int, *, complete: bool = False) -> None:
        _atomic_torch_save({"format": "heterofold-calibration-progress-v3",
                            "geometry": mapper.geometry, "identity": args.run_identity,
                            "epoch": current_epoch,
                            "next_position": position, "factors": _factor_state(mapper),
                            "optimizer": optimizer.state_dict(), "history": history,
                            "step_metrics": step_metrics, "best_loss": best_loss,
                            "best_factors": best_factors, "complete": complete}, state_path)

    layer_count = len(mapper.k_maps)
    while epoch < args.epochs:
        order = list(range(len(train_rows)))
        random.Random(args.seed + epoch).shuffle(order)
        for position in range(next_position, len(order)):
            optimizer.zero_grad(set_to_none=True)
            row = train_rows[order[position]]
            example_key = example_value = 0.0
            # Only one layer graph is live. Dividing before backward produces
            # the exact gradient of the paper's layer-mean objective.
            failed_layer = -1
            try:
                for layer in range(layer_count):
                    failed_layer = layer
                    key_loss, value_loss, _ = _layer_loss(
                        mapper, layer, row, receiver, capture_paths, args)
                    ((key_loss + value_loss) / layer_count).backward()
                    example_key += float(key_loss.detach()) / layer_count
                    example_value += float(value_loss.detach()) / layer_count
            except Exception as exc:
                failure = {"epoch": epoch + 1, "position": position + 1,
                           "id": str(row["id"]), "failed_layer": failed_layer,
                           "completed_layer_key": example_key,
                           "completed_layer_value": example_value,
                           "error_type": type(exc).__name__, "error": str(exc)}
                step_metrics.append({**failure, "status": "failed"})
                # Cursor remains on this example so resume retries it. Factor
                # values have not stepped; partial gradients are intentionally
                # excluded from the serialized optimizer state.
                save_state(epoch, position)
                _atomic_json(failure, args.output_dir / "calibration-failure.json")
                raise
            gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip)
            optimizer.step()
            step_metrics.append({"epoch": epoch + 1, "position": position + 1,
                                 "id": str(row["id"]), "key": example_key,
                                 "value": example_value,
                                 "preclip_gradient_norm": float(gradient_norm)})
            completed = position + 1
            if completed % args.checkpoint_every == 0:
                save_state(epoch, completed)
        heldout = _evaluate_joint(mapper, heldout_rows, receiver, capture_paths, args)
        combined = heldout["key"] + heldout["value"]
        history.append({"epoch": epoch + 1, **heldout, "combined": combined})
        if combined < best_loss:
            best_loss = combined
            best_factors = _factor_state(mapper)
        epoch += 1
        next_position = 0
        save_state(epoch, next_position)
    if best_factors is None:
        raise RuntimeError("joint calibration completed without a held-out checkpoint")
    _load_factor_state(mapper, best_factors)
    save_state(epoch, next_position, complete=True)
    return {"best_combined": best_loss, "history": history,
            "steps": len(step_metrics), "selection": "global combined held-out layer mean"}


@torch.no_grad()
def _qa_and_latency(mapper: HeteroFoldMapper, rows: Sequence[Mapping[str, Any]],
                    sender: FrozenDecoder, receiver: FrozenDecoder, sender_tok: Any,
                    receiver_tok: Any, framing: ChatFraming,
                    capture_paths: Mapping[str, Path], args: argparse.Namespace) -> list[dict[str, Any]]:
    def sync(device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def join(left: Mapping[str, Sequence[Tensor]],
             right: Mapping[str, Sequence[Tensor]]) -> dict[str, list[Tensor]]:
        return {kind: [torch.cat((a, b), dim=0) for a, b in zip(left[kind], right[kind], strict=True)]
                for kind in ("k", "v")}

    def generate(logits: Tensor, cache: Any) -> list[int]:
        generated = []
        for _ in range(args.max_new_tokens):
            token = int(logits[0, -1].argmax())
            generated.append(token)
            if token in eos:
                break
            logits, cache = receiver.forward([token], cache)
        return generated

    results = []
    configured_eos = receiver.outer.generation_config.eos_token_id
    eos = {int(configured_eos)} if isinstance(configured_eos, int) else set(map(int, configured_eos or []))
    for row in rows:
        record = _load_capture(row, capture_paths)
        tokenized = record["tokenized"]
        native_front = record["native_front"]

        sync(sender.device)
        started = time.perf_counter()
        source = sender.capture(tokenized["sender_ids"])
        sync(sender.device)
        source_seconds = time.perf_counter() - started

        sync(receiver.device)
        started = time.perf_counter()
        mapped = mapper.translate(source, tokenized["alignment"], folded=True)
        sync(receiver.device)
        mapping_seconds = time.perf_counter() - started

        transferred_raw = join(native_front, mapped)
        sync(receiver.device)
        started = time.perf_counter()
        transferred_cache = receiver.native_cache(transferred_raw)
        sync(receiver.device)
        injection_seconds = time.perf_counter() - started

        receiver_suffix = tokenized["question_ids"] + tokenized["back_ids"]
        sync(receiver.device)
        started = time.perf_counter()
        transfer_logits, transferred_cache = receiver.forward(receiver_suffix, transferred_cache)
        sync(receiver.device)
        receiver_question_seconds = time.perf_counter() - started

        native_ids = (tokenized["front_ids"] + tokenized["receiver_ids"] + receiver_suffix)
        sync(receiver.device)
        started = time.perf_counter()
        native_logits, native_cache = receiver.forward(native_ids)
        sync(receiver.device)
        native_prefill_seconds = time.perf_counter() - started

        no_context_logits, _ = receiver.forward(tokenized["front_ids"] + receiver_suffix)
        zero_mapped = {kind: [torch.zeros_like(value) for value in values]
                       for kind, values in mapped.items()}
        zero_logits, _ = receiver.forward(receiver_suffix,
                                          receiver.native_cache(join(native_front, zero_mapped)))
        native_last = native_logits[0, -1].float()
        transfer_last = transfer_logits[0, -1].float()
        native_logp = F.log_softmax(native_last, dim=-1)
        transfer_logp = F.log_softmax(transfer_last, dim=-1)
        raw_logits_kl = float((native_logp.exp() * (native_logp - transfer_logp)).sum())
        generated = generate(transfer_logits, transferred_cache)
        native_generated = generate(native_logits, native_cache)
        results.append({"id": row["id"], "dataset": row["dataset"],
                        "output": receiver_tok.decode(generated),
                        "native_output": receiver_tok.decode(native_generated),
                        "generated_tokens": len(generated),
                        "first_token_agreement": int(transfer_last.argmax()) == int(native_last.argmax()),
                        "raw_first_logits_kl": raw_logits_kl,
                        "control_first_tokens": {
                            "native": int(native_last.argmax()), "transferred": int(transfer_last.argmax()),
                            "no_context": int(no_context_logits[0, -1].argmax()),
                            "cache_zero": int(zero_logits[0, -1].argmax())},
                        "latency_seconds": {
                            "sender_prefill_and_cpu_capture": source_seconds,
                            "folded_mapping_and_transfer": mapping_seconds,
                            "native_cache_injection": injection_seconds,
                            "receiver_question_to_first_logits": receiver_question_seconds,
                            "transfer_total": source_seconds + mapping_seconds + injection_seconds
                                              + receiver_question_seconds,
                            "native_receiver_prefill_to_first_logits": native_prefill_seconds},
                        "sender_context_tokens": len(tokenized["sender_ids"]),
                        "receiver_context_tokens": len(tokenized["receiver_ids"])})
    return results


@torch.no_grad()
def _native_cache_preflight(rows: Sequence[Mapping[str, Any]], receiver: FrozenDecoder,
                            sender_tok: Any, receiver_tok: Any, framing: ChatFraming,
                            args: argparse.Namespace, identity: Mapping[str, Any]) -> dict[str, Any]:
    """Real receiver full-prefill vs reconstructed-native-cache validation."""
    targets = [int(value) for value in args.preflight_lengths.split(",") if value.strip()]
    if not targets or any(value < 1 for value in targets):
        raise ValueError("--preflight-lengths must contain positive comma-separated integers")
    candidates = []
    for row in rows:
        tokenized = _tokenize_example(row, sender_tok, receiver_tok, args.separator, framing)
        context_length = len(tokenized["front_ids"]) + len(tokenized["receiver_ids"])
        candidates.append((row, tokenized, context_length))
    selected, used = [], set()
    for target in targets:
        choices = [item for item in candidates if str(item[0]["id"]) not in used]
        if not choices:
            raise ValueError("not enough distinct examples for native-cache preflight lengths")
        choice = min(choices, key=lambda item: abs(item[2] - target))
        used.add(str(choice[0]["id"]))
        selected.append((target, *choice))

    def sync() -> None:
        if receiver.device.type == "cuda":
            torch.cuda.synchronize(receiver.device)

    examples, all_pass = [], True
    for target, row, tokenized, context_length in selected:
        prefix_ids = tokenized["front_ids"] + tokenized["receiver_ids"]
        suffix_ids = tokenized["question_ids"] + tokenized["back_ids"]
        sync()
        started = time.perf_counter()
        full_logits, full_cache = receiver.forward(
            prefix_ids + suffix_ids, logits_last=len(suffix_ids))
        sync()
        full_seconds = time.perf_counter() - started
        del full_cache
        gc.collect()
        sync()
        started = time.perf_counter()
        native_prefix_logits, native_cache = receiver.forward(prefix_ids, logits_last=1)
        native_before = int(native_cache.get_seq_length())
        native_split_logits, native_cache = receiver.forward(suffix_ids, native_cache)
        sync()
        native_split_seconds = time.perf_counter() - started
        native_after = int(native_cache.get_seq_length())
        del native_prefix_logits, native_cache
        gc.collect()
        raw = receiver.capture(prefix_ids)
        cache = receiver.native_cache(raw)
        before = int(cache.get_seq_length())
        sync()
        started = time.perf_counter()
        split_logits, cache = receiver.forward(suffix_ids, cache)
        sync()
        split_seconds = time.perf_counter() - started
        after = int(cache.get_seq_length())
        reference = native_split_logits.float()
        reconstructed = split_logits.float()
        difference = reconstructed - reference
        reference_logp = F.log_softmax(reference[:, -1], dim=-1)
        reconstructed_logp = F.log_softmax(reconstructed[:, -1], dim=-1)
        final_kl = float((reference_logp.exp()
                          * (reference_logp - reconstructed_logp)).sum())
        full_reference = full_logits.float()
        full_logp = F.log_softmax(full_reference[:, -1], dim=-1)
        native_split_logp = F.log_softmax(reference[:, -1], dim=-1)
        full_vs_native_split_kl = float((full_logp.exp()
                                         * (full_logp - native_split_logp)).sum())
        full_difference = reference - full_reference
        max_abs = float(difference.abs().max())
        suffix_top1_match = torch.equal(reference.argmax(dim=-1), reconstructed.argmax(dim=-1))
        reconstructed_length_ok = (before == len(prefix_ids)
                                   and after == len(prefix_ids) + len(suffix_ids))
        native_length_ok = (native_before == len(prefix_ids)
                            and native_after == len(prefix_ids) + len(suffix_ids))
        length_ok = reconstructed_length_ok and native_length_ok
        length_target_ok = abs(context_length - target) / target <= args.preflight_length_tolerance
        passed = (length_target_ok and max_abs <= args.preflight_atol
                  and final_kl <= args.preflight_kl_tolerance
                  and suffix_top1_match and length_ok)
        all_pass = all_pass and passed
        examples.append({"id": str(row["id"]), "dataset": row["dataset"],
                         "target_context_tokens": target,
                         "actual_context_tokens": context_length,
                         "target_relative_error": abs(context_length - target) / target,
                         "target_length_pass": length_target_ok,
                         "suffix_tokens": len(suffix_ids), "max_abs_logits": max_abs,
                         "mean_abs_logits": float(difference.abs().mean()),
                         "final_logits_kl": final_kl,
                         "suffix_wide_top1_match": suffix_top1_match,
                         "final_top1_match": (int(reference[0, -1].argmax())
                                              == int(reconstructed[0, -1].argmax())),
                         "full_vs_native_split_max_abs_logits_diagnostic": float(full_difference.abs().max()),
                         "full_vs_native_split_mean_abs_logits_diagnostic": float(full_difference.abs().mean()),
                         "full_vs_native_split_final_kl_diagnostic": full_vs_native_split_kl,
                         "full_vs_native_split_final_top1_match_diagnostic": (
                             int(full_reference[0, -1].argmax()) == int(reference[0, -1].argmax())),
                         "native_split_cache_length_before_suffix": native_before,
                         "native_split_cache_length_after_suffix": native_after,
                         "cache_length_before_suffix": before,
                         "cache_length_after_suffix": after,
                         "expected_cache_length_before_suffix": len(prefix_ids),
                         "expected_cache_length_after_suffix": len(prefix_ids) + len(suffix_ids),
                         "cache_advancement_pass": length_ok,
                         "full_prefill_seconds_single_diagnostic": full_seconds,
                         "native_split_prefix_and_suffix_seconds_single_diagnostic": native_split_seconds,
                         "reconstructed_suffix_seconds_single_diagnostic": split_seconds,
                         "pass": passed})
        del raw, cache, full_logits, native_split_logits, split_logits
        gc.collect()
    report = {"format": "heterofold-native-cache-preflight-v2",
              "identity": identity,
              "gating_reference": "reconstructed raw cache versus native split cache with matching suffix kernel shape",
              "tolerances": {"max_abs_logits": args.preflight_atol,
                             "final_logits_kl": args.preflight_kl_tolerance,
                             "target_length_relative_error": args.preflight_length_tolerance},
              "known_deviations": [
                  "SDPA kernel; the paper latency benchmark uses FlashAttention-2",
                  "single diagnostic timing per length; paper latency uses batch size 2 and three repetitions",
                  "selected calibration/public/synthetic cohort, not paper QA benchmark scoring"],
              "examples": examples, "pass": all_pass}
    _atomic_json(report, args.output_dir / "native-cache-preflight.json")
    if not all_pass:
        raise RuntimeError("native-cache preflight failed; evidence saved to native-cache-preflight.json")
    return report


def deviations(args: argparse.Namespace) -> list[str]:
    values = []
    for name, actual, paper in (("train_size", args.train_size, PAPER_TRAIN_SIZE),
                                ("heldout_size", args.heldout_size, PAPER_HELDOUT_SIZE),
                                ("epochs", args.epochs, PAPER_EPOCHS),
                                ("rank", args.rank, PAPER_RANK)):
        if actual != paper:
            values.append(f"{name}={actual} (paper={paper})")
    if args.token_sample_cap is not None:
        values.append(f"token_sample_cap={args.token_sample_cap} (paper=all aligned tokens)")
    if args.plain_text:
        values.append("plain_text=True (paper=native receiver chat template tokens)")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sender-model", required=True)
    parser.add_argument("--receiver-model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--capture-cache-dir", type=Path)
    parser.add_argument("--sender-device", default="cuda:0")
    parser.add_argument("--receiver-device", default="cuda:1")
    parser.add_argument("--train-size", type=int, default=PAPER_TRAIN_SIZE)
    parser.add_argument("--heldout-size", type=int, default=PAPER_HELDOUT_SIZE)
    parser.add_argument("--eval-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=PAPER_EPOCHS)
    parser.add_argument("--rank", type=int, default=PAPER_RANK)
    parser.add_argument("--learning-rate", type=float, default=PAPER_LR)
    parser.add_argument("--weight-decay", type=float, default=PAPER_WEIGHT_DECAY)
    parser.add_argument("--grad-clip", type=float, default=PAPER_GRAD_CLIP)
    parser.add_argument("--covariance-epsilon", type=float, default=1e-6)
    parser.add_argument("--loss-epsilon", type=float, default=1e-8)
    parser.add_argument("--token-sample-cap", type=int)
    parser.add_argument("--layer-start", type=int, default=0)
    parser.add_argument("--layer-end", type=int)
    parser.add_argument("--stage", choices=("preflight", "recolor", "calibrate", "evaluate", "all"),
                        default="all")
    parser.add_argument("--separator", default="\n\n")
    parser.add_argument("--plain-text", action="store_true",
                        help="explicit deviation: omit receiver-native chat framing")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--checkpoint-every", type=int, default=25,
                        help="save resumable joint-calibration cursor every N examples")
    parser.add_argument("--preflight-lengths", default="2048,16384,32768")
    parser.add_argument("--preflight-atol", type=float, default=0.05)
    parser.add_argument("--preflight-kl-tolerance", type=float, default=5e-4)
    parser.add_argument("--preflight-length-tolerance", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser


def _run(args: argparse.Namespace) -> None:
    if min(args.train_size, args.heldout_size, args.epochs, args.rank,
           args.checkpoint_every) < 1:
        raise ValueError("train/heldout sizes, epochs, rank, and checkpoint interval must be positive")
    if min(args.preflight_atol, args.preflight_kl_tolerance,
           args.preflight_length_tolerance) <= 0:
        raise ValueError("preflight tolerances must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(args.data)
    sender, receiver, sender_tok, receiver_tok = _load_models(args)
    framing = ChatFraming.build(receiver_tok, plain_text=args.plain_text)
    if args.stage == "preflight":
        args.run_identity = _run_identity(args, rows, sender, receiver, framing)
        _native_cache_preflight(rows, receiver, sender_tok, receiver_tok,
                                framing, args, args.run_identity)
        return
    train_rows, heldout_rows, eval_rows = split_rows(
        rows, args.train_size, args.heldout_size, args.eval_size)
    selected_rows = [*train_rows, *heldout_rows, *eval_rows]
    args.run_identity = _run_identity(args, selected_rows, sender, receiver, framing)
    mapper = HeteroFoldMapper(len(sender.layers), len(receiver.layers),
                              sender.kv_width, receiver.kv_width, args.rank).to(receiver.device)
    capture_rows = (eval_rows if args.stage == "evaluate" else train_rows
                    if args.stage == "recolor" else [*train_rows, *heldout_rows]
                    if args.stage == "calibrate" else [*train_rows, *heldout_rows, *eval_rows])
    capture_paths = _prepare_capture_cache(
        capture_rows, sender, receiver, sender_tok, receiver_tok, framing, mapper, args)
    checkpoint = args.output_dir / "heterofold-progress.pt"
    progress: dict[str, Any] = {"recolor_layers": [], "calibrated_layers": [], "reports": {}}
    if args.resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=receiver.device, weights_only=False)
        if saved["geometry"] != mapper.geometry:
            raise ValueError("resume checkpoint geometry differs from current run")
        if saved.get("identity") != args.run_identity:
            raise ValueError("resume checkpoint identity differs in data, models, protocol, or training settings")
        mapper.load_state_dict(saved["mapper"])
        progress = saved["progress"]
    end = len(receiver.layers) if args.layer_end is None else args.layer_end
    if not 0 <= args.layer_start < end <= len(receiver.layers):
        raise ValueError("invalid layer range")
    metadata = {"paper": "arXiv:2609.32259v2", "method": "HeteroFold",
                "direction": "Qwen3-4B -> Ministral-3-14B",
                "prompt_protocol": ("raw context cache; receiver-native chat front/back and "
                                    "separator+question processed natively; no gold answers"
                                    if not args.plain_text else
                                    "explicit plain-text deviation; separator+question processed natively; no gold answers"),
                "receiver_chat_framing": {"front": list(framing.front), "back": list(framing.back)},
                "arguments": {key: str(value) if isinstance(value, Path) else value
                              for key, value in vars(args).items() if key != "run_identity"},
                "identity": args.run_identity,
                "deviations": deviations(args),
                "known_system_deviations": [
                    "SDPA attention kernel; the paper latency benchmark uses FlashAttention-2",
                    "folded affine tensors stored in FP32 (~0.96 GB for this direction); paper reports BF16 (~0.5 GB)",
                    "qa-latency uses one diagnostic example pass, not paper batch size 2 with three repetitions",
                    "eval cohort is unscored calibration-style QA, not the paper's nine benchmark suites or Table 4"],
                "geometry": mapper.geometry}
    _atomic_json(metadata, args.output_dir / "run-metadata.json")
    if args.stage in {"recolor", "all"}:
        for layer in range(args.layer_start, end):
            if layer in progress["recolor_layers"]:
                continue
            report = _recolor_one_layer(mapper, layer, train_rows, receiver,
                                        capture_paths, args)
            progress["recolor_layers"].append(layer)
            progress["reports"][f"recolor_{layer}"] = report
            _atomic_torch_save({"geometry": mapper.geometry, "identity": args.run_identity,
                                "mapper": mapper.state_dict(),
                                "progress": progress, "metadata": metadata}, checkpoint)
    if args.stage in {"calibrate", "all"}:
        missing_recolor = set(range(len(receiver.layers))) - set(progress["recolor_layers"])
        if missing_recolor:
            raise RuntimeError(f"joint calibration requires every recolored layer; "
                               f"missing {sorted(missing_recolor)}")
        if "joint_calibration" not in progress["reports"]:
            report = _calibrate_joint(mapper, train_rows, heldout_rows,
                                      receiver, capture_paths, args)
            progress["calibrated_layers"] = list(range(len(receiver.layers)))
            progress["reports"]["joint_calibration"] = report
            _atomic_torch_save({"geometry": mapper.geometry, "identity": args.run_identity,
                                "mapper": mapper.state_dict(),
                                "progress": progress, "metadata": metadata}, checkpoint)
    if set(range(len(receiver.layers))).issubset(progress["calibrated_layers"]):
        folded = fold_mapper_state(mapper)
        folded["identity"] = args.run_identity
        folded["storage_dtype"] = "float32"
        _atomic_torch_save(folded, args.output_dir / "heterofold-folded.pt")
    if args.stage in {"evaluate", "all"} and eval_rows:
        missing = set(range(len(receiver.layers))) - set(progress["calibrated_layers"])
        if missing:
            raise RuntimeError(f"evaluation requires all calibrated layers; missing {sorted(missing)}")
        qa = _qa_and_latency(mapper, eval_rows, sender, receiver, sender_tok, receiver_tok,
                             framing, capture_paths, args)
        _atomic_json({"metadata": metadata, "examples": qa}, args.output_dir / "qa-latency.json")
    _atomic_json(progress, args.output_dir / "progress.json")


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        _run(args)
    except Exception as exc:
        failure = {"format": "heterofold-failure-v1", "stage": getattr(args, "stage", None),
                   "error_type": type(exc).__name__, "error": str(exc),
                   "traceback": traceback.format_exc(),
                   "identity": getattr(args, "run_identity", None),
                   "timestamp_unix": time.time()}
        try:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            _atomic_json(failure, args.output_dir / "failure.json")
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
