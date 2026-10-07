"""Frozen text decoders and tokenwise, cross-head cache translators.

Keys are captured at k_proj (before Qwen key normalization and before RoPE).
Only model-native normalization and positional transforms build a serving cache.
"""
from __future__ import annotations

import gc
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache

from alignment_lab import (
    LabAlignment,
    SparseTokenAlignment,
    apply_lab_alignment,
    select_alignment_range as select_sparse_range,
    select_alignment_rows as select_sparse_rows,
)


def depth_neighbors(source_layers: int, target_layers: int, offsets=(-4, 0, 4)):
    if source_layers < 1 or target_layers < 1:
        raise ValueError('models need at least one layer')
    return [[min(source_layers - 1, max(0, round(j * (source_layers - 1)
             / max(1, target_layers - 1)) + offset)) for offset in offsets]
            for j in range(target_layers)]


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class FrozenLM:
    """Expose a causal text decoder without computing all prefix vocabulary logits."""

    def __init__(self, model):
        self.wrapper = model.eval()
        self.wrapper.requires_grad_(False)
        self.decoder = (model.model.language_model
                        if hasattr(model.model, 'language_model') else model.model)
        self.head = model.lm_head
        self.config = self.decoder.config
        self.device = next(self.decoder.parameters()).device
        self.dtype = next(self.decoder.parameters()).dtype
        self.layers = self.decoder.layers
        self.heads = int(self.config.num_key_value_heads)
        self.head_dim = int(getattr(self.config, 'head_dim', None)
                            or self.config.hidden_size // self.config.num_attention_heads)
        self.width = self.heads * self.head_dim
        self.forward_lengths: list[int] = []

    def forward(self, ids, cache=None, *, logits_last: int | None = 1):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        if ids.ndim == 1:
            ids = ids[None]
        self.forward_lengths.append(int(ids.shape[-1]))
        length = 0 if cache is None else int(cache.get_seq_length())
        positions = torch.arange(length, length + ids.shape[-1], device=self.device)
        output = self.decoder(input_ids=ids, past_key_values=cache,
                              use_cache=True, cache_position=positions,
                              position_ids=positions[None])
        hidden = output.last_hidden_state
        if logits_last is not None:
            hidden = hidden[:, -logits_last:]
        return self.head(hidden), output.past_key_values

    @torch.no_grad()
    def capture(self, ids):
        """Return projected K/V without discarding key magnitudes through RMSNorm."""
        values: dict[str, list[Any]] = {kind: [None] * len(self.layers) for kind in ('k', 'v')}
        handles = []
        for index, layer in enumerate(self.layers):
            for kind in ('k', 'v'):
                def save(_module, _args, output, i=index, c=kind):
                    values[c][i] = output[0].detach()
                handles.append(getattr(layer.self_attn, f'{kind}_proj').register_forward_hook(save))
        try:
            ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)[None]
            self.forward_lengths.append(int(ids.shape[-1]))
            self.decoder(input_ids=ids, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        if any(value is None for side in values.values() for value in side):
            raise RuntimeError('projection capture missed a decoder layer')
        return values

    def cache(self, raw):
        """Build differentiable native-format cache, with the receiver's own RoPE."""
        length = raw['k'][0].shape[0]
        if len(raw['k']) != len(self.layers) or len(raw['v']) != len(self.layers):
            raise ValueError('cache layer count mismatch')
        positions = torch.arange(length, device=self.device)[None]
        dummy = torch.zeros(1, length, 1, dtype=self.dtype, device=self.device)
        cos, sin = self.decoder.rotary_emb(dummy, positions)
        result = DynamicCache(config=self.config)
        for index, layer in enumerate(self.layers):
            k = raw['k'][index].to(device=self.device, dtype=self.dtype)
            v = raw['v'][index].to(device=self.device, dtype=self.dtype)
            if k.shape != (length, self.width) or v.shape != k.shape:
                raise ValueError('cache token or channel geometry mismatch')
            k = k.reshape(1, length, self.heads, self.head_dim)
            norm = getattr(layer.self_attn, 'k_norm', None)
            if norm is not None:
                k = norm(k)
            k = k.transpose(1, 2)
            k = k * cos[:, None] + rotate_half(k) * sin[:, None]
            v = v.reshape(1, length, self.heads, self.head_dim).transpose(1, 2)
            result.update(k, v, index)
        return result

    def token_loss_logits(self, prefix_raw, suffix_ids, answer_ids):
        if not suffix_ids or not answer_ids:
            raise ValueError('suffix and supervised answer must not be empty')
        # The final suffix token predicts answer[0], then teacher-force the rest.
        ids = suffix_ids + answer_ids[:-1]
        logits, _ = self.forward(ids, self.cache(prefix_raw), logits_last=len(answer_ids))
        return logits[0].float()

    @torch.no_grad()
    def first_token(self, prefix_raw, suffix_ids):
        """Own and release the temporary serving cache for a timed first token."""
        cache = self.cache(prefix_raw) if prefix_raw is not None else None
        logits, cache = self.forward(suffix_ids, cache)
        token = int(logits[0, -1].argmax())
        del logits, cache
        # Cyclic Python references must not retain multi-GB cache tensors across
        # repetitions. This cleanup is inside the measured serving operation.
        gc.collect()
        return token

    @torch.no_grad()
    def decode(self, prefix_raw, suffix_ids, *, eos_ids, max_new_tokens=64):
        cache = self.cache(prefix_raw) if prefix_raw is not None else None
        logits, cache = self.forward(suffix_ids, cache)
        first = logits[0, -1].float()
        tokens = []
        ended = False
        for _ in range(max_new_tokens):
            token = int(logits[0, -1].argmax())
            tokens.append(token)
            if token in eos_ids:
                ended = True
                break
            logits, cache = self.forward([token], cache)
        del logits, cache
        gc.collect()
        return tokens, ended, first


def raw_to(raw, device, dtype=None):
    return {kind: [x.to(device=device, dtype=dtype or x.dtype) for x in tensors]
            for kind, tensors in raw.items()}


def raw_slice(raw, start=0, stop=None):
    return {kind: [x[start:stop] for x in tensors] for kind, tensors in raw.items()}


def raw_join(left, right):
    return {kind: [torch.cat((a.to(b.device, b.dtype), b), dim=0)
                   for a, b in zip(left[kind], right[kind], strict=True)]
            for kind in ('k', 'v')}


class ResidualMap(nn.Module):
    """Standardized ridge map with an optional zero-initialized SiLU correction."""

    def __init__(self, in_width, out_width, rank=64):
        super().__init__()
        self.register_buffer('x_mean', torch.zeros(in_width))
        self.register_buffer('x_scale', torch.ones(in_width))
        self.register_buffer('y_mean', torch.zeros(out_width))
        self.register_buffer('y_scale', torch.ones(out_width))
        self.linear = nn.Linear(in_width, out_width)
        self.down = nn.Linear(in_width, rank, bias=False)
        self.up = nn.Linear(rank, out_width, bias=False)
        nn.init.zeros_(self.up.weight)
        self.nonlinear = True

    def forward(self, x):
        x = (x.float() - self.x_mean) / self.x_scale
        y = self.linear(x)
        if self.nonlinear:
            y = y + self.up(F.silu(self.down(x)))
        return y * self.y_scale + self.y_mean

    @torch.no_grad()
    def fit(self, x, y, regularization=0.01):
        if regularization <= 0 or len(x) != len(y) or not len(x):
            raise ValueError('ridge needs matched nonempty data and positive regularization')
        x, y = x.double(), y.double()
        xm, ym = x.mean(0), y.mean(0)
        xs = x.std(0, unbiased=False).clamp_min(1e-3)
        ys = y.std(0, unbiased=False).clamp_min(1e-3)
        x, y = (x - xm) / xs, (y - ym) / ys
        gram = x.T @ x / len(x)
        gram.diagonal().add_(regularization)
        coefficient = torch.linalg.solve(gram, x.T @ y / len(x))
        if not torch.isfinite(coefficient).all():
            raise FloatingPointError('nonfinite ridge coefficient')
        for name, value in [('x_mean', xm), ('x_scale', xs), ('y_mean', ym), ('y_scale', ys)]:
            getattr(self, name).copy_(value)
        self.linear.weight.copy_(coefficient.T)
        self.linear.bias.zero_()
        self.up.weight.zero_()
        pred = x @ coefficient
        return {'standardized_mse': float((pred - y).square().mean()),
                'coefficient_norm': float(coefficient.norm()), 'rows': len(x)}


class CacheMapper(nn.Module):
    def __init__(self, source_layers, target_layers, source_width, target_width,
                 rank=64, offsets=(-4, 0, 4)):
        super().__init__()
        self.neighbors = depth_neighbors(source_layers, target_layers, offsets)
        self.maps = nn.ModuleDict({kind: nn.ModuleList([
            ResidualMap(len(offsets) * source_width, target_width, rank)
            for _ in range(target_layers)]) for kind in ('k', 'v')})
        self.geometry = dict(source_layers=source_layers, target_layers=target_layers,
                             source_width=source_width, target_width=target_width,
                             rank=rank, offsets=list(offsets))

    def features(self, raw, kind, layer, alignment):
        device = next(self.parameters()).device
        return torch.cat([apply_token_alignment(raw[kind][i], alignment).to(device)
                          for i in self.neighbors[layer]], dim=-1)

    def translate(self, raw, alignment, *, chunk_size=2048, output_device=None):
        if chunk_size < 1:
            raise ValueError('chunk_size must be positive')
        length = alignment_target_tokens(alignment)
        pieces = {kind: [[] for _ in self.maps[kind]] for kind in ('k', 'v')}
        raw_device = raw['k'][0].device
        for start in range(0, length, chunk_size):
            selected = select_token_alignment_range(
                alignment, start, min(start + chunk_size, length), device=raw_device
            )
            for kind in pieces:
                for layer, mapping in enumerate(self.maps[kind]):
                    # Recompute the small mapper on backward instead of retaining
                    # three-layer float32 feature matrices for every long token.
                    def apply(k=kind, l=layer, ix=selected, m=mapping):
                        return m(self.features(raw, k, l, ix))
                    if torch.is_grad_enabled():
                        y = checkpoint(apply, use_reentrant=False)
                    else:
                        y = apply()
                    pieces[kind][layer].append(
                        y.to(device=output_device or y.device, dtype=torch.bfloat16)
                    )
        return {kind: [torch.cat(layer_pieces) for layer_pieces in pieces[kind]]
                for kind in ('k', 'v')}

    def training_policy(self, mode):
        if mode not in {'affine', 'residual', 'joint'}:
            raise ValueError('unknown mapper training mode')
        for side in self.maps.values():
            for mapping in side:
                mapping.nonlinear = mode != 'affine'
                mapping.linear.requires_grad_(mode in {'affine', 'joint'})
                mapping.down.requires_grad_(mode in {'residual', 'joint'})
                mapping.up.requires_grad_(mode in {'residual', 'joint'})

    @torch.no_grad()
    def fit_captures(self, captures, *, regularization=0.01, callback=None):
        device = next(self.parameters()).device
        results = []
        for kind in ('k', 'v'):
            for layer, mapping in enumerate(self.maps[kind]):
                x = torch.cat([torch.cat([c['source'][kind][i]
                              for i in self.neighbors[layer]], dim=-1) for c in captures]).to(device)
                y = torch.cat([c['target'][kind][layer] for c in captures]).to(device)
                row = dict(kind=kind, layer=layer, **mapping.fit(x, y, regularization))
                results.append(row)
                if callback:
                    callback(row)
        return results


def alignment_target_tokens(alignment):
    if isinstance(alignment, LabAlignment):
        return alignment.sparse.target_tokens
    if isinstance(alignment, SparseTokenAlignment):
        return alignment.target_tokens
    return len(alignment)


def select_token_alignment_rows(alignment, rows, *, device=None):
    """Select target rows under either frozen alignment policy."""

    if isinstance(alignment, (LabAlignment, SparseTokenAlignment)):
        selected = select_sparse_rows(alignment, rows)
        return selected.to(device) if device is not None else selected
    source_rows = [alignment[row] for row in rows]
    return torch.as_tensor(source_rows, dtype=torch.long, device=device)


def select_token_alignment_range(alignment, start, stop, *, device=None):
    """Select a bounded contiguous target range without a dense token matrix."""

    if isinstance(alignment, (LabAlignment, SparseTokenAlignment)):
        selected = select_sparse_range(alignment, start, stop)
        return selected.to(device) if device is not None else selected
    return torch.as_tensor(alignment[start:stop], dtype=torch.long, device=device)


def apply_token_alignment(features, alignment):
    """Apply the selected policy to ``[source_seq, feature]`` rows."""

    if isinstance(alignment, (LabAlignment, SparseTokenAlignment)):
        return apply_lab_alignment(features, alignment)
    indices = torch.as_tensor(alignment, dtype=torch.long, device=features.device)
    return features.index_select(0, indices)


def supervised_objective(student, teacher, answer_ids, *, kl_weight=1., ce_weight=.5):
    labels = torch.tensor(answer_ids, dtype=torch.long, device=student.device)
    ce = F.cross_entropy(student.float(), labels)
    target_prob = teacher.detach().float().softmax(-1)
    kl = F.kl_div(student.float().log_softmax(-1), target_prob, reduction='batchmean')
    return ce_weight * ce + kl_weight * kl, {'ce': float(ce.detach()), 'kl': float(kl.detach())}
