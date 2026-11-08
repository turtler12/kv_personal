"""Retrieval-weighted ridge (``map_method="rwridge"``): the plain ``ridge`` map with each training
sample (token position) weighted, per target layer and KV head, by how much the decode model B's
own LONG-RANGE attention reads that token.

Same features / targets / top-k layer sets / canonical k selection as ``ridge``
(:func:`kvt.mapper.fit_transfer_map`); only the least-squares objective changes:

  1. :func:`retrieval_attention_mass` runs B natively once per calibration doc, hooks every layer's
     post-``q_norm`` queries at a SUBSET of positions q (every ``query_every``-th, q >= ``min_gap``),
     re-applies B's RoPE to them and takes the RoPE'd keys from the cache. Softmax rows (causal,
     scale = head_dim**-0.5, computed in query blocks) give, per (layer, KV head, key t), the
     attention mass from queries q with t <= q - ``min_gap``, summed over the GQA group's query heads.
     Sinks (t < ``sinks``) get 0. Masses are summed over each capture-stride window [t, t+stride).
  2. :func:`temper_weights` normalises each (layer, head) row to mean 1, raises it to ``gamma``,
     clips to [clip_min, clip_max] and renormalises to mean 1.
  3. :func:`fit_rwridge_map` solves a weighted centered ridge per target layer, K/V kind AND target
     head (weights differ per head): weighted means, ``Xc^T W Xc + lambda I``. The output is the
     ordinary :class:`~kvt.mapper.TransferMapArtifact` of per-head :class:`~kvt.mapper.LinearHeadMap`
     (per-head x_mean), so inference is exactly the ridge path.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from .layer_selection import LayerPairScore, select_top_k_source_layers
from .mapper import (
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
    _all_finite_chunked,
    _build_float32_design,
)
from .ridge import RidgeMap, _check_design, _require_torch, _solve_spd


@dataclass(frozen=True, slots=True)
class RWRidgeConfig:
    gamma: float = 0.5          # temper exponent on the mean-1 attention mass
    clip_min: float = 0.1
    clip_max: float = 10.0
    min_gap: int = 1024         # only queries >= min_gap tokens after the key count ("long-range")
    query_every: int = 64       # sampled query positions: min_gap, min_gap + query_every, ...
    sinks: int = 4              # attention-sink keys t < sinks get weight 0
    query_block: int = 256      # sampled queries per softmax block (memory bound)

    def as_metadata(self) -> dict[str, str]:
        return {f"rw_{key}": str(value) for key, value in asdict(self).items()}


DEFAULT_RW_CONFIG = RWRidgeConfig()


# --------------------------------------------------------------------------- attention weights


def _attn_geometry(model: Any) -> tuple[Any, int, int, float]:
    cfg = model.config
    layers = model.model.layers
    n_q = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", None) or n_q)
    head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // n_q)
    scaling = float(getattr(layers[0].self_attn, "scaling", head_dim ** -0.5))
    if n_q % n_kv:
        raise ValueError(f"query heads {n_q} not a multiple of KV heads {n_kv}")
    return layers, n_q, n_kv, scaling


def retrieval_attention_mass(
    model: Any,
    token_batches: list[list[int]],
    *,
    stride: int,
    config: RWRidgeConfig = DEFAULT_RW_CONFIG,
) -> Any:
    """Raw long-range attention mass, float32 CPU ``[layers, kv_heads, samples]``.

    ``samples`` follows :func:`kvt.calibration.capture_content_cache` exactly (docs concatenated,
    positions ``0, stride, 2*stride, ...`` per doc); the sample at captured position t holds the sum
    of per-token masses over ``[t, t + stride)``.
    """

    torch = _require_torch()
    from .cache_adapter import to_legacy_cache
    from .decode import model_device
    from .modeling import QwenRotaryAdapter

    if stride < 1 or config.min_gap < 1 or config.query_every < 1 or config.query_block < 1:
        raise ValueError("stride, min_gap, query_every and query_block must be positive")
    layers, n_q, n_kv, scaling = _attn_geometry(model)
    group = n_q // n_kv
    rope = QwenRotaryAdapter(model)
    device = model_device(model)
    per_doc: list[Any] = []
    for tokens in token_batches:
        length = len(tokens)
        n_samples = -(-length // stride)
        qpos_list = list(range(config.min_gap, length, config.query_every))
        mass = torch.zeros((len(layers), n_kv, n_samples * stride), dtype=torch.float32)
        if not qpos_list:  # doc too short for any long-range query -> all zero
            per_doc.append(mass.view(len(layers), n_kv, n_samples, stride).sum(-1))
            continue
        captured: dict[int, Any] = {}

        def make_hook(index: int) -> Any:
            def hook(_module: Any, _inputs: Any, output: Any) -> None:
                # q_norm output: [batch, seq, q_heads, head_dim] (post-norm, pre-RoPE)
                idx = torch.as_tensor(qpos_list, device=output.device)
                captured[index] = output[:, idx].detach().float()
            return hook

        handles = [layer.self_attn.q_norm.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
        try:
            input_ids = torch.tensor([tokens], device=device, dtype=torch.long)
            with torch.inference_mode():
                output = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
            legacy = to_legacy_cache(output.past_key_values)
        finally:
            for handle in handles:
                handle.remove()
        with torch.inference_mode():
            for layer_index, (key, _value) in enumerate(legacy):
                keys = key[0].float()                                    # [kv, T, d] RoPE'd (cache)
                dev = keys.device
                qpos = torch.as_tensor(qpos_list, device=dev, dtype=torch.long)
                query = captured.pop(layer_index).to(dev).permute(0, 2, 1, 3)  # [1, q_heads, nQ, d]
                query = rope.apply_keys(query, qpos)[0]                  # RoPE at the query positions
                arange = torch.arange(length, device=dev)
                layer_mass = torch.zeros((n_kv, length), dtype=torch.float32, device=dev)
                for start in range(0, len(qpos_list), config.query_block):
                    qb = qpos[start:start + config.query_block]          # [B]
                    span = int(qb[-1].item()) + 1                        # keys 0..max q of the block
                    keys_span = arange[:span]
                    causal = keys_span[None, :] > qb[:, None]            # [B, span] future keys
                    eligible = keys_span[None, :] <= (qb[:, None] - config.min_gap)
                    for head in range(n_kv):
                        qh = query[head * group:(head + 1) * group, start:start + config.query_block]
                        scores = torch.matmul(qh, keys[head, :span].transpose(0, 1)) * scaling  # [g, B, span]
                        scores.masked_fill_(causal[None], float("-inf"))
                        probs = torch.softmax(scores, dim=-1)
                        probs.masked_fill_(~eligible[None], 0.0)
                        layer_mass[head, :span] += probs.sum(dim=(0, 1))
                        del scores, probs
                mass[layer_index, :, :length] = layer_mass.cpu()
        mass[:, :, :config.sinks] = 0.0
        per_doc.append(mass.view(len(layers), n_kv, n_samples, stride).sum(-1))
        del input_ids, output, legacy, captured
    return torch.cat(per_doc, dim=-1)


def temper_weights(raw: Any, config: RWRidgeConfig = DEFAULT_RW_CONFIG) -> Any:
    """Mean-1 per (layer, head) row -> ``**gamma`` -> clip -> mean-1 again (float32).

    A row with no mass at all (e.g. docs shorter than ``min_gap``) falls back to uniform weights.
    """

    torch = _require_torch()
    w = raw.to(torch.float32)
    if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
        raise ValueError("raw attention mass must be finite and non-negative")
    mean = w.mean(dim=-1, keepdim=True)
    empty = mean <= 0
    w = torch.where(empty, torch.ones_like(w), w / torch.where(empty, torch.ones_like(mean), mean))
    w = w.pow(config.gamma).clamp(config.clip_min, config.clip_max)
    return w / w.mean(dim=-1, keepdim=True)


def retrieval_sample_weights(
    model: Any, token_batches: list[list[int]], *, stride: int, config: RWRidgeConfig = DEFAULT_RW_CONFIG
) -> Any:
    """Final per-(layer, KV head, sample) weights for :func:`fit_rwridge_map` (float32 CPU)."""

    return temper_weights(retrieval_attention_mass(model, token_batches, stride=stride, config=config), config)


# --------------------------------------------------------------------------- weighted ridge


def fit_weighted_centered_ridge(
    x: Any,
    y: Any,
    weights: Any,
    *,
    regularization: object = 0.0,
    solve_dtype: str | None = None,
    standardize: bool = False,
) -> RidgeMap:
    """Weighted centered ridge: ``x_mean = sum w x / sum w`` (same for y), then
    ``coef = (Xc^T W Xc + lambda I)^-1 Xc^T W Yc``.

    ``x``: ``[..., samples, features]``, ``y``: ``[..., samples, outputs]``, ``weights``:
    ``[..., samples]`` (non-negative, positive sum). Same dtype policy and primal/dual switch as
    :func:`kvt.ridge.fit_centered_ridge`; with all weights equal it reproduces that solver.
    """

    torch = _require_torch()
    _check_design(x, y)
    if not isinstance(regularization, int | float) or not math.isfinite(regularization):
        raise ValueError("regularization must be a finite float")
    if regularization < 0:
        raise ValueError("regularization must be non-negative")
    regularization = float(regularization)
    if tuple(weights.shape) != tuple(x.shape[:-1]):
        raise ValueError(f"weights shape {tuple(weights.shape)} must equal x.shape[:-1] {tuple(x.shape[:-1])}")

    common_dtype = torch.promote_types(x.dtype, y.dtype)
    if common_dtype in {torch.float16, torch.bfloat16}:
        common_dtype = torch.float32
    if solve_dtype is not None:
        solve_dtypes = {"float32": torch.float32, "float64": torch.float64}
        if solve_dtype not in solve_dtypes:
            raise ValueError("solve_dtype must be 'float32' or 'float64'")
        common_dtype = solve_dtypes[solve_dtype]
    w = weights.to(dtype=common_dtype, device=x.device)
    if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
        raise ValueError("weights must be finite and non-negative")
    w_sum = w.sum(dim=-1, keepdim=True)  # [..., 1]
    if bool((w_sum <= 0).any()):
        raise ValueError("weights must have a positive sum")
    x_work = x.to(dtype=common_dtype)
    y_work = y.to(dtype=common_dtype, device=x.device)
    x_mean = (w.unsqueeze(-2) @ x_work).squeeze(-2) / w_sum
    y_mean = (w.unsqueeze(-2) @ y_work).squeeze(-2) / w_sum
    sqrt_w = w.sqrt().unsqueeze(-1)
    x_scaled = x_work - x_mean.unsqueeze(-2)  # new tensor: safe to modify in place
    x_scaled.mul_(sqrt_w)
    y_scaled = (y_work - y_mean.unsqueeze(-2)).mul_(sqrt_w)
    del x_work, y_work

    x_scale = y_scale = None
    if standardize:  # weighted RMS of the centered data (== unweighted RMS when w is uniform)
        epsilon = torch.finfo(common_dtype).eps
        x_scale = (x_scaled.square().sum(dim=-2) / w_sum).sqrt()
        y_scale = (y_scaled.square().sum(dim=-2) / w_sum).sqrt()
        x_scale = torch.where(x_scale > epsilon, x_scale, torch.ones_like(x_scale))
        y_scale = torch.where(y_scale > epsilon, y_scale, torch.ones_like(y_scale))
        x_scaled.div_(x_scale.unsqueeze(-2))
        y_scaled.div_(y_scale.unsqueeze(-2))

    sample_count = int(x.shape[-2])
    feature_count = int(x.shape[-1])

    def _solve(xs: Any, ys: Any) -> Any:
        xt = xs.transpose(-2, -1)
        if regularization > 0 and sample_count < feature_count:  # dual form (as fit_centered_ridge)
            eye = torch.eye(sample_count, dtype=xs.dtype, device=xs.device)
            return xt @ _solve_spd(xs @ xt + regularization * eye, ys)
        eye = torch.eye(feature_count, dtype=xs.dtype, device=xs.device)
        return _solve_spd(xt @ xs + regularization * eye, xt @ ys)

    coef = _solve(x_scaled, y_scaled)
    if not bool(torch.isfinite(coef).all()):
        # Weighting (0.1-10) worsens conditioning; a float32 solve can break down on near-singular systems
        # (seen on GPU with few samples per feature). Re-solve in float64 and fail loudly if still non-finite.
        coef = _solve(x_scaled.to(torch.float64), y_scaled.to(torch.float64)).to(common_dtype)
        if not bool(torch.isfinite(coef).all()):
            raise FloatingPointError("weighted ridge solve is non-finite even in float64")
    if standardize:
        assert x_scale is not None and y_scale is not None
        coef = coef * y_scale.unsqueeze(-2) / x_scale.unsqueeze(-1)
    return RidgeMap(x_mean=x_mean.detach().clone(), y_mean=y_mean.detach().clone(),
                    coef=coef.detach().clone(), regularization=regularization)


def _fit_kind_weighted(
    source: Any,
    target_layer_cache: Any,
    selected_layers: tuple[int, ...],
    head_weights: Any,
    *,
    target_layer: int,
    kind: str,
    ridge_lambda: float,
    solve_dtype: str,
    standardize: bool,
) -> tuple[LinearHeadMap, ...]:
    """Like :func:`kvt.mapper._fit_kind` (same design/response layout) but one weighted solve per
    target head, with that head's sample weights ``head_weights[head]``."""

    torch = _require_torch()
    design = _build_float32_design(source, selected_layers)
    target_heads = int(target_layer_cache.shape[1])
    target_dim = int(target_layer_cache.shape[3])
    response = target_layer_cache.permute(0, 2, 1, 3).reshape(design.shape[0], target_heads * target_dim)
    response = response.to(dtype=torch.float32)
    if tuple(head_weights.shape) != (target_heads, design.shape[0]):
        raise ValueError(f"head weights {tuple(head_weights.shape)} != (heads, samples) "
                         f"{(target_heads, int(design.shape[0]))}")
    result: list[LinearHeadMap] = []
    for head in range(target_heads):
        cols = slice(head * target_dim, (head + 1) * target_dim)
        fitted = fit_weighted_centered_ridge(
            design, response[:, cols], head_weights[head].to(design.device),
            regularization=ridge_lambda, solve_dtype=solve_dtype, standardize=standardize,
        )
        result.append(LinearHeadMap(
            weights=fitted.coef.detach().cpu().contiguous(),
            x_mean=fitted.x_mean.detach().cpu().contiguous(),
            y_mean=fitted.y_mean.detach().cpu().contiguous(),
            source_layers=selected_layers, target_layer=target_layer, target_head=head,
            kind=kind,  # type: ignore[arg-type]
            ridge_lambda=ridge_lambda,
        ))
        del fitted
    return tuple(result)


def fit_rwridge_map(
    source_keys: Any,
    source_values: Any,
    target_keys: Any,
    target_values: Any,
    sample_weights: Any,
    *,
    layer_scores: list[LayerPairScore] | tuple[LayerPairScore, ...],
    k: int,
    ridge_lambda: float,
    solve_dtype: str = "float32",
    standardize: bool = False,
    source_model_id: str,
    source_revision: str,
    target_model_id: str,
    target_revision: str,
    config: RWRidgeConfig = DEFAULT_RW_CONFIG,
) -> TransferMapArtifact:
    """Weighted counterpart of :func:`kvt.mapper.fit_transfer_map`.

    ``sample_weights``: ``[target_layers, target_kv_heads, samples]`` (from
    :func:`retrieval_sample_weights`); samples are ``batch * sequence`` in the cache's order.
    """

    for name, tensor in (("source_keys", source_keys), ("source_values", source_values),
                         ("target_keys", target_keys), ("target_values", target_values)):
        if tensor.ndim != 5:
            raise ValueError(f"{name} must be [layers, batch, heads, sequence, dim]")
        if not _all_finite_chunked(tensor):
            raise ValueError(f"{name} contains non-finite values")
    if source_keys.shape != source_values.shape or target_keys.shape != target_values.shape:
        raise ValueError("key and value cache shapes differ")
    if source_keys.shape[1:4] != target_keys.shape[1:4]:
        raise ValueError("source and target batch, head, and token axes must match")
    if k <= 0 or k > source_keys.shape[0]:
        raise ValueError("k must be between one and the source layer count")
    n_target, _batch, target_heads, _seq, target_dim = (int(v) for v in target_keys.shape)
    samples = int(target_keys.shape[1] * target_keys.shape[3])
    if tuple(sample_weights.shape) != (n_target, target_heads, samples):
        raise ValueError(f"sample_weights {tuple(sample_weights.shape)} != "
                         f"(target_layers, kv_heads, samples) {(n_target, target_heads, samples)}")

    layer_maps: list[TargetLayerMap] = []
    for target_layer in range(n_target):
        selected = select_top_k_source_layers(layer_scores, target_layer=target_layer, k=k)
        kw = dict(target_layer=target_layer, ridge_lambda=ridge_lambda, solve_dtype=solve_dtype,
                  standardize=standardize)
        key_maps = _fit_kind_weighted(source_keys, target_keys[target_layer], selected,
                                      sample_weights[target_layer], kind="key", **kw)
        value_maps = _fit_kind_weighted(source_values, target_values[target_layer], selected,
                                        sample_weights[target_layer], kind="value", **kw)
        if len(key_maps) != target_heads or key_maps[0].weights.shape[-1] != target_dim:
            raise RuntimeError("fitted mapper geometry does not match target cache")
        layer_maps.append(TargetLayerMap(target_layer=target_layer, source_layers=selected,
                                         key_maps=key_maps, value_maps=value_maps))
    return TransferMapArtifact(
        source_model_id=source_model_id, source_revision=source_revision,
        target_model_id=target_model_id, target_revision=target_revision,
        layer_maps=tuple(layer_maps),
        source_kv_heads=int(source_keys.shape[2]), head_dim=int(source_keys.shape[4]),
        metadata={
            "k": str(k), "ridge_lambda": str(ridge_lambda), "solve_dtype": solve_dtype,
            "standardize": str(standardize).lower(), "fit": "rwridge", **config.as_metadata(),
        },
    )
