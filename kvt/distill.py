"""``ridge_distill`` -- KV-Lingo-style self-distillation of the ridge map (Stage 2).

KV-Lingo ("linear translators trained with self-distillation") is a two-stage method:

* **Stage 1 (init)** is the closed-form linear reconstruction map == our existing ridge map.
  It is NOT re-implemented here: ``learn.py`` fits it with :func:`kvt.mapper.fit_transfer_map`
  (the identical "ridge" path) and passes the selected-k artifact in as ``base``.
* **Stage 2 (this module)** trains the FULL per-layer linear map weights, initialised from the
  ridge ``coef``, by minimising the forward KL between the decode (target) model's next-token
  logits from its OWN cache (teacher) and from the TRANSLATED cache (student), averaged over a
  continuation window (paper Eq. 3.3). AdamW, cosine schedule with warmup, no weight decay,
  grad-clip 1.0 (paper App. E; step budget reduced from 5000 -> 1500 by default for our shorter,
  smaller FineWeb calibration -- see :class:`DistillConfig`).

This mirrors :func:`kvt.attn_calib.calibrate_artifact`'s shape (disjoint-doc draw, capture, held-out
checkpoint selection, write-back into ``LinearHeadMap`` weights). The key difference: the logit-KL
loss is GLOBAL (the whole translated cache feeds one target forward), so every layer's map trains
JOINTLY rather than layer-by-layer. Output is a plain :class:`kvt.mapper.TransferMapArtifact`, so the
store / k-selection / arms / eval / timing consume it unchanged.
"""

from __future__ import annotations

import contextlib
import functools
import math
from dataclasses import dataclass, field, replace
from typing import Any

from .early_stop import PatienceTracker
from .mapper import (
    CacheLayer,
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
    _concat_source_features,
)


@dataclass(frozen=True, slots=True)
class DistillConfig:
    """Hyperparameters for ``ridge_distill`` Stage-2 self-distillation (paper App. E defaults,
    with a reduced step budget for our 1024-token FineWeb calibration vs the paper's up-to-16k)."""

    # Stage-1 (ridge base) knobs:
    nu: int = 2                       # relative-depth band: # source layers per target layer
    center_ridge: bool = False        # False = paper no-bias uncentered map; True = centered (current ridge)
    # Adapter size: distill_rank > 0 trains only a LOW-RANK residual W = W0 + A[in,r] @ B[r,out] on
    # the frozen ridge weights W0 (B init 0 -> starts exactly at the base), folded into the final map
    # at save time. r=0 trains the full weight matrix (~150M params -> overfits tiny data). A small
    # rank regularises the ~150M-param full map down to r*(in+out) params/layer so it generalises
    # from a modest number of docs (the reason the full-weight distill never beat its ridge base).
    distill_rank: int = 16
    distill_init_std: float = 0.02
    # LoRA-style scaling of the low-rank residual: W = W0 + (alpha / r) * A @ B (None = no scaling, the historical
    # behaviour). With alpha = r_ref the residual's effective step size stays that of rank r_ref as the rank grows.
    distill_alpha: float | None = None
    # Stage-2 (self-distillation) knobs. Scaled to MATCH the repo's frugal ridge/heterofold regime
    # (heterofold calibrates on 50 train + 25 held-out FineWeb docs, tail 64) -- NOT the paper's
    # 2000-doc / 5000-step chat-SFT regime. The loss, schedule, and no-bias map stay paper-faithful;
    # only the data/step budget is cut for a fast, fair same-scale comparison. Scale up via config.
    steps: int = 400                  # AdamW steps (paper App. E uses 5000 on a huge streamed set)
    lr: float = 3e-4                  # the paper's one tuned knob (per-pair sweep NOT implemented)
    weight_decay: float = 0.0         # paper: none
    warmup_frac: float = 0.05         # cosine schedule, 5% warmup
    # "cosine" (paper default: warmup, then cosine decay to 0 at `steps`) | "constant" (warmup, then constant lr: the
    # schedule no longer depends on the planned step count -- for trajectory / early-stopping studies).
    # stopping="early_stop" REQUIRES "constant" (refused otherwise): a cosine schedule would decay towards a planned
    # step count the run may never reach.
    lr_schedule: str = "cosine"
    # Stopping rule (kvt/early_stop.py). "fixed_best" = train all `steps`, keep the best held-out checkpoint (historical,
    # bit-for-bit unchanged). "early_stop" = the same held-out KL checks (step 0 and every eval_every steps), but stop
    # after es_patience consecutive checks without a new best (kl < best * (1 - es_min_delta)); `steps` is the cap.
    stopping: str = "fixed_best"
    es_patience: int = 3
    es_min_delta: float = 0.0
    grad_clip: float = 1.0
    eff_batch: int = 8                # docs per optimizer step (gradient accumulation), paper App. E
    distill_docs: int = 200           # FineWeb docs for Stage 2 (disjoint from the base's fit docs)
    heldout_docs: int = 25            # held-out docs for checkpoint selection
    distill_seq_len: int = 1024       # FineWeb doc length for Stage 2 (= the default fineweb-1k length)
    distill_draw_len: int = 0         # >distill_seq_len: pick docs reaching this length, truncate (same docs)
    continuation_len: int = 128       # supervised continuation span per doc
    # Teacher support for the KL. None (default) = exact full-vocab forward KL (paper Eq. 3.3),
    # teacher computed on the fly (memory-light, no logit storage). An int K uses a precomputed
    # top-K teacher instead: cheaper, but a BIASED approximation of the full KL -- the teacher is
    # renormalised over its top-K support (q = p/Z), so both the loss value and its gradient use q
    # on the top-K and drop the teacher's off-support mass. Off by default; use only for smoke runs.
    teacher_topk: int | None = None
    eval_every: int = 50              # steps between held-out KL evaluations / checkpoints
    train_means: bool = False         # also train the centering means (default: freeze them)
    max_train_docs: int | None = None # cap train docs (smoke); None = all distill_docs
    # ---- training objective (new methods; defaults = paper KVLingo: final-logit KL only) ----
    # The adapters, base map, docs, steps and two-pass setup are unchanged; only WHAT is matched changes.
    # Every per-layer term compares the student pass (target on the continuation over the MAPPED prefix
    # cache) with the teacher pass (target on the full doc, native cache) at the continuation positions:
    #   loss_attn_out : relative MSE of each layer's attention output (o_proj output = what attention adds
    #                   to the residual stream)
    #   loss_attn_map : KL(teacher || student) of each layer's attention distribution (needs eager attention)
    #   loss_hidden   : relative MSE of each decoder layer's output hidden state (residual stream)
    # loss_every = N applies the per-layer terms to every N-th layer (always including the last layer).
    loss_kl: float = 1.0
    loss_attn_out: float = 0.0
    loss_attn_map: float = 0.0
    loss_hidden: float = 0.0
    loss_every: int = 1
    # Re-impose the decode model's key RMS-norm invariant on mapped keys BEFORE its RoPE, in training and inference
    # (kvt.arm.renorm_keys; KVLingo/HeteroFold map keys before k_norm, ours after -- this restores B's invariant).
    key_renorm: bool = False
    # Distill docs vs the base fit's docs (kvt.calibration.disjoint_docs): "exclude" (historical: disjoint by
    # identity) | "allow" (the first docs of the stream in key order, base docs included; 1013 sweep).
    doc_overlap: str = "exclude"
    # "corpus" | "traces" (task stage 2 on B's thinking traces: kvt/reason_distill.py distill_traces; KL over the first
    # trace_tokens trace tokens, early stopping by the val-item trace KL)
    data: str = "corpus"
    trace_tokens: int = 0
    # Stage-1 source-layer OVERRIDE (the 1016 warped-window arm): an explicit per-target-layer source-layer
    # assignment replacing the relative-depth band. Either an inline mapping {target_layer: [source layers]}
    # (JSON string keys fine, as a plain dict or a JSON string) or a path to a JSON file holding one. Each
    # target layer uses its FIRST nu listed layers (same capacity as the band). None (default) = the paper's
    # relative-depth band. The env var KVT_LAYER_OVERRIDE (a JSON path) is a fallback applied when this field
    # is None. The override flows into TargetLayerMap.source_layers, which the distill stage and every
    # artifact consumer (_concat_source_features, save/load) already carry through per layer.
    layer_override: Any = None
    # ---- 1016 manifold arms (all default-off; every one is a single knob on the recipe above) ----
    # ON-POLICY ROLLOUT DISTILLATION: per training doc, with probability onpolicy_frac, the continuation
    # tokens are NOT the gold doc tokens but sampled BY THE STUDENT (target model + mapped cache + current
    # adapter) under no_grad, seeded with the gold first continuation token; the teacher logits are then
    # computed on those SAME sampled tokens over B's native cache of the doc prefix, and the loss is the
    # usual full-vocab forward KL over the sampled rows. Held-out checkpointing stays pure teacher-forced
    # KL (pure_kl path), so early stopping is comparable across arms. Sampling params match the eval decode.
    onpolicy_frac: float = 0.0
    onpolicy_temperature: float = 0.6
    onpolicy_top_p: float = 0.95
    onpolicy_top_k: int = 20
    # MOMENT (manifold) PENALTY: loss += moment_weight * sum over target layers and kinds of
    #   ||mu_mapped - mu_native||^2 / d  +  ||diagvar_mapped - diagvar_native||^2 / d
    # over the mapped prefix positions of the current doc; the native per-layer mu/var come from B's native
    # cache of the same prefix (one no-grad prefill with use_cache=True, memoised per doc like the teacher).
    moment_weight: float = 0.0
    # Stage-1 base: "ridge" (relative-depth ridge, historical) | "recolor" (HeteroFold Recolor
    # moment-matching base over the fixed 3-layer alignment neighbourhood; kvt/moment_match.py solve).
    base_fit: str = "ridge"
    # Optimizer for the stage-2 adapter params: "adamw" (historical) | "muon" (Newton-Schulz
    # orthogonalised momentum for the 2-D A/B factors; Adam fallback for any 1-D params).
    optimizer: str = "adamw"
    # ---- 1017 anchor-aware distillation (train/deploy match for the anchor-tail recompute arm) ----
    # anchor_tokens m > 0 reproduces the DEPLOYED configuration (eval --native-window m) inside the
    # objective: per training doc of length S (prefix P = S - continuation_len), the source prefills ONLY
    # [0, P - m); the trainable map bridges those positions; the student (decode model B) then runs the
    # last m prefix tokens + the continuation in ONE forward over the mapped past -- B natively recomputes
    # the anchor span [P - m, P) exactly as the eval's run-on-prefix recompute does (causal attention makes
    # the single forward identical to anchor-then-continuation) -- and the loss stays the full-vocab
    # forward KL on the continuation rows vs the UNCHANGED native teacher. Gradients flow from that KL
    # through B's frozen forward over the anchor span into the mapped prefix (plain autograd through the
    # student forward; recompute_layers_in_backward keeps memory flat; logits_to_keep bounds the lm_head
    # to the loss rows). The held-out checkpoint KL uses the SAME anchored configuration, so early
    # stopping selects on the deployed objective -- anchored KL values are NOT comparable to
    # anchor_tokens=0 KL values. 0 (default) = exact historical behaviour (tests/kvt/test_distill_anchor.py
    # proves loss/grad equality at 0). Requires anchor_tokens < distill_seq_len - continuation_len
    # (the bridge needs a non-empty mapped prefix: at L1024/cont128, P=896 < m=1024 is impossible --
    # anchor-aware distillation needs longer docs, e.g. L4096 for m=1024). Composes only with the
    # default objective (final-logit KL on corpus docs).
    anchor_tokens: int = 0

    def __post_init__(self) -> None:
        from .calibration import DOC_OVERLAP
        from .early_stop import validate

        if self.doc_overlap not in DOC_OVERLAP:
            raise ValueError(f"DistillConfig: doc_overlap must be one of {DOC_OVERLAP}, got {self.doc_overlap!r}")
        if not 0.0 <= self.onpolicy_frac <= 1.0:
            raise ValueError(f"DistillConfig: onpolicy_frac must be in [0, 1], got {self.onpolicy_frac}")
        if self.onpolicy_frac > 0 and (self.onpolicy_temperature <= 0 or not 0 < self.onpolicy_top_p <= 1
                                       or self.onpolicy_top_k < 0):
            raise ValueError("DistillConfig: onpolicy sampling needs temperature > 0, 0 < top_p <= 1, top_k >= 0")
        if self.moment_weight < 0:
            raise ValueError(f"DistillConfig: moment_weight must be >= 0, got {self.moment_weight}")
        if self.base_fit not in ("ridge", "recolor"):
            raise ValueError(f"DistillConfig: base_fit must be 'ridge' or 'recolor', got {self.base_fit!r}")
        if self.optimizer not in ("adamw", "muon"):
            raise ValueError(f"DistillConfig: optimizer must be 'adamw' or 'muon', got {self.optimizer!r}")
        if self.anchor_tokens < 0:
            raise ValueError(f"DistillConfig: anchor_tokens must be >= 0, got {self.anchor_tokens}")
        if self.anchor_tokens > 0:
            if self.anchor_tokens >= self.distill_seq_len - self.continuation_len:
                raise ValueError(
                    f"DistillConfig: anchor_tokens {self.anchor_tokens} leaves no mapped prefix: need "
                    f"anchor_tokens < distill_seq_len - continuation_len "
                    f"({self.distill_seq_len} - {self.continuation_len} = "
                    f"{self.distill_seq_len - self.continuation_len}); use longer distill docs "
                    f"(e.g. distill_seq_len=4096 for anchor_tokens=1024)")
            incompatible = [n for n, v in (("onpolicy_frac", self.onpolicy_frac),
                                           ("moment_weight", self.moment_weight),
                                           ("loss_attn_out", self.loss_attn_out),
                                           ("loss_attn_map", self.loss_attn_map),
                                           ("loss_hidden", self.loss_hidden)) if v > 0]
            if incompatible or self.data != "corpus":
                raise ValueError("DistillConfig: anchor_tokens > 0 composes only with the default objective "
                                 f"(final-logit KL on corpus docs); remove {incompatible or [self.data]} "
                                 "(their position bookkeeping assumes anchor_tokens=0)")

        es = ("es_patience", "es_min_delta")
        validate("DistillConfig", self.stopping, self.es_patience, self.es_min_delta,
                 defaults={k: DistillConfig.__dataclass_fields__[k].default for k in es},
                 values={k: getattr(self, k) for k in es})
        if self.stopping == "early_stop":
            if self.lr_schedule != "constant":
                raise ValueError("DistillConfig: stopping='early_stop' requires lr_schedule='constant' (constant lr "
                                 f"after the warmup; got {self.lr_schedule!r})")
            if self.eval_every < 1:
                raise ValueError("DistillConfig: early_stop needs eval_every >= 1")

    @staticmethod
    def resolve(config: Any) -> "DistillConfig":
        if config is None:
            return DistillConfig()
        if isinstance(config, DistillConfig):
            return config
        if isinstance(config, str):
            if config not in DISTILL_CONFIGS:
                raise ValueError(f"unknown distill config {config!r}; have {sorted(DISTILL_CONFIGS)}")
            return DISTILL_CONFIGS[config]
        if isinstance(config, dict):
            return DistillConfig(**config)
        raise TypeError("distill_config must be None, DistillConfig, str, or dict")


DISTILL_CONFIGS: dict[str, DistillConfig] = {
    "default": DistillConfig(),
    # Fast CPU/2-example GPU gate: tiny docs, few steps (CLAUDE.md rule 4).
    "distill-smoke": DistillConfig(
        steps=20, distill_docs=6, heldout_docs=2, distill_seq_len=128, continuation_len=16,
        eff_batch=2, eval_every=10, teacher_topk=64, distill_rank=4,
    ),
}


def resolve_layer_override(cfg: "DistillConfig | None" = None) -> dict[int, tuple[int, ...]] | None:
    """The stage-1 source-layer override as ``{target_layer: (source layers...)}``, or None (relative depth).

    Resolution order: ``cfg.layer_override`` (an inline mapping, a JSON string, or a path to a JSON file),
    else the env var ``KVT_LAYER_OVERRIDE`` (a JSON path). The JSON may be the bare mapping or an object with
    a ``"layers"`` key (the documented export format, which also carries provenance fields)."""

    import json as _json
    import os
    from pathlib import Path

    raw: Any = cfg.layer_override if cfg is not None and cfg.layer_override is not None else None
    if raw is None:
        env = os.environ.get("KVT_LAYER_OVERRIDE", "").strip()
        if not env:
            return None
        raw = env
    if isinstance(raw, str):
        p = Path(raw)
        if p.exists():
            raw = _json.loads(p.read_text())
        else:
            try:
                raw = _json.loads(raw)
            except _json.JSONDecodeError:
                raise ValueError(f"layer_override {raw!r} is neither an existing JSON file nor inline JSON") from None
    if isinstance(raw, dict) and "layers" in raw:
        raw = raw["layers"]
    if not isinstance(raw, dict):
        raise TypeError(f"layer_override must resolve to a mapping target_layer -> [source layers], got {type(raw)}")
    return {int(t): tuple(int(s) for s in layers) for t, layers in raw.items()}


# --------------------------------------------------------------------------------------------
# Pure tensor helpers (unit-tested on synthetic data; no model dependency).
# These mirror kvt.attn_calib._reconstruct_layer_affine / _reslice_layer_affine deliberately so
# ridge_distill stays decoupled from that actively-edited module.
# --------------------------------------------------------------------------------------------

def reconstruct_layer_affine(head_maps: tuple[LinearHeadMap, ...]) -> tuple[Any, Any, Any]:
    """Concatenate per-head ``(weights, y_mean)`` into the shared layer affine ``(x_mean, coef, y_mean)``.

    All heads of a target layer+kind share one source design, so they share ``x_mean``; ``coef`` is
    ``[in_features, n_kv*head_dim]`` and ``y_mean`` is ``[n_kv*head_dim]``.
    """

    import torch

    x_mean = torch.as_tensor(head_maps[0].x_mean)
    coef = torch.cat([torch.as_tensor(hm.weights) for hm in head_maps], dim=1)
    y_mean = torch.cat([torch.as_tensor(hm.y_mean) for hm in head_maps], dim=0)
    return x_mean, coef, y_mean


def reslice_layer_affine(
    head_maps: tuple[LinearHeadMap, ...], coef: Any, y_mean: Any, head_dim: int
) -> tuple[LinearHeadMap, ...]:
    """Inverse of :func:`reconstruct_layer_affine`: write trained ``coef, y_mean`` back per head."""

    out = []
    for head, hm in enumerate(head_maps):
        sl = slice(head * head_dim, (head + 1) * head_dim)
        out.append(replace(
            hm,
            weights=coef[:, sl].detach().cpu().contiguous(),
            y_mean=y_mean[sl].detach().cpu().contiguous(),
        ))
    return tuple(out)


def topk_forward_kl(teacher_idx: Any, teacher_prob: Any, student_logits: Any) -> Any:
    """BIASED top-k approximation of the forward KL(teacher || student), averaged over positions.

    ``teacher_idx``/``teacher_prob`` are ``[T, K]`` (teacher probs ALREADY renormalised over the
    top-K support, q = p/Z); ``student_logits`` are ``[T, vocab]`` (full-vocab log-softmax). Because
    the teacher is renormalised, this is not the exact KL: its value carries a per-position offset
    and its gradient (``softmax(student) - q`` on the top-K, ``softmax(student)`` off it) drops the
    teacher's off-support mass. Use :func:`full_forward_kl` for the paper-exact objective."""

    import torch

    logp = torch.log_softmax(student_logits.float(), dim=-1)
    student_logp = torch.gather(logp, -1, teacher_idx)
    eps = 1e-9
    return (teacher_prob * (torch.log(teacher_prob + eps) - student_logp)).sum(-1).mean()


def full_forward_kl(teacher_logits: Any, student_logits: Any, weights: Any = None) -> Any:
    """Exact forward KL(teacher || student) over the full vocab, averaged over positions (weighted mean when
    ``weights`` [positions] is given -- kvt/reason_distill.py up-weights positions that copy from the context)."""

    import torch

    tp = torch.log_softmax(teacher_logits.float(), dim=-1)
    sp = torch.log_softmax(student_logits.float(), dim=-1)
    per_pos = (tp.exp() * (tp - sp)).sum(-1)
    if weights is None:
        return per_pos.mean()
    w = weights.to(per_pos.device, per_pos.dtype)
    return (w * per_pos).sum() / w.sum()


def _fit_kind_uncentered(
    source: Any, target_layer_cache: Any, selected_layers: tuple[int, ...],
    *, target_layer: int, kind: str, ridge_lambda: float, solve_dtype: str, standardize: bool,
) -> tuple[LinearHeadMap, ...]:
    """Uncentered (no-bias) per-layer ridge fit -- mirrors ``kvt.mapper._fit_kind`` but calls
    ``fit_centered_ridge(center=False)`` so the resulting ``LinearHeadMap``s have zero means (the
    paper's pure-linear translator ``x @ coef``). Reuses the mapper's exact design/response layout."""

    from .mapper import _build_float32_design
    from .ridge import fit_centered_ridge

    design = _build_float32_design(source, selected_layers)
    target_heads = int(target_layer_cache.shape[1])
    target_dim = int(target_layer_cache.shape[3])
    response = target_layer_cache.permute(0, 2, 1, 3).reshape(design.shape[0], target_heads * target_dim)
    fitted = fit_centered_ridge(
        design, response.to(design.dtype), regularization=ridge_lambda,
        solve_dtype=solve_dtype, standardize=standardize, center=False,
    )
    maps: list[LinearHeadMap] = []
    for head in range(target_heads):
        sl = slice(head * target_dim, (head + 1) * target_dim)
        maps.append(LinearHeadMap(
            weights=fitted.coef[:, sl].detach().cpu().contiguous(),
            x_mean=fitted.x_mean.detach().cpu().contiguous(),   # zeros (no bias)
            y_mean=fitted.y_mean[sl].detach().cpu().contiguous(),  # zeros (no bias)
            source_layers=selected_layers, target_layer=target_layer, target_head=head,
            kind=kind, ridge_lambda=ridge_lambda,
        ))
    return tuple(maps)


def fit_relative_depth_base(
    source_keys: Any, source_values: Any, target_keys: Any, target_values: Any,
    *, layer_scores: Any, k: int, ridge_lambda: float, standardize: bool, center: bool,
    source_model_id: str, source_revision: str, target_model_id: str, target_revision: str,
    moments: Any = None,
) -> TransferMapArtifact:
    """Fit the ridge_distill Stage-1 base with relative-depth source-layer assignment.

    ``center=True`` reuses :func:`kvt.mapper.fit_transfer_map` verbatim (the repo's centered ridge).
    ``center=False`` (paper default) fits the pure-linear, no-bias map via :func:`_fit_kind_uncentered`.
    In both cases the per-target-layer source layers come from ``layer_scores`` (relative-depth) + the
    shared ``select_top_k_source_layers`` top-``k`` rule.

    ``moments=(key_moments, value_moments)`` (``kvt.suffstats.MomentAccumulator``; the cache tensors are then unused
    and may be None) reads the same fits off streamed float64 sufficient statistics -- centered moments for
    ``center=True``, raw second moments for ``center=False`` -- equal to the full-tensor fit to float tolerance."""

    from .layer_selection import select_top_k_source_layers
    from .mapper import fit_transfer_map

    if moments is not None:
        from .mapper import _ridge_layer_maps_from_moments, fit_transfer_map_from_moments
        from .suffstats import SCHEME

        key_moments, value_moments = moments
        if center:
            return fit_transfer_map_from_moments(
                key_moments, value_moments, layer_scores=layer_scores, k=k, ridge_lambda=ridge_lambda,
                solve_dtype="float32", standardize=standardize,
                source_model_id=source_model_id, source_revision=source_revision,
                target_model_id=target_model_id, target_revision=target_revision,
            )
        layer_maps = _ridge_layer_maps_from_moments(
            key_moments, value_moments, layer_scores=layer_scores, k=k, ridge_lambda=ridge_lambda,
            solve_dtype="float32", standardize=standardize, center=False)
        return TransferMapArtifact(
            source_model_id=source_model_id, source_revision=source_revision,
            target_model_id=target_model_id, target_revision=target_revision,
            layer_maps=tuple(layer_maps), source_kv_heads=int(key_moments.kv_heads),
            head_dim=int(key_moments.source_dim),
            metadata={"fit": "ridge_distill", "stage": "base", "center": "false", "stage1_stats": SCHEME},
        )

    if center:
        return fit_transfer_map(
            source_keys, source_values, target_keys, target_values, layer_scores=layer_scores, k=k,
            ridge_lambda=ridge_lambda, solve_dtype="float32", standardize=standardize,
            source_model_id=source_model_id, source_revision=source_revision,
            target_model_id=target_model_id, target_revision=target_revision,
        )
    n_tgt = int(target_keys.shape[0])
    n_kv = int(source_keys.shape[2])  # artifact.source_kv_heads describes the SOURCE cache
    head_dim = int(source_keys.shape[4])
    layer_maps: list[TargetLayerMap] = []
    for target_layer in range(n_tgt):
        selected = select_top_k_source_layers(layer_scores, target_layer=target_layer, k=k)
        key_maps = _fit_kind_uncentered(
            source_keys, target_keys[target_layer], selected, target_layer=target_layer,
            kind="key", ridge_lambda=ridge_lambda, solve_dtype="float32", standardize=standardize)
        value_maps = _fit_kind_uncentered(
            source_values, target_values[target_layer], selected, target_layer=target_layer,
            kind="value", ridge_lambda=ridge_lambda, solve_dtype="float32", standardize=standardize)
        layer_maps.append(TargetLayerMap(
            target_layer=target_layer, source_layers=selected, key_maps=key_maps, value_maps=value_maps))
    return TransferMapArtifact(
        source_model_id=source_model_id, source_revision=source_revision,
        target_model_id=target_model_id, target_revision=target_revision,
        layer_maps=tuple(layer_maps), source_kv_heads=n_kv, head_dim=head_dim,
        metadata={"fit": "ridge_distill", "stage": "base", "center": "false"},
    )


def _cosine_lr(step: int, cfg: DistillConfig) -> float:
    warmup = max(1, int(cfg.warmup_frac * cfg.steps))
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    if getattr(cfg, "lr_schedule", "cosine") == "constant":
        return cfg.lr
    if getattr(cfg, "lr_schedule", "cosine") != "cosine":
        raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")
    progress = (step - warmup) / max(1, cfg.steps - warmup)
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def sample_next_token(logits: Any, *, temperature: float, top_p: float, top_k: int, generator: Any = None) -> int:
    """One token sampled from ``logits`` [vocab] with temperature / top-k / top-p (nucleus) filtering --
    the HF convention: top-k keeps the k highest logits; top-p keeps the smallest prefix of the
    descending-probability order whose cumulative mass reaches ``top_p`` (the crossing token included)."""

    import torch

    logits = logits.float() / max(float(temperature), 1e-6)
    if top_k and 0 < top_k < logits.shape[-1]:
        kth = torch.topk(logits, top_k).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        keep = (sp.cumsum(-1) - sp) < top_p  # cumulative mass BEFORE each token; crossing token kept
        sp = sp * keep
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
        probs = probs / probs.sum(-1, keepdim=True)
    return int(torch.multinomial(probs, 1, generator=generator).item())


def newton_schulz_orthogonalize(g: Any, steps: int = 5, eps: float = 1e-7) -> Any:
    """Approximate UV^T of the SVD of the 2-D matrix ``g`` via the quintic Newton-Schulz iteration
    (Muon's zeropower; Jordan et al. coefficients). float32, same device as ``g``."""

    import torch

    if g.ndim != 2:
        raise ValueError(f"newton_schulz_orthogonalize needs a 2-D matrix, got shape {tuple(g.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T.to(g.dtype) if transposed else x.to(g.dtype)


def make_optimizer(params: list, cfg: DistillConfig) -> Any:
    """The stage-2 optimizer. "adamw" (historical) = one AdamW over all params. "muon" = Muon
    (Newton-Schulz orthogonalised momentum, lr scaled by sqrt(max(1, rows/cols))) for the 2-D
    adapter factors + AdamW for any 1-D params (e.g. trained means); one wrapper exposing the
    merged ``param_groups`` so the training loop's lr schedule applies to every group."""

    import torch

    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    class Muon(torch.optim.Optimizer):
        def __init__(self, ps: list, lr: float, momentum: float = 0.95, nesterov: bool = True,
                     ns_steps: int = 5) -> None:
            super().__init__(ps, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps))

        @torch.no_grad()
        def step(self, closure: Any = None) -> None:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    buf = self.state[p].setdefault("momentum_buffer", torch.zeros_like(p.grad))
                    buf.mul_(group["momentum"]).add_(p.grad)
                    upd = p.grad.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                    upd = newton_schulz_orthogonalize(upd, group["ns_steps"])
                    scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                    p.add_(upd, alpha=-group["lr"] * scale)

    two_d = [p for p in params if p.ndim == 2]
    other = [p for p in params if p.ndim != 2]
    muon = Muon(two_d, lr=cfg.lr)
    if not other:
        return muon
    adam = torch.optim.AdamW(other, lr=cfg.lr, weight_decay=cfg.weight_decay)

    class _Both:
        param_groups = muon.param_groups + adam.param_groups

        @staticmethod
        def zero_grad() -> None:
            muon.zero_grad()
            adam.zero_grad()

        @staticmethod
        def step() -> None:
            muon.step()
            adam.step()

    return _Both()


# --------------------------------------------------------------------------------------------
# Model-driven self-distillation.
# --------------------------------------------------------------------------------------------

class PerLayerCapture:
    """Forward hooks on a decoder model that record, for selected layers, the attention output (o_proj
    output, i.e. what attention adds to the residual stream), the attention distribution (eager only) and
    the decoder-layer output hidden state, at a slice of positions. ``loss(teacher, student)`` turns two
    captures into the weighted per-layer objective of DistillConfig (relative MSE / KL)."""

    def __init__(self, model: Any, cfg: "DistillConfig", device: Any) -> None:
        import torch
        self.torch, self.cfg, self.device = torch, cfg, device
        layers = model.model.layers
        n = len(layers)
        self.every = max(1, int(cfg.loss_every))
        self.layers = sorted({i for i in range(n) if (i + 1) % self.every == 0} | {n - 1})
        self.capt: dict[str, Any] = {"on": False, "sl": None, "ao": {}, "aw": {}, "hs": {}}
        self.hooks: list[Any] = []
        if cfg.loss_attn_map > 0:  # attention weights are only returned by the eager implementation
            model.config._attn_implementation = "eager"
        for i in self.layers:
            if cfg.loss_attn_out > 0 or cfg.loss_attn_map > 0:
                self.hooks.append(layers[i].self_attn.register_forward_hook(self._attn_hook(i)))
            if cfg.loss_hidden > 0:
                self.hooks.append(layers[i].register_forward_hook(self._layer_hook(i)))

    def _attn_hook(self, i: int) -> Any:
        def hook(_mod: Any, _inp: Any, out: Any) -> None:
            c = self.capt
            if not c["on"]:
                return
            o, w = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
            if self.cfg.loss_attn_out > 0:
                c["ao"][i] = o[0, c["sl"]]
            if self.cfg.loss_attn_map > 0 and w is not None:
                c["aw"][i] = w[0, :, c["sl"]]  # [heads, positions, keys]
        return hook

    def _layer_hook(self, i: int) -> Any:
        def hook(_mod: Any, _inp: Any, out: Any) -> None:
            c = self.capt
            if c["on"]:
                h = out[0] if isinstance(out, tuple) else out
                c["hs"][i] = h[0, c["sl"]]
        return hook

    def start(self, sl: slice) -> None:
        self.capt.update(on=True, sl=sl, ao={}, aw={}, hs={})

    def stop(self) -> dict[str, dict]:
        self.capt["on"] = False
        return {"ao": self.capt["ao"], "aw": self.capt["aw"], "hs": self.capt["hs"]}

    def _rel_mse(self, s_: Any, t_: Any) -> Any:
        s_, t_ = s_.float().to(self.device), t_.float().to(self.device)
        return ((s_ - t_) ** 2).sum() / ((t_ ** 2).sum() + 1e-6)

    def loss(self, tc: dict[str, dict], sc: dict[str, dict]) -> Any:
        torch, cfg, L = self.torch, self.cfg, self.layers
        total = torch.zeros((), device=self.device)
        if cfg.loss_attn_out > 0:
            total = total + cfg.loss_attn_out * sum(self._rel_mse(sc["ao"][i], tc["ao"][i]) for i in L) / len(L)
        if cfg.loss_hidden > 0:
            total = total + cfg.loss_hidden * sum(self._rel_mse(sc["hs"][i], tc["hs"][i]) for i in L) / len(L)
        if cfg.loss_attn_map > 0:
            am = torch.zeros((), device=self.device)
            for i in L:
                t_ = tc["aw"][i].float().to(self.device).clamp_min(1e-12)
                s_ = sc["aw"][i].float().to(self.device).clamp_min(1e-12)
                am = am + (t_ * (t_.log() - s_.log())).sum(-1).mean()
            total = total + cfg.loss_attn_map * am / len(L)
        return total

    def remove(self) -> None:
        for h in self.hooks:
            h.remove()


def init_trainable(base: TransferMapArtifact, cfg: DistillConfig, train_dev: Any) -> tuple[list, dict, dict, dict]:
    """Trainable state initialised from the ridge ``base``: ``(params, coefs, lora, means)``, keyed by
    ``(layer index, kind)``. Means are frozen unless ``cfg.train_means``. rank==0 trains the full coef;
    rank>0 freezes W0 (``coefs``) and trains only the low-rank residual A@B (B init 0 => starts at the base)."""

    import torch

    rank = int(cfg.distill_rank)
    params: list[Any] = []
    coefs: dict[tuple[int, str], Any] = {}            # rank==0: trainable coef; rank>0: frozen W0
    lora: dict[tuple[int, str], tuple[Any, Any]] = {}  # rank>0: (A, B) trainable residual factors
    means: dict[tuple[int, str], tuple[Any, Any]] = {}
    for li, lm in enumerate(base.layer_maps):
        for kind, head_maps in (("key", lm.key_maps), ("value", lm.value_maps)):
            x_mean, coef, y_mean = reconstruct_layer_affine(head_maps)
            coef = coef.to(train_dev, torch.float32)
            x_mean = x_mean.to(train_dev, torch.float32)
            y_mean = y_mean.to(train_dev, torch.float32)
            if cfg.train_means:
                y_mean = y_mean.clone().requires_grad_(True)
                params.append(y_mean)
            if rank > 0:
                in_f, out_f = int(coef.shape[0]), int(coef.shape[1])
                a = (torch.randn(in_f, rank, device=train_dev) * cfg.distill_init_std).requires_grad_(True)
                b = torch.zeros(rank, out_f, device=train_dev).requires_grad_(True)
                lora[(li, kind)] = (a, b)
                params += [a, b]
            else:
                coef = coef.clone().requires_grad_(True)
                params.append(coef)
            coefs[(li, kind)] = coef
            means[(li, kind)] = (x_mean, y_mean)
    return params, coefs, lora, means


def teacher_topk(target_model: Any, doc: list[int], cont_len: int, k: int) -> tuple[Any, Any]:
    """Renormalised top-``k`` teacher over the continuation (the doc's last ``cont_len`` tokens), on CPU.
    ``logits_to_keep=cont_len`` runs the lm_head on those positions only (the full-length logits are
    never materialised)."""

    import torch

    from .decode import model_device

    tokens = torch.tensor([doc], device=model_device(target_model), dtype=torch.long)
    with torch.no_grad():
        out = target_model(input_ids=tokens, use_cache=False, logits_to_keep=cont_len)
    logits = out.logits[0, -cont_len:, :].float()  # [m, vocab] = positions [len-cont_len, len)
    prob = torch.softmax(logits, dim=-1)
    top_p, top_i = torch.topk(prob, k, dim=-1)
    top_p = top_p / top_p.sum(-1, keepdim=True)  # renormalise over the retained support
    return top_i.detach().cpu(), top_p.detach().cpu()


def prefix_cache(layer_pairs: list[tuple[Any, Any]]) -> Any:
    """A Transformers ``Cache`` holding a FIXED prefix: each layer's ``update(k, v)`` returns
    ``cat(prefix, new)`` (exactly what ``DynamicCache`` returns) but does not store it. Because the forward
    leaves the cache unchanged, a decoder layer can be re-run in backward (activation checkpointing) and
    see the identical keys/values; it also skips DynamicCache's initial copy of the prefix."""

    import torch
    from transformers.cache_utils import DynamicCache, DynamicLayer

    class _PrefixLayer(DynamicLayer):
        def update(self, key_states: Any, value_states: Any, cache_kwargs: Any = None) -> tuple[Any, Any]:
            return torch.cat([self.keys, key_states], dim=-2), torch.cat([self.values, value_states], dim=-2)

    layers = []
    for key, value in layer_pairs:
        layer = _PrefixLayer()
        layer.lazy_initialization(key)
        layer.keys, layer.values = key, value
        layers.append(layer)
    cache = DynamicCache()
    cache.layers, cache.layer_class_to_replicate = layers, None
    return cache


@contextlib.contextmanager
def recompute_layers_in_backward(model: Any, enabled: bool = True) -> Any:
    """Within the block, every decoder layer of ``model`` runs under non-reentrant
    ``torch.utils.checkpoint``: autograd keeps only each layer's inputs and re-runs the layer in backward
    (bit-identical: same deterministic kernels on the same inputs). Needs a cache whose forward does not
    mutate it (:func:`prefix_cache`). Wraps the INSTANCE ``forward`` (preserving an accelerate offload
    wrapper, which also lives there) and restores it on exit. HF's own gradient checkpointing is not used: it
    needs train mode and drops ``past_key_values``."""

    if not enabled:
        yield
        return
    from torch.utils.checkpoint import checkpoint

    saved = []
    for layer in model.model.layers:
        saved.append((layer, layer.__dict__.get("forward")))
        layer.forward = functools.partial(checkpoint, layer.forward, use_reentrant=False)
    try:
        yield
    finally:
        for layer, inst in saved:
            if inst is None:
                del layer.forward
            else:
                layer.forward = inst


class DocObjective:
    """The per-document loss of :func:`distill_artifact`: source prefill of the prefix (no grad) -> the
    trainable map (differentiable) -> student pass of the continuation over the mapped cache -> KL against
    the teacher (the target's native pass over the whole doc).

    Memory-lean, with the SAME math as the plain version (``tests/kvt/test_distill_memory.py`` keeps that
    version as the reference and checks loss + gradients against it):
    * source prefill: ``logits_to_keep=1`` (its logits are never used), and its cache is dropped as soon as
      the RoPE-stripped copy exists;
    * teacher: ``logits_to_keep=cont_len`` -- the continuation is the doc's last ``cont_len`` tokens
      (``split_prefix_continuation``), so only those lm_head rows are computed (not [L, vocab]);
    * map: each target layer's map runs under ``torch.utils.checkpoint`` (recomputed in backward), so autograd
      keeps the shared source cache instead of every layer's [L, k*n_kv*d] fp32 feature matrix;
    * student: the mapped prefix sits in a :func:`prefix_cache`; on the default objective (final-logit KL
      only) each decoder layer is recomputed in backward, so autograd keeps no per-layer [L, heads, d]
      (GQA-expanded) K/V copies. With per-layer loss terms (hooks inside the layers) the student keeps
      the plain forward.
    """

    def __init__(self, source_model: Any, target_model: Any, base: TransferMapArtifact, cfg: DistillConfig, *,
                 coefs: dict, lora: dict, means: dict, teacher: list | None, plc: PerLayerCapture | None,
                 train_dev: Any, rt_dtype: Any) -> None:
        import torch

        from .decode import model_device
        from .modeling import QwenRotaryAdapter

        self.torch = torch
        self.source_model, self.target_model, self.cfg = source_model, target_model, cfg
        self.coefs, self.lora, self.means, self.teacher, self.plc = coefs, lora, means, teacher, plc
        self.rank = int(cfg.distill_rank)
        self.cont_len = cfg.continuation_len
        self.train_dev, self.rt_dtype = train_dev, rt_dtype
        self.src_dev, self.tgt_dev = model_device(source_model), model_device(target_model)
        self.src_rotary, self.tgt_rotary = QwenRotaryAdapter(source_model), QwenRotaryAdapter(target_model)
        self.ordered = sorted(base.layer_maps, key=lambda m: m.target_layer)
        self.n_kv, self.head_dim = base.source_kv_heads, base.head_dim
        # Output heads = the TARGET model's KV heads (differ from source for e.g. q25-1.5B->72B).
        self.tgt_kv = int(target_model.config.num_key_value_heads)
        self.per_layer = plc is not None
        self.terms_log: dict[str, float] = {}
        # Teacher memo: the teacher pass (target over the whole doc, no grad) is the same every time a doc is
        # revisited (~6.4 passes/doc), so its continuation logits are kept in host RAM within the run, up to
        # $KVT_TEACHER_MEMO_GB (default 24; 0 disables). Exact KL objective only (top-k / per-layer unaffected).
        # Exactness: the teacher forward (no grad, logits_to_keep) is bitwise deterministic (verified on an A5000 at
        # 256/1k/4k tokens, 2026-10-09), so replaying the first pass == recomputing it. (Whole-run GPU digests still
        # differ run to run, memo or not, even seeded: the BACKWARD kernels are non-deterministic.)
        import os

        self.teacher_memo: dict[int, Any] = {}
        self.teacher_memo_budget = float(os.environ.get("KVT_TEACHER_MEMO_GB", "24")) * 2**30
        self.teacher_memo_bytes = 0
        self.teacher_memo_hits = 0
        # On-policy rollouts (cfg.onpolicy_frac > 0): dedicated RNGs so the doc coin and the token sampling
        # are reproducible and independent of other global RNG draws. Moment penalty (cfg.moment_weight > 0):
        # per-doc native prefix moments memo (CPU float32; ~2.6 MB/doc for 72B) like the teacher memo.
        import random as _random

        self.op_coin = _random.Random(12345)
        self.op_gen = torch.Generator().manual_seed(12345)
        self.onpolicy_docs = 0
        self.moment_memo: dict[int, list] = {}

    # ---- moment (manifold) penalty -----------------------------------------------------------------

    def _mapped_stats(self, mapped: list[tuple[Any, Any]]) -> list[tuple[Any, ...]]:
        """Per target layer ``(mu_k, var_k, mu_v, var_v)`` of the mapped prefix, feature dim = tgt_kv * head_dim,
        population variance over positions. Differentiable w.r.t. the adapter; float32 on each layer's device."""

        out = []
        for key, value in mapped:
            stats = []
            for t in (key, value):
                feats = t[0].permute(1, 0, 2).reshape(t.shape[2], -1).float()  # [s, kv*d]
                stats += [feats.mean(0), feats.var(0, unbiased=False)]
            out.append(tuple(stats))
        return out

    def _native_stats(self, native_cache: Any, split: int) -> list[tuple[Any, ...]]:
        """The same per-layer stats from B's NATIVE cache of the doc prefix (positions [0, split)), no grad, CPU."""

        from .cache_adapter import to_legacy_cache

        out = []
        with self.torch.no_grad():
            for key, value in to_legacy_cache(native_cache):
                stats = []
                for t in (key[:, :, :split], value[:, :, :split]):
                    feats = t[0].permute(1, 0, 2).reshape(split, -1).float()
                    stats += [feats.mean(0).cpu(), feats.var(0, unbiased=False).cpu()]
                out.append(tuple(stats))
        return out

    def _moment_penalty(self, mapped_stats: list, native_stats: list) -> Any:
        """Sum over target layers and kinds of ||mu_m - mu_n||^2 / d + ||var_m - var_n||^2 / d (d = feature dim)."""

        torch = self.torch
        total = torch.zeros((), device=self.train_dev, dtype=torch.float32)
        for (mk, vk, mv, vv), (nmk, nvk, nmv, nvv) in zip(mapped_stats, native_stats, strict=True):
            for m_, n_ in ((mk, nmk), (vk, nvk), (mv, nmv), (vv, nvv)):
                d = m_.shape[0]
                total = total + ((m_ - n_.to(m_.device)) ** 2).sum().to(self.train_dev) / d
        return total

    def map_layer(self, lm: TargetLayerMap, src_layers: list[CacheLayer], positions: Any) -> tuple[Any, Any]:
        """One target layer's mapped (key, value) [1, n_kv, s, d] from the source content cache (keys get
        the target's RoPE). Differentiable w.r.t. the trainable params."""

        torch, layer, rank = self.torch, lm.target_layer, self.rank
        out_kv = {}
        for kind in ("key", "value"):
            feats = _concat_source_features(
                src_layers, lm.source_layers, source_kv_heads=self.n_kv, head_dim=self.head_dim,
                positions=positions, source_rope=None, kind=kind,
            )  # [1, s, in_features]
            x_mean, y_mean = self.means[(layer, kind)]
            centered = feats.to(self.train_dev, torch.float32) - x_mean
            flat = centered @ self.coefs[(layer, kind)] + y_mean  # W0 (frozen if rank>0)
            if rank > 0:  # + low-rank residual A@B (differentiable), optionally scaled alpha / r
                a, b = self.lora[(layer, kind)]
                scale = 1.0 if self.cfg.distill_alpha is None else self.cfg.distill_alpha / rank
                flat = flat + scale * ((centered @ a) @ b)
            s = flat.shape[1]
            heads = flat.view(1, s, self.tgt_kv, self.head_dim).permute(0, 2, 1, 3)  # [1, tgt_kv, s, d]
            if kind == "key" and self.cfg.key_renorm:  # same math as kvt.arm.renorm_keys (before B's RoPE)
                norm = self.target_model.model.layers[layer].self_attn.k_norm
                g = norm.weight.to(heads.device, torch.float32)
                g = torch.where(g.abs() < 1e-4, torch.full_like(g, 1e-4), g)
                u = heads.float() / g
                heads = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon) * g
            if kind == "key":
                heads = self.tgt_rotary.apply_keys(heads.to(self.rt_dtype), positions, layer).to(self.train_dev)
            out_kv[kind] = heads.to(self.rt_dtype)
        return out_kv["key"], out_kv["value"]

    def map_cache(self, src_layers: list[CacheLayer], positions: Any) -> list[tuple[Any, Any]]:
        """All target layers (ascending target layer); each recomputed in backward when grad is on."""

        from torch.utils.checkpoint import checkpoint

        if not self.torch.is_grad_enabled():
            return [self.map_layer(lm, src_layers, positions) for lm in self.ordered]
        return [tuple(checkpoint(self.map_layer, lm, src_layers, positions, use_reentrant=False))
                for lm in self.ordered]

    def source_layers(self, prefix: list[int]) -> list[CacheLayer]:
        """The source model's RoPE-free content cache of ``prefix`` on the train device (no grad)."""

        from .cache_adapter import to_legacy_cache

        torch = self.torch
        prefix_ids = torch.tensor([prefix], device=self.src_dev, dtype=torch.long)
        with torch.no_grad():
            src_out = self.source_model(input_ids=prefix_ids, use_cache=True, logits_to_keep=1)
        legacy = to_legacy_cache(src_out.past_key_values)
        del src_out
        positions = torch.arange(len(prefix), device=self.src_dev)
        return [
            CacheLayer(
                keys=self.src_rotary.strip_keys(key.float(), positions).to(self.train_dev, self.rt_dtype),
                values=value.to(self.train_dev, self.rt_dtype),
            )
            for key, value in legacy
        ]

    def _native_moment_stats(self, doc: list[int], di: int, split: int) -> list[tuple[Any, ...]]:
        """Per-layer native (mu, var) of B's OWN cache of the doc prefix, memoised per doc (CPU float32)."""

        if di in self.moment_memo:
            return self.moment_memo[di]
        torch = self.torch
        prefix_ids = torch.tensor([doc[:split]], device=self.tgt_dev, dtype=torch.long)
        with torch.no_grad():
            out = self.target_model(input_ids=prefix_ids, use_cache=True, logits_to_keep=1)
        stats = self._native_stats(out.past_key_values, split)
        del out
        self.moment_memo[di] = stats
        return stats

    def _rollout(self, cache_pairs: list[tuple[Any, Any]], first_token: int, split: int, n: int) -> list[int]:
        """The student's sampled continuation INPUT tokens over the mapped prefix (no grad): the gold first
        continuation token, then ``n - 1`` tokens sampled one by one from the student's own logits
        (temperature / top-p / top-k from the config, dedicated generator). Length ``n``."""

        from .cache_adapter import create_dynamic_cache

        torch, cfg = self.torch, self.cfg
        cache = create_dynamic_cache(cache_pairs)
        tokens, tok = [first_token], first_token
        with torch.no_grad():
            for i in range(n - 1):
                ids = torch.tensor([[tok]], device=self.tgt_dev, dtype=torch.long)
                pos = torch.arange(split + i, split + i + 1, device=self.tgt_dev)
                out = self.target_model(input_ids=ids, past_key_values=cache, cache_position=pos,
                                        position_ids=pos.unsqueeze(0), use_cache=True)
                cache = out.past_key_values
                tok = sample_next_token(out.logits[0, -1].float().cpu(), temperature=cfg.onpolicy_temperature,
                                        top_p=cfg.onpolicy_top_p, top_k=cfg.onpolicy_top_k, generator=self.op_gen)
                tokens.append(tok)
        del cache
        return tokens

    def loss(self, doc: list[int], di: int, pure_kl: bool = False) -> Any:
        """Training loss for one doc. pure_kl=True returns the plain final-logit KL instead (checkpoint
        selection uses it for EVERY objective, so runs differ only in what they train on).

        cfg.anchor_tokens m > 0 (anchor-aware distillation, 1017): the deployed anchor-recompute
        configuration is reproduced INSIDE the objective. The source prefills only [0, split - m); the
        map bridges those positions; the student runs the last m prefix tokens + the continuation in ONE
        forward over the mapped past (by causality identical to the eval's anchor-recompute-then-question
        two-step: every KV the loss rows attend to is computed from the same inputs), and the KL is taken
        on the final cont_len rows against the unchanged native teacher. Gradients reach the adapter
        through B's frozen forward over the anchor span (plain autograd; recompute_layers_in_backward
        keeps memory flat; logits_to_keep bounds the lm_head to the loss rows). pure_kl (held-out
        checkpoint selection) uses the SAME anchored configuration -- early stopping selects on the
        deployed objective, and anchored KL values are not comparable across different anchor_tokens.
        m = 0 is the historical objective (equality proven in tests/kvt/test_distill_anchor.py).

        Training-only extensions (never on the pure_kl held-out checks, so checkpoint selection stays the
        pure teacher-forced KL for every arm; both refused with anchor_tokens > 0 at config time):
        * cfg.onpolicy_frac > 0: with that probability the continuation rows are the student's OWN sampled
          tokens (:meth:`_rollout`, no grad); the teacher logits are recomputed on those SAME tokens over
          B's native cache of the prefix (no memo: the tokens differ per visit) and the loss is the usual
          full-vocab forward KL over the sampled rows. Gradients flow only through the student scoring pass.
        * cfg.moment_weight > 0: + moment_weight * sum over layers/kinds of the (mu, diag-var) mismatch of
          the mapped prefix vs B's native prefix cache (:meth:`_moment_penalty`; native stats memoised).
        """

        from .calibration import split_prefix_continuation

        torch, cfg, cont_len, plc, per_layer = self.torch, self.cfg, self.cont_len, self.plc, self.per_layer
        train_dev, tgt_dev, teacher = self.train_dev, self.tgt_dev, self.teacher
        _prefix, _cont, split = split_prefix_continuation(doc, cont_len)
        anchor = int(cfg.anchor_tokens)
        if anchor >= split:
            raise ValueError(f"anchor_tokens {anchor} >= prefix length {split}: the bridge needs a "
                             f"non-empty mapped prefix (doc length {len(doc)}, continuation {cont_len})")
        map_split = split - anchor  # source prefills / map bridges [0, map_split); B recomputes [map_split, split)
        src_layers = self.source_layers(doc[:map_split])
        layer_devs = [next(l.parameters()).device for l in self.target_model.model.layers]
        training = torch.is_grad_enabled() and not pure_kl
        onpolicy = (training and cfg.onpolicy_frac > 0 and not per_layer
                    and self.op_coin.random() < cfg.onpolicy_frac)
        moment = training and cfg.moment_weight > 0
        cont_input = doc[split:split + cont_len]
        if onpolicy:  # sample the continuation from the CURRENT adapter's mapped cache (no grad)
            with torch.no_grad():
                samp = self.map_cache(src_layers, torch.arange(map_split, device=train_dev))
                cont_input = self._rollout(
                    [(k.to(layer_devs[i]), v.to(layer_devs[i])) for i, (k, v) in enumerate(samp)],
                    doc[split], split, cont_len)
            del samp
            self.onpolicy_docs += 1
        mapped = self.map_cache(src_layers, torch.arange(map_split, device=train_dev))
        mapped_stats = self._mapped_stats(mapped) if moment else None
        cache = prefix_cache([(k.to(layer_devs[i]), v.to(layer_devs[i])) for i, (k, v) in enumerate(mapped)])
        del mapped, src_layers  # still referenced by the cache / the map's checkpoints as needed
        student_input = doc[map_split:split] + cont_input  # anchor span ([] at m=0) + supervised rows
        cont_tokens = torch.tensor([student_input], device=tgt_dev, dtype=torch.long)
        cont_positions = torch.arange(map_split, split + cont_len, device=tgt_dev)
        if per_layer:
            plc.start(slice(0, cont_len))
        try:
            with recompute_layers_in_backward(self.target_model, enabled=torch.is_grad_enabled() and not per_layer):
                student = self.target_model(
                    input_ids=cont_tokens, past_key_values=cache,
                    cache_position=cont_positions, position_ids=cont_positions.unsqueeze(0), use_cache=True,
                    **({"logits_to_keep": cont_len} if anchor else {}),  # lm_head on the loss rows only
                )
        finally:
            s_capt = plc.stop() if per_layer else None
        student_logits = student.logits[0, -cont_len:].to(train_dev)  # [cont_len, vocab]
        del student, cache

        def _with_extras(loss: Any) -> Any:
            if moment:
                mp = self._moment_penalty(mapped_stats, self._native_moment_stats(doc, di, split))
                self.terms_log["moment"] = self.terms_log.get("moment", 0.0) + float(mp)
                loss = loss + cfg.moment_weight * mp
            return loss

        if onpolicy:  # teacher on the SAME sampled tokens over B's native prefix cache (never memoised)
            full_doc = torch.tensor([doc[:split] + cont_input], device=tgt_dev, dtype=torch.long)
            with torch.no_grad():
                t_out = self.target_model(input_ids=full_doc, use_cache=False, logits_to_keep=cont_len)
            kl = full_forward_kl(t_out.logits[0, -cont_len:, :].to(train_dev), student_logits)
            del t_out
            return _with_extras(cfg.loss_kl * kl if cfg.loss_kl > 0 else torch.zeros((), device=train_dev))
        if teacher is None and not per_layer and di in self.teacher_memo:  # exact KL from the memoised teacher
            self.teacher_memo_hits += 1
            kl = full_forward_kl(self.teacher_memo[di].to(train_dev), student_logits,
                                 None if pure_kl else getattr(self, "pos_weight", None))
            return kl if pure_kl else _with_extras(
                cfg.loss_kl * kl if cfg.loss_kl > 0 else torch.zeros((), device=train_dev))
        if teacher is None or per_layer:  # teacher pass on the fly (exact KL and/or per-layer targets)
            full_doc = torch.tensor([doc], device=tgt_dev, dtype=torch.long)
            if per_layer:
                plc.start(slice(split, split + cont_len))
            try:
                with torch.no_grad():
                    t_out = self.target_model(input_ids=full_doc, use_cache=False, logits_to_keep=cont_len)
            finally:
                t_capt = plc.stop() if per_layer else None
            if teacher is None:  # logits of positions [split, split + cont_len) = the last cont_len
                t_logits = t_out.logits[0, -cont_len:, :]
                if not per_layer and self.teacher_memo_budget > 0:
                    nbytes = t_logits.numel() * t_logits.element_size()
                    if self.teacher_memo_bytes + nbytes <= self.teacher_memo_budget:
                        self.teacher_memo[di] = t_logits.detach().to("cpu", copy=True)
                        self.teacher_memo_bytes += nbytes
                kl = full_forward_kl(t_logits.to(train_dev), student_logits,
                                     None if pure_kl else getattr(self, "pos_weight", None))
            else:
                top_i, top_p = teacher[di]
                kl = topk_forward_kl(top_i.to(train_dev), top_p.to(train_dev), student_logits)
            del t_out
            if pure_kl:
                if per_layer:  # log the per-layer term on held-out docs too
                    self.terms_log["layer"] = self.terms_log.get("layer", 0.0) + float(plc.loss(t_capt, s_capt))
                return kl
            loss = cfg.loss_kl * kl if cfg.loss_kl > 0 else torch.zeros((), device=train_dev)
            if per_layer:
                loss = loss + plc.loss(t_capt, s_capt)
            return _with_extras(loss)
        top_i, top_p = teacher[di]
        kl = topk_forward_kl(top_i.to(train_dev), top_p.to(train_dev), student_logits)
        return kl if pure_kl else _with_extras(kl)


def distill_artifact(
    prefill: str,
    decode: str,
    base: TransferMapArtifact,
    *,
    k: int,
    calibration: Any,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    config: Any = None,
    snapshot: Any = None,
    snapshot_every: int = 0,
) -> TransferMapArtifact:
    """Self-distil the ridge ``base`` map into a drop-in ``TransferMapArtifact``.

    ``snapshot(step, heldout_kl, artifact)`` (optional, with ``snapshot_every`` > 0) receives the CURRENT map
    (not the best) before training (step 0) and after every ``snapshot_every`` optimizer steps -- trajectory
    studies (tools/trajectory.py). It does not change training or the returned (best-checkpoint) artifact.

    ``cfg.stopping == "early_stop"`` (needs ``lr_schedule="constant"``): the held-out KL checks (step 0 = the ridge
    base, then every ``eval_every`` steps and at the cap ``steps``) feed :class:`kvt.early_stop.PatienceTracker`;
    training STOPS after ``es_patience`` consecutive checks without a new best and the best checkpoint is returned;
    the metadata records the curve, best / stop step and the knobs (``distill_es_*``).

    Signature matches :func:`kvt.attn_calib.calibrate_artifact`. Both the prefill (source) and decode
    (target) models stay resident and FROZEN: the source re-prefills each doc's prefix (no grad) to
    feed the differentiable map; the target runs the continuation forward (with grad w.r.t. the map)
    for the student logits. Teacher logits are precomputed once (top-k) from the target's own cache.
    """

    import torch

    from .calibration import CALIBRATIONS
    from .decode import empty_cuda, runtime_dtype
    from .registry import FINEWEB, load_model

    cfg = DistillConfig.resolve(config)
    spec = CALIBRATIONS[calibration] if isinstance(calibration, str) else calibration
    if cfg.data == "traces":  # task stage 2 on B's thinking traces (1013 §3.2)
        from .reason_distill import distill_traces

        return distill_traces(prefill, decode, base, spec=spec, cfg=cfg, device=device, dtype=dtype)
    rt_dtype = runtime_dtype(dtype)
    cont_len = cfg.continuation_len

    # ---- distill docs: disjoint BY IDENTITY from the base fit's train+selection docs, held-out block FIRST
    # (fixed as distill_docs varies). The stream is PINNED to FineWeb generic text, except the opt-in
    # eval-matched corpora, which distill on the same corpus (kvt/evalmatched.py). ----
    from .calibration import disjoint_docs
    from .evalmatched import is_evalmatched

    tok = load_model(prefill, device=device, dtype=dtype)  # the source model: its tokenizer draws the docs, then it stays
    stream = spec.dataset if is_evalmatched(spec.dataset) else FINEWEB
    train_docs, heldout_docs = disjoint_docs(
        spec, tok.tokenizer, length=cfg.distill_seq_len, n_train=cfg.distill_docs, n_heldout=cfg.heldout_docs,
        dataset=stream, draw_length=cfg.distill_draw_len, heldout_first=True, overlap=cfg.doc_overlap)
    if cfg.max_train_docs is not None:
        train_docs = train_docs[: cfg.max_train_docs]
    n_train = len(train_docs)
    if n_train == 0:
        raise ValueError("no distill training docs after the disjoint split; raise distill_docs")
    seq = len(train_docs[0])
    if cont_len >= seq:
        raise ValueError(f"continuation_len {cont_len} must be < doc length {seq}")

    source = tok  # keep the already-loaded source resident
    head_dim = base.head_dim

    target = load_model(decode, device=device, dtype=dtype)
    train_dev = torch.device(device if torch.cuda.is_available() else "cpu")
    for p in source.model.parameters():
        p.requires_grad_(False)
    for p in target.model.parameters():
        p.requires_grad_(False)

    all_docs = [*train_docs, *heldout_docs]
    # ---- teacher logits over the continuation span ----
    # Default (teacher_topk=None): exact, computed on the fly in _doc_kl (no storage). A top-k
    # config precomputes a compact top-k teacher once (frozen) to trade exactness for speed/RAM.
    teacher: list[tuple[Any, Any]] | None = None
    if cfg.teacher_topk is not None:
        teacher = [teacher_topk(target.model, doc, cont_len, cfg.teacher_topk) for doc in all_docs]

    # ---- trainable params init from ridge; means frozen by default (see init_trainable) ----
    rank = int(cfg.distill_rank)
    params, coefs, lora, means = init_trainable(base, cfg, train_dev)
    opt = make_optimizer(params, cfg)

    per_layer = (cfg.loss_attn_out > 0) or (cfg.loss_attn_map > 0) or (cfg.loss_hidden > 0)
    plc = PerLayerCapture(target.model, cfg, train_dev) if per_layer else None
    every = plc.every if plc else max(1, int(cfg.loss_every))
    hooks = plc.hooks if plc else []

    objective = DocObjective(source.model, target.model, base, cfg, coefs=coefs, lora=lora, means=means,
                             teacher=teacher, plc=plc, train_dev=train_dev, rt_dtype=rt_dtype)
    terms_log = objective.terms_log
    _doc_kl = objective.loss
    if teacher is None and not per_layer and objective.teacher_memo_budget > 0 and len(heldout_docs) > 0:
        # held-out teachers from the shared store (kvt/teachercache.py; the identical forward HeteroFold's early
        # stopping uses, so the pair's two methods compute it once): pre-fills the in-run memo, exact
        from .teachercache import teachers as _shared_teachers

        for j, t_logits in enumerate(_shared_teachers(target.model, decode, list(heldout_docs), cont_len)):
            nbytes = t_logits.numel() * t_logits.element_size()
            if objective.teacher_memo_bytes + nbytes > objective.teacher_memo_budget:
                break
            objective.teacher_memo[n_train + j] = t_logits
            objective.teacher_memo_bytes += nbytes

    def _heldout_kl() -> float:
        if len(heldout_docs) == 0:
            return float("nan")
        terms_log.clear()
        with torch.no_grad():
            vals = [float(_doc_kl(all_docs[n_train + j], n_train + j, pure_kl=True)) for j in range(len(heldout_docs))]
        if "layer" in terms_log:
            terms_log["layer"] /= len(heldout_docs)
        return sum(vals) / len(vals)

    def _snapshot() -> dict[tuple[int, str], Any]:
        if rank > 0:
            return {k: (a.detach().clone(), b.detach().clone()) for k, (a, b) in lora.items()}
        return {key: coef.detach().clone() for key, coef in coefs.items()}

    def _eff_coef(key: tuple[int, str], state: dict | None = None) -> Any:
        """Effective coef [in, out] from a checkpoint (default: the best): W0 + A@B (low-rank) or the full coef."""
        state = best["state"] if state is None else state
        if rank > 0:
            a, b = state[key]
            scale = 1.0 if cfg.distill_alpha is None else cfg.distill_alpha / rank
            return coefs[key] + scale * (a @ b)
        return state[key]

    def _layer_maps(state: dict | None = None) -> list[TargetLayerMap]:
        out = []
        for lm in base.layer_maps:
            layer = lm.target_layer
            _xk, yk = means[(layer, "key")]
            _xv, yv = means[(layer, "value")]
            out.append(TargetLayerMap(
                target_layer=layer,
                source_layers=lm.source_layers,
                key_maps=reslice_layer_affine(lm.key_maps, _eff_coef((layer, "key"), state), yk, head_dim),
                value_maps=reslice_layer_affine(lm.value_maps, _eff_coef((layer, "value"), state), yv, head_dim),
            ))
        return out

    def _artifact(layer_maps: list[TargetLayerMap], meta: dict) -> TransferMapArtifact:
        return TransferMapArtifact(
            source_model_id=base.source_model_id, source_revision=base.source_revision,
            target_model_id=base.target_model_id, target_revision=base.target_revision,
            layer_maps=tuple(layer_maps), source_kv_heads=base.source_kv_heads, head_dim=base.head_dim,
            metadata=meta)

    last_hl: dict[int, float] = {}

    def _snap(step: int) -> None:
        hl = last_hl[step] if step in last_hl else _heldout_kl()
        snapshot(step, hl, _artifact(_layer_maps(_snapshot()),
                                     {**base.metadata, "fit": "ridge_distill", "stage": f"trajectory-step{step}"}))

    best = {"loss": float("inf"), "state": _snapshot(), "step": -1}
    # early_stop: the patience rule over the same held-out checks (kvt/early_stop.py), keyed by optimizer steps done
    early = cfg.stopping == "early_stop"
    if early and len(heldout_docs) == 0:
        raise ValueError("stopping='early_stop' needs held-out docs (heldout_docs > 0)")
    tracker = PatienceTracker(cfg.es_patience, cfg.es_min_delta) if early else None

    def _maybe_checkpoint(step: int) -> None:
        hl = _heldout_kl()
        last_hl[step + 1] = hl
        if early:  # new best iff hl < best * (1 - es_min_delta) (== the fixed_best rule at es_min_delta = 0)
            if tracker.update(step + 1, hl):
                best.update(loss=hl, step=step, state=_snapshot())
        elif hl == hl and hl < best["loss"]:  # hl==hl filters NaN (no held-out docs)
            best.update(loss=hl, step=step, state=_snapshot())

    _maybe_checkpoint(-1)  # step -1 = the pure ridge base (no training) is a valid candidate
    if snapshot is not None and snapshot_every > 0:
        _snap(0)
    print(f"distill {prefill}->{decode}: base (step -1) heldout KL={best['loss']:.4f} "
          f"(rank={rank}, docs={n_train}, cont={cont_len}, steps={cfg.steps})", flush=True)
    stop_step = cfg.steps  # optimizer steps actually run (early_stop may end before the cap)
    for step in range(cfg.steps):
        for group in opt.param_groups:
            group["lr"] = _cosine_lr(step, cfg)
        opt.zero_grad()
        for j in range(cfg.eff_batch):
            di = (step * cfg.eff_batch + j) % n_train
            loss = _doc_kl(train_docs[di], di) / cfg.eff_batch
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        if (step + 1) % cfg.eval_every == 0 or step == cfg.steps - 1:
            _maybe_checkpoint(step)
            extra = f" heldout layer-term={terms_log['layer']:.4f}" if "layer" in terms_log else ""
            if train_dev.type == "cuda":  # peak GPU memory so far (allocated = live tensors; reserved = allocator)
                extra += (f" gpu_peak alloc={torch.cuda.max_memory_allocated(train_dev) / 2**30:.1f}GiB "
                          f"reserved={torch.cuda.max_memory_reserved(train_dev) / 2**30:.1f}GiB")
            print(f"distill {prefill}->{decode}: step {step+1}/{cfg.steps} "
                  f"lr={_cosine_lr(step, cfg):.2e} best heldout KL={best['loss']:.4f} @ step {best['step']}{extra}",
                  flush=True)
        if snapshot is not None and snapshot_every > 0 and (step + 1) % snapshot_every == 0:
            _snap(step + 1)
        if early and tracker.exhausted:
            stop_step = step + 1
            print(f"distill {prefill}->{decode}: EARLY STOP at step {stop_step}/{cfg.steps}: {tracker.bad} checks "
                  f"without a new best (patience {cfg.es_patience}); best heldout KL={tracker.best:.4f} "
                  f"@ step {tracker.best_step}", flush=True)
            break

    # ---- restore the best held-out checkpoint and write trained coef back per head ----
    improved = best["step"] >= 0  # step -1 = the pure ridge base (no training) won checkpoint selection
    if not improved:
        print(f"distill {prefill}->{decode}: WARNING best held-out KL={best['loss']:.4f} is the "
              f"UNDISTILLED ridge base (step -1); self-distillation did not improve over the base.",
              flush=True)
    new_layer_maps = _layer_maps()

    for h in hooks:
        h.remove()
    del source, target
    empty_cuda()

    meta = dict(base.metadata)
    meta.update({
        "fit": "ridge_distill", "stage": "distilled", "distill_steps": str(cfg.steps),
        "distill_lr": str(cfg.lr), "distill_docs": str(n_train),
        "distill_continuation": str(cont_len), "distill_teacher_topk": str(cfg.teacher_topk),
        "distill_rank": str(rank), "distill_best_step": str(best["step"]),
        "distill_improved": "true" if improved else "false",
        "distill_loss": (f"kl={cfg.loss_kl},attn_out={cfg.loss_attn_out},attn_map={cfg.loss_attn_map},"
                         f"hidden={cfg.loss_hidden},every={every}"),
        "distill_selection": "held-out final-logit KL (all objectives)",
    })
    if cfg.onpolicy_frac > 0:
        meta.update({"distill_onpolicy_frac": str(cfg.onpolicy_frac),
                     "distill_onpolicy_sampling": (f"temp={cfg.onpolicy_temperature},top_p={cfg.onpolicy_top_p},"
                                                   f"top_k={cfg.onpolicy_top_k}"),
                     "distill_onpolicy_docs": str(objective.onpolicy_docs)})
    if cfg.moment_weight > 0:
        meta["distill_moment_weight"] = str(cfg.moment_weight)
    if cfg.anchor_tokens > 0:  # anchor-aware distillation (1017): held-out selection runs anchored too
        meta.update({"distill_anchor_tokens": str(cfg.anchor_tokens),
                     "distill_selection": (f"held-out final-logit KL in the anchored configuration "
                                           f"(anchor_tokens={cfg.anchor_tokens}; values not comparable to "
                                           "anchor_tokens=0 runs)")})
    if cfg.optimizer != "adamw":
        meta["distill_optimizer"] = cfg.optimizer
    if cfg.base_fit != "ridge":
        meta["distill_base_fit"] = cfg.base_fit
    if early:  # (fixed_best metadata is unchanged: the artifact digest covers it)
        meta.update({
            "distill_stopping": "early_stop", "distill_lr_schedule": cfg.lr_schedule,
            "distill_es_best_step": str(tracker.best_step),  # optimizer steps done at the best check (0 = base)
            "distill_es_stop_step": str(stop_step), "distill_es_stopped_early": str(stop_step < cfg.steps).lower(),
            "distill_es_curve": tracker.curve_json(),  # {optimizer steps done: held-out KL} for every check
            "distill_es_patience": str(cfg.es_patience), "distill_es_min_delta": str(cfg.es_min_delta),
            "distill_es_eval_every": str(cfg.eval_every),
            "distill_selection": "held-out final-logit KL, early stopping (patience rule)",
        })
    return _artifact(new_layer_maps, meta)
