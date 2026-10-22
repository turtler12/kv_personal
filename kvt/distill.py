"""``ridge_distill`` -- KV-Lingo-style self-distillation of the ridge map (Stage 2).

KV-Lingo ("linear translators trained with self-distillation") is a two-stage method:

* **Stage 1 (init)** is a closed-form linear reconstruction map, but NOT the repo's selected-k ridge map:
  ``learn.py`` (``_learn_ridge_distill``) assigns each target layer its source layers by RELATIVE DEPTH with band
  ``nu`` (``DistillConfig.nu``, default 2; no k selection) and fits the ridge solve (uncentered unless
  ``center_ridge``) on the base docs; that base artifact is passed in as ``base``.
* **Stage 2 (this module)** trains a rank-``distill_rank`` residual on the per-layer linear map weights
  (``distill_rank=0``: the full weights), initialised at the ridge ``coef``, by minimising the forward KL between the
  decode (target) model's next-token logits from its OWN cache (teacher) and from the TRANSLATED cache (student),
  averaged over a continuation window (paper Eq. 3.3). AdamW, no weight decay, grad-clip 1.0 (paper App. E); lr =
  linear warmup over ``warmup_frac`` of ``steps``, then ``lr_schedule`` "cosine" (decay to 0 at ``steps``; default)
  or "constant" (required by ``stopping="early_stop"``). Budgets and data per :class:`DistillConfig` (``data``
  "corpus" = documents; "traces" = task stage 2 in :mod:`kvt.reason_distill`).

This mirrors :func:`kvt.attn_calib.calibrate_artifact`'s shape (learned-stage doc draw, capture, held-out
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
from .resume import crash_point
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
    # Adapter form. "linear" (historical): the low-rank residual x @ A @ B above, folded into W at save time.
    # "mlp": a NON-linear per-token residual y = x @ W0 + gelu(x @ U + b1) @ V (exact erf GELU; hidden width =
    # distill_rank; U ~ N(0, distill_init_std^2), b1 = 0, V = 0 -> training starts exactly at the ridge base). It cannot
    # be folded, so the artifact carries U, b1, V per layer and kind (kvt.mapper.MlpResidual) and every apply path adds
    # it. Needs distill_rank > 0 and no distill_alpha.
    # "full": train the WHOLE base weight matrix W of every target layer and kind directly (a trainable fp32 copy
    # initialised exactly at W0; x_mean / y_mean as the base: frozen unless train_means) -- the distill_rank == 0 path
    # (``trainable_rank``); distill_rank and distill_init_std are then unused. The artifact is the trained W (folded
    # linear maps, the usual format). Needs no distill_alpha.
    adapter: str = "linear"
    # 1015 null-map CONTROL (kvt.runconfig.DistillStage.pair_shuffle): "cross_doc" = stage 1 and stage 2 see mismatched
    # (source doc d, target doc sigma(d)) pairs; sigma = :func:`pair_partner` within the train docs and within the
    # held-out docs. "none" = the normal aligned fit (bitwise unchanged).
    pair_shuffle: str = "none"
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
    distill_docs: int = 200           # FineWeb docs for Stage 2 (vs the base's fit docs: see doc_overlap)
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
    # trace_tokens trace tokens, early stopping by the val-item trace KL) | "reasoning:<corpus>[/<domain>]" (a generic
    # CHAT corpus, kvt/reasoning_corpus.py, instead of FineWeb: train + held-out docs from its rows, held-out = the first
    # heldout_docs rows; everything else -- ridge base, KL objective, stopping, batching -- as for FineWeb)
    data: str = "corpus"
    trace_tokens: int = 0
    # Mixed mapped-prefix lengths (corpus mode): () = every doc's prefix is distill_seq_len - continuation_len (the
    # historical single length). (P1, P2, ...) = doc i (train and held-out, each in its own order) is truncated to
    # P[i % len(P)] + continuation_len tokens: the same drawn docs, a balanced deterministic mix of prefix lengths, the
    # same supervised span after every prefix. distill_seq_len must be >= max(P) + continuation_len.
    prefix_mix: tuple[int, ...] = ()
    # What the supervised span is (corpus mode): "next" = the document's own next continuation_len tokens (historical);
    # "repeat" = a VERBATIM repeat of a span of the mapped prefix (restatement / copy objective: the native teacher copies
    # it, so the KL directly penalises recall errors through the mapped cache). Doc lengths are unchanged; the repeated
    # span starts at a deterministic offset per doc (0 when the prefix is no longer than the span; a shorter prefix
    # is repeated cyclically); "policy" = ON-POLICY: the decode model (B native) SAMPLES the continuation_len tokens
    # after each mapped prefix (raw text, no chat template; Qwen3 non-thinking sampling t 0.7 / top-p 0.8 / top-k 20,
    # each doc its own seeded stream, no stop token) -- the teacher then scores B's own text, as in task trace mode.
    # Sampled spans are stored on disk (KVT_POLICY_STORE, default <mappers>/../policy_cont) so a resumed fit reuses them.
    continuation_source: str = "next"
    # Chat corpora only (data="reasoning:..."). chat_layout "prompt": mapped prefix = the whole user prompt (prompts
    # longer than distill_seq_len - continuation_len are skipped), supervised = the assistant response; "transcript":
    # doc = the whole rendered conversation treated EXACTLY like a FineWeb doc (rows whose transcript reaches
    # max(distill_draw_len, distill_seq_len) tokens, truncated to distill_seq_len, mapped prefix = all but the last
    # continuation_len tokens; prefix_mix / continuation_source as for FineWeb).
    # continuation_mode "fixed": every doc supervises continuation_len tokens (prompt layout: the first continuation_len
    # response tokens; shorter responses skipped); "natural" (prompt layout only): each doc supervises its WHOLE response
    # capped at continuation_len -- its own split. KL normalisation (both modes, and FineWeb): each doc's KL is the mean
    # over ITS supervised positions, the loss / held-out KL the mean over docs (= the task-trace recipe "per-item mean
    # over rows, then mean over items"), so a short response weighs as much as a capped one.
    chat_layout: str = "prompt"
    continuation_mode: str = "fixed"
    # Prompt layout: rows are kept when their response reaches min_response tokens (0 = the mode's default: fixed ->
    # continuation_len, natural -> 1). Arms that must see the SAME rows (fixed vs natural) set the same min_response and
    # the same prompt cap distill_seq_len - continuation_len. continuation_source="policy" in the prompt layout = B's OWN
    # thinking-mode response: sampled after prompt + the chat TAIL ('<|im_end|>\n<|im_start|>assistant\n'; Qwen3
    # thinking sampling t 0.6 / top-p 0.95 / top-k 20), supervised span = TAIL + the sample (continuation_len tokens).
    # With continuation_mode="natural" B samples its WHOLE turn: it stops at <|im_end|> (or <|endoftext|> / the eos;
    # the stop token is kept, exactly like a real assistant turn) or at the cap continuation_len - len(TAIL); supervised
    # span = TAIL + the sample (its own length per doc). Loops are NOT cut (on-policy), only counted. Each doc samples
    # from the same seeded stream as the fixed arm (item_seed(0, doc index); token t uses uniform t whatever the budget).
    min_response: int = 0
    # 1015 round 2 (training against wandering; prompt layout + natural mode only):
    # continuation_source="student" = the MAPPED model's own thinking-mode turn: B samples after [the base map's cache of
    # the prompt (A prefills it, kvt.arm path)] + the chat TAIL, same streams / stop rule / cap as "policy" (which is B
    # native on the whole prompt). heldout_source="student": the held-out docs' supervised spans are ALWAYS the base
    # map's own rollouts, sampled in a separate call (indices 0.. over the held-out prompts) -> arms that share the base
    # and the held-out prompts select checkpoints on the IDENTICAL held-out set. divergence="reverse": the TRAINING loss
    # is KL(student || teacher) (mode seeking); checkpoint selection always uses the forward KL.
    heldout_source: str = "same"
    divergence: str = "forward"
    # 1017 big->small: the TEACHER model (registry short name). None (default, historical) = the decode model B: the KL
    # target is B's next-token distribution with its own cache, and policy continuations are B's own samples. Set
    # (e.g. "8B" for an 8B->1.7B map): the KL target is THIS model's native next-token distribution over the whole
    # sequence (prompt + continuation, its own cache), and every policy continuation (continuation_source="policy") is
    # sampled by THIS model (store key / file name under its name) -- the student is still B decoding the continuation on
    # the mapped cache. Qwen3 models share one tokenizer / vocab, so the logits align (checked at load). Exact-KL
    # objective only: no teacher_topk, no per-layer terms, no student rollouts, no task traces.
    teacher: str | None = None
    # 1017 FUSION (tools/fusion_1017.py): the low-rank correction reads only input features [adapter_skip:] (rows
    # [:adapter_skip] of A are zero and stay zero: their gradient is masked). 0 = every feature (historical).
    adapter_skip: int = 0
    # 1017 round 2, FUSION-CW (scratchpads/1017_bigsmall_critic.md §2.1): CONTEXT-WEIGHTED KL. None (default) = the
    # plain per-doc mean KL (historical). eps in [0, 1]: token t of a doc's continuation weighs
    #   w_t = eps + (1 - eps) * d_t / mean_doc(d),   d_t = KL(T(. | prompt, y<t) || T(. | chat header, y<t))
    # (T = the teacher; the "no-context" pass keeps only the leading '<|im_start|>user\n' header + the continuation),
    # so per doc mean(w) = 1 and the doc loss = sum(w KL) / sum(w). Tokens the teacher predicts without the prompt
    # (style, copied from the continuation) get ~eps. The held-out early-stopping KL uses the same weights.
    cw_eps: float | None = None
    # 1017 round 2, FUSION-anchor (critic §2.4): training loss + anchor_alpha * KL(decode model native || student), the
    # decode model's own next-token distribution over the whole doc (an extra no-grad forward per doc). 0 = off
    # (historical). Held-out early stopping keeps the teacher KL alone.
    anchor_alpha: float = 0.0
    # 1017 round 4, READER-LoRA (tools/fusion_1017.py / self_control_1017.py --decoder-lora): a LoRA (kvt.reason_sft.add_lora:
    # q/k/v/o + MLP projections, alpha = rank, A ~ N(0, .02), B = 0) on the DECODE model, trained jointly with the map on
    # the same loss; the decode model's prefill of its own cache (a dual source) is NOT LoRA'd. 0 = off. The best
    # checkpoint's LoRA is handed back through distill_artifact(extra_out=...) and merged at eval ("<model>+lora:<name>").
    decoder_lora_rank: int = 0
    # 1018 SPLIT layout (scratchpads/1018_bigsmall_iterate.md #1; chat prompt layout, generic-selfstudy rows only):
    # the mapped prefix is only the CONTEXT piece of the prompt ('<|im_start|>user\n' + context + '\n\n', as the
    # eval's ctx split builds it); the decode model runs the instruction + chat tail + continuation natively (with any
    # decoder LoRA), and the KL (training and held-out) covers the continuation only. Chat rows (no instruction): the
    # whole prompt is the context. False = the whole prompt is mapped (historical).
    split_at_context: bool = False
    # freeze_map: the map's parameters are not trained (LoRA-only control on an identity base).
    freeze_map: bool = False
    # 1015 task-trace variants (data="traces"; kvt.runconfig.DistillStage): the answer text ("model" | "gold" |
    # "8b_filt") and the loss over it ("kl" to B native | "ce" through the mapped cache)
    trace_target: str = "model"
    trace_loss: str = "kl"

    def __post_init__(self) -> None:
        from .calibration import DOC_OVERLAP

        if self.adapter not in ("linear", "mlp", "full"):
            raise ValueError(f"DistillConfig: adapter must be 'linear', 'mlp' or 'full', got {self.adapter!r}")
        if self.adapter == "full" and self.distill_alpha is not None:
            raise ValueError("DistillConfig: adapter='full' trains W itself (no low-rank residual): no distill_alpha")
        if self.pair_shuffle not in ("none", "cross_doc"):
            raise ValueError(f"DistillConfig: pair_shuffle must be 'none' or 'cross_doc', got {self.pair_shuffle!r}")
        if self.adapter == "mlp" and (int(self.distill_rank) < 1 or self.distill_alpha is not None):
            raise ValueError("DistillConfig: adapter='mlp' needs distill_rank >= 1 (the hidden width) and no "
                             "distill_alpha")
        if self.continuation_mode not in ("fixed", "natural"):
            raise ValueError(f"DistillConfig: continuation_mode must be 'fixed' or 'natural', got {self.continuation_mode!r}")
        if self.chat_layout not in ("prompt", "transcript"):
            raise ValueError(f"DistillConfig: chat_layout must be 'prompt' or 'transcript', got {self.chat_layout!r}")
        if self.data.startswith("reasoning:"):
            from .reasoning_corpus import parse_data

            parse_data(self.data)
            if self.chat_layout == "prompt":
                if self.prefix_mix or self.distill_draw_len or self.continuation_source not in ("next", "policy",
                                                                                                    "student"):
                    raise ValueError("DistillConfig: a chat corpus in the 'prompt' layout (mapped prefix = the prompt) "
                                     "takes no prefix_mix / distill_draw_len and continuation_source 'next' or "
                                     "'policy'")
                if self.continuation_mode == "fixed" and 0 < self.min_response < self.continuation_len:
                    raise ValueError("DistillConfig: fixed continuation needs min_response 0 or >= continuation_len")
            elif self.continuation_mode != "fixed" or self.min_response:
                raise ValueError("DistillConfig: chat_layout='transcript' takes continuation_mode='fixed', no "
                                 "min_response")
            from .reasoning_corpus import policy_only

            if policy_only(self.data) and (self.chat_layout, self.continuation_mode, self.continuation_source,
                                           self.min_response, self.heldout_source) not in (
                    ("prompt", "natural", "policy", 0, "same"), ("prompt", "natural", "student", 0, "same")):
                raise ValueError(f"DistillConfig: {self.data} has no responses: it needs chat_layout='prompt', "
                                 "continuation_mode='natural', continuation_source='policy', min_response=0, "
                                 "heldout_source='same'")
        elif self.data not in ("corpus", "traces"):
            raise ValueError(f"DistillConfig: data must be 'corpus', 'traces' or 'reasoning:<corpus>[/<domain>]', "
                             f"got {self.data!r}")
        elif self.continuation_mode != "fixed" or self.chat_layout != "prompt" or self.min_response:
            raise ValueError("DistillConfig: continuation_mode / chat_layout / min_response need "
                             "data='reasoning:<corpus>'")

        if self.continuation_source not in ("next", "repeat", "policy", "student"):
            raise ValueError("DistillConfig: continuation_source must be 'next', 'repeat', 'policy' or 'student', "
                             f"got {self.continuation_source!r}")
        if self.heldout_source not in ("same", "student") or self.divergence not in ("forward", "reverse"):
            raise ValueError(f"DistillConfig: heldout_source {self.heldout_source!r} (same|student) / divergence "
                             f"{self.divergence!r} (forward|reverse)")
        if (self.continuation_source == "student" or self.heldout_source == "student") and not (
                self.data.startswith("reasoning:") and self.chat_layout == "prompt" and self.continuation_mode == "natural"):
            raise ValueError("DistillConfig: student rollouts need data='reasoning:...', chat_layout='prompt', "
                             "continuation_mode='natural'")

        if self.teacher is not None and (
                not self.teacher or self.teacher_topk is not None or self.loss_attn_out or self.loss_attn_map
                or self.loss_hidden or self.heldout_source != "same"):
            raise ValueError("DistillConfig: teacher (a model other than the decode model) supports the exact final-logit "
                             "KL only: no teacher_topk, no per-layer loss terms, heldout_source 'same'")

        if self.cw_eps is not None and (not 0.0 <= float(self.cw_eps) <= 1.0 or self.teacher_topk is not None
                                        or self.loss_attn_out or self.loss_attn_map or self.loss_hidden
                                        or self.data == "traces"):
            raise ValueError("DistillConfig: cw_eps in [0, 1], exact final-logit KL only (no top-k / per-layer / traces)")
        if self.anchor_alpha and (self.anchor_alpha < 0 or self.teacher_topk is not None or self.loss_attn_out
                                  or self.loss_attn_map or self.loss_hidden or self.data == "traces"):
            raise ValueError("DistillConfig: anchor_alpha >= 0, exact final-logit KL only")
        if self.adapter_skip and (self.adapter != "linear" or int(self.distill_rank) < 1 or self.adapter_skip < 0):
            raise ValueError("DistillConfig: adapter_skip needs the linear low-rank adapter (rank >= 1)")

        if self.prefix_mix:
            if any(int(p) < 1 for p in self.prefix_mix):
                raise ValueError(f"DistillConfig: prefix_mix lengths must be >= 1, got {self.prefix_mix}")
            if max(self.prefix_mix) + self.continuation_len > self.distill_seq_len:
                raise ValueError(f"DistillConfig: max(prefix_mix) + continuation_len = "
                                 f"{max(self.prefix_mix) + self.continuation_len} > distill_seq_len {self.distill_seq_len}")
        from .early_stop import validate

        if self.doc_overlap not in DOC_OVERLAP:
            raise ValueError(f"DistillConfig: doc_overlap must be one of {DOC_OVERLAP}, got {self.doc_overlap!r}")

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

    @property
    def trainable_rank(self) -> int:
        """The adapter rank the trainer uses: 0 (= train the full W) for adapter='full', else distill_rank."""
        return 0 if self.adapter == "full" else int(self.distill_rank)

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


# --------------------------------------------------------------------------------------------
# Pure tensor helpers (unit-tested on synthetic data; no model dependency).
# These mirror kvt.attn_calib._reconstruct_layer_affine / _reslice_layer_affine deliberately so
# ridge_distill stays decoupled from that actively-edited module.
# --------------------------------------------------------------------------------------------

def pair_partner(n: int) -> list[int]:
    """The null-map pairing: doc i is paired with doc (i + 1) mod n (a derangement for n >= 2)."""
    if n < 2:
        raise ValueError("pair_shuffle needs at least 2 documents per block")
    return [(i + 1) % n for i in range(n)]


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


def full_reverse_kl(teacher_logits: Any, student_logits: Any) -> Any:
    """Exact reverse KL(student || teacher) over the full vocab, averaged over positions (1015 round 2, mode seeking)."""
    import torch

    tp = torch.log_softmax(teacher_logits.float(), dim=-1)
    sp = torch.log_softmax(student_logits.float(), dim=-1)
    return (sp.exp() * (sp - tp)).sum(-1).mean()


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
            layer_maps=tuple(layer_maps), source_kv_heads=int(key_moments.source_kv_heads),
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
    from .mapper import _check_pair_axes

    _check_pair_axes(source_keys, target_keys)  # batch/seq equal, head_dim equal; KV head counts may differ
    n_tgt = int(target_keys.shape[0])
    n_kv = int(source_keys.shape[2])  # the artifact records the SOURCE kv heads (target heads = len(key_maps))
    head_dim = int(target_keys.shape[4])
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
    rank>0 freezes W0 (``coefs``) and trains only the low-rank residual A@B (B init 0 => starts at the base).
    ``cfg.adapter == "mlp"``: ``lora[key] = (U, b1, V)`` (the non-linear residual gelu(x U + b1) V, V init 0).
    ``cfg.adapter == "full"``: the rank==0 path whatever distill_rank (``cfg.trainable_rank``)."""

    import torch

    rank = 0 if getattr(cfg, "adapter", "linear") == "full" else int(cfg.distill_rank)  # == cfg.trainable_rank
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
                skip = int(getattr(cfg, "adapter_skip", 0) or 0)
                if skip:  # FUSION: the correction ignores the first `skip` input features (A rows zero, frozen)
                    with torch.no_grad():
                        a[:skip].zero_()
                    a.register_hook(lambda g, s=skip: torch.cat([torch.zeros_like(g[:s]), g[s:]]))
                if getattr(cfg, "adapter", "linear") == "mlp":  # (U, b1, V): same U init draw as the linear A
                    b1 = torch.zeros(rank, device=train_dev).requires_grad_(True)
                    lora[(li, kind)] = (a, b1, b)
                    params += [a, b1, b]
                else:
                    lora[(li, kind)] = (a, b)
                    params += [a, b]
            else:
                coef = coef.clone().requires_grad_(True)
                params.append(coef)
            coefs[(li, kind)] = coef
            means[(li, kind)] = (x_mean, y_mean)
    return params, coefs, lora, means


def adapter_maps(head_maps: tuple[LinearHeadMap, ...], coef: Any, y_mean: Any, entry: Any, *, rank: int,
                 cfg: DistillConfig, head_dim: int) -> tuple[tuple[LinearHeadMap, ...], Any]:
    """One layer + kind of a trained state as ``(head maps, MlpResidual | None)``: linear adapters fold into the head
    weights (W0 + scale * A @ B; rank 0: ``entry`` is the full coef); the mlp adapter keeps W0 in the head maps and
    returns its (U, b1, V) as a :class:`kvt.mapper.MlpResidual` (detached, on the CPU)."""
    from .mapper import MlpResidual

    if rank > 0 and getattr(cfg, "adapter", "linear") == "mlp":
        u, b1, v = entry
        mlp = MlpResidual(up=u.detach().cpu().contiguous(), bias=b1.detach().cpu().contiguous(),
                          down=v.detach().cpu().contiguous())
        return reslice_layer_affine(head_maps, coef.detach(), y_mean.detach(), head_dim), mlp
    if rank > 0:
        a, b = entry
        scale = 1.0 if cfg.distill_alpha is None else cfg.distill_alpha / rank
        eff = coef.detach() + scale * (a.detach() @ b.detach())
    else:
        eff = entry.detach()
    return reslice_layer_affine(head_maps, eff, y_mean.detach(), head_dim), None


def saved_map_state(art: TransferMapArtifact, cfg: DistillConfig, train_dev: Any) -> tuple[DistillConfig, dict, dict]:
    """A SAVED linear map (a fitted mapper file: the low-rank adapter already folded into W = W0 + A @ B) as the
    training objective's state, for scoring it with the fit's own held-out check (tools/heldout_kl.py):
    ``(cfg', coefs, means)`` with ``cfg'`` = ``cfg`` on the rank-0 ("full") path, so :class:`DocObjective` maps
    ``(x - x_mean) @ W + y_mean`` in fp32 (no grad; pass ``lora={}``). ``coefs`` / ``means`` are keyed by
    ``(layer index, kind)`` with the values :func:`init_trainable` would build from ``art``. An mlp adapter artifact
    (W0 + a non-linear residual) is refused."""

    import torch

    if any(lm.key_mlp is not None or lm.value_mlp is not None for lm in art.layer_maps):
        raise ValueError("saved_map_state: mlp-adapter artifacts are not supported (linear maps only)")
    cfg0 = replace(cfg, adapter="full", distill_alpha=None, adapter_skip=0, train_means=False)
    coefs: dict[tuple[int, str], Any] = {}
    means: dict[tuple[int, str], tuple[Any, Any]] = {}
    for li, lm in enumerate(art.layer_maps):
        for kind, head_maps in (("key", lm.key_maps), ("value", lm.value_maps)):
            x_mean, coef, y_mean = reconstruct_layer_affine(head_maps)
            coefs[(li, kind)] = coef.to(train_dev, torch.float32)
            means[(li, kind)] = (x_mean.to(train_dev, torch.float32), y_mean.to(train_dev, torch.float32))
    return cfg0, coefs, means


def clone_state(state: dict) -> dict:
    """Detached copy of a ``{key: tensor | tuple of tensors}`` trainable state (checkpoint snapshots)."""
    return {k: (tuple(t.detach().clone() for t in v) if isinstance(v, tuple) else v.detach().clone())
            for k, v in state.items()}


class ZStats:
    """Non-linearity diagnostic of the mlp adapter: the pre-activation z = x_c @ U + b1 over the mapped positions,
    per (layer, kind): std and the fraction of |z| > 1 (GELU is ~linear, z/2, for |z| << 1). Accumulated while the
    held-out KL is computed; ``summary()`` = per kind, averaged over layers."""

    def __init__(self) -> None:
        self.acc: dict[tuple[int, str], Any] = {}  # [sum z, sum z^2, count |z| > 1, count] (float64, on device)

    def add(self, layer: int, kind: str, z: Any) -> None:
        import torch

        z = z.detach().double()
        row = torch.stack([z.sum(), z.pow(2).sum(), (z.abs() > 1).sum().double(),
                           torch.tensor(float(z.numel()), dtype=torch.float64, device=z.device)])
        key = (layer, kind)
        self.acc[key] = row if key not in self.acc else self.acc[key] + row

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        acc = {key: row.tolist() for key, row in self.acc.items()}  # (one host copy per layer and kind)
        for kind in ("key", "value"):
            rows = [a for (_l, k), a in acc.items() if k == kind and a[3] > 0]
            if not rows:
                continue
            stds = [math.sqrt(max(0.0, a[1] / a[3] - (a[0] / a[3]) ** 2)) for a in rows]
            fracs = [a[2] / a[3] for a in rows]
            out[kind] = {"z_std": round(sum(stds) / len(stds), 6), "frac_abs_gt1": round(sum(fracs) / len(fracs), 6),
                         "layers": len(rows)}
        return out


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
                 train_dev: Any, rt_dtype: Any, teacher_model: Any = None) -> None:
        import torch

        from .decode import model_device
        from .modeling import QwenRotaryAdapter

        self.torch = torch
        self.source_model, self.target_model, self.cfg = source_model, target_model, cfg
        self.coefs, self.lora, self.means, self.teacher, self.plc = coefs, lora, means, teacher, plc
        self.rank = 0 if getattr(cfg, "adapter", "linear") == "full" else int(cfg.distill_rank)  # trainable_rank
        self.mlp = self.rank > 0 and getattr(cfg, "adapter", "linear") == "mlp"
        self.z_stats: ZStats | None = None  # set while held-out checks run (mlp adapter: non-linearity diagnostic)
        self.cont_len = cfg.continuation_len
        self.train_dev, self.rt_dtype = train_dev, rt_dtype
        self.src_dev, self.tgt_dev = model_device(source_model), model_device(target_model)
        # teacher_model (DistillConfig.teacher): the model whose native pass over the whole doc is the KL target;
        # None = the target (decode) model itself (historical, the identical calls).
        self.teacher_model = target_model if teacher_model is None else teacher_model
        self.teacher_dev = self.tgt_dev if teacher_model is None else model_device(teacher_model)
        self.src_rotary, self.tgt_rotary = QwenRotaryAdapter(source_model), QwenRotaryAdapter(target_model)
        if getattr(cfg, "key_renorm", False):  # the receiver's k_norm invariant (Qwen3 only; ERNIE has no k_norm)
            from .arch import require_k_norm

            require_k_norm(target_model, "DistillConfig.key_renorm")
        self.ordered = sorted(base.layer_maps, key=lambda m: m.target_layer)
        # multi-GPU target (accelerate device_map, e.g. mistral-128B): mapped layer i lives on target layer i's device
        # (its prefix-cache layer concatenates the student's new keys there); one device: None = everything on tgt_dev
        from .decode import layer_devices

        devs = layer_devices(target_model)
        self.cache_devs = [devs[lm.target_layer] for lm in self.ordered] if len(set(devs)) > 1 else None
        self.n_kv, self.head_dim = base.source_kv_heads, base.head_dim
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
        # Speed knobs (every one exact: the same tensors / floats as the default path; tests/kvt/test_distill_speed.py):
        # * KVT_TEACHER_MEMO_GPU_GB (default 0): memoised teachers live on the train device up to this budget (no
        #   host->device copy per held-out check); the rest stay in host RAM under KVT_TEACHER_MEMO_GB.
        # * KVT_HELDOUT_SRC_CACHE_GB (default 0): the frozen source model's content cache of each held-out doc is
        #   computed once and kept on the train device up to this budget (every check reuses it).
        # * KVT_DISTILL_RECOMPUTE=0 (default 1): no activation recompute in backward (student layers, map) -- more
        #   GPU memory, ~1 fewer student forward per training doc.
        # * memo_ids (set by distill_artifact): only docs that are evaluated again are memoised (a 1-pass run never
        #   revisits a training doc, so copying its teacher to the host is pure overhead).
        # * doc_rows (set by distill_artifact): every doc's token ids uploaded to the device once (equal lengths).
        self.teacher_memo_gpu_budget = float(os.environ.get("KVT_TEACHER_MEMO_GPU_GB", "0")) * 2**30
        self.teacher_memo_gpu_bytes = 0
        self.src_cache_budget = float(os.environ.get("KVT_HELDOUT_SRC_CACHE_GB", "0")) * 2**30
        self.src_cache: dict[int, list[CacheLayer]] = {}
        self.src_cache_bytes = 0
        self.src_cache_ids: set[int] = set()
        self.recompute = os.environ.get("KVT_DISTILL_RECOMPUTE", "1") != "0"
        self.memo_ids: set[int] | None = None
        self.doc_rows: Any = None
        # doc_conts (set by distill_artifact for continuation_mode="natural"): doc index -> its supervised length (the
        # doc's last doc_conts[di] tokens); None = every doc supervises cont_len (the historical path, unchanged).
        self.doc_conts: list[int] | None = None
        # src_partner (pair_shuffle="cross_doc", set by distill_artifact): doc index -> the OTHER doc whose tokens the
        # source model prefills for this doc's mapped prefix (same length); None = the doc itself (aligned, default).
        self.src_partner: dict[int, list[int]] | None = None
        self.reverse = getattr(cfg, "divergence", "forward") == "reverse"  # training loss KL(student || teacher)
        # context weighting (cfg.cw_eps; set by distill_artifact): the chat header kept in the no-context teacher pass,
        # and the per-doc weights (computed once per doc, exact: two deterministic no-grad teacher forwards)
        self.cw_eps = getattr(cfg, "cw_eps", None)
        self.cw_header: list[int] = []
        self.cw_memo: dict[int, Any] = {}
        self.doc_masks: dict[int, Any] | None = None  # split_at_context: per-doc 0/1 KL mask over the decode-side span

    def context_weights(self, doc: list[int], cont_len: int, t_logits: Any) -> Any:
        """w_t = eps + (1 - eps) d_t / mean(d) over the doc's last ``cont_len`` tokens (cfg.cw_eps), d_t = KL(teacher with
        the prompt || teacher on [chat header] + continuation), on the train device."""
        torch = self.torch
        split = len(doc) - cont_len
        hdr = self.cw_header if doc[:len(self.cw_header)] == self.cw_header and len(self.cw_header) <= split else []
        ids = torch.tensor([hdr + doc[split:]], device=self.teacher_dev, dtype=torch.long)
        with torch.no_grad():
            t0 = self.teacher_model(input_ids=ids, use_cache=False, logits_to_keep=cont_len).logits[0, -cont_len:, :]
            tp = torch.log_softmax(t_logits.to(self.train_dev).float(), dim=-1)
            d = (tp.exp() * (tp - torch.log_softmax(t0.to(self.train_dev).float(), dim=-1))).sum(-1)
        eps = float(self.cw_eps)
        return eps + (1.0 - eps) * d / d.mean().clamp_min(1e-8)

    def _anchored(self, loss: Any, doc: list[int], di: int | None, cont_len: int, student_logits: Any,
                  pure_kl: bool) -> Any:
        """+ anchor_alpha * KL(decode model native over the whole doc || student) on training losses (cfg.anchor_alpha)."""
        alpha = float(getattr(self.cfg, "anchor_alpha", 0.0) or 0.0)
        if pure_kl or not alpha:
            return loss
        with self.torch.no_grad():
            native = self.target_model(input_ids=self._ids(doc, di, 0, len(doc), self.tgt_dev), use_cache=False,
                                       logits_to_keep=cont_len).logits[0, -cont_len:, :]
        return loss + alpha * full_forward_kl(native.to(self.train_dev), student_logits)

    def _kl_weights(self, doc: list[int], di: int | None, cont_len: int, t_logits: Any, pure_kl: bool) -> Any:
        """The KL position weights: cw (when cfg.cw_eps is set: training AND held-out checks), else pos_weight
        (training only; kvt/reason_distill.py), else None."""
        mask = self.doc_masks.get(di) if (self.doc_masks is not None and di is not None) else None
        if mask is not None and self.cw_eps is None:  # split layout: KL over the continuation rows only
            return mask
        if self.cw_eps is None:
            return None if pure_kl else getattr(self, "pos_weight", None)
        w = self.cw_memo.get(di) if di is not None else None
        if w is None:
            w = self.context_weights(doc, cont_len, t_logits)
            if di is not None:
                self.cw_memo[di] = w
        return w if mask is None else w * mask.to(w.device)

    def cont_of(self, di: int | None) -> int:
        """Supervised length (the doc's last N tokens) of doc ``di``."""
        if self.doc_conts is None or di is None:
            return self.cont_len
        return self.doc_conts[di]

    def memo_put(self, di: int, t_logits: Any) -> bool:
        """Memoise one doc's teacher logits: on the train device while KVT_TEACHER_MEMO_GPU_GB allows, else on the
        host while KVT_TEACHER_MEMO_GB allows. False = not memoised (budgets full)."""
        nbytes = t_logits.numel() * t_logits.element_size()
        if self.teacher_memo_gpu_bytes + nbytes <= self.teacher_memo_gpu_budget:
            self.teacher_memo[di] = t_logits.detach().to(self.train_dev, copy=True)
            self.teacher_memo_gpu_bytes += nbytes
            return True
        if self.teacher_memo_bytes + nbytes <= self.teacher_memo_budget:
            self.teacher_memo[di] = t_logits.detach().to("cpu", copy=True)
            self.teacher_memo_bytes += nbytes
            return True
        return False

    def _ids(self, doc: list[int], di: int | None, lo: int, hi: int, device: Any) -> Any:
        """Token ids doc[lo:hi] as a [1, hi-lo] long tensor on ``device`` (from the uploaded rows when present)."""
        if self.doc_rows is not None and di is not None:
            return self.doc_rows[di, lo:hi].unsqueeze(0).to(device)
        return self.torch.tensor([doc[lo:hi]], device=device, dtype=self.torch.long)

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
            if self.mlp:  # + non-linear residual gelu(x U + b1) V (differentiable)
                u, b1, v = self.lora[(layer, kind)]
                z = centered @ u + b1
                if self.z_stats is not None:
                    self.z_stats.add(layer, kind, z)
                flat = flat + torch.nn.functional.gelu(z) @ v
            elif rank > 0:  # + low-rank residual A@B (differentiable), optionally scaled alpha / r
                a, b = self.lora[(layer, kind)]
                scale = 1.0 if self.cfg.distill_alpha is None else self.cfg.distill_alpha / rank
                flat = flat + scale * ((centered @ a) @ b)
            bsz, s = flat.shape[0], flat.shape[1]
            # target kv heads = output width / head_dim (1018: may differ from the source's n_kv, e.g. ERNIE 2 -> 4)
            heads = flat.view(bsz, s, flat.shape[-1] // self.head_dim, self.head_dim).permute(0, 2, 1, 3)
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

    def to_cache_devices(self, mapped: list[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
        """Mapped (key, value) pairs (ascending target layer) on the student's cache devices: ``tgt_dev`` on one device
        (the historical ``.to(tgt_dev)``), else each target layer's own device (autograd copies across devices)."""
        if self.cache_devs is None:
            return [(k.to(self.tgt_dev), v.to(self.tgt_dev)) for k, v in mapped]
        return [(k.to(d), v.to(d)) for (k, v), d in zip(mapped, self.cache_devs, strict=True)]

    def map_cache(self, src_layers: list[CacheLayer], positions: Any) -> list[tuple[Any, Any]]:
        """All target layers (ascending target layer); each recomputed in backward when grad is on."""

        from torch.utils.checkpoint import checkpoint

        if not self.torch.is_grad_enabled() or not self.recompute:
            return [self.map_layer(lm, src_layers, positions) for lm in self.ordered]
        return [tuple(checkpoint(self.map_layer, lm, src_layers, positions, use_reentrant=False))
                for lm in self.ordered]

    def source_layers(self, prefix: list[int], di: int | None = None) -> list[CacheLayer]:
        """The source model's RoPE-free content cache of ``prefix`` on the train device (no grad). Held-out docs
        (``src_cache_ids``) are computed once and reused while KVT_HELDOUT_SRC_CACHE_GB allows (the source model is
        frozen and its forward is deterministic, so the cached tensors are the recomputed ones)."""

        if di is not None and di in self.src_cache:
            return self.src_cache[di]
        layers = self._source_layers(prefix, di)
        if di is not None and di in self.src_cache_ids and self.src_cache_budget > 0:
            nbytes = sum(t.numel() * t.element_size() for cl in layers for t in (cl.keys, cl.values))
            if self.src_cache_bytes + nbytes <= self.src_cache_budget:
                self.src_cache[di] = layers
                self.src_cache_bytes += nbytes
        return layers

    def _source_layers(self, prefix: list[int], di: int | None) -> list[CacheLayer]:
        from .cache_adapter import to_legacy_cache

        torch = self.torch
        if self.src_partner is not None and di is not None:  # null-map control: the partner doc's prefix tokens
            prefix_ids = self._ids(self.src_partner[di], None, 0, len(prefix), self.src_dev)
        else:
            prefix_ids = self._ids(prefix, di, 0, len(prefix), self.src_dev)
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

    def _source_layers_batch(self, prefixes: list[list[int]], dis: list[int]) -> list[CacheLayer]:
        """Batched :meth:`_source_layers` of equal-length prefixes -> CacheLayers with batch dim len(prefixes)."""
        from .cache_adapter import to_legacy_cache

        torch = self.torch
        if self.src_partner is not None:  # null-map control: the partner docs' prefix tokens
            ids = torch.cat([self._ids(self.src_partner[di], None, 0, len(p), self.src_dev)
                             for p, di in zip(prefixes, dis)])
        else:
            ids = torch.cat([self._ids(p, di, 0, len(p), self.src_dev) for p, di in zip(prefixes, dis)])
        with torch.no_grad():
            src_out = self.source_model(input_ids=ids, use_cache=True, logits_to_keep=1)
        legacy = to_legacy_cache(src_out.past_key_values)
        del src_out
        positions = torch.arange(ids.shape[1], device=self.src_dev)
        return [CacheLayer(keys=self.src_rotary.strip_keys(key.float(), positions).to(self.train_dev, self.rt_dtype),
                           values=value.to(self.train_dev, self.rt_dtype)) for key, value in legacy]

    def loss_many(self, docs: list[list[int]], dis: list[int], pure_kl: bool = False) -> list[Any]:
        """Per-doc losses of several EQUAL-LENGTH docs computed as one batch (source prefill, map, student pass and the
        teacher pass of the docs without a memoised teacher), the KL still per doc. Same math as :meth:`loss` per doc;
        equal up to float tolerance (batched kernels). Falls back to the per-doc loss for per-layer objectives, top-k
        teachers, unequal lengths or a single doc."""
        torch = self.torch
        if (len(docs) == 1 or self.per_layer or self.teacher is not None or len({len(d) for d in docs}) > 1
                or self.cw_eps is not None or getattr(self.cfg, "anchor_alpha", 0.0) or self.doc_masks is not None
                or len({self.cont_of(di) for di in dis}) > 1):
            return [self.loss(d, di, pure_kl) for d, di in zip(docs, dis)]
        from .calibration import split_prefix_continuation

        cfg, cont_len, train_dev, tgt_dev = self.cfg, self.cont_of(dis[0]), self.train_dev, self.tgt_dev
        _p, _c, split = split_prefix_continuation(docs[0], cont_len)
        bsz = len(docs)
        # ---- source content caches: cached held-out docs reused, the rest prefilled as ONE batch ----
        missing = [i for i, di in enumerate(dis) if di not in self.src_cache]
        per_doc: dict[int, list[CacheLayer]] = {}
        batch_layers = None
        if missing:
            batch_layers = self._source_layers_batch([docs[i][:split] for i in missing], [dis[i] for i in missing])
            for j, i in enumerate(missing):
                if dis[i] in self.src_cache_ids and self.src_cache_budget > 0:
                    one = [CacheLayer(keys=cl.keys[j:j + 1].clone(), values=cl.values[j:j + 1].clone())
                           for cl in batch_layers]
                    nbytes = sum(t.numel() * t.element_size() for cl in one for t in (cl.keys, cl.values))
                    if self.src_cache_bytes + nbytes <= self.src_cache_budget:
                        self.src_cache[dis[i]] = one
                        self.src_cache_bytes += nbytes
        if len(missing) == bsz:
            src_layers = batch_layers
        else:
            pos = {i: j for j, i in enumerate(missing)}
            for i, di in enumerate(dis):
                per_doc[i] = (self.src_cache[di] if i not in pos else
                              [CacheLayer(keys=cl.keys[pos[i]:pos[i] + 1], values=cl.values[pos[i]:pos[i] + 1])
                               for cl in batch_layers])
            src_layers = [CacheLayer(keys=torch.cat([per_doc[i][li].keys for i in range(bsz)]),
                                     values=torch.cat([per_doc[i][li].values for i in range(bsz)]))
                          for li in range(len(per_doc[0]))]
        mapped = self.map_cache(src_layers, torch.arange(split, device=train_dev))
        cache = prefix_cache(self.to_cache_devices(mapped))
        del mapped, src_layers, batch_layers, per_doc
        cont_tokens = torch.cat([self._ids(d, di, split, split + cont_len, tgt_dev) for d, di in zip(docs, dis)])
        cont_positions = torch.arange(split, split + cont_len, device=tgt_dev)
        with recompute_layers_in_backward(self.target_model, enabled=torch.is_grad_enabled() and self.recompute):
            student = self.target_model(
                input_ids=cont_tokens, past_key_values=cache, cache_position=cont_positions,
                position_ids=cont_positions.unsqueeze(0).expand(bsz, -1), use_cache=True,
            )
        student_logits = student.logits.to(train_dev)  # [B, m, vocab]
        del student, cache
        # ---- teachers: memo hits, the rest as ONE batch (no grad) ----
        t_of: dict[int, Any] = {}
        need = [i for i, di in enumerate(dis) if di not in self.teacher_memo]
        for i, di in enumerate(dis):
            if di in self.teacher_memo:
                self.teacher_memo_hits += 1
                t_of[i] = self.teacher_memo[di].to(train_dev)
        if need:
            full = torch.cat([self._ids(docs[i], dis[i], 0, len(docs[i]), self.teacher_dev) for i in need])
            with torch.no_grad():
                t_out = self.teacher_model(input_ids=full, use_cache=False, logits_to_keep=cont_len)
            for j, i in enumerate(need):
                t_logits = t_out.logits[j, -cont_len:, :]
                if self.memo_ids is None or dis[i] in self.memo_ids:
                    self.memo_put(dis[i], t_logits)
                t_of[i] = t_logits.to(train_dev)
            del t_out
        weights = None if pure_kl else getattr(self, "pos_weight", None)
        out = []
        for i in range(bsz):
            kl = (full_reverse_kl(t_of[i], student_logits[i]) if self.reverse and not pure_kl
                  else full_forward_kl(t_of[i], student_logits[i], weights))
            out.append(kl if pure_kl else (cfg.loss_kl * kl if cfg.loss_kl > 0 else torch.zeros((), device=train_dev)))
        return out

    def loss(self, doc: list[int], di: int, pure_kl: bool = False) -> Any:
        """Training loss for one doc. pure_kl=True returns the plain final-logit KL instead (checkpoint
        selection uses it for EVERY objective, so runs differ only in what they train on)."""

        from .calibration import split_prefix_continuation

        torch, cfg, cont_len, plc, per_layer = self.torch, self.cfg, self.cont_of(di), self.plc, self.per_layer
        train_dev, tgt_dev, teacher = self.train_dev, self.tgt_dev, self.teacher
        _prefix, _cont, split = split_prefix_continuation(doc, cont_len)
        src_layers = self.source_layers(doc[:split], di)
        mapped = self.map_cache(src_layers, torch.arange(split, device=train_dev))
        cache = prefix_cache(self.to_cache_devices(mapped))
        del mapped, src_layers  # still referenced by the cache / the map's checkpoints as needed
        cont_tokens = self._ids(doc, di, split, split + cont_len, tgt_dev)
        cont_positions = torch.arange(split, split + cont_len, device=tgt_dev)
        if per_layer:
            plc.start(slice(0, cont_len))
        try:
            with recompute_layers_in_backward(self.target_model,
                                              enabled=torch.is_grad_enabled() and not per_layer and self.recompute):
                student = self.target_model(
                    input_ids=cont_tokens, past_key_values=cache,
                    cache_position=cont_positions, position_ids=cont_positions.unsqueeze(0), use_cache=True,
                )
        finally:
            s_capt = plc.stop() if per_layer else None
        student_logits = student.logits[0].to(train_dev)  # [m, vocab]
        del student, cache
        if teacher is None and not per_layer and di in self.teacher_memo:  # exact KL from the memoised teacher
            self.teacher_memo_hits += 1
            kl = (full_reverse_kl(self.teacher_memo[di].to(train_dev), student_logits) if self.reverse and not pure_kl
                  else full_forward_kl(self.teacher_memo[di].to(train_dev), student_logits,
                                       self._kl_weights(doc, di, cont_len, self.teacher_memo[di], pure_kl)))
            return kl if pure_kl else self._anchored(cfg.loss_kl * kl if cfg.loss_kl > 0 else torch.zeros(
                (), device=train_dev), doc, di, cont_len, student_logits, pure_kl)
        if teacher is None or per_layer:  # teacher pass on the fly (exact KL and/or per-layer targets)
            full_doc = self._ids(doc, di, 0, len(doc), self.teacher_dev)
            if per_layer:
                plc.start(slice(split, split + cont_len))
            try:
                with torch.no_grad():
                    t_out = self.teacher_model(input_ids=full_doc, use_cache=False, logits_to_keep=cont_len)
            finally:
                t_capt = plc.stop() if per_layer else None
            if teacher is None:  # logits of positions [split, split + cont_len) = the last cont_len
                t_logits = t_out.logits[0, -cont_len:, :]
                if not per_layer and (self.memo_ids is None or di in self.memo_ids):
                    self.memo_put(di, t_logits)
                kl = (full_reverse_kl(t_logits.to(train_dev), student_logits) if self.reverse and not pure_kl
                      else full_forward_kl(t_logits.to(train_dev), student_logits,
                                           self._kl_weights(doc, di, cont_len, t_logits, pure_kl)))
            else:
                top_i, top_p = teacher[di]
                kl = topk_forward_kl(top_i.to(train_dev), top_p.to(train_dev), student_logits)
            del t_out
            if pure_kl:
                if per_layer:  # log the per-layer term on held-out docs too
                    self.terms_log["layer"] = self.terms_log.get("layer", 0.0) + float(plc.loss(t_capt, s_capt))
                return kl
            loss = cfg.loss_kl * kl if cfg.loss_kl > 0 else torch.zeros((), device=train_dev)
            loss = self._anchored(loss, doc, di, cont_len, student_logits, pure_kl)
            if per_layer:
                loss = loss + plc.loss(t_capt, s_capt)
            return loss
        top_i, top_p = teacher[di]
        return topk_forward_kl(top_i.to(train_dev), top_p.to(train_dev), student_logits)


@dataclass
class DistillData:
    """The learned stage's documents and models, as :func:`distill_artifact` uses them (built by
    :func:`prepare_distill_data`): ``all_docs = [*train_docs, *heldout_docs]``; ``conts`` = per-doc supervised lengths
    (the doc's last N tokens; None = ``continuation_len`` each); ``split_masks`` = split_at_context KL masks."""

    source: Any
    target: Any
    tmodel: Any
    teacher_name: str
    train_docs: list
    heldout_docs: list
    conts: list | None
    split_masks: dict | None
    policy_stats: dict | None

    @property
    def n_train(self) -> int:
        return len(self.train_docs)

    @property
    def all_docs(self) -> list:
        return [*self.train_docs, *self.heldout_docs]


def prepare_distill_data(prefill: str, decode: str, base: Any, cfg: DistillConfig, spec: Any, *, device: str,
                         dtype: str, models: tuple | None = None) -> DistillData:
    """The fit's train / held-out documents and the loaded models (source, decode, teacher): the exact code path of
    :func:`distill_artifact` (shared with tools/heldout_kl.py). ``models = (source, target, teacher)`` reuses already
    loaded models (``load_model`` results) instead of loading them. ``base`` is read only by student rollouts
    (``continuation_source`` / ``heldout_source`` = "student")."""

    import torch

    from .registry import FINEWEB, load_model

    cont_len = cfg.continuation_len

    # ---- distill docs vs the base fit's train+selection docs per cfg.doc_overlap: "exclude" (default) = disjoint BY
    # IDENTITY; "allow" = the first docs of the stream in key order, base docs included. Held-out block FIRST
    # (fixed as distill_docs varies). The stream is PINNED to FineWeb generic text, except the opt-in
    # eval-matched corpora, which distill on the same corpus (kvt/evalmatched.py). ----
    from .calibration import disjoint_docs
    from .evalmatched import is_evalmatched

    # the source model: its tokenizer draws the docs, then it stays resident
    tok = load_model(prefill, device=device, dtype=dtype) if models is None else models[0]
    conts: list[int] | None = None  # per-doc supervised lengths (continuation_mode="natural"); None = cont_len each
    policy_stats: dict | None = None  # chat policy + natural: sampled-turn lengths (stopped / capped / loops)
    thinking: list[bool] | None = None  # per-doc thinking flags (prompts-only chat corpora); None = all thinking-on
    if cfg.data.startswith("reasoning:"):  # a generic chat corpus instead of FineWeb (kvt/reasoning_corpus.py)
        from .reasoning_corpus import distill_docs as chat_docs
        from .reasoning_corpus import row_thinking

        train_docs, heldout_docs, train_conts, heldout_conts = chat_docs(
            cfg.data, tok.tokenizer, n_train=cfg.distill_docs, n_heldout=cfg.heldout_docs, cont_len=cont_len,
            max_len=cfg.distill_seq_len, mode=cfg.continuation_mode, layout=cfg.chat_layout,
            draw_len=cfg.distill_draw_len, min_response=cfg.min_response)
        flags = row_thinking(cfg.data, n_train=cfg.distill_docs, n_heldout=cfg.heldout_docs)
        if cfg.max_train_docs is not None:
            train_docs, train_conts = train_docs[: cfg.max_train_docs], train_conts[: cfg.max_train_docs]
        if flags is not None:  # per-row thinking flags (generic-selfstudy), in [*train_docs, *heldout_docs] order
            thinking = [*flags[0][: len(train_docs)], *flags[1]]
        if cfg.continuation_mode == "natural":
            conts = [*train_conts, *heldout_conts]
        print(f"distill {prefill}->{decode}: data {cfg.data} layout {cfg.chat_layout} continuation "
              f"{cfg.continuation_mode} {cont_len}: {len(train_docs)}+{len(heldout_docs)} docs, tokens "
              f"{min(map(len, train_docs + heldout_docs))}-{max(map(len, train_docs + heldout_docs))}, supervised "
              f"{sum(train_conts + heldout_conts)} tokens", flush=True)
    else:
        stream = spec.dataset if is_evalmatched(spec.dataset) else FINEWEB
        train_docs, heldout_docs = disjoint_docs(
            spec, tok.tokenizer, length=cfg.distill_seq_len, n_train=cfg.distill_docs, n_heldout=cfg.heldout_docs,
            dataset=stream, draw_length=cfg.distill_draw_len, heldout_first=True, overlap=cfg.doc_overlap)
        if cfg.max_train_docs is not None:
            train_docs = train_docs[: cfg.max_train_docs]
    if cfg.prefix_mix:  # doc i -> prefix_mix[i % n] + continuation tokens (train and held-out each in their own order)
        mix = [int(p) for p in cfg.prefix_mix]
        train_docs = [d[: mix[i % len(mix)] + cont_len] for i, d in enumerate(train_docs)]
        heldout_docs = [d[: mix[i % len(mix)] + cont_len] for i, d in enumerate(heldout_docs)]
    if cfg.continuation_source == "repeat":  # supervised span = a verbatim repeat of a span of the prefix
        train_docs = [repeat_continuation(d, cont_len, i) for i, d in enumerate(train_docs)]
        heldout_docs = [repeat_continuation(d, cont_len, i) for i, d in enumerate(heldout_docs)]
    n_train = len(train_docs)
    if n_train == 0:
        raise ValueError("no distill training docs after the disjoint split; raise distill_docs")
    if conts is not None:
        bad = [i for i, d in enumerate([*train_docs, *heldout_docs]) if not 1 <= conts[i] < len(d)]
        if bad:
            raise ValueError(f"natural continuation: doc {bad[0]} has no prefix before its supervised span")
    seq = min(len(d) for d in train_docs)
    if conts is None and cont_len >= seq:
        raise ValueError(f"continuation_len {cont_len} must be < doc length {seq}")

    if models is not None:  # preloaded (source, decode model, teacher model) -- tools/heldout_kl.py
        target, tmodel = models[1], models[2]
        teacher_name = cfg.teacher or decode
    else:
        target = load_model(decode, device=device, dtype=dtype)
        # Teacher (cfg.teacher; default = the decode model, the historical path, unchanged): KL target + policy sampler.
        teacher_name = cfg.teacher or decode
        if teacher_name == decode:
            tmodel = target
        elif teacher_name == prefill:
            tmodel = tok  # the already-resident source model (big->small: the 8B prefills AND teaches)
        elif hasattr(tok.model, "big") and getattr(tok.model, "big_name", None) == teacher_name:
            from types import SimpleNamespace  # dual-prefill source (kvt/fusion.py): its big model IS the teacher

            tmodel = SimpleNamespace(model=tok.model.big, tokenizer=tok.tokenizer)
        else:
            tmodel = load_model(teacher_name, device=device, dtype=dtype)
        if tmodel is not target:
            tv, sv = tmodel.model.get_output_embeddings().weight.shape[0], target.model.get_output_embeddings().weight.shape[0]
            if tv != sv or len(tmodel.tokenizer) != len(target.tokenizer):
                raise ValueError(f"distill teacher {teacher_name}: vocab {tv} / tokenizer {len(tmodel.tokenizer)} != decode "
                                 f"{decode}: {sv} / {len(target.tokenizer)} (logits must align)")
            print(f"distill {prefill}->{decode}: TEACHER = {teacher_name} (native logits over the whole sequence; policy "
                  f"continuations sampled by {teacher_name}); student = {decode} on the mapped cache", flush=True)
    if (cfg.continuation_source in ("policy", "student") or cfg.heldout_source == "student") \
            and cfg.data.startswith("reasoning:") and cfg.chat_layout == "prompt":
        # chat prompt layout: supervised span = the chat TAIL + B's own THINKING-mode response sampled after it
        from .reason import SAMPLING as THINKING
        from .reasoning_corpus import TAIL

        tail = tok.tokenizer.encode(TAIL, add_special_tokens=False)
        if conts is None:  # fixed: continuation_len supervised tokens per doc (no stop token)
            pol = policy_continuations(tmodel.model, teacher_name,
                                       [d[:-cont_len] + tail for d in [*train_docs, *heldout_docs]],
                                       cont_len - len(tail), seed=0, sampling=THINKING)
            train_docs = [d[:-cont_len] + tail + c for d, c in zip(train_docs, pol[:n_train])]
            heldout_docs = [d[:-cont_len] + tail + c for d, c in zip(heldout_docs, pol[n_train:])]
        else:  # natural: B's whole turn, up to and including its stop token, capped at continuation_len
            stop = chat_stop_ids(tok.tokenizer)
            prompts = [d[:-conts[i]] for i, d in enumerate([*train_docs, *heldout_docs])]
            if thinking is not None:  # per-row thinking flag: ON = TAIL + thinking turn, OFF = TAIL + empty think block
                if cfg.continuation_source == "student":  # 1017 GKD: B's own turns on the base map's cache (on-policy)
                    tails_, pol = mixed_thinking_turns(target.model, decode, tok.tokenizer, prompts, thinking, cont_len,
                                                       mapped_src=(tok.model, base))
                    print(f"[kvt] distill student rollouts: {decode} on the base map's cache of each prompt "
                          f"(prefill {prefill}), scored by teacher {teacher_name}", flush=True)
                else:
                    tails_, pol = mixed_thinking_turns(tmodel.model, teacher_name, tok.tokenizer, prompts, thinking,
                                                       cont_len)
                docs_ = [p + t + c for p, t, c in zip(prompts, tails_, pol)]
                train_docs, heldout_docs = docs_[:n_train], docs_[n_train:]
                conts = [len(t) + len(c) for t, c in zip(tails_, pol)]
                policy_stats = {
                    ("thinking_on" if flag else "thinking_off"): natural_policy_stats(
                        [c for c, t in zip(pol, thinking) if t == flag],
                        cont_len - len(tails_[thinking.index(flag)]), stop)
                    for flag in (True, False) if flag in thinking}
                print(f"[kvt] distill policy natural, per-row thinking: {policy_stats}", flush=True)

            if thinking is None:
                def roll(ps: list[list[int]], student: bool) -> list[list[int]]:
                    """B's own turn after each prompt + TAIL: native (policy) or on the base map's cache of the prompt
                    (student, the mapped model = the eval path); same streams, stop rule and cap either way."""
                    extra = {"mapped": (tok.model, base, [len(p) for p in ps])} if student else {}
                    return policy_continuations(tmodel.model, teacher_name, [p + tail for p in ps],
                                                cont_len - len(tail),
                                                seed=0, sampling=THINKING, stop_ids=stop, **extra)

                if cfg.heldout_source == "student":  # train and held-out sampled separately; held-out = base-map rollouts
                    pol_tr = (roll(prompts[:n_train], cfg.continuation_source == "student")
                              if cfg.continuation_source in ("policy", "student") else None)
                    pol_he = roll(prompts[n_train:], True)
                    if pol_tr is None:  # train docs keep the dataset responses
                        tr_docs, tr_conts = train_docs, conts[:n_train]
                    else:
                        tr_docs = [p + tail + c for p, c in zip(prompts[:n_train], pol_tr)]
                        tr_conts = [len(tail) + len(c) for c in pol_tr]
                    heldout_docs = [p + tail + c for p, c in zip(prompts[n_train:], pol_he)]
                    train_docs, conts = tr_docs, [*tr_conts, *[len(tail) + len(c) for c in pol_he]]
                    pol = [*(pol_tr or []), *pol_he]
                else:
                    pol = roll(prompts, cfg.continuation_source == "student")
                    docs_ = [p + tail + c for p, c in zip(prompts, pol)]
                    train_docs, heldout_docs = docs_[:n_train], docs_[n_train:]
                    conts = [len(tail) + len(c) for c in pol]
                policy_stats = natural_policy_stats(pol, cont_len - len(tail), stop)
                print(f"[kvt] distill {cfg.continuation_source} natural (held-out {cfg.heldout_source}): {policy_stats}",
                      flush=True)
    elif cfg.continuation_source == "policy":  # supervised span = B's own sampled continuation of each prefix
        pol = policy_continuations(tmodel.model, teacher_name, [d[:-cont_len] for d in [*train_docs, *heldout_docs]],
                                   cont_len, seed=0)
        train_docs = [d[:-cont_len] + c for d, c in zip(train_docs, pol[:n_train])]
        heldout_docs = [d[:-cont_len] + c for d, c in zip(heldout_docs, pol[n_train:])]
    split_masks: dict[int, Any] | None = None
    if getattr(cfg, "split_at_context", False):  # 1018 SPLIT layout: map only the context piece of each prompt
        from .reasoning_corpus import parse_data, selfstudy_rows

        if not (cfg.data.startswith("reasoning:") and cfg.chat_layout == "prompt" and conts is not None):
            raise ValueError("split_at_context needs a generic self-study chat corpus in the natural prompt layout")
        n_he = len(heldout_docs)
        rows = selfstudy_rows(parse_data(cfg.data)[0], n_train + n_he, None)
        order = [rows[n_he + i] for i in range(n_train)] + [rows[j] for j in range(n_he)]  # [*train, *held-out]
        split_masks, new_conts = {}, []
        all_d = [*train_docs, *heldout_docs]
        for i, (r, d) in enumerate(zip(order, all_d)):
            pre = r["prefix"]
            cut = pre.rfind("\n\n") if r["family"] != "chat" else -1
            if cut < 0:  # chat (or no instruction): the whole prompt is the context
                b = len(d) - conts[i]
            else:
                b = len(tok.tokenizer.encode(pre[:cut + 2], add_special_tokens=False))
                if d[:b] != tok.tokenizer.encode(pre[:cut + 2], add_special_tokens=False):
                    raise ValueError(f"split_at_context: doc {i} does not start with its context piece")
            span = len(d) - b
            split_masks[i] = torch.cat([torch.zeros(span - conts[i]), torch.ones(conts[i])])
            new_conts.append(span)
        print(f"distill {prefill}->{decode}: SPLIT layout: mapped prefix = context piece; decode-side span "
              f"{sum(new_conts) / len(new_conts):.0f} tokens on average (supervised {sum(conts) / len(conts):.0f})",
              flush=True)
    return DistillData(source=tok, target=target, tmodel=tmodel, teacher_name=teacher_name,
                       train_docs=train_docs, heldout_docs=heldout_docs, conts=conts, split_masks=split_masks,
                       policy_stats=policy_stats)


def build_objective(prefill: str, decode: str, data: DistillData, base: TransferMapArtifact, cfg: DistillConfig, *,
                    coefs: dict, lora: dict, means: dict, teacher: list | None, plc: Any, train_dev: Any,
                    rt_dtype: Any) -> DocObjective:
    """The fit's :class:`DocObjective` over ``data`` for the map state ``(coefs, lora, means)`` (see
    :func:`init_trainable`), wired exactly as :func:`distill_artifact` wires it (supervised lengths, split masks,
    context weights, pair shuffle, held-out source-cache ids, teacher-memo ids, uploaded token rows). Shared with
    tools/heldout_kl.py; the held-out teacher memo is filled separately (:func:`prefill_heldout_teachers`)."""

    import torch

    source, target, tmodel, tok = data.source, data.target, data.tmodel, data.source
    conts, split_masks, all_docs, n_train = data.conts, data.split_masks, data.all_docs, data.n_train
    per_layer = plc is not None
    objective = DocObjective(source.model, target.model, base, cfg, coefs=coefs, lora=lora, means=means,
                             teacher=teacher, plc=plc, train_dev=train_dev, rt_dtype=rt_dtype,
                             teacher_model=None if tmodel is target else tmodel.model)
    objective.doc_conts = conts
    objective.doc_masks = split_masks
    if cfg.cw_eps is not None:  # context-weighted KL: the chat header the no-context teacher pass keeps
        from .chat import for_tokenizer, head_ids  # the family's user header (Qwen3: '<|im_start|>user\n', as before)

        objective.cw_header = head_ids(for_tokenizer(tok.tokenizer), tok.tokenizer)
        print(f"distill {prefill}->{decode}: CONTEXT-WEIGHTED KL eps={cfg.cw_eps} (header {objective.cw_header}); "
              "held-out checks use the same weights", flush=True)
    if cfg.pair_shuffle == "cross_doc":  # null-map control: mismatched (source doc, target doc) pairs, per block
        partner = {}
        for lo, hi in ((0, n_train), (n_train, len(all_docs))):
            if hi - lo:
                for j, pj in enumerate(pair_partner(hi - lo)):
                    partner[lo + j] = all_docs[lo + pj]
        if any(len(partner[i]) < len(all_docs[i]) for i in partner):
            raise ValueError("pair_shuffle: a partner doc is shorter than its doc (needs equal-length docs)")
        objective.src_partner = partner
        print(f"distill {prefill}->{decode}: pair_shuffle=cross_doc (null-map control): source prefixes from the "
              f"partner doc (i+1 mod n) within the {n_train} train / {len(all_docs) - n_train} held-out docs", flush=True)
    objective.src_cache_ids = set(range(n_train, len(all_docs)))  # held-out docs (KVT_HELDOUT_SRC_CACHE_GB)
    if teacher is None and not per_layer and cfg.steps * cfg.eff_batch <= n_train:
        objective.memo_ids = set(range(n_train, len(all_docs)))  # one pass: a training doc is never revisited
    if len({len(d) for d in all_docs}) == 1:  # equal-length docs: token ids uploaded once (no per-doc copy)
        objective.doc_rows = torch.tensor(all_docs, dtype=torch.long, device=objective.tgt_dev)
    return objective


def prefill_heldout_teachers(objective: DocObjective, data: DistillData, cfg: DistillConfig, teacher: list | None,
                             plc: Any) -> None:
    """Pre-fill the objective's in-run teacher memo with the held-out docs' teacher logits (shared store
    kvt/teachercache.py when enabled), until the memo budget is full -- as :func:`distill_artifact` does (exact)."""

    tmodel, teacher_name, heldout_docs = data.tmodel, data.teacher_name, data.heldout_docs
    conts, n_train, cont_len, per_layer = data.conts, data.n_train, cfg.continuation_len, plc is not None
    if teacher is None and not per_layer and objective.teacher_memo_budget > 0 and len(heldout_docs) > 0:
        # held-out teachers from the shared store (kvt/teachercache.py; the identical forward HeteroFold's early
        # stopping uses, so the pair's two methods compute it once): pre-fills the in-run memo, exact
        from .teachercache import teachers as _shared_teachers

        if conts is None:
            for j, t_logits in enumerate(_shared_teachers(tmodel.model, teacher_name, list(heldout_docs), cont_len)):
                if not objective.memo_put(n_train + j, t_logits):
                    break
        else:  # natural: each held-out doc its own supervised length (stored per doc), until the memo is full
            for j, d in enumerate(heldout_docs):
                if not objective.memo_put(n_train + j, _shared_teachers(tmodel.model, teacher_name, [d],
                                                                        conts[n_train + j])[0]):
                    break


def distill_batches() -> tuple[int, int]:
    """(docs per training forward, docs per held-out forward): $KVT_DISTILL_BATCH (default 1, <= eff_batch) and
    $KVT_DISTILL_EVAL_BATCH (default = the training batch)."""
    import os as _os

    train_batch = max(1, int(_os.environ.get("KVT_DISTILL_BATCH", "1")))  # docs per training forward (<= eff_batch)
    eval_batch = max(1, int(_os.environ.get("KVT_DISTILL_EVAL_BATCH", str(train_batch))))  # docs per held-out forward
    return train_batch, eval_batch


def heldout_kls(objective: DocObjective, all_docs: list, n_train: int, eval_batch: int) -> list[float]:
    """The held-out check of :func:`distill_artifact`: per held-out doc (``all_docs[n_train:]``, in order) the pure
    final-logit KL ``objective.loss(doc, di, pure_kl=True)`` (map applied in fp32 by the training objective);
    ``eval_batch`` > 1 = that many equal-length held-out docs per forward (``loss_many``). The fit's held-out KL is
    ``sum(vals) / len(vals)``."""

    import torch

    with torch.no_grad():  # one host sync per check (.tolist() == float() of each element)
        if eval_batch <= 1:
            kls = [objective.loss(all_docs[n_train + j], n_train + j, pure_kl=True)
                   for j in range(len(all_docs) - n_train)]
        else:  # KVT_DISTILL_EVAL_BATCH held-out docs per forward
            order = sorted(range(n_train, len(all_docs)),  # equal-length (and equal-split) chunks
                           key=lambda i: (len(all_docs[i]), objective.cont_of(i)))
            got = {}
            for c0 in range(0, len(order), eval_batch):
                ids = order[c0:c0 + eval_batch]
                got.update(zip(ids, objective.loss_many([all_docs[i] for i in ids], ids, pure_kl=True)))
            kls = [got[i] for i in range(n_train, len(all_docs))]  # held-out order (float sum order unchanged)
        return torch.stack([v.reshape(()) for v in kls]).tolist()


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
    keep_resume: list | None = None,
    extra_out: dict | None = None,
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
    for the student logits. Teacher = the target on the whole doc (its own cache): by default (``teacher_topk=None``)
    the exact full-vocab logits computed on the fly, memoised in host RAM within the run (``KVT_TEACHER_MEMO_GB``;
    held-out docs pre-filled; exact); ``teacher_topk=K`` precomputes a biased top-K teacher (smoke runs only).

    Crash-resumable (kvt/resume.py): every held-out check saves the trainable params, the AdamW state, the best
    checkpoint and the patience tracker; a re-run of the same fit (same base, config, docs, dtype, GPU model)
    continues after the last saved check instead of from step 0 (the doc order is a function of the step). The state
    is cleared once the artifact is returned, or handed to the caller via ``keep_resume`` (cleared after the save).
    """

    import torch

    from .calibration import CALIBRATIONS
    from .decode import empty_cuda, runtime_dtype

    cfg = DistillConfig.resolve(config)
    spec = CALIBRATIONS[calibration] if isinstance(calibration, str) else calibration
    if cfg.data == "traces":  # task stage 2 on B's thinking traces (1013 §3.2)
        from .reason_distill import distill_traces

        return distill_traces(prefill, decode, base, spec=spec, cfg=cfg, device=device, dtype=dtype)
    rt_dtype = runtime_dtype(dtype)
    cont_len = cfg.continuation_len

    data = prepare_distill_data(prefill, decode, base, cfg, spec, device=device, dtype=dtype)
    source, target, tmodel, teacher_name = data.source, data.target, data.tmodel, data.teacher_name
    tok = source  # the source model (its tokenizer drew the docs); stays resident
    train_docs, heldout_docs, conts = data.train_docs, data.heldout_docs, data.conts
    policy_stats, n_train = data.policy_stats, data.n_train
    head_dim = base.head_dim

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
        teacher = [teacher_topk(target.model, doc, cont_len if conts is None else conts[i], cfg.teacher_topk)
                   for i, doc in enumerate(all_docs)]

    # ---- trainable params init from ridge; means frozen by default (see init_trainable) ----
    rank = cfg.trainable_rank  # adapter="full": 0 (the whole W trains)
    params, coefs, lora, means = init_trainable(base, cfg, train_dev)
    if getattr(cfg, "freeze_map", False):  # LoRA-only control: the map stays at its base
        for p_ in params:
            p_.requires_grad_(False)
        params = []
    dec_lora_rank = int(getattr(cfg, "decoder_lora_rank", 0) or 0)
    if dec_lora_rank:  # READER-LoRA on the decode model, trained jointly (kvt.reason_sft.add_lora; alpha = rank)
        from .reason_sft import add_lora

        if tok.model is target.model:
            raise ValueError("decoder_lora: the decode model must not be the source model instance")
        dstate = add_lora(target.model, dec_lora_rank, float(dec_lora_rank), 0.02, train_dev)
        for name_, (a_, b_) in dstate.items():
            lora[("dec", name_)] = (a_, b_)
            params += [a_, b_]
        print(f"distill {prefill}->{decode}: decoder LoRA rank {dec_lora_rank} on {len(dstate)} projections "
              f"({sum(a_.numel() + b_.numel() for a_, b_ in dstate.values()):,} params)", flush=True)
    if not params:
        raise ValueError("distill: nothing to train")
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    n_trainable = sum(int(p.numel()) for p in params)
    print(f"distill {prefill}->{decode}: adapter={cfg.adapter} trainable params {n_trainable:,} "
          f"({n_trainable * 4 / 2**30:.2f} GiB fp32; + grads {n_trainable * 4 / 2**30:.2f} GiB + AdamW state "
          f"{2 * n_trainable * 4 / 2**30:.2f} GiB)", flush=True)

    per_layer = (cfg.loss_attn_out > 0) or (cfg.loss_attn_map > 0) or (cfg.loss_hidden > 0)
    plc = PerLayerCapture(target.model, cfg, train_dev) if per_layer else None
    every = plc.every if plc else max(1, int(cfg.loss_every))
    hooks = plc.hooks if plc else []

    objective = build_objective(prefill, decode, data, base, cfg, coefs=coefs, lora=lora, means=means,
                                teacher=teacher, plc=plc, train_dev=train_dev, rt_dtype=rt_dtype)
    terms_log = objective.terms_log
    _doc_kl = objective.loss
    import os as _os

    train_batch, eval_batch = distill_batches()
    prefill_heldout_teachers(objective, data, cfg, teacher, plc)

    z_last: dict[str, Any] = {}  # mlp adapter: z statistics of the latest held-out check

    def _heldout_kl() -> float:
        if len(heldout_docs) == 0:
            return float("nan")
        terms_log.clear()
        if objective.mlp:
            objective.z_stats = ZStats()
        try:
            return _heldout_kl_inner()
        finally:
            if objective.z_stats is not None:
                z_last["z"] = objective.z_stats.summary()
                objective.z_stats = None

    def _heldout_kl_inner() -> float:
        vals = heldout_kls(objective, all_docs, n_train, eval_batch)  # (shared with tools/heldout_kl.py)
        if "layer" in terms_log:
            terms_log["layer"] /= len(heldout_docs)
        return sum(vals) / len(vals)

    def _snapshot() -> dict[tuple[int, str], Any]:
        state = clone_state(lora if rank > 0 else {**coefs, **{k: v for k, v in lora.items() if k[0] == "dec"}})
        if cfg.train_means:  # the trained output means belong to the checkpoint too (before 10-15 the best checkpoint
            # was returned with the LAST step's means)
            state.update({(layer, f"{kind}_ymean"): ym.detach().clone() for (layer, kind), (_x, ym) in means.items()})
        return state

    def _layer_maps(state: dict | None = None) -> list[TargetLayerMap]:
        """The map of a checkpoint (default: the best): linear adapters folded into W (W0 + A@B, or the full coef);
        the mlp adapter as W0 + its MlpResidual."""
        state = best["state"] if state is None else state
        out = []
        for lm in base.layer_maps:
            layer = lm.target_layer
            kinds = {}
            for kind, head_maps in (("key", lm.key_maps), ("value", lm.value_maps)):
                y_mean = state.get((layer, f"{kind}_ymean"), means[(layer, kind)][1])
                kinds[kind] = adapter_maps(head_maps, coefs[(layer, kind)], y_mean,
                                           state[(layer, kind)], rank=rank, cfg=cfg, head_dim=head_dim)
            out.append(TargetLayerMap(
                target_layer=layer,
                source_layers=lm.source_layers,
                key_maps=kinds["key"][0], value_maps=kinds["value"][0],
                key_mlp=kinds["key"][1], value_mlp=kinds["value"][1],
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

    # z / z_init: the mlp adapter's non-linearity statistics at the best check / the step-0 check (resumed with the rest)
    best = {"loss": float("inf"), "state": _snapshot(), "step": -1, "z": None, "z_init": None}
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
                best.update(loss=hl, step=step, state=_snapshot(), z=z_last.get("z"))
        elif hl == hl and hl < best["loss"]:  # hl==hl filters NaN (no held-out docs)
            best.update(loss=hl, step=step, state=_snapshot(), z=z_last.get("z"))

    rs = (distill_resume_state(prefill, decode, base, cfg=cfg, docs=all_docs, n_train=n_train, dtype=dtype,
                               device=device)
          if snapshot is None and teacher is None else None)  # trajectory / top-k runs are not resumed
    start = load_distill_resume(rs, params, opt, best, tracker) if rs is not None else 0
    if start:
        print(f"distill {prefill}->{decode}: RESUMING after step {start}/{cfg.steps} from {rs.dir} "
              f"(best heldout KL={best['loss']:.4f} @ step {best['step']})", flush=True)
    else:
        _maybe_checkpoint(-1)  # step -1 = the pure ridge base (no training) is a valid candidate
        if objective.mlp:  # z statistics of the step-0 check (the ridge base + U's init)
            best["z_init"] = z_last.get("z")
        if snapshot is not None and snapshot_every > 0:
            _snap(0)
        print(f"distill {prefill}->{decode}: base (step -1) heldout KL={best['loss']:.4f} "
              f"(rank={rank}, docs={n_train}, cont={cont_len}, steps={cfg.steps}"
              f"{', adapter=' + cfg.adapter if cfg.adapter != 'linear' else ''})", flush=True)
    z_init = best["z_init"]
    if objective.mlp:
        print(f"distill {prefill}->{decode}: mlp adapter hidden {rank}: init z = x U + b1 on the held-out docs "
              f"{_zfmt(z_init)}", flush=True)
    stop_step = cfg.steps  # optimizer steps actually run (early_stop may end before the cap)
    stopped_by_file = False  # 1018: KVT_DISTILL_STOP_FILE (wall-clock stop at a held-out check; recorded in the metadata)
    import time as _time

    t_train = _time.perf_counter()  # wall time per optimizer step (incl. the held-out checks), printed with each check
    if start and early and tracker.exhausted:  # crashed after the stopping check, before the save
        stop_step = start
    for step in range(start, cfg.steps):
        if early and tracker.exhausted:
            break
        for group in opt.param_groups:
            group["lr"] = _cosine_lr(step, cfg)
        opt.zero_grad()
        if train_batch <= 1:
            for j in range(cfg.eff_batch):
                di = (step * cfg.eff_batch + j) % n_train
                loss = _doc_kl(train_docs[di], di) / cfg.eff_batch
                loss.backward()
        else:  # KVT_DISTILL_BATCH docs per forward (float-tolerance equal to the per-doc path)
            idx = [(step * cfg.eff_batch + j) % n_train for j in range(cfg.eff_batch)]
            idx.sort(key=lambda i: (len(train_docs[i]), objective.cont_of(i)))  # equal-length/split chunks; sum order-free
            for c0 in range(0, len(idx), train_batch):
                chunk = idx[c0:c0 + train_batch]
                losses = objective.loss_many([train_docs[i] for i in chunk], chunk)
                loss = torch.stack([x.reshape(()) for x in losses]).sum() / cfg.eff_batch
                loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        if (step + 1) % cfg.eval_every == 0 or step == cfg.steps - 1:
            _maybe_checkpoint(step)
            if rs is not None:
                save_distill_resume(rs, step + 1, params, opt, best, tracker)
                crash_point(f"distill:step{step + 1}")
            extra = f" heldout layer-term={terms_log['layer']:.4f}" if "layer" in terms_log else ""
            if objective.mlp:
                extra += f" mlp z {_zfmt(z_last.get('z'))}"
            if train_dev.type == "cuda":  # peak GPU memory so far (allocated = live tensors; reserved = allocator)
                extra += (f" gpu_peak alloc={torch.cuda.max_memory_allocated(train_dev) / 2**30:.1f}GiB "
                          f"reserved={torch.cuda.max_memory_reserved(train_dev) / 2**30:.1f}GiB")
            extra += f" {(_time.perf_counter() - t_train) / (step + 1 - start):.1f}s/step"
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
        stop_file = _os.environ.get("KVT_DISTILL_STOP_FILE")  # 1018: wall-clock stop, at a held-out check only
        if stop_file and (step + 1) % cfg.eval_every == 0 and _os.path.exists(stop_file):
            stop_step = step + 1
            stopped_by_file = True
            print(f"distill {prefill}->{decode}: STOPPED by {stop_file} at step {stop_step}/{cfg.steps} (NOT converged: "
                  f"{tracker.bad} checks without a new best, patience {cfg.es_patience}); best heldout KL="
                  f"{best['loss']:.4f} @ step {best['step']}", flush=True)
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
    del source, target, tmodel, data
    empty_cuda()

    meta = dict(base.metadata)
    meta.update({
        "fit": "ridge_distill", "stage": "distilled", "distill_steps": str(cfg.steps),
        "distill_lr": str(cfg.lr), "distill_docs": str(n_train),
        "distill_continuation": str(cont_len), "distill_teacher_topk": str(cfg.teacher_topk),
        "distill_rank": str(rank), "distill_best_step": str(best["step"]),
        "distill_improved": "true" if improved else "false",
        **({"distill_stopped_by_file": str(stop_step)} if stopped_by_file else {}),
        "distill_loss": (f"kl={cfg.loss_kl},attn_out={cfg.loss_attn_out},attn_map={cfg.loss_attn_map},"
                         f"hidden={cfg.loss_hidden},every={every}"),
        "distill_selection": "held-out final-logit KL (all objectives)",
    })
    if cfg.data.startswith("reasoning:"):  # (FineWeb metadata is unchanged: the artifact digest covers it)
        meta.update({"distill_data": cfg.data, "distill_chat_layout": cfg.chat_layout,
                     "distill_continuation_mode": cfg.continuation_mode, "distill_min_response": str(cfg.min_response),
                     "distill_continuation_source": cfg.continuation_source,
                     "distill_heldout_source": cfg.heldout_source, "distill_divergence": cfg.divergence,
                     "distill_kl_norm": "per-doc mean over its supervised tokens, then mean over docs"})
    if cfg.anchor_alpha:
        meta["distill_anchor_alpha"] = repr(float(cfg.anchor_alpha))
    if cfg.cw_eps is not None:
        meta.update({"distill_cw_eps": repr(float(cfg.cw_eps)),
                     "distill_cw_note": "per-token KL weight eps + (1-eps) d_t/mean(d), d_t = KL(T with prompt || T on "
                                        "chat header + continuation); held-out KL weighted the same"})
    if cfg.teacher is not None:  # (default-teacher metadata unchanged: the artifact digest covers it)
        meta.update({"distill_teacher": teacher_name,
                     "distill_teacher_note": "KL(teacher native on the whole sequence || decode model on the mapped "
                                             "cache); policy continuations sampled by the teacher"})
    if cfg.adapter == "full":  # (linear / mlp metadata unchanged)
        meta.update({"distill_adapter": "full", "distill_trainable_params": str(n_trainable),
                     "distill_best_heldout_kl": repr(float(best["loss"]))})
    if objective.mlp:  # (linear metadata is unchanged: the artifact digest covers it)
        import json

        meta.update({"distill_adapter": "mlp", "distill_mlp_hidden": str(rank), "distill_mlp_activation": "gelu",
                     "distill_mlp_z_init": json.dumps(z_init, sort_keys=True),
                     "distill_mlp_z_best": json.dumps(best["z"] if improved else z_init, sort_keys=True),
                     "distill_best_heldout_kl": repr(float(best["loss"]))})
        print(f"distill {prefill}->{decode}: mlp adapter: best-step z {_zfmt(best['z'] if improved else z_init)} "
              f"(init {_zfmt(z_init)})", flush=True)
    if policy_stats is not None:  # (only the chat policy + natural mode)
        import json

        meta["distill_policy_natural"] = json.dumps(policy_stats, sort_keys=True)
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
    if extra_out is not None and dec_lora_rank:  # the best checkpoint's decoder LoRA (merged at eval)
        extra_out["decoder_lora"] = {k[1]: tuple(t.detach().cpu() for t in v) for k, v in best["state"].items()
                                     if k[0] == "dec"}
        extra_out["decoder_lora_rank"] = dec_lora_rank
        meta["distill_decoder_lora_rank"] = str(dec_lora_rank)
    if rs is not None:  # the result is final: drop the resume state now, or once the caller has saved the artifact
        if keep_resume is not None:
            keep_resume.append(rs)
        else:
            rs.clear()
    return _artifact(new_layer_maps, meta)


def _zfmt(z: dict | None) -> str:
    """'key std 0.123 |z|>1 4.5% · value ...' (mlp adapter diagnostic) or 'n/a'."""
    if not z:
        return "n/a"
    return " · ".join(f"{k} std {v['z_std']:.4f} |z|>1 {100 * v['frac_abs_gt1']:.2f}%" for k, v in sorted(z.items()))


def repeat_continuation(doc: list[int], cont_len: int, index: int) -> list[int]:
    """``doc`` with its last ``cont_len`` tokens replaced by a verbatim repeat of a span of its prefix (same length):
    the span starts at a deterministic offset (Knuth hash of ``index``) when the prefix is longer than the span, else at
    0, repeating a shorter prefix cyclically."""
    p = len(doc) - cont_len
    if p < 1:
        raise ValueError(f"doc of {len(doc)} tokens has no prefix before a {cont_len}-token continuation")
    prefix = doc[:p]
    if p > cont_len:
        r = (index * 2654435761) % (p - cont_len + 1)
        span = prefix[r:r + cont_len]
    else:
        span = [prefix[j % p] for j in range(cont_len)]
    return prefix + span


POLICY_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}  # Qwen3 non-thinking (= kvt.qa_onpolicy)


def chat_stop_ids(tokenizer: Any) -> set[int]:
    """Token ids that end an assistant turn in the tokenizer's chat family (kvt.chat) + the tokenizer's eos. Qwen3:
    <|im_end|>, <|endoftext|> and eos (as kvt.reason; the same set as before kvt.chat); ERNIE-4.5: <|end_of_sentence|>,
    </s>."""
    from .chat import for_tokenizer

    return for_tokenizer(tokenizer).stop_ids(tokenizer)


def natural_policy_stats(conts: list[list[int]], cap: int, stop_ids: set[int]) -> dict:
    """Sampled-turn lengths of a natural policy sample: how many stopped on a stop token vs hit the cap, how many loop
    (kvt.reason.is_looping on the tokens before any stop token; DIAGNOSTIC -- loops are kept), length quantiles."""
    from .reason import is_looping

    stopped = [bool(c) and c[-1] in stop_ids for c in conts]
    lens = sorted(map(len, conts))
    q = lambda f: lens[min(len(lens) - 1, int(len(lens) * f))] if lens else 0
    return {"n": len(conts), "cap": cap, "stopped": sum(stopped), "capped": sum(len(c) >= cap and not s
                                                                                for c, s in zip(conts, stopped)),
            "loops": sum(is_looping(c[:-1] if s else c) for c, s in zip(conts, stopped)),
            "loops_capped": sum(is_looping(c) for c, s in zip(conts, stopped) if not s),
            "len_min": lens[0] if lens else 0, "len_p25": q(.25), "len_p50": q(.5), "len_p75": q(.75),
            "len_p90": q(.9), "len_max": lens[-1] if lens else 0,
            "len_mean": round(sum(lens) / max(1, len(lens)), 1)}


def mixed_thinking_turns(model: Any, decode: str, tokenizer: Any, prompts: list[list[int]], thinking: list[bool],
                         cont_len: int, mapped_src: tuple[Any, Any] | None = None, *,
                         qwen35_sequential: bool = False, qwen35_prefill_chunk: int | None = None
                         ) -> tuple[list[list[int]], list[list[int]]]:
    """(tails, turns): B's own natural turn after each chat prompt with a PER-ROW thinking flag (prompts-only corpora,
    kvt.reasoning_corpus.row_thinking). Thinking ON: tail = TAIL ('<|im_end|>\\n<|im_start|>assistant\\n'), Qwen3
    thinking sampling (kvt.reason.SAMPLING) -- exactly the historical chat policy layout. Thinking OFF: tail = TAIL +
    kvt.reason.NO_THINK (the empty think block Qwen3's template adds with enable_thinking=False; the layout
    kvt.reason.build_ids builds for thinking-off benches), non-thinking sampling (kvt.reason.SAMPLING_NOTHINK).
    Each turn stops at a chat stop token or at cont_len - len(its tail) tokens, so tail + turn <= cont_len. Row i
    samples from the stream item_seed(0, str(i)) (its index in ``prompts``), whatever the grouping.

    ``mapped_src = (source model, map)`` (1017 GKD, continuation_source="student"): the turn is B's own sample on the
    MAPPED cache of the prompt (the source prefills the prompt, the map bridges it, B runs the tail natively: the eval
    path, kvt.arm.bridged_prefix_cache), same streams / sampling / stop rule / cap; store key includes the map digest.

    ``qwen35_sequential`` is the stage-2 Qwen3.8 receiver fallback: it keeps the same tails, sampling, item streams,
    stop rules, and policy-store keys, but decodes each row through the model's native hybrid ``DynamicCache`` instead
    of the legacy tuple-K/V continuous batcher. ``qwen35_prefill_chunk`` bounds each native prompt chunk.

    Chat family (kvt.chat, read off ``tokenizer``; 1018): the tails / stop ids are the family's. A family WITHOUT a
    thinking toggle (ERNIE-4.5) serves every row as its plain turn (the "no-think equivalent": tail = the family's
    assistant header for both flags) with the NON-thinking sampling (kvt.reason.SAMPLING_NOTHINK, t 0.7 / top-p 0.8 /
    top-k 20) -- see :func:`mixed_thinking_requests`."""
    tails, reqs = mixed_thinking_requests(tokenizer, prompts, thinking, cont_len)
    out: list[list[int] | None] = [None] * len(prompts)
    for r in reqs:
        extra = ({"mapped": (mapped_src[0], mapped_src[1], [len(prompts[i]) for i in r["idx"]])}
                 if mapped_src is not None else {})
        qwen35 = ({"qwen35_sequential": True, "qwen35_prefill_chunk": qwen35_prefill_chunk}
                  if qwen35_sequential else {})
        got = policy_continuations(model, decode, r["prefixes"], r["cap"], seed=0, sampling=r["sampling"],
                                   stop_ids=r["stop_ids"], item_keys=r["item_keys"], **qwen35, **extra)
        for i, c in zip(r["idx"], got):
            out[i] = c
    return tails, out  # type: ignore[return-value]


def mixed_thinking_requests(tokenizer: Any, prompts: list[list[int]], thinking: list[bool], cont_len: int
                            ) -> tuple[list[list[int]], list[dict]]:
    """(per-row tails, the policy_continuations calls of :func:`mixed_thinking_turns`: one per thinking flag present,
    {flag, idx, prefixes, cap, sampling, stop_ids, item_keys}) -- shared with readers of the policy store.

    Tails / stop ids follow the tokenizer's chat family (kvt.chat.for_tokenizer). Qwen3: ON = TAIL, OFF = TAIL +
    NO_THINK, SAMPLING / SAMPLING_NOTHINK, stop <|im_end|> / <|endoftext|> / eos -- the identical token ids, sampling
    dicts and hence store keys as before kvt.chat. A family without a thinking toggle (ERNIE-4.5): both flags get the
    plain turn (tail = ``fmt.assistant_open(...)`` = its assistant header) and the non-thinking sampling
    (SAMPLING_NOTHINK: temperature 0.7, top-p 0.8, top-k 20; there is no thinking mode to sample for). The per-flag
    GROUPS are kept anyway (identical tails / sampling, so they could be one call): one store file per group, rows
    keep their streams item_seed(0, str(i)) (a row's tokens do not depend on the grouping), the manifest keeps its
    per-thinking-group format; the decode name in the store key separates the families."""
    from .chat import for_tokenizer
    from .reason import SAMPLING, SAMPLING_NOTHINK

    if len(thinking) != len(prompts):
        raise ValueError(f"mixed_thinking_turns: {len(thinking)} flags for {len(prompts)} prompts")
    fmt = for_tokenizer(tokenizer)
    stop = chat_stop_ids(tokenizer)
    tails = {flag: tokenizer.encode(fmt.assistant_open(flag), add_special_tokens=False) for flag in (True, False)}
    reqs = []
    for flag, sampling in ((True, SAMPLING if fmt.supports_thinking else SAMPLING_NOTHINK), (False, SAMPLING_NOTHINK)):
        idx = [i for i, t in enumerate(thinking) if bool(t) == flag]
        if idx:
            reqs.append({"flag": flag, "idx": idx, "prefixes": [prompts[i] + tails[flag] for i in idx],
                         "cap": cont_len - len(tails[flag]), "sampling": sampling, "stop_ids": stop,
                         "item_keys": [str(i) for i in idx]})
    return [tails[bool(t)] for t in thinking], reqs


def policy_store_path(decode: str, prefixes: list[list[int]], cont_len: int, *, seed: int, sampling: dict | None = None,
                      stop_ids: set[int] | None = None, mapped: tuple[Any, Any, list[int]] | None = None,
                      item_keys: list[str] | None = None) -> Any:
    """The KVT_POLICY_STORE file :func:`policy_continuations` reads / writes for these arguments."""
    import hashlib
    import json
    import os
    from pathlib import Path

    from .resume import tokens_sha
    from .store import MAPPER_ROOT

    sampling = POLICY_SAMPLING if sampling is None else dict(sampling)
    fields = {"decode": decode, "prefixes": tokens_sha(prefixes), "cont": cont_len, "sampling": sampling, "seed": seed}
    if stop_ids is not None:  # (fixed-length keys unchanged)
        stop_ids = {int(t) for t in stop_ids}
        if not stop_ids:
            raise ValueError("policy_continuations: stop_ids must be non-empty (None = fixed length)")
        fields["stop"] = sorted(stop_ids)
    if mapped is not None:  # 1015 student rollouts: B on (A's mapped cache of prefix[:split]) + prefix[split:]
        fields["mapped"] = {"digest": mapped[1].digest(), "splits": tokens_sha([[int(x)] for x in mapped[2]])}
    if item_keys is not None:  # per-prefix stream names (default: the prefix's index); only then in the store key
        if len(item_keys) != len(prefixes):
            raise ValueError("policy_continuations: one item key per prefix")
        fields["item_keys"] = hashlib.sha256(json.dumps(list(item_keys)).encode()).hexdigest()
    key = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]
    root = Path(os.environ.get("KVT_POLICY_STORE", str(MAPPER_ROOT.parent / "policy_cont")))
    return root / (f"{decode}{'-mapped' if mapped is not None else ''}-c{cont_len}"
                   f"{'-stop' if stop_ids is not None else ''}-n{len(prefixes)}-{key}.json")


def _qwen35_sequential_policy_continuations(
    model: Any,
    prefixes: list[list[int]],
    cont_len: int,
    *,
    seed: int,
    sampling: dict,
    stop_ids: set[int] | None,
    item_keys: list[str] | None,
    prefill_chunk: int | None,
) -> list[list[int]]:
    """Sample one Qwen3.5 hybrid-cache row at a time without legacy K/V conversion."""

    import torch

    from .qwen35 import input_device, is_qwen35_model, to_dynamic
    from .reason import _pick, _uniforms, item_seed

    if not is_qwen35_model(model):
        raise TypeError("qwen35_sequential policy generation requires a Qwen3.5-family model")
    chunk = 256 if prefill_chunk is None else int(prefill_chunk)
    if chunk < 1:
        raise ValueError(f"qwen35_prefill_chunk must be positive, got {chunk}")

    device = input_device(model)
    continuations: list[list[int]] = []
    with torch.inference_mode():
        for index, prefix in enumerate(prefixes):
            if not prefix:
                raise ValueError(f"policy_continuations: prefix {index} is empty")
            cache = to_dynamic(model, None)
            ids = torch.as_tensor(prefix, dtype=torch.long, device=device).reshape(1, -1)
            result = None
            for offset in range(0, ids.shape[1], chunk):
                piece = ids[:, offset : offset + chunk]
                positions = torch.arange(offset, offset + piece.shape[1], device=device).unsqueeze(0)
                result = model(
                    input_ids=piece,
                    past_key_values=cache,
                    position_ids=positions,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = result.past_key_values
            if result is None or cache is None:  # pragma: no cover - guarded by non-empty prefix
                raise RuntimeError("Qwen3.5 policy prefill did not return a cache")

            key = item_keys[index] if item_keys is not None else str(index)
            uniforms = _uniforms(item_seed(seed, key), cont_len)
            logits = result.logits[:, -1, :]
            generated: list[int] = []
            for step, uniform in enumerate(uniforms):
                u = torch.tensor([uniform], dtype=torch.float64, device=logits.device)
                token = int(_pick(logits, u, sampling)[0, 0])
                generated.append(token)
                if (stop_ids is not None and token in stop_ids) or step + 1 >= cont_len:
                    break
                position = len(prefix) + step
                result = model(
                    input_ids=torch.tensor([[token]], dtype=torch.long, device=device),
                    past_key_values=cache,
                    position_ids=torch.tensor([[position]], dtype=torch.long, device=device),
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = result.past_key_values
                logits = result.logits[:, -1, :]
            continuations.append(generated)
            del result, cache, logits, ids
    return continuations


def policy_continuations(model: Any, decode: str, prefixes: list[list[int]], cont_len: int, *, seed: int,
                         sampling: dict | None = None, stop_ids: set[int] | None = None,
                         mapped: tuple[Any, Any, list[int]] | None = None,
                         item_keys: list[str] | None = None, qwen35_sequential: bool = False,
                         qwen35_prefill_chunk: int | None = None) -> list[list[int]]:
    """``cont_len`` tokens SAMPLED from ``model`` (B native) after each prefix (no stop token: fixed length); prefix i
    draws from its own stream (kvt.reason.item_seed(seed, str(i))), so the result does not depend on the batch; a
    looping continuation is kept (B's own text) rather than cut at the loop.
    Stored on disk keyed by (decode model, prefixes, cont_len, sampling, seed) and reused when present. ``sampling``
    defaults to POLICY_SAMPLING (Qwen3 non-thinking); chat prompts pass the thinking settings (kvt.reason.SAMPLING).

    ``stop_ids`` (natural length): a sample ENDS at the first of these tokens (kept, as the last token) or at
    ``cont_len`` tokens, whichever comes first -- 1..cont_len tokens per prefix; loops are still not cut. Same per-prefix
    stream: token t is drawn with the stream's uniform t whatever the budget, so a stop sample agrees with the fixed
    sample of the same prefix / seed up to the stop token (up to float differences of the forward: other cache lengths
    / batch layouts are not bitwise identical on GPU). Stored under a separate key and file name (``-stop-``).

    ``qwen35_sequential`` changes only the cache-compatible receiver implementation on a store miss. It uses the same
    per-item uniforms and does not enter the legacy tuple-K/V batcher; the policy store path and record stay unchanged."""
    import json
    import os

    sampling = POLICY_SAMPLING if sampling is None else dict(sampling)
    if stop_ids is not None:
        stop_ids = {int(t) for t in stop_ids}
    path = policy_store_path(decode, prefixes, cont_len, seed=seed, sampling=sampling, stop_ids=stop_ids,
                             mapped=mapped, item_keys=item_keys)
    root = path.parent

    def valid(c: list[int]) -> bool:
        if stop_ids is None:
            return len(c) == cont_len
        return 1 <= len(c) <= cont_len and (len(c) == cont_len or c[-1] in stop_ids) \
            and not any(t in stop_ids for t in c[:-1])

    if path.exists():
        conts = json.loads(path.read_text())["continuations"]
        if len(conts) == len(prefixes) and all(map(valid, conts)):
            print(f"[kvt] distill policy continuations from {path}", flush=True)
            return conts

    # Per-item random streams are prefix-stable across token budgets.  A natural
    # policy sample generated with a larger cap can therefore seed a shorter cap
    # exactly by truncating at the requested budget, while preserving any earlier
    # stop token.  Recompute each candidate's canonical path before trusting it so
    # prefixes, sampling, seed, stop ids, mapped artifact, and item keys must all
    # match the current request.
    prefix = f"{decode}{'-mapped' if mapped is not None else ''}-c"
    pattern = f"{prefix}*-stop-n{len(prefixes)}-*.json" if stop_ids is not None else None
    if pattern is not None and root.exists():
        candidates = []
        for candidate in root.glob(pattern):
            try:
                record = json.loads(candidate.read_text())
                candidate_cap = int(record.get("cont_len", 0))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
            if candidate_cap <= cont_len:
                continue
            expected = policy_store_path(
                decode,
                prefixes,
                candidate_cap,
                seed=seed,
                sampling=sampling,
                stop_ids=stop_ids,
                mapped=mapped,
                item_keys=item_keys,
            )
            if expected != candidate:
                continue
            continuations = record.get("continuations")
            if not isinstance(continuations, list) or len(continuations) != len(prefixes):
                continue
            candidates.append((candidate_cap, candidate, continuations))
        for candidate_cap, candidate, continuations in sorted(candidates):
            out = [list(row[:cont_len]) for row in continuations]
            if not all(map(valid, out)):
                continue
            record = {
                "decode": decode,
                "cont_len": cont_len,
                "seed": seed,
                "sampling": sampling,
                "continuations": out,
                "stop": sorted(stop_ids),
                "stats": natural_policy_stats(out, cont_len, stop_ids),
            }
            root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(path)
            print(
                f"[kvt] distill policy continuations truncated from {candidate_cap} tokens "
                f"in {candidate} -> {path}",
                flush=True,
            )
            return out
    import torch

    what = f"up to {cont_len} tokens (stop {sorted(stop_ids)})" if stop_ids is not None else f"{cont_len} tokens"
    if qwen35_sequential and mapped is not None:
        raise ValueError("qwen35_sequential policy generation does not support mapped source caches")

    if qwen35_sequential:
        print(
            f"[kvt] distill policy continuations: sampling {len(prefixes)} x {what} from {decode} "
            f"(sequential native Qwen3.5 cache)",
            flush=True,
        )
        out = _qwen35_sequential_policy_continuations(
            model,
            prefixes,
            cont_len,
            seed=seed,
            sampling=sampling,
            stop_ids=stop_ids,
            item_keys=item_keys,
            prefill_chunk=qwen35_prefill_chunk,
        )
    else:
        from . import arm as arm_mod
        from .reason import GenJob, cache_len, generate, item_seed

        slots = max(
            1,
            int(os.environ.get("KVT_POLICY_SLOTS", "0"))
            or max(4, min(64, 65536 // max(map(len, prefixes)))),
        )
        out = [[] for _ in prefixes]

        def start(p: list[int], split: int | None = None) -> tuple[Any, Any]:
            with torch.no_grad():
                if split is None:
                    res = arm_mod.run_native(model, torch.tensor([p]))
                else:  # the eval path: A prefills p[:split], maps it, then B runs p[split:]
                    from .modeling import QwenRotaryAdapter

                    src, art, _ = mapped
                    c = arm_mod.bridged_prefix_cache(
                        src,
                        model,
                        art,
                        torch.tensor([p[:split]]),
                        bridge="mapped",
                        source_rope=QwenRotaryAdapter(src),
                        target_rope=QwenRotaryAdapter(model),
                    )
                    res = arm_mod.run_on_prefix(model, torch.tensor([p[split:]]), c)
            return res.logits[0], res.cache

        def done(job: Any, generated: list[int], _finished: bool) -> None:
            out[job.key] = list(generated[:cont_len])

        order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
        jobs = [
            GenJob(
                key=i,
                seed=item_seed(seed, item_keys[i] if item_keys is not None else str(i)),
                length=len(prefixes[i]),
                budget=cont_len,
                start=lambda p=prefixes[i], sp=(mapped[2][i] if mapped is not None else None): start(p, sp),
            )
            for i in order
        ]
        print(f"[kvt] distill policy continuations: sampling {len(prefixes)} x {what} from {decode} ({slots} slots)",
              flush=True)
        with torch.no_grad():
            generate(model, jobs, slots=slots, cache_len=cache_len(max(map(len, prefixes)), cont_len),
                     stop_ids=set() if stop_ids is None else stop_ids, on_done=done, sampling=sampling,
                     label="distill-policy", stop_loops=False,
                     compiled=os.environ.get("KVT_POLICY_COMPILE") == "1")  # CUDA-graph decode (as kvt.reason evals)
    torch.cuda.empty_cache()
    bad = [i for i, c in enumerate(out) if not valid(c)]
    if bad:
        raise RuntimeError(f"policy continuations: {len(bad)} prefixes got an invalid sample (e.g. #{bad[0]}: "
                           f"{len(out[bad[0]])} tokens, cap {cont_len})")
    from .reason import is_looping

    print(f"[kvt] distill policy continuations: {sum(map(is_looping, out))}/{len(out)} loop (kept: on-policy)", flush=True)
    record = {"decode": decode, "cont_len": cont_len, "seed": seed, "sampling": sampling, "continuations": out}
    if stop_ids is not None:
        record.update(stop=sorted(stop_ids), stats=natural_policy_stats(out, cont_len, stop_ids))
    root.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(path)
    return out


# ---- crash-resume of the distillation (kvt/resume.py) ------------------------------------------------------------
def distill_resume_state(prefill: str, decode: str, base: TransferMapArtifact, *, cfg: Any, docs: list, n_train: int,
                         dtype: str, device: str) -> Any:
    """Resume state of one distillation: keyed by the base map's digest, the whole DistillConfig, the exact docs
    (train + held-out token digest), dtype, GPU model and torch version."""
    import dataclasses
    import hashlib
    import json

    import torch

    from .resume import ResumeState, device_identity, tokens_sha

    cd = dataclasses.asdict(cfg)
    for k, default in (("chat_layout", "prompt"), ("continuation_mode", "fixed"), ("min_response", 0), ("trace_target", "model"), ("trace_loss", "kl"),  # added 10-15
                       ("adapter", "linear"), ("teacher", None), ("adapter_skip", 0),
                       ("cw_eps", None), ("anchor_alpha", 0.0), ("decoder_lora_rank", 0),
                       ("freeze_map", False), ("split_at_context", False)):  # teacher / skip / cw / anchor / lora: added 10-17 / 18
        if cd[k] == default:
            del cd[k]
    fields = {"kind": "kvlingo-distill", "base_digest": base.digest(), "cfg": cd,
              "data_sha": f"{n_train}:{tokens_sha(docs)}", "dtype": dtype, "gpu": device_identity(device),
              "torch": torch.__version__.split("+")[0]}
    name = "kv-distill-" + hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return ResumeState(prefill, decode, name, fields)


def _state_tensors(prefix: str, state: dict) -> dict:
    """A checkpoint dict {(layer, role): tensor | (A, B)} as flat named tensors."""
    out = {}
    for (layer, role), v in state.items():
        for j, t in enumerate(v if isinstance(v, tuple) else (v,)):
            out[f"{prefix}.{layer}.{role}.{j}"] = t
    return out


def save_distill_resume(rs: Any, done: int, params: list, opt: Any, best: dict, tracker: Any) -> None:
    """One atomic checkpoint after ``done`` optimizer steps: params, AdamW state, best checkpoint, tracker."""
    import torch

    from .resume import hexf

    tensors = {f"p{i}": p for i, p in enumerate(params)}
    for i, p in enumerate(params):
        for k, v in opt.state.get(p, {}).items():
            tensors[f"o{i}.{k}"] = v if torch.is_tensor(v) else torch.tensor(float(v))
    tensors.update(_state_tensors("best", best["state"]))
    trk = None if tracker is None else {"best": hexf(tracker.best), "best_step": tracker.best_step, "bad": tracker.bad,
                                        "curve": {str(k): hexf(v) for k, v in tracker.curve.items()}}
    z = {}  # mlp adapter diagnostics (absent for linear adapters)
    if best.get("z") is not None or best.get("z_init") is not None:
        z = {"z": {"best": best.get("z"), "init": best.get("z_init")}}
    rs.save_tensors("distill_state", tensors, done=int(done), best_loss=hexf(best["loss"]), best_step=int(best["step"]),
                    tracker=trk, **z)


def load_distill_resume(rs: Any, params: list, opt: Any, best: dict, tracker: Any) -> int:
    """Restore the last checkpoint into params / opt / best / tracker; returns the optimizer steps done (0 = none)."""
    import torch

    from .resume import unhexf

    if not rs.resumed:
        return 0
    got = rs.load_tensors("distill_state")
    if got is None:
        return 0
    t, entry = got
    if any(f"p{i}" not in t for i in range(len(params))):
        return 0
    if any(f"best.{layer}.{role}.0" not in t for (layer, role) in best["state"]):  # an older layout: start over
        return 0
    with torch.no_grad():
        for i, p in enumerate(params):
            p.copy_(t[f"p{i}"].to(device=p.device, dtype=p.dtype))
    sd = opt.state_dict()
    state = {}
    for i, p in enumerate(params):
        st = {k.split(".", 1)[1]: v for k, v in t.items() if k.startswith(f"o{i}.")}
        if st:
            state[i] = {k: (v.to(p.device) if v.dim() else v) for k, v in st.items()}
    opt.load_state_dict({"state": state, "param_groups": sd["param_groups"]})
    template = best["state"]
    restored = {}
    for (layer, role), v in template.items():
        parts = [t[f"best.{layer}.{role}.{j}"].to(device=x.device, dtype=x.dtype)
                 for j, x in enumerate(v if isinstance(v, tuple) else (v,))]
        restored[(layer, role)] = tuple(parts) if isinstance(v, tuple) else parts[0]
    best.update(loss=unhexf(entry["best_loss"]), step=int(entry["best_step"]), state=restored)
    if entry.get("z"):
        best.update(z=entry["z"]["best"], z_init=entry["z"]["init"])
    if tracker is not None and entry.get("tracker"):
        trk = entry["tracker"]
        tracker.best, tracker.best_step, tracker.bad = unhexf(trk["best"]), trk["best_step"], int(trk["bad"])
        tracker.curve = {int(k): unhexf(v) for k, v in trk["curve"].items()}
    return int(entry["done"])
