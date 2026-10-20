"""Every frozen config dataclass of kvt: models, OpenRouter endpoints, prompt sets, pairs, methods (stage 1 x stage 2),
controls, evals, speed knobs and pipelines. ``kvt/config/load.py`` builds these from TOML (``extends`` + dotted
overrides; unknown keys rejected), ``kvt/config/keys.py`` hashes their canonical JSON (sha256, 16 hex chars) and
``kvt/config/validate.py`` runs the cross-file checks of ``kvt run --plan``. The config kinds are documented for
users in ``docs/CONFIGS.md``; the on-disk layouts in ``scratchpads/cleanup/SCHEMAS.md``.

Rules that this module enforces:

* **Nothing about a run is assumed.** Run-defining fields have NO defaults: a TOML that omits one fails to load.
  Defaults exist only for discriminator tags (``kind``), load mechanics that never change numerics, and the
  non-hashed ``SpeedConfig`` knobs (``"auto"``). Every value that decides which data is used, how it is tokenized,
  truncated, filtered, ordered or supervised, or what the result is, is a field here (hashed where it matters), a
  recorded provenance field of a pinned data file, a ``[speed]`` knob (numerics only) or a documented definition in a
  docstring below (DECISIONS #33).
* **Additive variants never re-key** (DECISIONS #18). Choices with variants are tagged unions dispatched on ``kind``
  (stage 1, stage 2, data, adapters, stopping rules, loss terms, controls) with no filler fields: adding a variant or
  a loss term leaves every existing canonical JSON, and so every existing key, unchanged. Loss terms are a map: an
  absent term is off.
* **Containers are immutable.** Lists become tuples and tables become :class:`FrozenMap` in ``__post_init__``;
  an int given for a float field becomes a float (so ``lr = 1`` and ``lr = 1.0`` hash alike).
* **Every field is type-checked** against its annotation (Literal members included) at construction; cross-field
  rules of ONE config live in each class's ``_check``; rules across configs (pair x models x evals) live in
  ``kvt/config/validate.py``.
* Only stdlib types here (no torch, no kvt imports): configs are loadable on any CPU box.

Dropped legacy fields
---------------------
Map from the old ``kvt/runconfig.py`` (``BaseFit``, ``CalibStage``, ``DistillStage``, ``RunConfig``),
``kvt/distill.py`` ``DistillConfig``, ``kvt/attn_calib.py`` ``AttnCalibConfig``, ``kvt/rwridge.py`` ``RWRidgeConfig``,
``kvt/sft_small.py`` / ``kvt/reason_sft.py`` CLI flags and the ``KVT_*`` env knobs to the new fields.
"DROPPED" = removed per the user decisions in PLAN.md / DECISIONS.md (no compat code anywhere); a legacy map whose
recipe used a dropped behaviour is migrated read-only with the difference written in its ``LEGACY.md`` (#35).

``RunConfig``
  method ``ridge``             -> stage1 ``TopkRidgeConfig``, stage2 None
  method ``rwridge``           -> stage1 ``RwridgeConfig``, stage2 None
  method ``heterofold``        -> stage1 ``RecolorConfig`` + stage2 ``AttnCalibConfig``
  method ``ridge_distill``     -> stage1 ``ReldepthRidgeConfig`` + stage2 ``KLDistillConfig``
  base                         -> ``<stage1>.docs`` (``DocSetConfig``)
  learned                      -> ``MethodConfig.stage2``
  ridge_lambda                 -> ``<stage1>.lam`` (explicit per stage-1 config; 0.01 in every kept recipe)
  k_candidates                 -> ``TopkRidgeConfig.k_candidates`` / ``RwridgeConfig.k_candidates``
  kv_nu                        -> ``ReldepthRidgeConfig.nu``
  kv_center_ridge              -> ``ReldepthRidgeConfig.center``
  seed                         -> ``MethodConfig.seed`` (required int; legacy ``None`` = unseeded exists only in
                                  migrated map records)
  store_tag, legacy_id, legacy_v1_doc_order, _preset, _flags        DROPPED (keys are hashes of resolved configs)
  standardize (threaded, always False)                              DROPPED
``BaseFit``
  corpus ``domain:generic-mix`` -> ``DocSetConfig(source="pool", name="generic-mix-v1")``
  corpus ``task:<bench>``       -> ``DocSetConfig(source="task", name="<bench>")``
  corpus ``fineweb`` / ``domain:<other>`` / ``evalmatched:<c>``    DROPPED (corpus code deleted; FineWeb-like
                                  sources come back as ``source="hf"`` or a ``families`` filter on the pool)
  n_train, n_select, context_len, stride, scan_limit, token_cap  -> same names on ``DocSetConfig``
  draw_len, extra_pool, reseed, chat_wrap, dedupe                 DROPPED (default in every kept recipe)
  bos                          -> DROPPED; replaced by ``ModelSpec.seq_prefix`` (raw sequences only)
  the pool eligibility "stored Qwen3-1.7B count AND own count >= L" DROPPED: own tokenizer only (DECISIONS #34)
``CalibStage`` / ``AttnCalibConfig`` (HeteroFold stage 2)
  n_train, n_heldout, context_len (cal_train, cal_heldout, cal_seq_len) -> ``AttnCalibConfig.data``
                                  (Trace | SelfStudy | Corpus; the generic recipe trains on the KVLingo self-study
                                  examples, DECISIONS #37)
  epochs, rank, tail_window, lr, weight_decay, grad_clip, init_std, key_kl_weight, key_out_weight, value_eps,
  item_views                   -> same names on ``AttnCalibConfig``
  warmup_frac                  -> ``AttnCalibConfig.warmup_steps`` (old ``max(1, int(frac * n * epochs))``, written out)
  es_continuation              -> ``AttnCalibConfig.cont.length`` (the end-to-end held-out KL span)
  stopping / es_patience / es_min_delta -> ``AttnCalibConfig.stop`` (``EarlyStop`` | ``FixedBest``)
  es_eval_every                -> ``AttnCalibConfig.snapshot_every`` (per-layer steps between whole-map snapshots)
  the selection metric implied by stopping (fixed_best = per-layer attention loss, early_stop = e2e KL)
                               -> ``AttnCalibConfig.select_metric``
  doc_overlap                  -> ``CorpusData.doc_overlap``
  data ``corpus`` | ``traces`` -> ``CorpusData`` | ``TraceData``;  trace_tokens -> ``TraceData.trace_tokens``
  max_train_docs (smoke cap), draw_len / cal_draw_len             DROPPED
``DistillStage`` / ``DistillConfig`` (KVLingo stage 2)
  n_train / distill_docs, n_heldout / heldout_docs, context_len / distill_seq_len -> ``KLDistillConfig.data.*``
  data ``reasoning:generic-selfstudy`` -> ``SelfStudyData(prompts="generic-selfstudy-v1")``; ``traces`` ->
                                  ``TraceData``; ``corpus`` -> ``CorpusData``
  steps, eff_batch, lr, weight_decay, grad_clip -> ``OptimConfig``; lr_schedule -> ``.schedule``
  warmup_frac                  -> ``OptimConfig.warmup_steps`` (old ``max(1, int(frac * steps))``, written out)
  AdamW betas / eps (hard-coded 0.9 / 0.999 / 1e-8) -> ``OptimConfig.betas / .eps``
  rank / distill_rank          -> ``LowRankAdapter.rank`` (or ``MlpAdapter.hidden``; legacy hidden = rank)
  init_std / distill_init_std, train_means, distill_alpha -> ``LowRankAdapter.init_std / .train_means / .alpha``
  adapter ``linear`` | ``mlp`` | ``full`` -> ``LowRankAdapter`` | ``MlpAdapter`` | ``FullAdapter``
  continuation / continuation_len -> ``ContinuationConfig.length`` (traces: == ``TraceData.trace_tokens``)
  continuation_source ``policy`` -> ``cont.source="stored"`` (the answer set); ``student`` -> ``"student"``;
                                  ``next`` -> ``"document"`` (corpus only); ``repeat`` DROPPED
  continuation_mode            -> ``ContinuationConfig.mode``
  heldout_source               -> ``HeldoutConfig.source``
  the whole-turn loss mask     -> ``ContinuationConfig.supervise = "both"``, ``window = "turn_prefix"`` (DECISIONS #15)
  chat_layout ``prompt``       -> implied by ``SelfStudyData``; ``transcript`` DROPPED
  min_response                 DROPPED
  eval_every                   -> ``HeldoutConfig.every``; stopping / es_patience / es_min_delta -> ``StopConfig``
  the held-out selection path chosen by data kind (fp32 training path vs bf16 eval bridge) -> ``HeldoutConfig.path``
  teacher_topk, divergence, loss_kl -> ``LossConfig.terms["kl"]`` (``KLTerm``)
  loss_attn_out, loss_attn_map, loss_hidden, loss_every -> ``LossConfig.terms["attn_out" | "attn_map" | "hidden"]``
                                  (absent = off; ``layer_every`` per term; they need ``Capability.ATTENTION_PROBS``)
  the per-example-mean reduction -> ``LossConfig.reduce``
  doc_overlap                  -> ``CorpusData.doc_overlap`` (selfstudy / traces: DROPPED, it was a no-op there)
  prefix_mix, pair_shuffle     -> ``CorpusData.prefix_mix / .pair_shuffle``
  trace_target ``model``       -> implied by ``TraceData`` (receiver traces); ``gold`` -> ``SftControl.target`` only;
                                  ``8b_filt`` DROPPED
  trace_loss ``kl`` implied; ``ce`` DROPPED
  the trace-row filters (looped / empty dropped, out of budget kept, trailing stop ids stripped on thinking-off
  benches)                     -> ``TraceData.drop_looped / drop_empty / keep_out_of_budget / strip_stop``
  over-cap self-study prompts (Qwen raised, other families kept) DROPPED: one rule, skip + count (DECISIONS #35)
  key_renorm                   DROPPED
  teacher, adapter_skip, cw_eps, anchor_alpha, decoder_lora_rank, split_at_context, freeze_map   DROPPED (big->small)
  max_train_docs, draw_len / distill_draw_len                     DROPPED
  nu, center_ridge (stage-1 knobs inside DistillConfig) -> ``ReldepthRidgeConfig.nu / .center``
GLM ``glm5_map`` index intercept "fit both, keep lower held-out NRMSE" -> ``ReldepthRidgeConfig.intercept = {index =
  "auto"}``; the per-slot ``"none" | "fit" | "auto"`` is a general knob. Reldepth solve dtype (hard-coded float32)
  -> ``ReldepthRidgeConfig.solve_dtype``.
Recolor (``mapper.fit_heterofold*``): hard-coded radius 4, jitter 1e-6, solve float32 -> ``RecolorConfig``.
``RWRidgeConfig`` gamma, clip_min, clip_max, min_gap, query_every, sinks -> ``RwridgeConfig``; query_block (memory
  bound, exact) -> ``SpeedConfig.rw_query_block``. Layer-scoring probe lambda 1e-6 -> ``TopkRidgeConfig.score_lam``;
  the scored slots (key + value R^2 averaged) -> ``score_slots``. k selection: lowest held-out NLL, then smaller k
  (DECISIONS #36; the old cosine / mapping-time tie-breaks DROPPED).
Controls: ``reason_sft --task`` (A+LoRA KL) -> ``LoraKLControl``; ``sft_small train`` -> ``SftControl`` (--mode,
  --target, --kd, --kd-weight, --lr, --epochs, --eff-batch, --rank, --alpha, --dropout, --seed, --finished-only ->
  ``finished_only``; the per-epoch checkpoint picked by val -> ``checkpoint_epoch``; the task-train items ->
  ``n_train``). ``--fold`` (DevEval CV) DROPPED; target ``gold`` -> ``"gold"``; ``8b_s0`` (the task map's own
  first-pass trace file) -> ``"traces"`` (DevEval / QMSum) or ``"eval_rows"`` (MATH-500 / BCB, whose 8b_s0 rows
  were merged with the seed-0 out-of-budget retry); ``8b_think`` -> ``"eval_rows"`` (the receiver's eval-protocol rows
  on the task splits, first pass + retry merged); ``8b_filt`` DROPPED; ``--teacher`` = the pair's receiver (not a
  field). Eff batch "8 below 500 items, else 16" is written out per control. Control recipes are presets
  (``configs/controls/*.toml``) referenced from a pair's ``[controls]`` (DECISIONS #26).
Env knobs (never hashed): KVT_DISTILL_BATCH / KVT_GLM5_TRAIN_BATCH -> ``SpeedConfig.train_batch``;
  KVT_DISTILL_EVAL_BATCH / KVT_GLM5_HELDOUT_BATCH -> ``heldout_batch``; KVT_TEACHER_MEMO_GB -> ``teacher_memo_gb``;
  KVT_HELDOUT_SRC_CACHE_GB -> ``heldout_src_cache_gb``; KVT_PREFILL_CHUNK -> ``prefill_chunk`` (``"auto"`` =
  ``ModelSpec.prefill_chunk``); KVT_GLM5_MOMENTS_EVERY -> ``moments_checkpoint_docs``; KVT_CALIB_HOST_GB /
  KVT_JOB_MEM_GB -> ``calib_host_gb``; KVT_FP8_BWD_DTYPE -> ``ModelSpec.fp8_bwd_dtype`` (hashed into run_key via
  ``ModelSpec.train_identity``); KVT_RECEIVER_GPUS / KVT_RECEIVER_GPU0_SHARE -> ``PairConfig.layout``;
  KVT_GLM5_EFFORT -> ``ModelSpec.chat_options``;
  KVT_STAGE1_MOMENTS, KVT_MAP_FP32, KVT_MAP_FUSED, KVT_RESUME, KVT_BASE_CACHE DROPPED (one path each);
  ``EvalSpec.map_dtype`` replaces KVT_MAP_FP32.
"""

from __future__ import annotations

import functools
import types
import typing
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Literal, TypeAlias, TypeVar

_V = TypeVar("_V")


class ConfigError(ValueError):
    """A config value is missing, mistyped or violates a cross-field rule."""


class FrozenMap(dict[str, _V]):
    """An immutable, hashable ``dict`` (TOML tables inside frozen configs). Subclasses ``dict`` so ``json.dumps`` and
    ``dataclasses.asdict`` treat it as a plain mapping; every mutator raises."""

    def _immutable(self, *_: object, **__: object) -> typing.NoReturn:
        raise TypeError("FrozenMap is immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable  # type: ignore[assignment]

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(frozenset(self.items()))

    def __reduce__(self) -> tuple[type, tuple[dict[str, _V]]]:
        return (FrozenMap, (dict(self),))

    def __copy__(self) -> FrozenMap[_V]:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> FrozenMap[_V]:
        return self


# ------------------------------------------------------------------------------------------------- validation
@functools.cache
def _hints(cls: type) -> dict[str, object]:
    return typing.get_type_hints(cls)


def _is_union(tp: object) -> bool:
    return typing.get_origin(tp) in (typing.Union, types.UnionType)


def _conforms(v: object, tp: object) -> bool:
    """Whether ``v`` matches annotation ``tp`` (after :func:`_coerce`)."""
    if tp is object:
        return True
    if tp is None or tp is type(None):
        return v is None
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is Literal:
        return any(v == a and type(v) is type(a) for a in args)
    if _is_union(tp):
        return any(_conforms(v, a) for a in args)
    if tp is bool:
        return isinstance(v, bool)
    if tp is int:
        return isinstance(v, int) and not isinstance(v, bool)
    if tp is float:
        return isinstance(v, float)
    if tp is str:
        return isinstance(v, str)
    if origin is tuple:
        if not isinstance(v, tuple):
            return False
        if len(args) == 2 and args[1] is Ellipsis:
            return all(_conforms(x, args[0]) for x in v)
        return len(args) == len(v) and all(_conforms(x, a) for x, a in zip(v, args, strict=True))
    if origin in (Mapping, dict) or tp in (Mapping, dict):
        if not isinstance(v, Mapping):
            return False
        kt, vt = args if args else (object, object)
        return all(_conforms(k, kt) and _conforms(x, vt) for k, x in v.items())
    if isinstance(tp, type):
        return isinstance(v, tp)
    raise TypeError(f"unsupported annotation {tp!r}")


def _coerce(v: object, tp: object) -> object:
    """Containers to immutable types (list -> tuple, dict -> FrozenMap) and int -> float for float fields."""
    if _conforms(v, tp):
        if isinstance(v, Mapping) and not isinstance(v, FrozenMap):
            return FrozenMap(dict(v))
        return v
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if _is_union(tp):
        for a in args:
            c = _coerce(v, a)
            if _conforms(c, a):
                return c
        return v
    if tp is float and isinstance(v, int) and not isinstance(v, bool):
        return float(v)
    if origin is tuple and isinstance(v, list | tuple):
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(x, args[0]) for x in v)
        if len(args) == len(v):
            return tuple(_coerce(x, a) for x, a in zip(v, args, strict=True))
        return v
    if (origin in (Mapping, dict)) and isinstance(v, Mapping):
        kt, vt = args if args else (object, object)
        return FrozenMap({k: _coerce(x, vt) for k, x in v.items()})
    return v


class _Config:
    """Mixin for every config dataclass: coerce + type-check each field, then the class's cross-field ``_check``."""

    def __post_init__(self) -> None:
        hints = _hints(type(self))
        for f in fields(self):  # type: ignore[arg-type]
            tp = hints[f.name]
            v = getattr(self, f.name)
            c = _coerce(v, tp)
            if c is not v:
                object.__setattr__(self, f.name, c)
            if not _conforms(c, tp):
                raise ConfigError(f"{type(self).__name__}.{f.name} = {c!r} does not match {tp}")
        self._check()

    def _check(self) -> None:
        """Cross-field rules; raise :class:`ConfigError`."""

    def _require(self, ok: bool, msg: str) -> None:
        if not ok:
            raise ConfigError(f"{type(self).__name__}: {msg}")


def config_dataclass(cls: type) -> type:
    """``@dataclass(frozen=True, kw_only=True)`` for config classes (keyword-only: TOML order never matters)."""
    return dataclass(frozen=True, kw_only=True)(cls)


Auto: TypeAlias = Literal["auto"]
RopeConvention: TypeAlias = Literal["half", "interleaved", "none"]
MapDtype: TypeAlias = Literal["bf16", "fp32"]
SolveDtype: TypeAlias = Literal["float32", "float64"]
Supervise: TypeAlias = Literal["think", "answer", "both"]


def _is_hex(s: str, n: int) -> bool:
    return len(s) == n and all(c in "0123456789abcdef" for c in s)


# ------------------------------------------------------------------------------------------------- sampling
@config_dataclass
class Sampling(_Config):
    """Temperature / top-k / top-p sampling (``kvt.engine.base.pick``: inverse CDF of the top-k distribution, top-p
    applied inside the top-k). Greedy decoding is ``Sampling | None`` = None. Qwen3 thinking: (0.6, 0.95, 20);
    non-thinking: (0.7, 0.8, 20)."""

    temperature: float
    top_p: float
    top_k: int

    def _check(self) -> None:
        self._require(self.temperature > 0 and 0 < self.top_p <= 1 and self.top_k >= 1, f"bad sampling {self}")


@config_dataclass
class LoopConfig(_Config):
    """The loop detector of generated rows (old ``reason.is_looping``): a tail that repeats a period of
    ``min_period``..``max_period`` tokens at least ``repeats`` times, checked every ``check_every`` generated tokens;
    ``stop`` = end the row there (eval and traces generations; answer sets and student rollouts never stop). A looped
    row is a failure for scoring, is never retried and is dropped by trace / SFT consumers (``TraceData.drop_looped``).
    """

    min_period: int
    max_period: int
    repeats: int
    check_every: int
    stop: bool

    def _check(self) -> None:
        self._require(1 <= self.min_period <= self.max_period and self.repeats >= 2 and self.check_every >= 1,
                      f"bad loop detector {self}")


# ------------------------------------------------------------------------------------------------- models
@config_dataclass
class ModelSpec(_Config):
    """One pinned checkpoint (``configs/models/<name>.toml``).

    ``adapter`` names an entry of ``kvt.models.registry.ADAPTERS`` (checked by ``load.py``; a new family is one
    registry line); ``adapter_options`` = family options the adapter validates (e.g. a DSA dense / sparse switch;
    ``{}`` for every current model). Both are identity.
    ``tokenizer_id`` / ``tokenizer_revision`` and ``chat`` may name ANOTHER checkpoint's tokenizer and chat template
    when a pair must see identical ids (``ministral-3b`` uses the Mistral-Medium-3.5-128B tokenizer and template,
    critic #25); ``kvt run --plan`` refuses a pair whose source and receiver tokenizer fingerprints differ
    (``kvt.config.validate.check_pair``, DECISIONS #20).
    ``seq_prefix`` = start tokens (as token strings) of RAW (non-chat) sequences only: stage-1 docs and choice-mode
    raw prompts. Chat formats own their start tokens (``kvt/models/chat.py``). Encoding always uses
    ``add_special_tokens=False`` and every builder calls ``kvt.models.base.exactly_one_start``.
    ``thinking`` = the model's thinking capability (DECISIONS #23): ``toggle`` (Qwen3), ``always`` (GLM: no real off
    mode) or ``never`` (ERNIE, Mistral); ``kvt.models.thinking.resolve_thinking`` is the only consumer.
    ``rope`` = the explicit RoPE convention of EVERY cache slot of this model's adapter (GQA: ``k``, ``v``; MLA:
    ``rope_k``, ``latent`` and, on DSA models, ``index``); ``"none"`` for slots without RoPE. ``"half"`` = the
    half-split strip/apply (Qwen, Mistral, and GLM's de-interleaved write); ``"interleaved"`` = ERNIE-4.5.
    ``context_max`` = the model's REAL trained window from its pinned config / model card (DECISIONS #32; Qwen3 32768:
    its config's 40960 is 32k output + 8k prompt headroom); ``--plan`` checks every recipe / eval length against
    ``min(source, receiver).context_max``.
    ``hf_cache`` picks the weight cache root that ``kvt/paths.py`` derives (``shm`` = /dev/shm, ``disk`` = hot disk);
    one model, one cache dir (critic #20).
    """

    name: str
    hf_id: str
    revision: str
    adapter: str                                # a key of kvt.models.registry.ADAPTERS (checked by load.py)
    adapter_options: Mapping[str, str | int | bool]
    tokenizer_id: str
    tokenizer_revision: str
    chat: str                                   # a format name in kvt/models/chat.py (checked by load.py)
    chat_options: Mapping[str, str]             # e.g. {"effort": "high"} (GLM-5)
    thinking: Literal["toggle", "always", "never"]
    seq_prefix: tuple[str, ...]                 # () | ("<s>",) | ("[gMASK]", "<sop>")
    weights: Literal["bf16", "fp8_dequant", "fp8_native"]
    fp8_bwd_dtype: Literal["bf16", "fp32"] | None   # fp8_native only: dtype of the FP8 input-grad backward
    rope: Mapping[str, RopeConvention]          # slot -> convention
    geometry: Mapping[str, int]                 # asserted at load, e.g. {"layers": 36, "kv_heads": 8, "head_dim": 128}
    context_max: int
    hf_cache: Literal["shm", "disk"]
    gpus: int                                   # default device count of this model (not identity)
    prefill_chunk: int | None                   # recommended prefill chunk; SpeedConfig.prefill_chunk="auto" uses it
    skip_modules: tuple[str, ...] = ()          # modules not loaded (vision tower); load mechanics only
    weight_key_remap: Mapping[str, str] = field(default_factory=FrozenMap)   # checkpoint key prefix -> model prefix

    def _check(self) -> None:
        self._require(len(self.revision) >= 12, f"{self.name}: revision must be an immutable commit hash")
        self._require(len(self.tokenizer_revision) >= 12, f"{self.name}: tokenizer revision must be pinned")
        self._require((self.fp8_bwd_dtype is not None) == (self.weights == "fp8_native"),
                      f"{self.name}: fp8_bwd_dtype is set iff weights == 'fp8_native'")
        self._require(bool(self.rope), f"{self.name}: rope must name every cache slot")
        self._require(self.gpus >= 1 and self.context_max > 0, f"{self.name}: gpus >= 1, context_max > 0")
        self._require(self.prefill_chunk is None or self.prefill_chunk > 0, f"{self.name}: prefill_chunk > 0")

    def identity(self) -> dict[str, object]:
        """The run-defining fields (embedded in answers / stats / run / result keys). Excludes name, geometry,
        context_max, hf_cache, gpus, prefill_chunk, skip_modules, weight_key_remap, thinking (eval protocols and answer
        headers carry the resolved thinking) and fp8_bwd_dtype (training only: :meth:`train_identity`)."""
        return {"hf_id": self.hf_id, "revision": self.revision, "adapter": self.adapter,
                "adapter_options": dict(self.adapter_options), "tokenizer_id": self.tokenizer_id,
                "tokenizer_revision": self.tokenizer_revision, "chat": self.chat,
                "chat_options": dict(self.chat_options), "seq_prefix": list(self.seq_prefix),
                "weights": self.weights, "rope": dict(self.rope)}

    def train_identity(self) -> dict[str, object]:
        """Fields that change only gradients through this model (hashed into run_key / control_key, not elsewhere)."""
        return {"fp8_bwd_dtype": self.fp8_bwd_dtype}


@config_dataclass
class ReaskConfig(_Config):
    """OpenRouter re-ask rules (they decide which rows exist, so they are identity). ``empty_accept_from``: a reply
    that stops with an empty answer is asked again and accepted from this attempt on (old ``or_native``: the third).
    ``cut_extra`` / ``cut_rounds``: an ANSWER-SET turn the provider cut at its budget that re-tokenises shorter than
    the set's cap is asked again with ``cut_extra`` more tokens, at most ``cut_rounds`` times, then cut (evals accept
    length stops as returned)."""

    empty_accept_from: int
    cut_extra: int
    cut_rounds: int

    def _check(self) -> None:
        self._require(self.empty_accept_from >= 1 and self.cut_extra >= 0 and self.cut_rounds >= 0, "bad re-ask rule")


@config_dataclass
class OpenRouterEndpoint(_Config):
    """A named, pinned OpenRouter endpoint (``configs/openrouter.toml``): requests send ``provider.order=[provider]``,
    ``allow_fallbacks=false`` and the quantization; the served dated slug is pinned from the first row and drift is
    refused. ``rpm`` / ``workers`` are rate mechanics and ``legacy`` is a usage rule (none of them identity). A
    ``legacy`` endpoint exists only so migrated rows resolve to a named endpoint: no pair backend may name it
    (``kvt/config/load.py``), so no new generation ever uses it.

    Thinking (DECISIONS #23): ``thinking_modes`` = the modes the provider HONOURS (``on`` / ``off``);
    ``reasoning_returned`` = whether the reasoning text comes back (``full`` | ``summary`` | ``none``); ``effort`` =
    the reasoning effort sent (None = not sent). A thinking-on request sends ``reasoning = {**reasoning, "effort":
    effort}``; a thinking-off request sends ``{"enabled": false}``. ``reasoning`` holds the OTHER provider reasoning
    parameters as typed (``{"max_tokens": 1024, "exclude": true}``); ``exclude = true`` means ``reasoning_returned =
    "none"``. ``kvt.models.thinking.resolve_thinking`` refuses a mode the endpoint does not honour, and a served row
    in the wrong mode is ``ServedDrift``."""

    name: str
    model: str | None                # ModelSpec name it stands for; None = a scorer-only endpoint (the QMSum judge)
    slug: str                        # e.g. "z-ai/glm-5.3"
    provider: str                    # e.g. "z-ai"
    quantization: str                # e.g. "fp8"
    reasoning: Mapping[str, str | int | bool]   # other reasoning params, sent as is when thinking
    effort: str | None
    thinking_modes: tuple[Literal["on", "off"], ...]
    reasoning_returned: Literal["full", "summary", "none"]
    reask: ReaskConfig
    rpm: int
    workers: int
    legacy: bool = False             # read-only: names the served endpoint of migrated rows; never generates

    def _check(self) -> None:
        self._require(self.rpm >= 1 and self.workers >= 1, f"{self.name}: rpm and workers >= 1")
        self._require(bool(self.thinking_modes) and len(set(self.thinking_modes)) == len(self.thinking_modes),
                      f"{self.name}: thinking_modes = a non-empty subset of on / off")
        self._require("effort" not in self.reasoning and "enabled" not in self.reasoning,
                      f"{self.name}: effort is its own field and enabled is set per request; not in reasoning")
        self._require(self.reasoning.get("exclude") is not True or self.reasoning_returned == "none",
                      f"{self.name}: reasoning.exclude = true means reasoning_returned = 'none'")

    def identity(self) -> dict[str, object]:
        return {"slug": self.slug, "provider": self.provider, "quantization": self.quantization,
                "reasoning": dict(self.reasoning), "effort": self.effort,
                "reask": {"empty_accept_from": self.reask.empty_accept_from, "cut_extra": self.reask.cut_extra,
                          "cut_rounds": self.reask.cut_rounds}}


@config_dataclass
class BackendId(_Config):
    """Where generations come from: local HF (``"hf"``), a pinned OpenRouter endpoint (``"openrouter:<name>"``) or a
    MIGRATED legacy multi-provider set (``kind = "legacy"``, ``endpoints`` = the endpoints its rows mix, in the order
    the pair's ``BackendsConfig.legacy`` lists them; read-only: generation refuses it). Part of every native result
    key and of the answers key; the legacy identity is ``{"kind": "legacy-multi-provider", "endpoints": [identity,
    ...]}`` (SCHEMAS.md section 4)."""

    kind: Literal["hf", "openrouter", "legacy"]
    endpoint: OpenRouterEndpoint | None = None
    endpoints: tuple[OpenRouterEndpoint, ...] = ()

    def _check(self) -> None:
        self._require((self.endpoint is not None) == (self.kind == "openrouter"), "openrouter needs an endpoint")
        self._require((len(self.endpoints) >= 2) == (self.kind == "legacy"),
                      "a legacy multi-provider backend names >= 2 endpoints; other kinds none")

    def identity(self) -> dict[str, object]:
        if self.kind == "hf":
            return {"kind": "hf"}
        if self.kind == "legacy":
            return {"kind": "legacy-multi-provider", "endpoints": [e.identity() for e in self.endpoints]}
        assert self.endpoint is not None
        return {"kind": "openrouter", **self.endpoint.identity()}

    def spec_str(self) -> str:
        if self.kind == "legacy":
            return "legacy:" + "+".join(e.name for e in self.endpoints)
        return "hf" if self.endpoint is None else f"openrouter:{self.endpoint.name}"

    @classmethod
    def parse(cls, spec: str, endpoints: Mapping[str, OpenRouterEndpoint]) -> BackendId:
        """``"hf"`` | ``"openrouter:<endpoint name>"`` (resolved against ``configs/openrouter.toml``). Legacy sets are
        never parsed from a backend string: :meth:`legacy_set` builds them from ``BackendsConfig.legacy``."""
        if spec == "hf":
            return cls(kind="hf")
        kind, _, name = spec.partition(":")
        if kind != "openrouter" or name not in endpoints:
            raise ConfigError(f"unknown backend {spec!r} (endpoints: {sorted(endpoints)})")
        return cls(kind="openrouter", endpoint=endpoints[name])

    @classmethod
    def legacy_set(cls, names: Iterable[str], endpoints: Mapping[str, OpenRouterEndpoint]) -> BackendId:
        """The migrated multi-provider backend of ``BackendsConfig.legacy[<artifact>]``."""
        names = tuple(names)
        missing = [n for n in names if n not in endpoints]
        if missing:
            raise ConfigError(f"legacy backend: unknown endpoints {missing}")
        return cls(kind="legacy", endpoints=tuple(endpoints[n] for n in names))


# ------------------------------------------------------------------------------------------------- prompt sets
@config_dataclass
class InstructionTemplate(_Config):
    """One instruction of a prompt-set family: ``text`` is a ``str.format`` template over the row's ``fill`` values
    (``{speaker}``, ``{topic}``); ``""`` = no instruction (the context alone)."""

    name: str
    text: str


@config_dataclass
class PromptFamily(_Config):
    """A family of a prompt set: its thinking flag (mapped through the receiver's thinking rule, DECISIONS #23) and its
    instruction templates IN ORDER (the order is the assignment index)."""

    thinking: bool
    templates: tuple[InstructionTemplate, ...]

    def _check(self) -> None:
        names = [t.name for t in self.templates]
        self._require(bool(names) and len(set(names)) == len(names), "templates: non-empty, unique names")


@config_dataclass
class TemplateAssign(_Config):
    """Which template a row gets: ``sha256_mod`` = ``int(sha256("\\0".join((salt, tag, row_id))).hexdigest(), 16) %
    len(family.templates)`` (old ``generic_data._pick``); ``missing_fill = "first"``: a template whose fill value is
    missing or empty in the row falls back to ``templates[0]`` (old speaker / topic rule)."""

    rule: Literal["sha256_mod"]
    salt: str
    tag: str
    missing_fill: Literal["first"]


@config_dataclass
class PromptAssembly(_Config):
    """The user-turn text of a row: ``template.format(context=..., instruction=...)``, or ``empty_instruction``
    when the instruction is ``""`` (old ``generic_data._prompt``: ``context + "\\n\\n" + instruction``). The chat
    format then wraps it (head + text + tail); the context is stored as built (no strip at assembly)."""

    template: str
    empty_instruction: str

    def _check(self) -> None:
        self._require("{context}" in self.template and "{instruction}" in self.template,
                      "template must place {context} and {instruction}")
        self._require("{context}" in self.empty_instruction and "{instruction}" not in self.empty_instruction,
                      "empty_instruction places {context} only")


@config_dataclass
class ContextPin(_Config):
    """The pinned contexts of a prompt set: ``data/<pin>/<file>`` rows ``{id, family, context, fill}`` (SCHEMAS.md
    section 13); the pin's ``MANIFEST.json`` holds the file sha (verified on load)."""

    pin: str
    file: str


@config_dataclass
class PromptSetProvenance(_Config):
    """How the pinned contexts were BUILT (recorded, never re-derived; DECISIONS #33 (b)). It mirrors the pin
    manifest's ``provenance`` block, which ``kvt/data/prompts.py`` checks against this table. ``context_cap`` = the
    contexts were cut to at most this many tokens of ``count_tokenizer["cut"]``; ``max_prompt`` = rows whose built
    prompt exceeded it were not built; ``count_tokenizer`` = role -> ``"<hf id>@<revision>"``; ``derived_from`` = the
    legacy file the rows were converted from (``file``, ``sha256``); ``rules`` = every other build rule, verbatim."""

    context_cap: int
    max_prompt: int
    count_tokenizer: Mapping[str, str]
    derived_from: Mapping[str, str]
    rules: Mapping[str, str]


@config_dataclass
class PromptSetConfig(_Config):
    """``configs/prompts/<name>.toml`` (DECISIONS #16): a self-study prompt set with every instruction visible.

    ``kvt/data/prompts.py`` assembles row r of family f as ``assemble`` over (``contexts`` row r's context, the
    template ``assign`` picks from ``families[f].templates`` filled from the row's ``fill``), with thinking =
    ``families[f].thinking``. The set's identity is CONTENT only: ``prompt_sha = h16([[id, assembled_text, thinking],
    ...])`` in row order (SCHEMAS.md section 2), so an equivalent TOML spelled differently keeps every key and any
    change to a template, the rule or a context changes them. A new instruction mix (e.g. summarize only, or no
    instruction) is a new TOML, no code change."""

    name: str
    contexts: ContextPin
    families: Mapping[str, PromptFamily]
    assign: TemplateAssign
    assemble: PromptAssembly
    provenance: PromptSetProvenance

    def _check(self) -> None:
        self._require(bool(self.families), "a prompt set needs at least one family")


# ------------------------------------------------------------------------------------------------- stage 1
@config_dataclass
class DocSetConfig(_Config):
    """The stage-1 document set (``kvt/data/sources.py`` DocSource plug-ins; its token sha enters stats_key and run_key).

    ``source`` / ``name``:
      * ``pool`` / ``<pinned pool>`` (e.g. ``generic-mix-v1``): rows of a pinned JSONL pool in canonical selection-key
        order (namespace, dataset name and split recorded in the pool pin's manifest); a doc is eligible when the
        MODEL'S OWN tokenizer gives it at least ``context_len`` tokens (``seq_prefix`` included in the length,
        DECISIONS #34; so doc sets may differ per pair) and is truncated to its first ``context_len`` tokens.
      * ``hf`` / ``<dataset>@<revision>:<split>:<field>``: streamed text docs reaching ``context_len``.
      * ``task`` / ``<bench>``: the bench's task-train documents (opened with the receiver's chat head) at natural
        length (never truncated, at most ``context_len``) in doc-id order, stopping at the first doc that would push
        the token total over ``token_cap``; ``n_train`` / ``n_select`` = train / val docs.
    ``families``: per-family TRAIN quotas over the pool's ``family`` column (``{web = 200}`` = only web docs); empty =
    no family filter (key order over all families, the canonical generic-mix-v1 recipe: 40 per family by construction).
    With quotas, ``n_train == sum(quotas)`` and the ``n_select`` held-out docs are the next docs in key order among the
    listed families. ``scan_limit`` caps the pool rows scanned (0 = task sets, where it is unused). ``stride`` = capture
    stride: the fit samples are positions 0, stride, 2 * stride, ... of the whole sequence (start tokens included).
    ``select_stride`` = the stride of the held-out NRMSE pass over the ``n_select`` docs (it decides intercept
    ``auto``; select_k scores one boundary token per doc and does not use it).
    """

    source: Literal["pool", "hf", "task"]
    name: str
    families: Mapping[str, int]
    n_train: int
    n_select: int
    context_len: int
    stride: int
    select_stride: int
    scan_limit: int
    token_cap: int

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_select >= 0, "n_train >= 1, n_select >= 0")
        self._require(self.context_len >= 1 and self.stride >= 1 and self.select_stride >= 1 and self.scan_limit >= 0,
                      "bad length/stride/scan")
        self._require((self.token_cap > 0) == (self.source == "task"), "token_cap > 0 iff source == 'task'")
        self._require(not self.families or self.source == "pool", "families quotas apply to pool sources only")
        self._require(not self.families or sum(self.families.values()) == self.n_train, "family quotas must sum to "
                      "n_train")

    def spec_str(self) -> str:
        return f"{self.source}:{self.name}"


@config_dataclass
class ReldepthRidgeConfig(_Config):
    """KVLingo stage 1: target layer t reads the ``nu`` source layers nearest c(t) = t*(S-1)/(T-1) (0 when T = 1; ties
    to the lower layer, so an even ``nu`` gives a band one layer lower on the left; ``routing()`` decides which slots);
    ridge with ``lam`` added to the SUMMED Gram (unnormalised: its effective strength is lam / rows), uncentered
    (``center=False``: the paper's no-bias map) or centered, solved in ``solve_dtype``. ``intercept`` per TARGET slot
    (key ``"*"`` = every slot not listed): ``none``; ``fit`` (augmented ones column, also penalised); ``auto`` = fit
    both and keep the intercept only if its held-out NRMSE is strictly lower (GLM index, ``glm5_map.py:978-989``)."""

    kind: Literal["reldepth_ridge"] = "reldepth_ridge"
    docs: DocSetConfig
    nu: int
    lam: float
    center: bool
    intercept: Mapping[str, Literal["none", "fit", "auto"]]
    solve_dtype: SolveDtype

    def _check(self) -> None:
        self._require(self.nu >= 1 and self.lam > 0, "nu >= 1, lam > 0")
        self._require("*" in self.intercept, "intercept needs a '*' entry")

    def intercept_for(self, slot: str) -> Literal["none", "fit", "auto"]:
        return self.intercept.get(slot, self.intercept["*"])


@config_dataclass
class TopkRidgeConfig(_Config):
    """Ridge on the top-k source layers per target layer, ranked by the mean single-source R^2 over ``score_slots``
    (same-head ridge probes with ``score_lam``; a listed slot that cannot be scored is refused, never skipped; ties to
    the lower layer; one layer set for every slot); every k in ``k_candidates`` fitted (``lam`` on the summed Gram,
    centered (x_mean / y_mean) when ``center``), then the k rule (``kvt/methods/select_k.py``, DECISIONS #36): on the
    ``n_select`` held-out stage-1 docs map the source's cache of [0, L-2), let the receiver decode token L-2 and take
    the NLL of token L-1; the lowest mean NLL wins, ties go to the smaller k; a candidate with a non-finite doc NLL is
    invalid."""

    kind: Literal["topk_ridge"] = "topk_ridge"
    docs: DocSetConfig
    lam: float
    score_lam: float
    score_slots: tuple[str, ...]
    k_candidates: tuple[int, ...]
    center: bool
    solve_dtype: SolveDtype

    def _check(self) -> None:
        self._require(self.lam > 0 and self.score_lam > 0 and bool(self.k_candidates), "lam, score_lam > 0; k grid")
        self._require(all(k >= 1 for k in self.k_candidates), "k >= 1")
        self._require(bool(self.score_slots) and len(set(self.score_slots)) == len(self.score_slots),
                      "score_slots: non-empty, unique")


@config_dataclass
class RecolorConfig(_Config):
    """HeteroFold stage 1: closed-form moment-matching (Recolor) per target layer over the fixed source neighbourhood
    {pi - radius, pi, pi + radius} (pi(t) = Python ``round`` (half to even) of the relative depth, clipped and
    de-duplicated, so the edge layers read 2 layers); covariance floor ``jitter * (mean diag + jitter)``; needs target
    covariances (``Stage1.target_cov``) and no receiver capability (runs on MLA pairs too, DECISIONS #1)."""

    kind: Literal["recolor"] = "recolor"
    docs: DocSetConfig
    radius: int
    jitter: float
    solve_dtype: SolveDtype

    def _check(self) -> None:
        self._require(self.radius >= 0 and self.jitter > 0, "radius >= 0, jitter > 0")


@config_dataclass
class RwridgeConfig(_Config):
    """Retrieval-weighted ridge: ``TopkRidgeConfig``'s map with each sample weighted per (target layer, head) by the
    receiver's long-range attention mass (queries every ``query_every`` from ``min_gap``; keys t < ``sinks`` weigh 0),
    normalised to mean 1 over all samples, raised to ``gamma``, clipped to [clip_min, clip_max], renormalised. Same
    layer scoring (``score_slots``) and k rule as ``TopkRidgeConfig``."""

    kind: Literal["rwridge"] = "rwridge"
    docs: DocSetConfig
    lam: float
    score_lam: float
    score_slots: tuple[str, ...]
    k_candidates: tuple[int, ...]
    gamma: float
    clip_min: float
    clip_max: float
    min_gap: int
    query_every: int
    sinks: int
    solve_dtype: SolveDtype

    def _check(self) -> None:
        self._require(self.lam > 0 and self.score_lam > 0 and bool(self.k_candidates), "lam, score_lam > 0; k grid")
        self._require(bool(self.score_slots) and len(set(self.score_slots)) == len(self.score_slots),
                      "score_slots: non-empty, unique")
        self._require(0 < self.clip_min <= self.clip_max, "0 < clip_min <= clip_max")
        self._require(self.min_gap >= 1 and self.query_every >= 1 and self.sinks >= 0, "bad query geometry")
        self._require(self.docs.context_len > self.min_gap, "docs must be longer than min_gap")


Stage1Config: TypeAlias = ReldepthRidgeConfig | TopkRidgeConfig | RecolorConfig | RwridgeConfig


# ------------------------------------------------------------------------------------------------- stage 2 data
@config_dataclass
class SelfStudyData(_Config):
    """Generic stage 2 on a prompt set (``prompts`` = ``configs/prompts/<name>.toml``; its CONTENT sha, not the name,
    enters ``run_key`` / ``answers_key``): held-out = the first ``n_heldout`` rows, train = the next ``n_train``.

    ``mapped``: which part of the user turn the SOURCE prefills (DECISIONS #19): ``context+instruction`` (legacy) or
    ``context`` (the receiver reads the instruction natively). ``prompt_cap``: a row whose prompt (the receiver chat
    format's start tokens + head + assembled text, counted with the receiver's own tokenizer) is longer is SKIPPED and
    counted in the record (one rule, DECISIONS #35); ``prompt_cap + cont.length == context_len`` (the
    assistant-open tail counts in ``cont.length``).

    ``answers_cap`` / ``answers_sampling`` (DECISIONS #5) = the answer set this recipe trains on: its generation
    ``cap`` (tail + turn tokens, the header's ``cap``) and its per-thinking-flag sampling (keys ``think`` and
    ``nothink``, the header's ``sampling``; a row samples with the entry of its flag under the receiver's thinking
    rule). Both are hashed with the method, so a recipe names its answers explicitly; ``cont.length <= answers_cap``
    (the stored turn is truncated to ``cont.length``). The canonical sup1k value is cap 1024. Student rollouts
    (``cont.source`` / ``heldout.source`` = ``student``) sample with ``answers_sampling`` too."""

    kind: Literal["selfstudy"] = "selfstudy"
    prompts: str
    mapped: Literal["context+instruction", "context"]
    n_train: int
    n_heldout: int
    prompt_cap: int
    context_len: int
    answers_cap: int
    answers_sampling: Mapping[str, Sampling]

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_heldout >= 1 and self.context_len >= 1, "bad sizes")
        self._require(1 <= self.prompt_cap < self.context_len, "1 <= prompt_cap < context_len")
        self._require(self.answers_cap >= 1, "answers_cap >= 1")
        self._require(set(self.answers_sampling) == {"think", "nothink"},
                      f"answers_sampling keys must be think and nothink, got {sorted(self.answers_sampling)}")


@config_dataclass
class TraceData(_Config):
    """Task stage 2 on the receiver's traces of ``task`` (bench): the rows of eval ``traces_eval`` (mode ``traces``)
    over the bench's task train / val splits; ``n_train`` / ``n_heldout`` = train / val ITEMS; the loss runs over the
    first ``trace_tokens`` trace tokens (the trace = the row's generated ids).

    Row filters (they decide which items train, so they are hashed): ``drop_looped`` (loop detector rows),
    ``drop_empty`` (empty traces), ``keep_out_of_budget`` (rows that hit the budget); ``strip_stop`` = remove the
    trailing stop ids of finished rows (legacy: true on thinking-off benches, false on thinking-on ones)."""

    kind: Literal["traces"] = "traces"
    task: str
    traces_eval: str
    n_train: int
    n_heldout: int
    context_len: int
    trace_tokens: int
    drop_looped: bool
    drop_empty: bool
    keep_out_of_budget: bool
    strip_stop: bool

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_heldout >= 1 and self.trace_tokens >= 1, "bad sizes")


@config_dataclass
class CorpusData(_Config):
    """Corpus stage 2: documents of a DocSource (same ``source`` / ``name`` / ``families`` / ``scan_limit`` meaning as
    :class:`DocSetConfig`) of ``context_len`` tokens; the held-out docs are the first ``n_heldout`` in key order, then
    the train docs; the supervised span is the document's own last ``cont.length`` tokens. ``doc_overlap`` vs the
    stage-1 docs: ``exclude`` = disjoint by doc id, ``allow`` = first docs in key order. ``prefix_mix`` = mixed
    mapped-prefix lengths (doc i uses P[i % len(P)]); ``pair_shuffle`` ``cross_doc`` = the null-map control (source doc
    i prefills doc (i + 1) mod n of its split while the student and teacher use doc i)."""

    kind: Literal["corpus"] = "corpus"
    source: Literal["pool", "hf"]
    name: str
    families: Mapping[str, int]
    n_train: int
    n_heldout: int
    context_len: int
    scan_limit: int
    doc_overlap: Literal["exclude", "allow"]
    prefix_mix: tuple[int, ...]
    pair_shuffle: Literal["none", "cross_doc"]

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_heldout >= 1 and self.context_len >= 1, "bad sizes")
        self._require(self.scan_limit >= 0, "scan_limit >= 0")


DataConfig: TypeAlias = SelfStudyData | TraceData | CorpusData


# ------------------------------------------------------------------------------------------------- stage 2 parts
@config_dataclass
class ContinuationConfig(_Config):
    """What is teacher-forced and supervised after the mapped prefix (``kvt/data/examples.py`` builds the one loss
    mask, ``Example.loss_rows``, from these fields and ``ChatFormat.split_turn``; batching never derives it).

    ``source``: ``stored`` = the receiver's stored turn (selfstudy: the answer set; traces: the trace rows);
    ``student`` = the base map's own rollout; ``document`` = the doc's own next tokens (corpus only).
    ``mode``: ``natural`` = each example's whole turn capped at ``length``; ``fixed`` = exactly ``length`` tokens.
    ``length`` counts the assistant-open tail too (selfstudy); traces: ``length == TraceData.trace_tokens``.

    Supervision (DECISIONS #15 / #19 / #39). A loss row is the receiver's next-token distribution AT a continuation
    token (row j predicts token j + 1; the first token is never predicted, the row after the last token is), and a row
    carries loss when the token it predicts lies in the supervised span:
      * ``supervise``: ``think`` = the reasoning block (open and close markers included); ``answer`` = the tokens after
        the block (a thinking-off turn: the whole turn); ``both`` = the whole continuation (assistant-open tail
        included: the legacy mask of every old recipe).
      * ``window``: ``turn_prefix`` = teacher-force the first ``length`` tokens and supervise the span inside them
        (legacy); ``span`` = teacher-force everything up to the span and take its first ``length`` tokens.
        ``both`` has one spelling: ``turn_prefix``.
      * ``supervise_question``: the receiver-native question tokens carry loss too (traces: the question is read
        natively; selfstudy only with ``mapped = "context"``). Legacy is false everywhere (#39: the trace loss sits on
        the rows predicting the first ``trace_tokens`` trace tokens, including the last prompt row that predicts
        trace[0]).
      * ``on_unclosed``: under ``answer``, a row whose think block never closed (truncated at the cap) is dropped and
        counted (``drop``) or refused (``error``); read only under ``answer``.
    Held-out KL uses the same mask as training."""

    source: Literal["stored", "student", "document"]
    mode: Literal["natural", "fixed"]
    length: int
    supervise: Supervise
    window: Literal["turn_prefix", "span"]
    supervise_question: bool
    on_unclosed: Literal["drop", "error"]

    def _check(self) -> None:
        self._require(self.length >= 1, "length >= 1")
        self._require(self.supervise != "both" or self.window == "turn_prefix",
                      "supervise 'both' is spelled with window 'turn_prefix'")


@config_dataclass
class HeldoutConfig(_Config):
    """The held-out check of stage 2 (the checkpoint-selection signal; never a ranking of methods): every ``every``
    optimizer steps, plus at step 0 (the stage-1 map is a candidate) when ``at_step0``, plus the final step; the best
    check wins, ties to the earliest. ``metric`` = the forward KL of the receiver through the mapped prefix over the
    held-out examples' supervised rows (whatever the training divergence). ``source`` = the held-out continuations:
    ``same`` as training, or ``student`` (the base map's rollouts; selfstudy only). ``path`` = how the map is applied
    for the check: ``train_fp32`` (the training objective, fp32 map) or ``eval_dtype`` (the eval path, the cache dtype;
    legacy task recipes)."""

    every: int
    at_step0: bool
    metric: Literal["forward_kl"]
    source: Literal["same", "student"]
    path: Literal["train_fp32", "eval_dtype"]

    def _check(self) -> None:
        self._require(self.every >= 1, "every >= 1")


@config_dataclass
class LowRankAdapter(_Config):
    """W0 + (alpha / rank, or 1 when alpha is None) * A @ B per trainable target slot and layer; A ~ N(0, init_std^2),
    B = 0 (drawn up front per layer, key then value); folded into W. ``train_means`` also trains ``y_mean``. Which
    slots are trainable is the adapter's ``Slot.trainable`` (GLM's index slot is not)."""

    kind: Literal["lowrank"] = "lowrank"
    rank: int
    init_std: float
    alpha: float | None
    train_means: bool

    def _check(self) -> None:
        self._require(self.rank >= 1 and self.init_std > 0, "rank >= 1, init_std > 0")


@config_dataclass
class MlpAdapter(_Config):
    """Residual ``act(x_c @ U + b1) @ V`` of width ``hidden`` (U ~ N(0, init_std^2), b1 = 0, V = 0), carried in the
    SlotMap (``mlp.*`` tensors)."""

    kind: Literal["mlp"] = "mlp"
    hidden: int
    activation: Literal["gelu_erf"]
    init_std: float
    train_means: bool

    def _check(self) -> None:
        self._require(self.hidden >= 1 and self.init_std > 0, "hidden >= 1, init_std > 0")


@config_dataclass
class FullAdapter(_Config):
    """W itself trained from W0."""

    kind: Literal["full"] = "full"
    train_means: bool


AdapterConfig: TypeAlias = LowRankAdapter | MlpAdapter | FullAdapter


@config_dataclass
class KLTerm(_Config):
    """Final-logit KL per supervised row: ``forward`` = KL(teacher || student), ``reverse`` = KL(student || teacher);
    ``teacher_topk`` = the biased top-K teacher (None = exact full vocabulary)."""

    kind: Literal["kl"] = "kl"
    weight: float
    divergence: Literal["forward", "reverse"]
    teacher_topk: int | None

    def _check(self) -> None:
        self._require(self.weight > 0 and (self.teacher_topk is None or self.teacher_topk >= 1),
                      "weight > 0, teacher_topk >= 1")


@config_dataclass
class AttnOutTerm(_Config):
    """Per-layer attention-output MSE on every ``layer_every``-th layer (+ the last); needs ATTENTION_PROBS."""

    kind: Literal["attn_out"] = "attn_out"
    weight: float
    layer_every: int

    def _check(self) -> None:
        self._require(self.weight > 0 and self.layer_every >= 1, "weight > 0, layer_every >= 1")


@config_dataclass
class AttnMapTerm(_Config):
    """Per-layer attention-map KL on every ``layer_every``-th layer (+ the last); needs ATTENTION_PROBS."""

    kind: Literal["attn_map"] = "attn_map"
    weight: float
    layer_every: int

    def _check(self) -> None:
        self._require(self.weight > 0 and self.layer_every >= 1, "weight > 0, layer_every >= 1")


@config_dataclass
class HiddenTerm(_Config):
    """Per-layer hidden-state MSE on every ``layer_every``-th layer (+ the last); needs ATTENTION_PROBS."""

    kind: Literal["hidden"] = "hidden"
    weight: float
    layer_every: int

    def _check(self) -> None:
        self._require(self.weight > 0 and self.layer_every >= 1, "weight > 0, layer_every >= 1")


LossTermConfig: TypeAlias = KLTerm | AttnOutTerm | AttnMapTerm | HiddenTerm


@config_dataclass
class LossConfig(_Config):
    """Training loss = sum over ``terms`` of weight x term (``kvt/train/loss_terms`` registry). Each key is its term's
    ``kind``; an ABSENT term is off (so adding a term kind never re-keys an existing recipe). ``reduce``:
    ``example_mean`` = mean over each example's supervised rows, then over the examples of the step (legacy KVLingo);
    ``token_mean`` = mean over every supervised row of the step."""

    terms: Mapping[str, LossTermConfig]
    reduce: Literal["example_mean", "token_mean"]

    def _check(self) -> None:
        self._require(bool(self.terms), "at least one loss term")
        for k, t in self.terms.items():
            self._require(k == t.kind, f"loss term key {k!r} must equal its kind {t.kind!r}")

    @property
    def per_layer(self) -> bool:
        """Any per-layer term (every term but ``kl``) is on."""
        return any(k != "kl" for k in self.terms)


@config_dataclass
class OptimConfig(_Config):
    """AdamW (``betas``, ``eps``, ``weight_decay``); ``eff_batch`` examples per step; example order cyclic
    ((step-1)*eff_batch + j) % n_train, no shuffle; linear warmup over the first ``warmup_steps`` steps (written out;
    the old rule was ``max(1, int(warmup_frac * steps))``), then ``schedule`` (constant, or cosine to 0); gradients
    clipped to ``grad_clip`` (global norm)."""

    steps: int
    eff_batch: int
    lr: float
    schedule: Literal["constant", "cosine"]
    warmup_steps: int
    weight_decay: float
    grad_clip: float
    betas: tuple[float, float]
    eps: float

    def _check(self) -> None:
        self._require(self.steps >= 1 and self.eff_batch >= 1 and self.lr > 0, "steps, eff_batch >= 1; lr > 0")
        self._require(0 <= self.warmup_steps <= self.steps and self.weight_decay >= 0 and self.grad_clip > 0,
                      "bad optim (0 <= warmup_steps <= steps)")
        self._require(all(0 <= b < 1 for b in self.betas) and self.eps > 0, "bad betas / eps")


@config_dataclass
class EarlyStop(_Config):
    """Stop after ``patience`` held-out checks without a new best (kl < best * (1 - min_delta)); keep the best
    (needs a constant learning-rate schedule)."""

    kind: Literal["early_stop"] = "early_stop"
    patience: int
    min_delta: float

    def _check(self) -> None:
        self._require(self.patience >= 1 and self.min_delta >= 0, "patience >= 1, min_delta >= 0")


@config_dataclass
class FixedBest(_Config):
    """Train the whole budget; keep the best held-out check (strictly lower wins)."""

    kind: Literal["fixed_best"] = "fixed_best"


StopConfig: TypeAlias = EarlyStop | FixedBest


@config_dataclass
class KLDistillConfig(_Config):
    """KVLingo stage 2 on ``kvt/train/loop.py``."""

    kind: Literal["kl_distill"] = "kl_distill"
    data: DataConfig
    cont: ContinuationConfig
    adapter: AdapterConfig
    loss: LossConfig
    optim: OptimConfig
    heldout: HeldoutConfig
    stop: StopConfig

    def _check(self) -> None:
        if isinstance(self.stop, EarlyStop):
            self._require(self.optim.schedule == "constant", "early_stop needs schedule 'constant'")
        self._require(self.heldout.source == "same" or isinstance(self.data, SelfStudyData),
                      "heldout.source 'student' needs selfstudy data")
        _check_data_cont(self, self.data, self.cont)


def _check_data_cont(owner: _Config, d: DataConfig, c: ContinuationConfig) -> None:
    """The data x continuation rules shared by every stage-2 config and control."""
    owner._require((d.kind == "corpus") == (c.source == "document"), "cont.source 'document' iff corpus data")
    if isinstance(d, CorpusData):
        owner._require(c.supervise == "both" and not c.supervise_question,
                       "corpus data: supervise 'both', no question (a document has no turn)")
    if isinstance(d, TraceData):
        owner._require(c.source == "stored" and c.mode == "natural" and c.length == d.trace_tokens,
                       "traces: cont = stored, natural, length == trace_tokens")
    if isinstance(d, SelfStudyData):
        owner._require(c.length <= d.answers_cap, f"cont.length {c.length} > answers_cap {d.answers_cap}")
        owner._require(d.prompt_cap + c.length == d.context_len,
                       f"prompt_cap {d.prompt_cap} + cont.length {c.length} != context_len {d.context_len}")
        owner._require(not c.supervise_question or d.mapped == "context",
                       "supervise_question needs mapped = 'context' (the source maps the instruction otherwise)")


@config_dataclass
class AttnCalibConfig(_Config):
    """HeteroFold output-side calibration y0 + (y0 B) G per target layer x {k, v}; its own per-layer-group loop and
    post-hoc whole-map snapshot selection (``kvt/methods/attn_calib.py``, critic #2). Needs ATTENTION_OUTPUT.

    Data (DECISIONS #37): ``SelfStudyData`` = the same self-study examples as KVLingo (so HeteroFold vs KVLingo differ
    only in the stage-2 objective); ``TraceData`` = the task traces; ``CorpusData`` = whole documents. Query positions:
    ``queries = "native"`` = every position the receiver processes itself after the mapped prefix (selfstudy: the
    assistant-open tail + the turn, plus the instruction under ``mapped = "context"``; traces: the question + the
    trace); ``"supervised"`` = only the rows ``cont`` supervises. Corpus data queries the last ``tail_window``
    positions of each document (``queries = "native"``); ``tail_window`` is None for the other data kinds and a
    document no longer than it is refused (never clamped). ``cont`` = the continuation of the end-to-end held-out KL
    (corpus: the document's last ``cont.length`` tokens).

    Per-layer budget: ``item_views`` steps over the trace items (traces, ``epochs = 1``), else ``n_train * epochs``;
    linear warmup over the first ``warmup_steps`` of it (written out; old ``max(1, int(frac * budget))``). B ~
    N(0, init_std^2) drawn up front (key then value), G = 0; the loss is key KL (``key_kl_weight``) + key output
    (``key_out_weight``, normalised by d_model, mean over heads) + value (``value_eps`` floor). Whole-map snapshots
    every ``snapshot_every`` per-layer steps (and step 0) are scored by ``select_metric``: ``layer_attn`` = the
    per-layer held-out calibration loss, ``e2e_kl`` = the end-to-end held-out KL through the eval path; ``stop``
    picks among them (``EarlyStop``: stop after ``patience`` snapshots without a new best)."""

    kind: Literal["attn_calib"] = "attn_calib"
    data: SelfStudyData | TraceData | CorpusData
    cont: ContinuationConfig
    queries: Literal["native", "supervised"]
    rank: int
    epochs: int
    item_views: int
    tail_window: int | None
    lr: float
    weight_decay: float
    grad_clip: float
    init_std: float
    warmup_steps: int
    key_kl_weight: float
    key_out_weight: float
    value_eps: float
    snapshot_every: int
    select_metric: Literal["layer_attn", "e2e_kl"]
    stop: StopConfig

    def _check(self) -> None:
        self._require(self.rank >= 1 and self.epochs >= 1 and self.snapshot_every >= 1, "rank, epochs, snapshot >= 1")
        self._require(self.warmup_steps >= 0, "warmup_steps >= 0")
        _check_data_cont(self, self.data, self.cont)
        if isinstance(self.data, TraceData):
            self._require(self.item_views >= 1 and self.epochs == 1 and isinstance(self.stop, EarlyStop),
                          "traces: item_views >= 1, epochs 1, early_stop")
        else:
            self._require(self.item_views == 0, "selfstudy / corpus: item_views 0")
        if isinstance(self.data, CorpusData):
            self._require(self.tail_window is not None and self.tail_window >= 1 and self.queries == "native",
                          "corpus: tail_window >= 1, queries 'native'")
        else:
            self._require(self.tail_window is None, "tail_window applies to corpus data only")


Stage2Config: TypeAlias = KLDistillConfig | AttnCalibConfig


@config_dataclass
class MethodConfig(_Config):
    """One map recipe = stage 1 (+ optional stage 2) + seed. Any combination is legal when
    ``kvt.methods.base.check_capabilities`` passes for the pair's adapters."""

    seed: int
    stage1: Stage1Config
    stage2: Stage2Config | None

    def _check(self) -> None:
        if self.stage2 is not None and isinstance(self.stage2.data, TraceData):
            d = self.stage1.docs
            self._require(d.source == "task" and d.name == self.stage2.data.task,
                          "trace stage 2 needs stage1.docs = task:<same bench>")

    def task(self) -> str | None:
        """The bench this recipe is specific to (trace stage 2 or task stage-1 docs), else None."""
        if self.stage2 is not None and isinstance(self.stage2.data, TraceData):
            return self.stage2.data.task
        return self.stage1.docs.name if self.stage1.docs.source == "task" else None


# ------------------------------------------------------------------------------------------------- controls
@config_dataclass
class LoraKLControl(_Config):
    """A+LoRA control (old ``reason_sft --task``): a LoRA on the SOURCE model's ``targets`` linears (alpha / rank
    scale; A ~ N(0, init_std), B = 0), trained with the forward KL to the receiver native over the same trace items,
    supervision, steps, batch, lr and stopping as the task map; the source then generates alone."""

    kind: Literal["lora_kl"] = "lora_kl"
    task: str
    data: TraceData
    cont: ContinuationConfig
    rank: int
    alpha: float
    init_std: float
    targets: tuple[str, ...]
    optim: OptimConfig
    heldout: HeldoutConfig
    stop: StopConfig
    seed: int

    def _check(self) -> None:
        self._require(self.rank >= 1 and bool(self.targets) and self.data.task == self.task, "rank >= 1, targets, "
                      "data.task == task")
        if isinstance(self.stop, EarlyStop):
            self._require(self.optim.schedule == "constant", "early_stop needs schedule 'constant'")
        self._require(self.heldout.source == "same", "heldout.source 'same' (trace data)")
        _check_data_cont(self, self.data, self.cont)


@config_dataclass
class SftControl(_Config):
    """A+FT control (old ``sft_small train``): completion-only SFT of the SOURCE on the eval prompts of
    ``prompts_eval`` (its chat format and thinking flag) over the first ``n_train`` items of ``task``'s task-train
    split. Targets:

    * ``gold``: the bench reference answer (``target_eval`` None);
    * ``traces``: the receiver's rows of the traces-mode eval ``target_eval`` (old ``8b_s0`` on DevEval / QMSum: the
      task map's own first-pass traces);
    * ``eval_rows``: the receiver's rows of the generate-mode eval ``target_eval`` on the task splits, first pass +
      out-of-budget retry merged (old ``8b_think`` on thinking-on benches; old ``8b_s0`` + seed-0 retry on MATH-500 /
      BCB). Trained on as generated (``gen_ids``).

    ``supervise`` (DECISIONS #19, the same meaning as ``ContinuationConfig.supervise`` over the target turn; gold
    targets have no reasoning block: ``both``); ``on_unclosed`` as there. Looped targets are always dropped;
    ``finished_only`` also drops out-of-budget ones. Loss: token-mean CE over the supervised target tokens of the
    effective batch (+ ``kd_weight`` x forward KL to the receiver native when ``kd``; teacher logits rounded to bf16).
    ``mode`` ``full``: fp32 master weights + bf16 autocast, rank / alpha / dropout 0; ``lora``: LoRA on ``targets``
    (kaiming-uniform A from a CPU generator, B = 0). AdamW (fused on CUDA, default betas / eps); linear warmup over
    ``max(1, round(warmup_frac * total steps))`` steps (the total depends on the targets kept), then ``schedule``; a
    permutation per epoch seeded by ``Random(f"sft1015|{seed}|{epoch}")``. The kept checkpoint is the one after
    ``checkpoint_epoch`` epochs of that ``epochs``-epoch schedule (the old per-epoch checkpoint picked on val or by the
    fixed E*; CV folds dropped)."""

    kind: Literal["sft"] = "sft"
    task: str
    prompts_eval: str
    n_train: int
    mode: Literal["full", "lora"]
    target: Literal["gold", "traces", "eval_rows"]
    target_eval: str | None
    supervise: Supervise
    on_unclosed: Literal["drop", "error"]
    finished_only: bool
    kd: bool
    kd_weight: float
    rank: int
    alpha: float
    dropout: float
    targets: tuple[str, ...]
    lr: float
    epochs: int
    checkpoint_epoch: int
    eff_batch: int
    weight_decay: float
    grad_clip: float
    warmup_frac: float
    schedule: Literal["cosine", "constant"]
    seed: int

    def _check(self) -> None:
        self._require((self.target_eval is not None) == (self.target != "gold"), "target_eval iff target != gold")
        self._require(not (self.finished_only and self.target == "gold"), "finished_only applies to model targets")
        self._require(self.target != "gold" or self.supervise == "both", "gold targets supervise 'both'")
        if self.mode == "full":
            self._require(self.rank == 0 and self.alpha == 0 and self.dropout == 0 and not self.targets,
                          "full: rank 0, alpha 0, dropout 0, no targets")
        else:
            self._require(self.rank >= 1 and bool(self.targets), "lora: rank >= 1 and targets")
        self._require(self.kd or self.kd_weight == 0, "kd_weight needs kd")
        self._require(self.epochs >= 1 and self.eff_batch >= 1 and self.lr > 0 and self.n_train >= 1,
                      "epochs, eff_batch, n_train >= 1; lr > 0")
        self._require(1 <= self.checkpoint_epoch <= self.epochs, "1 <= checkpoint_epoch <= epochs")
        self._require(0 <= self.warmup_frac < 1 and self.weight_decay >= 0 and self.grad_clip > 0, "bad optim")


ControlConfig: TypeAlias = LoraKLControl | SftControl


# ------------------------------------------------------------------------------------------------- evals
@config_dataclass
class PromptTemplate(_Config):
    """Every text an eval shows the model and the answer rule it reads back (DECISIONS #16; ``kvt/evals/protocol.py``
    renders from it; hashed into ``EvalSpec.protocol()``). ``str.format`` templates over the record fields each bench
    loader documents:

    * ``context``: the span the source prefills under ``split = "ctx"`` (``""`` = no context: short QA);
    * ``question``: the question body (no answer cue, no options, no answer-format instruction);
    * ``answer_cue``: raw (choice) formats, appended after the question (and the lettered options);
    * ``option_line`` (``{letter}``, ``{option}``) and ``letters``: the listed options of option benches;
    * ``continuation`` (``{option}``): option_nll, the scored continuation of one option;
    * ``chat_instruction``: chat format, appended after the question (+ options); ``""`` = none;
    * ``strip_before_instruction``: chat format, strip the question + options before the instruction;
    * ``qonly_context``: choice formats of the qonly arm, the placeholder replacing the context (chat qonly drops the
      context instead);
    * ``chat_joiner``: chat format, between the stripped context and the stripped question (old ``reason.py``);
    * ``short_fallback``: a raw choice prompt of fewer than 2 tokens is re-encoded with this prefix;
    * ``answer_pattern``: letter benches, the answer regex (last case-insensitive match, upper-cased); None = free
      text (scored by the eval's scorer); ``boxed_fallback``: when it never matches, a leading letter inside the last
      ``\\boxed{}``."""

    context: str
    question: str
    answer_cue: str
    option_line: str
    letters: str
    continuation: str
    chat_instruction: str
    strip_before_instruction: bool
    qonly_context: str
    chat_joiner: str
    short_fallback: str
    answer_pattern: str | None
    boxed_fallback: bool


@config_dataclass
class EvalSpec(_Config):
    """One resolved eval (``configs/evals/*.toml`` entry + ``[defaults]``).

    ``mode``: ``choice`` (letters argmax / option-text mean token NLL, first min wins; local HF only), ``generate``
    (first pass at ``budget_first`` + out-of-budget retry at min(``budget_retry``, ``context_cap`` - prompt): only
    rows that ran out of budget and did not loop are retried, a retry replaces its first-pass row, a correct row must
    have stopped; retry rows have ``pass="retry"``), ``traces`` (receiver native rows on the bench's task train / val
    splits: ``budget_first`` only, no retry, looped rows dropped by consumers). ``split``: ``ctx`` = the source
    prefills the context piece and the receiver processes the question; ``full`` = the whole prompt is mapped (short
    QA). ``sampler`` = the token sampler version (``continuous-v1``: top-k, softmax, top-p, inverse CDF with one fp64
    uniform per token from the per-item stream ``item_seed(seed, id, salt)``); None for choice. ``loop`` = the loop
    detector (None for choice). ``order``: ``bench`` = the bench's canonical item order; ``round_robin`` = interleaved
    across documents (question 1 of every document, then 2, ...; the old chat-format ``<bench>_think`` order), on the
    eval items only. ``prompt`` = the templates and the answer rule.

    Hashed into result_key: mode, format, split, thinking, budgets, sampling, seed, context_cap, score_after_think,
    filter_tokenizer, sampler, loop, order, prompt (+ bench version and the arm). Not hashed: n, screen_n, scorer,
    group, label, chance, task_splits, data.

    ``n`` = the items the eval holds after its filters (a pair's ``n`` / ``n_all`` only clip it,
    :meth:`EvalSelection.n_for`). ``scorer``: a name of ``kvt.scoring.base.SCORERS`` (a separate CPU score step), or
    None = the result row's ``correct`` is final (choice evals, scored in run) / never scored (traces). Traces evals:
    the step extent comes from the consumer (``TraceData`` / control: ``n_train`` task-train items + ``n_heldout``
    task-val items), never from ``n`` / ``screen_n``; ``n`` is the largest train-item count a consumer may ask for.
    ``data`` = the data pins the eval reads (``data/<pin>``; restored for its steps)."""

    id: str
    bench: str
    mode: Literal["choice", "generate", "traces"]
    format: Literal["letters", "option_nll", "chat"]
    split: Literal["ctx", "full"]
    thinking: bool
    budget_first: int | None
    budget_retry: int | None
    sampling: Sampling | None
    sampler: Literal["continuous-v1"] | None
    loop: LoopConfig | None
    order: Literal["bench", "round_robin"]
    prompt: PromptTemplate
    n: int
    screen_n: int
    scorer: str | None
    score_after_think: bool
    group: str
    label: str
    chance: float | None
    context_cap: int
    map_dtype: MapDtype
    seed: int
    task_splits: bool
    filter_tokenizer: str            # ModelSpec name whose tokenizer defines item length filters (critic #13)
    data: tuple[str, ...]

    def _check(self) -> None:
        self._require(1 <= self.screen_n <= self.n, f"{self.id}: 1 <= screen_n <= n")
        if self.mode == "choice":
            self._require(self.format in ("letters", "option_nll") and self.budget_first is None
                          and self.budget_retry is None and self.sampling is None and self.sampler is None
                          and self.loop is None,
                          f"{self.id}: choice = letters|option_nll, no budgets, sampling, sampler or loop detector")
            self._require(self.scorer is None, f"{self.id}: choice evals are scored in run (scorer none)")
        else:
            self._require(self.format == "chat" and self.budget_first is not None and self.sampling is not None
                          and self.sampler is not None and self.loop is not None,
                          f"{self.id}: generate/traces = chat format, budget_first, sampling, sampler, loop")
        if self.mode == "traces":
            self._require(self.budget_retry is None and self.task_splits and self.scorer is None,
                          f"{self.id}: traces = no retry, task splits, no scorer")
        if self.budget_retry is not None:
            self._require(self.budget_first is not None and self.budget_retry > self.budget_first,
                          f"{self.id}: budget_retry > budget_first")
        self._require(self.order == "bench" or self.format == "chat", f"{self.id}: round_robin is a chat-format order")

    def protocol(self) -> dict[str, object]:
        """The hashed protocol fields (``kvt.config.keys.result_key``)."""
        from kvt.config.keys import plain  # lazy: keys imports schema types for annotations only

        return {"mode": self.mode, "format": self.format, "split": self.split, "thinking": self.thinking,
                "budget_first": self.budget_first, "budget_retry": self.budget_retry,
                "sampling": plain(self.sampling), "sampler": self.sampler, "loop": plain(self.loop),
                "order": self.order, "prompt": plain(self.prompt),
                "seed": self.seed, "context_cap": self.context_cap, "score_after_think": self.score_after_think,
                "filter_tokenizer": self.filter_tokenizer}


@config_dataclass
class EvalRegistry(_Config):
    """All evals (``configs/evals/*.toml`` merged; one file per group) + named suites."""

    evals: Mapping[str, EvalSpec]
    suites: Mapping[str, tuple[str, ...]]

    def _check(self) -> None:
        for k, e in self.evals.items():
            self._require(k == e.id, f"eval key {k!r} != id {e.id!r}")
        for name, ids in self.suites.items():
            missing = [i for i in ids if i not in self.evals]
            self._require(not missing, f"suite {name}: unknown evals {missing}")


# ------------------------------------------------------------------------------------------------- speed
@config_dataclass
class SpeedConfig(_Config):
    """Exact-only speed knobs: never hashed, never change results beyond float / GPU noise. ``"auto"`` = sized from
    free memory by the step; on OOM the runner halves only the knobs that are ``"auto"`` here (recipe fields never
    change). Pair-level values override pipeline-level ones (:meth:`over`)."""

    train_batch: int | Auto = "auto"               # stage-2 examples per padded forward
    heldout_batch: int | Auto = "auto"             # held-out KL examples per padded forward
    teacher_memo_gb: float | Auto = "auto"         # host RAM for the teacher-logit memo
    teacher_memo_gpu_gb: float | Auto = "auto"     # GPU tier of the teacher memo
    heldout_teacher_disk: bool = True              # persist held-out teachers on hot disk (restarts skip them)
    heldout_src_cache_gb: float | Auto = "auto"    # held-out source-prefill (mapped prefix) cache
    recompute: bool | Auto = "auto"                # recompute receiver layers in backward
    prefill_chunk: int | Auto = "auto"             # "auto" = ModelSpec.prefill_chunk (None = unchunked)
    moments_device: str | Auto = "auto"            # device of the fp64 moment accumulators ("cpu", "cuda:1", ...)
    moments_checkpoint_docs: int = 20              # stage-1 docs between moment checkpoints
    capture_docs_per_forward: int | Auto = "auto"  # equal-length docs per stage-1 capture forward
    calib_host_gb: float | Auto = "auto"           # host RAM of one attn_calib layer group (auto: min(256, 0.5 free))
    ckpt_every_s: int | Auto = "auto"              # min seconds between stage-2 resume saves (auto: every held-out check)
    eval_batch: int | Auto = "auto"                # choice-mode docs per forward
    option_batch: int | Auto = "auto"              # choice-mode options per forward
    ring_slots: int | Auto = "auto"                # decode slots of the generation engines
    cuda_graphs: bool | Auto = "auto"              # auto = on for dense single-GPU models
    rw_query_block: int = 256                      # rwridge sampled queries per softmax block
    score_workers: int | Auto = "auto"             # CPU scorer processes

    def over(self, other: SpeedConfig) -> SpeedConfig:
        """``self`` with every field that ``other`` sets away from the class default taken from ``other``."""
        defaults = SpeedConfig()
        vals = {f.name: getattr(other, f.name) if getattr(other, f.name) != getattr(defaults, f.name)
                else getattr(self, f.name) for f in fields(self)}
        return SpeedConfig(**vals)

    def auto_fields(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self) if getattr(self, f.name) == "auto")


# ------------------------------------------------------------------------------------------------- pairs
@config_dataclass
class PhaseLayout(_Config):
    """GPU layout of one phase, in ids RELATIVE to the step's contiguous allocation of ``gpus`` devices.
    ``first_share`` = the byte share of ``receiver[0]`` when it also holds the source (and map); 1.0 = equal shares."""

    gpus: int
    source: tuple[int, ...]
    receiver: tuple[int, ...]
    first_share: float

    def _check(self) -> None:
        ids = self.source + self.receiver
        self._require(self.gpus >= 1 and bool(self.source) and bool(self.receiver), "gpus >= 1, source, receiver")
        self._require(all(0 <= i < self.gpus for i in ids), "device ids must be < gpus")
        self._require(list(self.receiver) == sorted(set(self.receiver)), "receiver ids sorted, unique")
        self._require(0 < self.first_share <= 1, "0 < first_share <= 1")
        self._require(self.first_share == 1 or self.receiver[0] in self.source, "first_share < 1 only when the "
                      "source shares receiver[0]")


@config_dataclass
class LayoutConfig(_Config):
    fit: PhaseLayout     # stats, fit (stage 1 + 2), controls
    eval: PhaseLayout    # mapped evals (natives use ModelSpec.gpus)


@config_dataclass
class BackendsConfig(_Config):
    """``answers`` = backend of the receiver's answer sets; ``natives`` = backend per model name for native / qonly
    arms (``"hf"`` | ``"openrouter:<endpoint>"``, never a legacy endpoint); ``parity_n`` = rows of the optional,
    non-blocking parity report.

    ``legacy`` declares the migrated ``legacy-multi-provider`` sets of this pair (SCHEMAS.md section 4): artifact
    (``"answers"`` | ``"native:<model>"``) -> the endpoint names (``configs/openrouter.toml``) its migrated rows mix, in
    the order the migration's backend identity lists them. The native arms of a declared model resolve to
    :meth:`BackendId.legacy_set` (read-only: those rows are plotted, never regenerated); new generations always use
    ``answers`` / ``natives``."""

    answers: str
    natives: Mapping[str, str]
    parity_n: int
    legacy: Mapping[str, tuple[str, ...]] = field(default_factory=FrozenMap)

    def _check(self) -> None:
        self._require(self.parity_n >= 0, "parity_n >= 0")
        for art, eps in self.legacy.items():
            kind, _, model = art.partition(":")
            self._require(art == "answers" or (kind == "native" and bool(model)),
                          f"legacy artifact {art!r} must be 'answers' or 'native:<model>'")
            self._require(len(eps) >= 2 and len(set(eps)) == len(eps),
                          f"legacy {art}: a multi-provider set names >= 2 distinct endpoints")


def _check_scope(owner: _Config, evals: object, task: str | None) -> None:
    owner._require(evals != "own_task" or task is not None, "evals 'own_task' needs a task-specific recipe")
    if isinstance(evals, tuple):
        owner._require(bool(evals) and len(set(evals)) == len(evals), "evals: a non-empty list without duplicates")


@config_dataclass
class MapEntry(_Config):
    """A named map of a pair: method preset + dotted overrides (recorded) -> the resolved ``method``.

    ``evals`` = the evals this map's arm runs on (DECISIONS #21 / #30): ``selection`` = every eval of the pair's
    selection; ``own_task`` = the selection's evals of the recipe's own bench (:meth:`MethodConfig.task`) whose
    thinking flag equals the recipe's traces eval (a stage-1-only task map: the bench's traces eval); or an explicit
    list (a subset of the selection, checked by ``kvt.config.validate``).

    ``legacy_run_key`` (DECISIONS #7 / #35): set only for a MIGRATED, read-only map whose recipe the clean code does not
    reproduce (Mistral nu8 / nu16 fitted on stage-1 docs without ``<s>``). It is never fitted and never re-keyed under
    the current identity; it lives at ``maps/legacy/<pair>/<legacy_run_key>/`` with a ``LEGACY.md`` listing how its
    recipe differs and the identities it was trained with in its record. The key is the legacy run hash
    (``"rc-<12 hex>"``). ``method`` still holds the method fields the preset reproduces."""

    preset: str
    override: Mapping[str, object]
    method: MethodConfig
    legacy_run_key: str | None
    evals: tuple[str, ...] | Literal["selection", "own_task"]

    def _check(self) -> None:
        k = self.legacy_run_key
        self._require(k is None or (k.startswith("rc-") and _is_hex(k[3:], 12)),
                      f"legacy_run_key must be 'rc-<12 hex>', got {k!r}")
        _check_scope(self, self.evals, self.method.task())


@config_dataclass
class ControlEntry(_Config):
    """A named control of a pair (DECISIONS #26): control preset (``configs/controls/<preset>.toml``) + dotted
    overrides (recorded) -> the resolved ``control``; ``evals`` as :class:`MapEntry` (controls are task-specific:
    ``own_task`` = the evals of the control's bench with its prompts / traces eval's thinking flag)."""

    preset: str
    override: Mapping[str, object]
    control: ControlConfig
    evals: tuple[str, ...] | Literal["selection", "own_task"]

    def _check(self) -> None:
        _check_scope(self, self.evals, self.control.task)


@config_dataclass
class EvalSelection(_Config):
    """WHICH evals a pair runs (orthogonal to WHAT runs on them: ``PairConfig.arms``, DECISIONS #25).
    ids = suite + add - drop, then ``substitute`` (eval id -> eval id, e.g. Mistral zebralogic -> zebralogic_cot).
    n per eval = :meth:`n_for` (a clip, never a request for more items than the eval holds)."""

    suite: str
    add: tuple[str, ...]
    drop: tuple[str, ...]
    substitute: Mapping[str, str]
    n: Mapping[str, int]
    n_all: int | None

    def _check(self) -> None:
        self._require(all(v >= 1 for v in self.n.values()) and (self.n_all is None or self.n_all >= 1), "n >= 1")

    def resolve(self, suites: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
        """The selected eval ids in order (suite order, then ``add``)."""
        if self.suite not in suites:
            raise ConfigError(f"EvalSelection: unknown suite {self.suite!r} (known: {sorted(suites)})")
        ids = [i for i in (*suites[self.suite], *self.add) if i not in self.drop]
        return tuple(self.substitute.get(i, i) for i in ids)

    def n_for(self, spec: EvalSpec) -> int:
        """``min(n[id] if set, else n_all if set, else spec.n; spec.n)``."""
        want = self.n.get(spec.id, self.n_all if self.n_all is not None else spec.n)
        return min(want, spec.n)


@config_dataclass
class PlotNames(_Config):
    """Display names: source, receiver, and any extra model shown (e.g. a native qwen3-4b bar)."""

    source: str
    receiver: str
    models: Mapping[str, str]


@config_dataclass
class PairConfig(_Config):
    """``configs/pairs/<source>__<receiver>.toml`` (``name`` = the file stem = the durable ``<pair>`` dir).

    Map resolution (``kvt/config/load.py``): preset -> ``map_override`` (dotted, every map of the pair) ->
    ``stage1_context_len`` (preset stage-1 ``context_len`` -> this pair's, e.g. ``{"32768" = 31488}`` for GLM, so the
    same docs survive under its tokenizer, DECISIONS #20) -> the entry's own ``override``. Both pair-level tables are
    key-neutral spellings: only the resolved method is hashed.
    ``arms`` = WHAT runs on the selected evals (DECISIONS #25): ``native:source|receiver|<model>``,
    ``qonly:<same>``, ``map:<name>|<glob>``, ``control:<name>|<glob>``; a map / control arm runs on the evals its
    entry's ``evals`` scope allows."""

    name: str
    source: str
    receiver: str
    layout: LayoutConfig
    backends: BackendsConfig
    stage1_context_len: Mapping[str, int]
    map_override: Mapping[str, object]
    maps: Mapping[str, MapEntry]
    controls: Mapping[str, ControlEntry]
    evals: EvalSelection
    arms: tuple[str, ...]
    plot: PlotNames
    speed: SpeedConfig

    def _check(self) -> None:
        self._require(self.name == f"{self.source}__{self.receiver}", f"pair name must be '{self.source}__"
                      f"{self.receiver}'")
        self._require(self.source != self.receiver, "source != receiver")
        self._require(all(k.isdigit() and v >= 1 for k, v in self.stage1_context_len.items()),
                      "stage1_context_len maps preset lengths (decimal strings) to lengths >= 1")
        self._require(bool(self.arms) and len(set(self.arms)) == len(self.arms), "arms: non-empty, no duplicates")
        for arm in self.arms:
            kind, _, what = arm.partition(":")
            self._require(kind in ("native", "qonly", "map", "control") and bool(what), f"bad arm {arm!r}")


# ------------------------------------------------------------------------------------------------- pipelines
@config_dataclass
class JobConfig(_Config):
    """One DAG job: a pair, which of its maps and controls; natives, scores and plots follow from the pair. ``evals``
    = the eval ids this job runs: empty = the pair's whole selection (``EvalSelection``), otherwise a subset of it.
    The evaluated arms = the pair's ``arms`` restricted to this job's maps and controls (+ natives / qonly), each map /
    control on the evals its entry's ``evals`` scope allows. ``stop_after_screen`` (DECISIONS #22) = run the screen
    phase only (no full eval, full score or full plot); the runner otherwise goes from screen to full by itself."""

    pair: str
    maps: tuple[str, ...]
    controls: tuple[str, ...]
    evals: tuple[str, ...]
    stop_after_screen: bool = False

    def _check(self) -> None:
        self._require(len(set(self.evals)) == len(self.evals), "evals: no duplicates")


@config_dataclass
class PlotStats(_Config):
    """The statistics a plot reports: percentile bootstrap CIs (``ci = "percentile95"``: 2.5 / 97.5 percentiles,
    linear interpolation; ratio resamples with a zero denominator dropped) over ``n_boot`` resamples of whole
    documents drawn with seed ``boot_seed``. Gap recovered = sum(map - A) / sum(B - A) over the common items, reported
    only when B - A is significant (``gap_require_sig``) and / or positive (``gap_require_positive``)."""

    n_boot: int
    boot_seed: int
    ci: Literal["percentile95"]
    gap_require_sig: bool
    gap_require_positive: bool

    def _check(self) -> None:
        self._require(self.n_boot >= 100 and self.boot_seed >= 0, "n_boot >= 100, boot_seed >= 0")


@config_dataclass
class PlotConfig(_Config):
    """``kind="pair"``: one pair (``pair``) with its configured arms; ``kind="ladder"``: one ``source`` and several
    ``receivers`` for map ``map``. ``stats`` = the reported statistics."""

    name: str
    kind: Literal["pair", "ladder"]
    pair: str | None
    source: str | None
    receivers: tuple[str, ...]
    map: str | None
    stats: PlotStats

    def _check(self) -> None:
        if self.kind == "pair":
            self._require(self.pair is not None and self.source is None and not self.receivers and self.map is None,
                          "pair plot: pair only")
        else:
            self._require(self.pair is None and self.source is not None and bool(self.receivers)
                          and self.map is not None, "ladder plot: source, receivers, map")


@config_dataclass
class PipelineConfig(_Config):
    """``configs/pipelines/<name>.toml``: what ``kvt run`` builds. Phases are fixed: answers/traces || stats -> fit ->
    screen -> score -> plot -> full -> score -> plot; natives and controls are independent nodes.

    ``allow_paid`` (DECISIONS #4): paid OpenRouter calls need it set. Without it ``kvt run --plan`` refuses every step
    that would call OpenRouter: answer sets and native / qonly arms on an ``openrouter:`` backend, parity rows and
    the QMSum judge (``kvt.scoring.base.SCORERS[...].endpoint``). ``screen_n`` replaces every eval's ``screen_n`` in the
    screen phase (clipped to the eval's n); like n it never enters a key. ``heartbeat_s`` / ``stale_after_s``: a
    running step heartbeats every ``heartbeat_s``; a dead pid or a heartbeat older than ``stale_after_s`` requeues it."""

    name: str
    gpus: int
    retries: int
    retry_backoff_s: tuple[int, ...]
    push_every_s: int
    push_moments_every_s: int
    push_resume_every_s: int
    heartbeat_s: int
    stale_after_s: int
    allow_paid: bool                 # False: --plan refuses every step that calls OpenRouter (DECISIONS #4)
    screen_n: int | None             # overrides EvalSpec.screen_n for every screen of this pipeline (not hashed)
    jobs: tuple[JobConfig, ...]
    plots: tuple[PlotConfig, ...]
    speed: SpeedConfig

    def _check(self) -> None:
        self._require(self.gpus >= 0 and self.retries >= 0, "gpus, retries >= 0")
        self._require(len(self.retry_backoff_s) >= self.retries, "one backoff per retry")
        self._require(self.screen_n is None or self.screen_n >= 1, "screen_n >= 1")
        self._require(1 <= self.heartbeat_s < self.stale_after_s, "1 <= heartbeat_s < stale_after_s")


def iter_config_classes() -> Iterable[type]:
    """Every config dataclass in this module (load.py dispatch tables and tests)."""
    return tuple(v for v in globals().values() if isinstance(v, type) and is_dataclass(v) and issubclass(v, _Config))
