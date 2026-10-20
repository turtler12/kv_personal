"""Every frozen config dataclass of kvt: models, OpenRouter endpoints, pairs, methods (stage 1 x stage 2), controls,
evals, speed knobs and pipelines. ``kvt/config/load.py`` builds these from TOML (``extends`` + dotted overrides; unknown
keys rejected) and ``kvt/config/keys.py`` hashes their canonical JSON (sha256, 16 hex chars).

Rules that this module enforces:

* **Nothing about a run is assumed.** Run-defining fields have NO defaults: a TOML that omits one fails to load.
  Defaults exist only for discriminator tags (``kind``), load mechanics that never change numerics, and the
  non-hashed ``SpeedConfig`` knobs (``"auto"``).
* **Containers are immutable.** Lists become tuples and tables become :class:`FrozenMap` in ``__post_init__``;
  an int given for a float field becomes a float (so ``lr = 1`` and ``lr = 1.0`` hash alike).
* **Every field is type-checked** against its annotation (Literal members included) at construction; cross-field
  rules live in each class's ``_check``.
* Only stdlib types here (no torch, no kvt imports): configs are loadable on any CPU box.

Dropped legacy fields
---------------------
Map from the old ``kvt/runconfig.py`` (``BaseFit``, ``CalibStage``, ``DistillStage``, ``RunConfig``),
``kvt/distill.py`` ``DistillConfig``, ``kvt/attn_calib.py`` ``AttnCalibConfig``, ``kvt/rwridge.py`` ``RWRidgeConfig``,
``kvt/sft_small.py`` / ``kvt/reason_sft.py`` CLI flags and the ``KVT_*`` env knobs to the new fields.
"DROPPED" = removed per the user decisions in PLAN.md (no compat code anywhere).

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
``CalibStage`` / ``AttnCalibConfig`` (HeteroFold stage 2)
  n_train, n_heldout, context_len (cal_train, cal_heldout, cal_seq_len) -> ``AttnCalibConfig.data`` (Trace|Corpus)
  epochs, rank, tail_window, lr, weight_decay, grad_clip, init_std, key_kl_weight, key_out_weight, value_eps,
  warmup_frac, item_views, es_continuation                        -> same names on ``AttnCalibConfig``
  stopping / es_patience / es_min_delta / es_eval_every           -> ``AttnCalibConfig.stop`` (rule / patience /
                                  min_delta / eval_every = per-layer steps between whole-map snapshots)
  doc_overlap                  -> ``CorpusData.doc_overlap``
  data ``corpus`` | ``traces`` -> ``CorpusData`` | ``TraceData``;  trace_tokens -> ``TraceData.trace_tokens``
  max_train_docs (smoke cap), draw_len / cal_draw_len             DROPPED
``DistillStage`` / ``DistillConfig`` (KVLingo stage 2)
  n_train / distill_docs, n_heldout / heldout_docs, context_len / distill_seq_len -> ``KLDistillConfig.data.*``
  data ``reasoning:generic-selfstudy`` -> ``SelfStudyData(prompts="generic-selfstudy-v1")``; ``traces`` ->
                                  ``TraceData``; ``corpus`` -> ``CorpusData``
  steps, eff_batch, lr, weight_decay, warmup_frac, grad_clip      -> ``OptimConfig``; lr_schedule -> ``.schedule``
  rank / distill_rank          -> ``AdapterConfig.rank`` (lowrank) or ``.hidden`` (mlp; legacy hidden = rank)
  init_std / distill_init_std, train_means, distill_alpha -> ``AdapterConfig.init_std / .train_means / .alpha``
  adapter ``linear`` | ``mlp`` | ``full`` -> ``AdapterConfig.kind`` ``lowrank`` | ``mlp`` | ``full``
  continuation / continuation_len -> ``ContinuationConfig.length`` (traces: == ``TraceData.trace_tokens``)
  continuation_source ``policy`` -> ``cont.source="stored"`` (the answer set); ``student`` -> ``"student"``;
                                  ``next`` -> ``"document"`` (corpus only); ``repeat`` DROPPED
  continuation_mode            -> ``ContinuationConfig.mode``;  heldout_source -> ``ContinuationConfig.heldout_source``
  chat_layout ``prompt``       -> implied by ``SelfStudyData``; ``transcript`` DROPPED
  min_response                 DROPPED
  eval_every, stopping, es_patience, es_min_delta -> ``StopConfig`` (eval_every / rule / patience / min_delta)
  teacher_topk, divergence     -> ``LossConfig.teacher_topk / .divergence``
  loss_kl, loss_attn_out, loss_attn_map, loss_hidden, loss_every -> ``LossConfig.kl / attn_out / attn_map / hidden /
                                  layer_every`` (attn_out / attn_map / hidden need ``Capability.ATTENTION_PROBS``)
  doc_overlap                  -> ``CorpusData.doc_overlap`` (selfstudy / traces: DROPPED, it was a no-op there)
  prefix_mix, pair_shuffle     -> ``CorpusData.prefix_mix / .pair_shuffle``
  trace_target ``model``       -> implied by ``TraceData`` (receiver traces); ``gold`` -> ``SftControl.target`` only;
                                  ``8b_filt`` DROPPED
  trace_loss ``kl`` implied; ``ce`` DROPPED
  key_renorm                   DROPPED
  teacher, adapter_skip, cw_eps, anchor_alpha, decoder_lora_rank, split_at_context, freeze_map   DROPPED (big->small)
  max_train_docs, draw_len / distill_draw_len                     DROPPED
  nu, center_ridge (stage-1 knobs inside DistillConfig) -> ``ReldepthRidgeConfig.nu / .center``
GLM ``glm5_map`` index intercept "fit both, keep lower held-out NRMSE" -> ``ReldepthRidgeConfig.intercept = {index =
  "auto"}``; the per-slot ``"none" | "fit" | "auto"`` is a general knob.
Recolor (``mapper.fit_heterofold*``): hard-coded radius 4, jitter 1e-6, solve float32 -> ``RecolorConfig``.
``RWRidgeConfig`` gamma, clip_min, clip_max, min_gap, query_every, sinks -> ``RwridgeConfig``; query_block (memory
  bound, exact) -> ``SpeedConfig.rw_query_block``. Layer-scoring probe lambda 1e-6 -> ``TopkRidgeConfig.score_lam``.
Controls: ``reason_sft --task`` (A+LoRA KL) -> ``LoraKLControl``; ``sft_small train`` -> ``SftControl`` (--mode,
  --target, --kd, --kd-weight, --lr, --epochs, --eff-batch, --rank, --alpha, --dropout, --seed, --finished-only ->
  ``finished_only``; the per-epoch checkpoint picked by val -> ``checkpoint_epoch``; the task-train items ->
  ``n_train``). ``--fold`` (DevEval CV) DROPPED; target ``gold`` -> ``"gold"``; ``8b_s0`` (the task map's own
  first-pass trace file) -> ``"traces"`` (DevEval / QMSum) or ``"eval_rows"`` (MATH-500 / BCB, whose 8b_s0 rows
  were merged with the seed-0 out-of-budget retry); ``8b_think`` -> ``"eval_rows"`` (the receiver's eval-protocol rows
  on the task splits, first pass + retry merged); ``8b_filt`` DROPPED; ``--teacher`` = the pair's receiver (not a
  field). Eff batch "8 below 500 items, else 16" is written out per control.
Env knobs (never hashed): KVT_DISTILL_BATCH / KVT_GLM5_TRAIN_BATCH -> ``SpeedConfig.train_batch``;
  KVT_DISTILL_EVAL_BATCH / KVT_GLM5_HELDOUT_BATCH -> ``heldout_batch``; KVT_TEACHER_MEMO_GB -> ``teacher_memo_gb``;
  KVT_HELDOUT_SRC_CACHE_GB -> ``heldout_src_cache_gb``; KVT_PREFILL_CHUNK -> ``prefill_chunk`` (``"auto"`` =
  ``ModelSpec.prefill_chunk``); KVT_GLM5_MOMENTS_EVERY -> ``moments_checkpoint_docs``; KVT_FP8_BWD_DTYPE ->
  ``ModelSpec.fp8_bwd_dtype`` (hashed into run_key via ``ModelSpec.train_identity``); KVT_RECEIVER_GPUS /
  KVT_RECEIVER_GPU0_SHARE -> ``PairConfig.layout``; KVT_GLM5_EFFORT -> ``ModelSpec.chat_options``;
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


# ------------------------------------------------------------------------------------------------- models
@config_dataclass
class ModelSpec(_Config):
    """One pinned checkpoint (``configs/models/<name>.toml``).

    ``seq_prefix`` = start tokens (as token strings) of RAW (non-chat) sequences only: stage-1 docs and choice-mode
    raw prompts. Chat formats own their start tokens (``kvt/models/chat.py``). Encoding always uses
    ``add_special_tokens=False`` and every builder calls ``kvt.models.base.exactly_one_start``.
    ``rope`` = the explicit RoPE convention of EVERY cache slot of this model's adapter (GQA: ``k``, ``v``; MLA:
    ``rope_k``, ``latent`` and, on DSA models, ``index``); ``"none"`` for slots without RoPE. ``"half"`` = the
    half-split strip/apply (Qwen, Mistral, and GLM's de-interleaved write); ``"interleaved"`` = ERNIE-4.5.
    ``hf_cache`` picks the weight cache root that ``kvt/paths.py`` derives (``shm`` = /dev/shm, ``disk`` = hot disk);
    one model, one cache dir (critic #20).
    """

    name: str
    hf_id: str
    revision: str
    adapter: Literal["gqa", "mla_dsa"]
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
        headers carry thinking) and fp8_bwd_dtype (training only: :meth:`train_identity`)."""
        return {"hf_id": self.hf_id, "revision": self.revision, "tokenizer_id": self.tokenizer_id,
                "tokenizer_revision": self.tokenizer_revision, "chat": self.chat,
                "chat_options": dict(self.chat_options), "seq_prefix": list(self.seq_prefix),
                "weights": self.weights, "rope": dict(self.rope)}

    def train_identity(self) -> dict[str, object]:
        """Fields that change only gradients through this model (hashed into run_key / control_key, not elsewhere)."""
        return {"fp8_bwd_dtype": self.fp8_bwd_dtype}


@config_dataclass
class OpenRouterEndpoint(_Config):
    """A named, pinned OpenRouter endpoint (``configs/openrouter.toml``): requests send ``provider.order=[provider]``,
    ``allow_fallbacks=false`` and the quantization; the served dated slug is pinned from the first row and drift is
    refused. ``rpm`` / ``workers`` are rate mechanics and ``legacy`` is a usage rule (none of them identity). A
    ``legacy`` endpoint exists only so migrated rows resolve to a named endpoint: no pair backend may name it
    (``kvt/config/load.py``), so no new generation ever uses it."""

    name: str
    model: str | None                # ModelSpec name it stands for; None = a scorer-only endpoint (the QMSum judge)
    slug: str                        # e.g. "z-ai/glm-5.3"
    provider: str                    # e.g. "z-ai"
    quantization: str                # e.g. "fp8"
    reasoning: Mapping[str, str | int | bool]   # sent as is: {"effort": "high"}, {"max_tokens": 1024, "exclude": true}
    rpm: int
    workers: int
    legacy: bool = False             # read-only: names the served endpoint of migrated rows; never generates

    def _check(self) -> None:
        self._require(self.rpm >= 1 and self.workers >= 1, f"{self.name}: rpm and workers >= 1")

    def identity(self) -> dict[str, object]:
        return {"slug": self.slug, "provider": self.provider, "quantization": self.quantization,
                "reasoning": dict(self.reasoning)}


@config_dataclass
class BackendId(_Config):
    """Where generations come from: local HF (``"hf"``) or a pinned OpenRouter endpoint (``"openrouter:<name>"``).
    Part of every native result key and of the answers key."""

    kind: Literal["hf", "openrouter"]
    endpoint: OpenRouterEndpoint | None = None

    def _check(self) -> None:
        self._require((self.endpoint is None) == (self.kind == "hf"), "openrouter needs an endpoint, hf none")

    def identity(self) -> dict[str, object]:
        if self.endpoint is None:
            return {"kind": "hf"}
        return {"kind": "openrouter", **self.endpoint.identity()}

    def spec_str(self) -> str:
        return "hf" if self.endpoint is None else f"openrouter:{self.endpoint.name}"

    @classmethod
    def parse(cls, spec: str, endpoints: Mapping[str, OpenRouterEndpoint]) -> BackendId:
        """``"hf"`` | ``"openrouter:<endpoint name>"`` (resolved against ``configs/openrouter.toml``)."""
        if spec == "hf":
            return cls(kind="hf")
        kind, _, name = spec.partition(":")
        if kind != "openrouter" or name not in endpoints:
            raise ConfigError(f"unknown backend {spec!r} (endpoints: {sorted(endpoints)})")
        return cls(kind="openrouter", endpoint=endpoints[name])


# ------------------------------------------------------------------------------------------------- stage 1
@config_dataclass
class DocSetConfig(_Config):
    """The stage-1 document set (``kvt/data/sources.py`` DocSource plug-ins; its token sha enters stats_key and run_key).

    ``source`` / ``name``:
      * ``pool`` / ``<pinned pool>`` (e.g. ``generic-mix-v1``): rows of a pinned JSONL pool in canonical selection-key
        order; docs must reach ``context_len`` tokens and are truncated to it (``seq_prefix`` included in the length).
      * ``hf`` / ``<dataset>@<revision>:<split>:<field>``: streamed text docs reaching ``context_len``.
      * ``task`` / ``<bench>``: the bench's task-train documents at natural length (never truncated, at most
        ``context_len``) while the token total stays <= ``token_cap``; ``n_train`` / ``n_select`` = train / val docs.
    ``families``: per-family TRAIN quotas over the pool's ``family`` column (``{web = 200}`` = only web docs); empty =
    no family filter (key order over all families, the canonical generic-mix-v1 recipe: 40 per family by construction).
    With quotas, ``n_train == sum(quotas)`` and the ``n_select`` held-out docs are the next docs in key order among the
    listed families. ``scan_limit`` caps the pool rows scanned (0 = task sets, where it is unused). ``stride`` = capture
    stride (every stride-th position is a fit sample).
    """

    source: Literal["pool", "hf", "task"]
    name: str
    families: Mapping[str, int]
    n_train: int
    n_select: int
    context_len: int
    stride: int
    scan_limit: int
    token_cap: int

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_select >= 0, "n_train >= 1, n_select >= 0")
        self._require(self.context_len >= 1 and self.stride >= 1 and self.scan_limit >= 0, "bad length/stride/scan")
        self._require((self.token_cap > 0) == (self.source == "task"), "token_cap > 0 iff source == 'task'")
        self._require(not self.families or self.source == "pool", "families quotas apply to pool sources only")
        self._require(not self.families or sum(self.families.values()) == self.n_train, "family quotas must sum to "
                      "n_train")

    def spec_str(self) -> str:
        return f"{self.source}:{self.name}"


@config_dataclass
class ReldepthRidgeConfig(_Config):
    """KVLingo stage 1: target layer t reads the ``nu`` source layers nearest t*(S-1)/(T-1) (``routing()`` decides
    which slots); ridge on the raw Gram (``center=False``: the paper's uncentered no-bias map) or centered.
    ``intercept`` per TARGET slot (key ``"*"`` = every slot not listed): ``none``; ``fit`` (augmented column);
    ``auto`` = fit both and keep the one with lower held-out NRMSE (GLM index, ``glm5_map.py:978-989``)."""

    kind: Literal["reldepth_ridge"] = "reldepth_ridge"
    docs: DocSetConfig
    nu: int
    lam: float
    center: bool
    intercept: Mapping[str, Literal["none", "fit", "auto"]]

    def _check(self) -> None:
        self._require(self.nu >= 1 and self.lam > 0, "nu >= 1, lam > 0")
        self._require("*" in self.intercept, "intercept needs a '*' entry")

    def intercept_for(self, slot: str) -> Literal["none", "fit", "auto"]:
        return self.intercept.get(slot, self.intercept["*"])


@config_dataclass
class TopkRidgeConfig(_Config):
    """Ridge on the top-k source layers by single-source R^2 (probe lambda ``score_lam``), every k in ``k_candidates``
    fitted, then the CANONICAL k rule (``kvt/methods/select_k.py``: held-out NLL, ties by attention-output cosine,
    mapping time, smaller k). Centered (x_mean / y_mean) when ``center``."""

    kind: Literal["topk_ridge"] = "topk_ridge"
    docs: DocSetConfig
    lam: float
    score_lam: float
    k_candidates: tuple[int, ...]
    center: bool
    solve_dtype: Literal["float32", "float64"]

    def _check(self) -> None:
        self._require(self.lam > 0 and self.score_lam > 0 and bool(self.k_candidates), "lam, score_lam > 0; k grid")
        self._require(all(k >= 1 for k in self.k_candidates), "k >= 1")


@config_dataclass
class RecolorConfig(_Config):
    """HeteroFold stage 1: closed-form moment-matching (Recolor) per target layer over the fixed source neighbourhood
    {pi - radius, pi, pi + radius}; needs target covariances (``Stage1.target_cov``) and no receiver capability (runs
    on MLA pairs too, DECISIONS #1)."""

    kind: Literal["recolor"] = "recolor"
    docs: DocSetConfig
    radius: int
    jitter: float
    solve_dtype: Literal["float32", "float64"]

    def _check(self) -> None:
        self._require(self.radius >= 0 and self.jitter > 0, "radius >= 0, jitter > 0")


@config_dataclass
class RwridgeConfig(_Config):
    """Retrieval-weighted ridge: ``TopkRidgeConfig``'s map with each sample weighted per (target layer, head) by the
    receiver's long-range attention mass (queries every ``query_every`` from ``min_gap``; keys t < ``sinks`` weigh 0),
    normalised to mean 1, raised to ``gamma``, clipped to [clip_min, clip_max], renormalised. Canonical k rule."""

    kind: Literal["rwridge"] = "rwridge"
    docs: DocSetConfig
    lam: float
    score_lam: float
    k_candidates: tuple[int, ...]
    gamma: float
    clip_min: float
    clip_max: float
    min_gap: int
    query_every: int
    sinks: int
    solve_dtype: Literal["float32", "float64"]

    def _check(self) -> None:
        self._require(self.lam > 0 and self.score_lam > 0 and bool(self.k_candidates), "lam, score_lam > 0; k grid")
        self._require(0 < self.clip_min <= self.clip_max, "0 < clip_min <= clip_max")
        self._require(self.min_gap >= 1 and self.query_every >= 1 and self.sinks >= 0, "bad query geometry")
        self._require(self.docs.context_len > self.min_gap, "docs must be longer than min_gap")


Stage1Config: TypeAlias = ReldepthRidgeConfig | TopkRidgeConfig | RecolorConfig | RwridgeConfig


# ------------------------------------------------------------------------------------------------- stage 2 data
@config_dataclass
class SelfStudyData(_Config):
    """Generic stage 2 on a pinned prompt set (``generic-selfstudy-v1``): held-out = the first ``n_heldout`` rows,
    train = the next ``n_train``; prompts longer than ``context_len - cont.length`` are skipped; supervised span = the
    receiver's turn (answer set, ``cont.source="stored"``) or the student's rollout.

    ``answers_cap`` / ``answers_sampling`` (DECISIONS #5) = the answer set this recipe trains on: its generation
    ``cap`` (tail + turn tokens, the header's ``cap``) and its per-thinking-flag sampling (keys ``think`` and
    ``nothink``, the header's ``sampling``; a row samples with the entry of its flag under the receiver's thinking
    rule). Both are hashed with the method, so a recipe names its answers explicitly; ``cont.length <= answers_cap``
    (the stored turn is truncated to ``cont.length``). The canonical sup1k value is cap 1024. Student rollouts
    (``cont.source`` / ``heldout_source`` = ``student``) sample with ``answers_sampling`` too."""

    kind: Literal["selfstudy"] = "selfstudy"
    prompts: str
    n_train: int
    n_heldout: int
    context_len: int
    answers_cap: int
    answers_sampling: Mapping[str, Sampling]

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_heldout >= 1 and self.context_len >= 1, "bad sizes")
        self._require(self.answers_cap >= 1, "answers_cap >= 1")
        self._require(set(self.answers_sampling) == {"think", "nothink"},
                      f"answers_sampling keys must be think and nothink, got {sorted(self.answers_sampling)}")


@config_dataclass
class TraceData(_Config):
    """Task stage 2 on the receiver's traces of ``task`` (bench): the rows of eval ``traces_eval`` (mode ``traces``)
    over the bench's task train / val splits; ``n_train`` / ``n_heldout`` = train / val ITEMS; the loss runs over the
    first ``trace_tokens`` trace tokens."""

    kind: Literal["traces"] = "traces"
    task: str
    traces_eval: str
    n_train: int
    n_heldout: int
    context_len: int
    trace_tokens: int

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_heldout >= 1 and self.trace_tokens >= 1, "bad sizes")


@config_dataclass
class CorpusData(_Config):
    """Corpus stage 2: documents of a DocSource (same ``source`` / ``name`` / ``families`` meaning as
    :class:`DocSetConfig`) of ``context_len`` tokens; the supervised span is the document's own last
    ``cont.length`` tokens. ``doc_overlap`` vs the stage-1 docs: ``exclude`` = disjoint by identity, ``allow`` = first
    docs in key order. ``prefix_mix`` = mixed mapped-prefix lengths (doc i uses P[i % len(P)]); ``pair_shuffle``
    ``cross_doc`` = the null-map control (source doc d vs target doc sigma(d))."""

    kind: Literal["corpus"] = "corpus"
    source: Literal["pool", "hf"]
    name: str
    families: Mapping[str, int]
    n_train: int
    n_heldout: int
    context_len: int
    doc_overlap: Literal["exclude", "allow"]
    prefix_mix: tuple[int, ...]
    pair_shuffle: Literal["none", "cross_doc"]

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_heldout >= 1 and self.context_len >= 1, "bad sizes")


DataConfig: TypeAlias = SelfStudyData | TraceData | CorpusData


# ------------------------------------------------------------------------------------------------- stage 2 parts
@config_dataclass
class ContinuationConfig(_Config):
    """What is supervised after the mapped prefix.

    ``source``: ``stored`` = the receiver's stored turn (selfstudy: the answer set; traces: the trace rows);
    ``student`` = the base map's own rollout; ``document`` = the doc's own next tokens (corpus only).
    ``heldout_source``: ``same`` | ``student`` (held-out spans are ALWAYS the base map's rollouts).
    ``mode``: ``natural`` = each example's whole turn capped at ``length``; ``fixed`` = exactly ``length`` tokens.
    ``length`` counts the assistant-open tail too (selfstudy); traces: ``length == TraceData.trace_tokens``.
    The answer set's generation cap is separate (``cap`` in its header, tail included); reuse needs ``length <= cap``
    (the stored turn is truncated to ``length``).
    """

    source: Literal["stored", "student", "document"]
    heldout_source: Literal["same", "student"]
    mode: Literal["natural", "fixed"]
    length: int

    def _check(self) -> None:
        self._require(self.length >= 1, "length >= 1")


@config_dataclass
class AdapterConfig(_Config):
    """The trainable part on the frozen stage-1 map (``kvt/maps/trainable.py``), per trainable target slot and layer.
    ``lowrank``: W0 + (alpha / rank or 1) * A @ B (B = 0 at init), folded into W. ``mlp``: residual
    ``act(x_c @ U + b1) @ V`` of width ``hidden`` (V = 0 at init), carried in the SlotMap. ``full``: W itself trained."""

    kind: Literal["lowrank", "mlp", "full"]
    rank: int
    hidden: int
    activation: Literal["none", "gelu_erf"]
    init_std: float
    alpha: float | None
    train_means: bool

    def _check(self) -> None:
        if self.kind == "lowrank":
            self._require(self.rank >= 1 and self.hidden == 0 and self.activation == "none", "lowrank: rank >= 1, "
                          "hidden 0, activation none")
        elif self.kind == "mlp":
            self._require(self.hidden >= 1 and self.rank == 0 and self.alpha is None and self.activation != "none",
                          "mlp: hidden >= 1, rank 0, no alpha, an activation")
        else:
            self._require(self.rank == 0 and self.hidden == 0 and self.alpha is None and self.activation == "none",
                          "full: rank 0, hidden 0, no alpha, activation none")


@config_dataclass
class LossConfig(_Config):
    """Training loss terms (``kvt/train/losses.py compute_loss``). Checkpoint selection always uses the held-out
    FORWARD KL whatever ``divergence`` is. ``teacher_topk`` = biased top-K teacher (None = exact full vocab).
    ``attn_out`` / ``attn_map`` / ``hidden`` are per-layer terms on every ``layer_every``-th layer (+ the last); any of
    them > 0 needs ``Capability.ATTENTION_PROBS`` on the receiver."""

    kl: float
    divergence: Literal["forward", "reverse"]
    teacher_topk: int | None
    attn_out: float
    attn_map: float
    hidden: float
    layer_every: int

    def _check(self) -> None:
        self._require(min(self.kl, self.attn_out, self.attn_map, self.hidden) >= 0, "weights >= 0")
        self._require(self.layer_every >= 1, "layer_every >= 1")
        self._require(self.teacher_topk is None or self.teacher_topk >= 1, "teacher_topk >= 1")

    @property
    def per_layer(self) -> bool:
        return bool(self.attn_out or self.attn_map or self.hidden)


@config_dataclass
class OptimConfig(_Config):
    """AdamW; ``eff_batch`` examples per step; example order ((step-1)*eff_batch + j) % n_train; linear warmup over
    ``warmup_frac`` of ``steps`` then constant or cosine to 0."""

    steps: int
    eff_batch: int
    lr: float
    schedule: Literal["constant", "cosine"]
    warmup_frac: float
    weight_decay: float
    grad_clip: float

    def _check(self) -> None:
        self._require(self.steps >= 1 and self.eff_batch >= 1 and self.lr > 0, "steps, eff_batch >= 1; lr > 0")
        self._require(0 <= self.warmup_frac < 1 and self.weight_decay >= 0 and self.grad_clip > 0, "bad optim")


@config_dataclass
class StopConfig(_Config):
    """``fixed_best``: train the whole budget, keep the best held-out check. ``early_stop``: stop after ``patience``
    checks without a new best (kl < best * (1 - min_delta)); checks at step 0 (= the base map) and every
    ``eval_every`` steps (attn_calib: per-layer steps between whole-map snapshots)."""

    rule: Literal["early_stop", "fixed_best"]
    eval_every: int
    patience: int
    min_delta: float

    def _check(self) -> None:
        self._require(self.eval_every >= 1 and self.patience >= 1 and self.min_delta >= 0, "bad stop")


@config_dataclass
class KLDistillConfig(_Config):
    """KVLingo stage 2 on ``kvt/train/loop.py``."""

    kind: Literal["kl_distill"] = "kl_distill"
    data: DataConfig
    cont: ContinuationConfig
    adapter: AdapterConfig
    loss: LossConfig
    optim: OptimConfig
    stop: StopConfig

    def _check(self) -> None:
        if self.stop.rule == "early_stop":
            self._require(self.optim.schedule == "constant", "early_stop needs schedule 'constant'")
        d, c = self.data, self.cont
        self._require((d.kind == "corpus") == (c.source == "document"), "cont.source 'document' iff corpus data")
        if isinstance(d, TraceData):
            self._require(c.source == "stored" and c.mode == "natural" and c.length == d.trace_tokens,
                          "traces: cont = stored, natural, length == trace_tokens")
        self._require(c.heldout_source == "same" or isinstance(d, SelfStudyData),
                      "heldout_source 'student' needs selfstudy data")
        if isinstance(d, SelfStudyData):
            self._require(c.length <= d.answers_cap, f"cont.length {c.length} > answers_cap {d.answers_cap}")


@config_dataclass
class AttnCalibConfig(_Config):
    """HeteroFold output-side calibration y0 + (y0 B) G per target layer x {k, v}; its own per-layer-group loop and
    post-hoc whole-map snapshot selection (``kvt/methods/attn_calib.py``, critic #2). Needs ATTENTION_OUTPUT."""

    kind: Literal["attn_calib"] = "attn_calib"
    data: TraceData | CorpusData
    rank: int
    epochs: int
    item_views: int
    tail_window: int
    lr: float
    weight_decay: float
    grad_clip: float
    init_std: float
    warmup_frac: float
    key_kl_weight: float
    key_out_weight: float
    value_eps: float
    es_continuation: int
    stop: StopConfig

    def _check(self) -> None:
        self._require(self.rank >= 1 and self.epochs >= 1 and self.tail_window >= 1, "rank, epochs, tail >= 1")
        if isinstance(self.data, TraceData):
            self._require(self.item_views >= 1 and self.epochs == 1 and self.stop.rule == "early_stop"
                          and self.es_continuation == self.data.trace_tokens,
                          "traces: item_views >= 1, epochs 1, early_stop, es_continuation == trace_tokens")
        else:
            self._require(self.item_views == 0, "corpus: item_views 0")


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


# ------------------------------------------------------------------------------------------------- controls
@config_dataclass
class LoraKLControl(_Config):
    """A+LoRA control (old ``reason_sft --task``): a LoRA on the SOURCE model's ``targets`` linears (alpha / rank
    scale; A ~ N(0, init_std), B = 0), trained with the forward KL to the receiver native over the same trace items,
    steps, batch, lr and stopping as the task map; the source then generates alone."""

    kind: Literal["lora_kl"] = "lora_kl"
    task: str
    data: TraceData
    rank: int
    alpha: float
    init_std: float
    targets: tuple[str, ...]
    optim: OptimConfig
    stop: StopConfig
    seed: int

    def _check(self) -> None:
        self._require(self.rank >= 1 and bool(self.targets) and self.data.task == self.task, "rank >= 1, targets, "
                      "data.task == task")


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

    Looped targets are always dropped; ``finished_only`` also drops out-of-budget ones. Loss: token-mean CE over the
    answer tokens of the effective batch (+ ``kd_weight`` x forward KL to the receiver native when ``kd``). ``mode``
    ``full``: fp32 master weights, rank / alpha / dropout 0; ``lora``: LoRA on ``targets``. AdamW; linear warmup over
    ``warmup_frac`` of the ``epochs``-epoch schedule (old ``max(1, round(warmup_frac * total))`` steps), then
    ``schedule``; a seeded permutation per epoch. The kept checkpoint is the one after ``checkpoint_epoch`` epochs of
    that ``epochs``-epoch schedule (the old per-epoch checkpoint picked on val or by the fixed E*; CV folds dropped)."""

    kind: Literal["sft"] = "sft"
    task: str
    prompts_eval: str
    n_train: int
    mode: Literal["full", "lora"]
    target: Literal["gold", "traces", "eval_rows"]
    target_eval: str | None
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
class EvalSpec(_Config):
    """One resolved eval (``configs/evals/*.toml`` entry + ``[defaults]``).

    ``mode``: ``choice`` (letters argmax / option-text mean NLL; local HF only), ``generate`` (first pass at
    ``budget_first`` + out-of-budget retry at min(``budget_retry``, ``context_cap`` - prompt); retry rows have
    ``pass="retry"``), ``traces`` (receiver native rows on the bench's task train / val splits: ``budget_first`` only,
    no retry, looped rows dropped by consumers). ``split``: ``ctx`` = the source prefills the context piece and the
    receiver processes the question; ``full`` = the whole prompt is mapped (short QA). Hashed into result_key: mode,
    format, split, thinking, budgets, sampling, seed, context_cap, score_after_think, filter_tokenizer (+ bench version
    and the arm). Not hashed: n, screen_n, scorer, group, label, chance, task_splits.

    ``scorer``: a name of ``kvt.scoring.base.SCORERS`` (a separate CPU score step), or None = the result row's
    ``correct`` is final (choice evals, scored in run) / never scored (traces). Traces evals: the step extent comes
    from the consumer (``TraceData`` / control: ``n_train`` task-train items + ``n_heldout`` task-val items), never
    from ``n`` / ``screen_n``; ``n`` is the largest train-item count a consumer may ask for, and ``kvt run --plan``
    checks that every consumer's ``trace_tokens`` fits ``budget_first``."""

    id: str
    bench: str
    mode: Literal["choice", "generate", "traces"]
    format: Literal["letters", "option_nll", "chat"]
    split: Literal["ctx", "full"]
    thinking: bool
    budget_first: int | None
    budget_retry: int | None
    sampling: Sampling | None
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

    def _check(self) -> None:
        self._require(1 <= self.screen_n <= self.n, f"{self.id}: 1 <= screen_n <= n")
        if self.mode == "choice":
            self._require(self.format in ("letters", "option_nll") and self.budget_first is None
                          and self.budget_retry is None and self.sampling is None,
                          f"{self.id}: choice = letters|option_nll, no budgets, no sampling")
        else:
            self._require(self.format == "chat" and self.budget_first is not None and self.sampling is not None,
                          f"{self.id}: generate/traces = chat format, budget_first and sampling")
        if self.mode == "traces":
            self._require(self.budget_retry is None and self.task_splits and self.scorer is None,
                          f"{self.id}: traces = no retry, task splits, no scorer")
        if self.mode == "choice":
            self._require(self.scorer is None, f"{self.id}: choice evals are scored in run (scorer none)")
        if self.budget_retry is not None:
            self._require(self.budget_first is not None and self.budget_retry > self.budget_first,
                          f"{self.id}: budget_retry > budget_first")

    def protocol(self) -> dict[str, object]:
        """The hashed protocol fields (``kvt.config.keys.result_key``)."""
        return {"mode": self.mode, "format": self.format, "split": self.split, "thinking": self.thinking,
                "budget_first": self.budget_first, "budget_retry": self.budget_retry,
                "sampling": None if self.sampling is None else {"temperature": self.sampling.temperature,
                                                                "top_p": self.sampling.top_p,
                                                                "top_k": self.sampling.top_k},
                "seed": self.seed, "context_cap": self.context_cap, "score_after_think": self.score_after_think,
                "filter_tokenizer": self.filter_tokenizer}


@config_dataclass
class EvalRegistry(_Config):
    """All evals (``configs/evals/*.toml`` merged; one file per group so phase-2 agents own entries) + named suites."""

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
    the order the migration's backend identity lists them. Recorded, never hashed itself: ``kvt migrate`` builds the
    ``{"kind": "legacy-multi-provider", "endpoints": [identity, ...]}`` backend from it and the plot footer names it.
    New generations always use ``answers`` / ``natives``."""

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


@config_dataclass
class MapEntry(_Config):
    """A named map of a pair: method preset + dotted overrides (recorded) -> the resolved ``method``.

    ``legacy_run_key`` (DECISIONS #7): set only for a MIGRATED map whose training identity differs from today's
    ``ModelSpec`` (Mistral nu8 / nu16 fitted on stage-1 docs without ``<s>``). Such a map is read-only: it is never
    fitted and never re-keyed under the current identity (so it cannot collide with a new fit of the same method); it
    lives at ``maps/<pair>/<legacy_run_key>/`` with the identities it was trained with in its record. The key is the
    legacy run hash (``"rc-<12 hex>"``), a namespace disjoint from the 16-hex run keys. ``method`` still holds the
    method fields the preset reproduces."""

    preset: str
    override: Mapping[str, object]
    method: MethodConfig
    legacy_run_key: str | None

    def _check(self) -> None:
        k = self.legacy_run_key
        self._require(k is None or (k.startswith("rc-") and len(k) == 15
                                    and all(c in "0123456789abcdef" for c in k[3:])),
                      f"legacy_run_key must be 'rc-<12 hex>', got {k!r}")


@config_dataclass
class EvalSelection(_Config):
    """Which evals and arms a pair runs. ids = suite + add - drop, then ``substitute`` (eval id -> eval id, e.g.
    Mistral zebralogic -> zebralogic_cot). n per eval = ``n[id]`` if set, else ``n_all`` if set, else
    ``EvalSpec.n``. Arms grammar: ``native:source|receiver|<model>``, ``qonly:<same>``, ``map:<name>|<glob>``,
    ``control:<name>|<glob>``."""

    suite: str
    add: tuple[str, ...]
    drop: tuple[str, ...]
    substitute: Mapping[str, str]
    n: Mapping[str, int]
    n_all: int | None
    arms: tuple[str, ...]


@config_dataclass
class PlotNames(_Config):
    """Display names: source, receiver, and any extra model shown (e.g. a native qwen3-4b bar)."""

    source: str
    receiver: str
    models: Mapping[str, str]


@config_dataclass
class PairConfig(_Config):
    """``configs/pairs/<source>__<receiver>.toml`` (``name`` = the file stem = the durable ``<pair>`` dir)."""

    name: str
    source: str
    receiver: str
    layout: LayoutConfig
    backends: BackendsConfig
    maps: Mapping[str, MapEntry]
    controls: Mapping[str, ControlConfig]
    evals: EvalSelection
    plot: PlotNames
    speed: SpeedConfig

    def _check(self) -> None:
        self._require(self.name == f"{self.source}__{self.receiver}", f"pair name must be '{self.source}__"
                      f"{self.receiver}'")
        self._require(self.source != self.receiver, "source != receiver")


# ------------------------------------------------------------------------------------------------- pipelines
@config_dataclass
class JobConfig(_Config):
    """One DAG job: a pair, which of its maps and controls; natives, scores and plots follow from the pair. ``evals``
    = the eval ids this job runs: empty = the pair's whole selection (``EvalSelection``), otherwise a subset of it
    (checked at ``kvt run --plan``)."""

    pair: str
    maps: tuple[str, ...]
    controls: tuple[str, ...]
    evals: tuple[str, ...]

    def _check(self) -> None:
        self._require(len(set(self.evals)) == len(self.evals), "evals: no duplicates")


@config_dataclass
class PlotConfig(_Config):
    """``kind="pair"``: one pair (``pair``) with its configured arms; ``kind="ladder"``: one ``source`` and several
    ``receivers`` for map ``map``."""

    name: str
    kind: Literal["pair", "ladder"]
    pair: str | None
    source: str | None
    receivers: tuple[str, ...]
    map: str | None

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
    screen phase (clipped to the eval's n); like n it never enters a key."""

    name: str
    gpus: int
    retries: int
    retry_backoff_s: tuple[int, ...]
    push_every_s: int
    push_moments_every_s: int
    push_resume_every_s: int
    allow_paid: bool                 # False: --plan refuses every step that calls OpenRouter (DECISIONS #4)
    screen_n: int | None             # overrides EvalSpec.screen_n for every screen of this pipeline (not hashed)
    jobs: tuple[JobConfig, ...]
    plots: tuple[PlotConfig, ...]
    speed: SpeedConfig

    def _check(self) -> None:
        self._require(self.gpus >= 0 and self.retries >= 0, "gpus, retries >= 0")
        self._require(len(self.retry_backoff_s) >= self.retries, "one backoff per retry")
        self._require(self.screen_n is None or self.screen_n >= 1, "screen_n >= 1")


def iter_config_classes() -> Iterable[type]:
    """Every config dataclass in this module (load.py dispatch tables and tests)."""
    return tuple(v for v in globals().values() if isinstance(v, type) and is_dataclass(v) and issubclass(v, _Config))

