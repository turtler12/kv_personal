"""Typed, fully explicit run configurations for every mapper we fit.

A run = (method, BASE fit, optional LEARNED stage). Every run-defining number is an explicit field -- corpus,
docs, held-out docs, tokens per doc, eligibility (draw) length, capture stride, scan window, extra pool, re-seed,
and every learned-stage hyperparameter -- so nothing is silently assumed (in particular the capture stride).

    from kvt.runconfig import from_legacy_id, RunConfig
    rc = from_legacy_id("hf_d200_cs1k_v2@fineweb-16k-s16-n200")
    rc.slug()          # 'heterofold · fineweb n200+6 L16384 s16 scan160000 · calib n200+25 L1024 ep4 rank16 tail64'
    rc.to_dict()       # every field, JSON-serialisable (saved next to the mapper as <selection>.config.json)
    rc.learn_args()    # ('heterofold', 'fineweb-16k-s16-n200-hf-d200-cs1k-v2', [...flags])  -> `kvt learn`
    rc.calibration_spec().key()   # == the store key the run was / will be saved under

STORE IDENTITY. A mapper is stored under (model pair, lambda, capture stride, standardize, calib_key, method, k)
(kvt/store.py). ``calib_key`` hashes the base-fit fields plus ``store_tag``. Historically the learned-stage
hyperparameters entered the key ONLY through ``store_tag`` (free text such as "kv-r16-d500-L8k-D8k-v2"), so two
runs with the same tag but different flags would have collided. Configs built here therefore come in two kinds:

* ``from_legacy_id`` -- reproduces a historical run EXACTLY (same preset name, flags and key; tested against
  every fit in the campaign's queue history). ``store_tag`` is the legacy text.
* ``RunConfig(...)`` built directly -- ``store_tag`` defaults to ``canonical_tag()``: a readable summary plus a
  hash of the WHOLE learned-stage config, so any hyperparameter change gets its own key (no collisions).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any

METHODS = ("ridge", "rwridge", "heterofold", "ridge_distill")
LEGACY_V1_NOTE = ("learned-stage docs drawn with the pre-2026-10-07 order (held-out block NOT first); the current code "
                  "draws them differently under the SAME key, so a re-fit would not reproduce this mapper")


def _k(n: int) -> str:
    return f"{n // 1024}k" if n % 1024 == 0 else str(n)


def _canon_override(override: Any) -> dict[str, list[int]]:
    """Canonical JSON form of a stage-1 layer override: {"<target>": [source layers]} with string keys in
    numeric order (hash- and serialisation-stable regardless of the input's key type / order)."""
    items = sorted(((int(t), [int(s) for s in layers]) for t, layers in dict(override).items()), key=lambda x: x[0])
    return {str(t): layers for t, layers in items}


# ----------------------------------------------------------------------------------------------- documents
@dataclass(frozen=True)
class BaseFit:
    """Documents + capture of the closed-form BASE fit (ridge / Recolor / KVLingo's ridge base)."""

    corpus: str           # "fineweb" | "domain:<pool>" | "evalmatched:<corpus>"
    n_train: int          # fit documents
    n_select: int         # held-out documents for canonical k-selection / NRMSE
    context_len: int      # tokens per document
    stride: int           # capture stride (every stride-th position is a fit sample) -- never implicit
    draw_len: int         # CalibrationSpec.draw_length verbatim: 0 = docs must reach context_len; N > 0 = docs must
                          # reach max(N, context_len) and are truncated to context_len (enters the key when > 0)
    scan_limit: int       # rows of the primary corpus window scanned for eligible docs
    extra_pool: str = ""  # second-tier long-doc pool after the primary window ("" = none)
    reseed: int = 0       # 0 = canonical doc order; N = re-seeded selection namespace (-ns<N>)
    chat_wrap: bool = False
    dedupe: bool = False
    # Task corpora ("task:<bench>", kvt/task_corpus.py): documents at their natural length (context_len = the
    # per-document maximum, never truncated) taken while the token total stays <= token_cap. Hashed only when set.
    token_cap: int = 0

    @property
    def samples(self) -> int:
        """Fit samples (positions) = n_train x ceil(context_len / stride); 0 for a task corpus (natural-length docs:
        known only from the data)."""
        if self.corpus.startswith("task:"):
            return 0
        return self.n_train * len(range(0, self.context_len, self.stride))

    def slug(self) -> str:
        if self.corpus.startswith("task:"):
            return (f"{self.corpus} n{self.n_train}+{self.n_select}val natural<=L{self.context_len} s{self.stride} "
                    f"cap{self.token_cap}tok")
        s = (f"{self.corpus} n{self.n_train}+{self.n_select} L{self.context_len} s{self.stride} "
             f"scan{self.scan_limit}")
        if self.draw_len:
            s += f" draw{self.draw_len}"
        if self.extra_pool:
            s += f" pool:{self.extra_pool}"
        if self.reseed:
            s += f" reseed{self.reseed}"
        if self.chat_wrap:
            s += " chat"
        if self.dedupe:
            s += " dedupe"
        return s


@dataclass(frozen=True)
class CalibStage:
    """HeteroFold attention-output calibration (kvt/attn_calib.py AttnCalibConfig), all fields explicit."""

    n_train: int
    n_heldout: int
    context_len: int
    epochs: int
    rank: int
    tail_window: int
    lr: float
    weight_decay: float
    grad_clip: float
    init_std: float
    key_kl_weight: float
    key_out_weight: float
    value_eps: float
    max_train_docs: int | None = None
    # Stopping rule (kvt/early_stop.py). Hashed / serialised ONLY when different from the default (_HASH_IF_SET), so
    # every existing record keeps its run_hash, calib_key and store tag.
    stopping: str = "fixed_best"      # "fixed_best" (per-layer best epoch, historical) | "early_stop"
    es_patience: int = 3              # early_stop: consecutive non-improving checks before stopping
    es_min_delta: float = 0.0         # early_stop: a new best needs kl < best * (1 - es_min_delta)
    es_eval_every: int = 80           # early_stop: per-layer optimizer steps between whole-map checks
    es_continuation: int = 128        # early_stop: continuation tokens of the end-to-end held-out KL
    doc_overlap: str = "exclude"      # "exclude" (docs disjoint from the base docs by identity) | "allow" (key order)
    warmup_frac: float = 0.0          # linear lr warmup over this fraction of the per-layer budget (0 = none)
    # Task stage 2 on B's thinking traces (kvt/task_stage2.py; 1013 §3.2): data="traces" -> items of the base task
    # corpus' bench, n_train / n_heldout = train / val ITEMS, queries at the first trace_tokens trace positions,
    # item_views = per-layer optimizer steps (items cycled in their seeded order; batch 1).
    data: str = "corpus"
    trace_tokens: int = 0
    item_views: int = 0
    draw_len: int = 0                 # AttnCalibConfig.cal_draw_len: > context_len = docs reaching draw_len, truncated

    def slug(self) -> str:
        if self.data == "traces":
            return (f"calib traces n{self.n_train}+{self.n_heldout}val T{self.trace_tokens} views{self.item_views} "
                    f"rank{self.rank}" + (f" warmup{self.warmup_frac:g}" if self.warmup_frac else ""))
        return (f"calib n{self.n_train}+{self.n_heldout} L{self.context_len}" + (f" draw{self.draw_len}" if self.draw_len else "")
                + f" ep{self.epochs} rank{self.rank} "
                f"tail{self.tail_window}" + (f" warmup{self.warmup_frac:g}" if self.warmup_frac else "")
                + (" docs:overlap-base" if self.doc_overlap != "exclude" else ""))

    def stop_slug(self) -> str:
        """'' for fixed_best; e.g. 'stop:early(p3,every80,cont128)' for early_stop."""
        if self.stopping == "fixed_best":
            return ""
        md = f",md{self.es_min_delta:g}" if self.es_min_delta else ""
        if self.data == "traces":
            return f"stop:early(p{self.es_patience},every{self.es_eval_every},val-trace-kl{self.es_continuation}{md})"
        return f"stop:early(p{self.es_patience},every{self.es_eval_every},cont{self.es_continuation}{md})"


@dataclass(frozen=True)
class DistillStage:
    """KVLingo stage-2 self-distillation (kvt/distill.py DistillConfig), all fields explicit."""

    n_train: int
    n_heldout: int
    context_len: int
    draw_len: int         # DistillConfig.distill_draw_len verbatim (0 = docs must reach context_len)
    steps: int
    rank: int
    continuation: int
    eff_batch: int
    lr: float
    weight_decay: float
    warmup_frac: float
    grad_clip: float
    init_std: float
    eval_every: int
    train_means: bool
    teacher_topk: int | None
    loss_kl: float
    loss_attn_out: float
    loss_attn_map: float
    loss_hidden: float
    loss_every: int
    max_train_docs: int | None = None
    # Hashed / serialised ONLY when different from the default (_HASH_IF_SET): existing records are unchanged.
    lr_schedule: str = "cosine"       # "cosine" | "constant" (DistillConfig.lr_schedule); early_stop requires constant
    stopping: str = "fixed_best"      # "fixed_best" (best held-out checkpoint over the whole budget) | "early_stop"
    es_patience: int = 3              # early_stop: consecutive non-improving held-out checks (every eval_every steps)
    es_min_delta: float = 0.0         # early_stop: a new best needs kl < best * (1 - es_min_delta)
    doc_overlap: str = "exclude"      # "exclude" (docs disjoint from the base docs by identity) | "allow" (key order)
    # Task stage 2 on B's thinking traces (kvt/reason_distill.py distill_traces; 1013 §3.2): data="traces" -> items of
    # the base task corpus' bench, n_train / n_heldout = train / val ITEMS, KL over the first trace_tokens trace tokens.
    data: str = "corpus"
    trace_tokens: int = 0
    # 1016 manifold arms (kvt/distill.py DistillConfig; hashed/serialised only when set away from the default,
    # so every existing record keeps its run_hash / calib_key / store tag):
    onpolicy_frac: float = 0.0        # P(doc trains on student-sampled continuation rows)
    onpolicy_temperature: float = 0.6
    onpolicy_top_p: float = 0.95
    onpolicy_top_k: int = 20
    moment_weight: float = 0.0        # lambda of the mapped-vs-native prefix (mu, diag-var) penalty
    base_fit: str = "ridge"           # "ridge" | "recolor" (stage-1 base family)
    optimizer: str = "adamw"          # "adamw" | "muon" (stage-2 adapter optimizer)
    # 1017 anchor-aware distillation (kvt/distill.py DistillConfig.anchor_tokens): m > 0 trains in the deployed
    # anchor-recompute configuration (source maps [0, P-m); B natively recomputes the last m prefix tokens;
    # KL on the continuation; held-out selection anchored too). Hashed/serialised only when set.
    anchor_tokens: int = 0
    prefix_mix: tuple[int, ...] = ()  # DistillConfig.prefix_mix: mixed mapped-prefix lengths (() = single length)
    continuation_source: str = "next"  # DistillConfig.continuation_source: "next" | "repeat" (restatement) | "policy" (B samples)
    # Generic CHAT corpus (data="reasoning:<corpus>[/<domain>]", kvt/reasoning_corpus.py; DistillConfig.chat_layout /
    # continuation_mode): "prompt" layout = mapped prefix is the prompt, supervised = the response ("fixed": its first
    # `continuation` tokens; "natural": the whole response capped at `continuation`); "transcript" = the whole
    # conversation as a FineWeb-style doc (draw_len / context_len / continuation / prefix_mix as for FineWeb).
    chat_layout: str = "prompt"
    continuation_mode: str = "fixed"
    min_response: int = 0             # chat prompt layout: keep rows with responses >= N tokens (0 = mode default)
    # 1015 task stage 2 variants (data="traces" only): trace_target = the answer text the loss runs over -- "model"
    # (B's own sampled responses, kvt.task_stage2.trace_file) | "gold" / "8b_filt" (kvt/sft_small.py target files);
    # trace_loss = "kl" (KL to B native on that text) | "ce" (cross-entropy of the target tokens through the mapped
    # cache, no teacher; early stopping on the val CE)
    trace_target: str = "model"
    trace_loss: str = "kl"
    # DistillConfig.adapter: "linear" (low-rank x A B, folded into W) | "mlp" (non-linear gelu(x U + b1) V residual,
    # hidden width = rank, carried in the artifact; kvt.mapper.MlpResidual) | "full" (the whole W trained directly from
    # W0, saved as the folded linear map; rank and init_std are unused -- slug "rank<r> adapter:full" keeps them visible)
    adapter: str = "linear"
    train_roles: str = "both"  # "both" | "key" | "value"; omitted from identity when default
    # 1015 CONTROL (tools/why_long_output.py, never a result map): "cross_doc" = every stage trains on MISMATCHED
    # pairs -- source (A) K/V of document d against target (B) K/V / teacher of document sigma(d) at the same positions
    # (sigma = cyclic shift by one within the run's train docs, and separately within the held-out docs) -> a map with
    # no information about the token content given position (the "null map"). Also enters the stage-1 base-cache key.
    pair_shuffle: str = "none"

    def __post_init__(self) -> None:
        object.__setattr__(self, "prefix_mix", tuple(int(p) for p in self.prefix_mix))  # JSON lists -> tuple
        if self.pair_shuffle not in ("none", "cross_doc") or (self.pair_shuffle != "none" and self.data != "corpus"):
            raise ValueError(f"DistillStage: pair_shuffle must be 'none' or 'cross_doc' (corpus data only), got "
                             f"{self.pair_shuffle!r}")
        if self.trace_target not in ("model", "gold", "8b_filt") or self.trace_loss not in ("kl", "ce") or (
                (self.trace_target, self.trace_loss) != ("model", "kl") and self.data != "traces"):
            raise ValueError(f"DistillStage: trace_target {self.trace_target!r} / trace_loss {self.trace_loss!r} "
                             "(model|gold|8b_filt / kl|ce; data='traces' only)")
        if self.adapter not in ("linear", "mlp", "full") or (self.adapter == "mlp" and self.rank < 1):
            raise ValueError(f"DistillStage: adapter must be 'linear', 'mlp' or 'full' (mlp: rank >= 1 = hidden width), got "
                             f"{self.adapter!r} rank {self.rank}")
        if self.train_roles not in ("both", "key", "value"):
            raise ValueError(f"DistillStage: train_roles must be 'both', 'key' or 'value', got {self.train_roles!r}")
        if self.continuation_mode not in ("fixed", "natural") or self.chat_layout not in ("prompt", "transcript"):
            raise ValueError(f"DistillStage: continuation_mode {self.continuation_mode!r} / chat_layout "
                             f"{self.chat_layout!r} unknown")
        if self.data.startswith("reasoning:"):
            from .reasoning_corpus import parse_data

            parse_data(self.data)
            if self.chat_layout == "prompt" and (self.prefix_mix or self.draw_len
                                                 or self.continuation_source not in ("next", "policy")):
                raise ValueError("DistillStage: a chat corpus in the 'prompt' layout takes no prefix_mix / draw_len "
                                 "and continuation_source 'next' or 'policy'")
            if self.chat_layout == "transcript" and (self.continuation_mode != "fixed" or self.min_response):
                raise ValueError("DistillStage: chat_layout='transcript' takes continuation_mode='fixed', no min_response")
            from .reasoning_corpus import policy_only

            if policy_only(self.data) and (self.chat_layout, self.continuation_mode, self.continuation_source,
                                           self.min_response) != ("prompt", "natural", "policy", 0):
                raise ValueError(f"DistillStage: {self.data} has no responses: it needs chat_layout='prompt', "
                                 "continuation_mode='natural', continuation_source='policy', min_response=0")
        elif self.continuation_mode != "fixed" or self.chat_layout != "prompt" or self.min_response:
            raise ValueError("DistillStage: continuation_mode / chat_layout need data='reasoning:<corpus>'")

    @property
    def chat_data(self) -> str | None:
        """'am-qwen3/chat' for data='reasoning:am-qwen3/chat'; None for FineWeb / traces."""
        return self.data.split(":", 1)[1] if self.data.startswith("reasoning:") else None

    def stop_slug(self) -> str:
        """'' for fixed_best; e.g. 'stop:early(p3,every10)' for early_stop."""
        if self.stopping == "fixed_best":
            return ""
        md = f",md{self.es_min_delta:g}" if self.es_min_delta else ""
        if self.data == "traces":
            return f"stop:early(p{self.es_patience},every{self.eval_every},val-trace-kl{md})"
        return f"stop:early(p{self.es_patience},every{self.eval_every}{md})"

    @property
    def passes_per_doc(self) -> float:
        return self.steps * self.eff_batch / self.n_train if self.n_train else float("nan")

    def slug(self) -> str:
        if self.data == "traces":
            s = (f"distill traces n{self.n_train}+{self.n_heldout}val T{self.trace_tokens} steps{self.steps}x"
                 f"{self.eff_batch} ({self.steps * self.eff_batch / max(1, self.n_train):.2f} passes/item) "
                 f"rank{self.rank}" + (f" adapter:{self.adapter}" if self.adapter != "linear" else "")
                 + (f" roles:{self.train_roles}" if self.train_roles != "both" else "")
                 + f" loss:kl{self.loss_kl:g}" + (f" lr:{self.lr_schedule}" if self.lr_schedule != "cosine" else ""))
            if self.trace_target != "model":
                s += f" targets:{self.trace_target}"
            if self.trace_loss != "kl":
                s += f" trace-loss:{self.trace_loss}"
            return s
        s = (f"distill n{self.n_train}+{self.n_heldout} L{self.context_len}"
             + (f" draw{self.draw_len}" if self.draw_len else "")
             + (f" prefixes{'+'.join(str(p) for p in self.prefix_mix)}" if self.prefix_mix else "")
             + f" steps{self.steps} ({self.passes_per_doc:.1f} passes/doc) rank{self.rank}"
             + (f" adapter:{self.adapter}" if self.adapter != "linear" else "")
             + (f" roles:{self.train_roles}" if self.train_roles != "both" else "")
             + (" means:trained" if self.train_means else "") + f" cont{self.continuation}"
             + (f":{self.continuation_source}" if self.continuation_source != "next" else "")
             + (":natural" if self.continuation_mode != "fixed" else ""))
        if self.chat_data:  # e.g. "data:am-qwen3/chat" (prompt layout) / "data:am-qwen3/chat:transcript"
            s += (f" data:{self.chat_data}" + (f":{self.chat_layout}" if self.chat_layout != "prompt" else "")
                  + (f" resp>={self.min_response}" if self.min_response else ""))
        losses = [f"{n}{v:g}" for n, v in (("kl", self.loss_kl), ("attn_out", self.loss_attn_out),
                                           ("attn_map", self.loss_attn_map), ("hidden", self.loss_hidden)) if v]
        s += " loss:" + "+".join(losses or ["none"])
        if self.onpolicy_frac:
            s += f" onpolicy{self.onpolicy_frac:g}(T{self.onpolicy_temperature:g},p{self.onpolicy_top_p:g},k{self.onpolicy_top_k})"
        if self.anchor_tokens:
            s += f" anchor{self.anchor_tokens}"
        if self.moment_weight:
            s += f" moment{self.moment_weight:g}"
        if self.base_fit != "ridge":
            s += f" base:{self.base_fit}"
        if self.optimizer != "adamw":
            s += f" opt:{self.optimizer}"
        if self.loss_every != 1 and (self.loss_attn_out or self.loss_attn_map or self.loss_hidden):
            s += f" every{self.loss_every}"
        if self.lr_schedule != "cosine":
            s += f" lr:{self.lr_schedule}"
        if self.doc_overlap != "exclude":
            s += " docs:overlap-base"
        if self.pair_shuffle != "none":
            s += " shuffle:cross-doc"
        return s


# Learned-stage fields added after records existed: they enter hashes / records only when set away from their
# default, so a config with every one at its default hashes exactly as before they existed (like RunConfig.seed).
_HASH_IF_SET = ("lr_schedule", "stopping", "es_patience", "es_min_delta", "es_eval_every", "es_continuation",
                "doc_overlap", "warmup_frac", "data", "trace_tokens", "item_views",
                # 1016 manifold knobs (DistillStage only)
                "onpolicy_frac", "onpolicy_temperature", "onpolicy_top_p", "onpolicy_top_k",
                "moment_weight", "base_fit", "optimizer",
                # 1017 anchor-aware distillation (DistillStage only)
                "anchor_tokens",
                "draw_len", "prefix_mix", "continuation_source", "chat_layout", "continuation_mode", "min_response", "trace_target", "trace_loss",
                "adapter", "pair_shuffle", "train_roles")  # defaults omitted for backward-compatible hashes


def _base_dict(base: BaseFit) -> dict[str, Any]:
    """asdict(base) minus token_cap when 0 (added 2026-10-14 for task corpora; old hashes unchanged)."""
    out = asdict(base)
    if not out["token_cap"]:
        del out["token_cap"]
    return out


def _learned_dict(learned: "CalibStage | DistillStage") -> dict[str, Any]:
    """asdict(learned) minus the _HASH_IF_SET fields that sit at their default (the hashed / serialised form)."""
    out = asdict(learned)
    for f in dataclasses.fields(learned):
        if f.name in _HASH_IF_SET and out[f.name] == f.default:
            del out[f.name]
    return out


# ----------------------------------------------------------------------------------------------- run
@dataclass(frozen=True)
class RunConfig:
    """One mapper fit. ``learned`` is None for closed-form runs (ridge, Recolor-only, KVLingo ridge base only)."""

    method: str                       # one of METHODS
    base: BaseFit
    learned: CalibStage | DistillStage | None = None
    ridge_lambda: float = 0.01
    k_candidates: tuple[int, ...] = (1, 2, 4)   # ridge family only (heterofold uses its fixed neighbourhood)
    kv_nu: int | None = None          # ridge_distill: relative-depth band (source layers per target layer)
    kv_center_ridge: bool | None = None
    # ridge_distill stage-1 source-layer override (1016 warped-window arm): {target_layer: [source layers]}
    # (string keys fine) replacing the relative-depth band; each target layer uses its first kv_nu listed
    # layers. None = relative depth. Enters run_hash / canonical_tag ONLY when set (existing runs unchanged).
    kv_layer_override: Any = None
    store_tag: str | None = None      # None -> canonical_tag(); legacy runs carry their historical text
    legacy_id: str = ""               # the campaign id this was parsed from (provenance only)
    legacy_v1_doc_order: bool = False  # see LEGACY_V1_NOTE
    seed: int | None = None           # RNG seed for the fit (adapter init, shuffles); None = unseeded (all legacy runs)
    _preset: str = field(default="", compare=False, repr=False)  # legacy preset name (exact replay)
    _flags: tuple[str, ...] = field(default=(), compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.ridge_lambda != 0.01:  # k-selection, evals and timing all look mappers up at lambda = 0.01
            raise ValueError("ridge_lambda must be 0.01 (the only value supported end to end: select_k, evals, timing)")
        if self.method == "ridge_distill" and (self.kv_nu is None or self.kv_center_ridge is None):
            raise ValueError("ridge_distill needs explicit kv_nu and kv_center_ridge")
        if self.learned is not None and self.method in ("ridge", "rwridge"):
            raise ValueError(f"{self.method} is closed-form: it takes no learned stage")
        if self.learned is not None:
            want = CalibStage if self.method == "heterofold" else DistillStage
            if not isinstance(self.learned, want):
                raise ValueError(f"{self.method} takes a {want.__name__} learned stage")
            if self.learned.data == "traces":  # task stage 2 (1013 §3.2): items + B's traces of the base task bench
                if not self.base.corpus.startswith("task:"):
                    raise ValueError("learned.data='traces' needs a task corpus base (base.corpus='task:<bench>')")
                if self.learned.stopping != "early_stop" or self.learned.trace_tokens < 1:
                    raise ValueError("learned.data='traces' needs stopping='early_stop' and trace_tokens >= 1")
                if isinstance(self.learned, CalibStage) and (self.learned.item_views < 1 or self.learned.epochs != 1
                                                             or self.learned.es_continuation != self.learned.trace_tokens):
                    raise ValueError("trace calibration: item_views >= 1, epochs = 1, es_continuation = trace_tokens")

    # -- identity -----------------------------------------------------------------------------------------
    def canonical_tag(self) -> str:
        """Store tag for NEW runs: readable summary + hash of the full learned-stage config."""
        body = {"method": self.method, "learned": _learned_dict(self.learned) if self.learned else None,
                "kv_nu": self.kv_nu, "kv_center_ridge": self.kv_center_ridge}
        if self.kv_layer_override is not None:
            body["kv_layer_override"] = _canon_override(self.kv_layer_override)
        if self.seed is not None:  # seed variants are different runs -> different store slots
            body["seed"] = self.seed
        if self.learned is None and self.method in ("ridge", "rwridge"):
            return "" if self.seed is None else f"seed{self.seed}"
        h = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:8]
        if self.learned is None:
            return f"{'hf' if self.method == 'heterofold' else 'kv'}-base-{h}"
        if isinstance(self.learned, CalibStage):
            return f"hf-n{self.learned.n_train}-L{_k(self.learned.context_len)}-ep{self.learned.epochs}-{h}"
        return f"kv-n{self.learned.n_train}-L{_k(self.learned.context_len)}-st{self.learned.steps}-{h}"

    def tag(self) -> str:
        return self.canonical_tag() if self.store_tag is None else self.store_tag

    def calibration_spec(self) -> Any:
        """The CalibrationSpec (base docs + store tag) the mapper is keyed by."""
        from .calibration import CALIBRATIONS, NAMESPACE, CalibrationSpec
        from .registry import FINEWEB

        if self._preset:  # exact legacy replay: resolve the historical preset name
            return CALIBRATIONS[self._preset]
        b = self.base
        if b.corpus == "fineweb":
            dataset = FINEWEB
        elif b.corpus.startswith("domain:"):
            from .domain import pin
            dataset = pin(b.corpus.split(":", 1)[1])
        elif b.corpus.startswith("evalmatched:"):
            from .evalmatched import pin
            dataset = pin(b.corpus.split(":", 1)[1])
        elif b.corpus.startswith("task:"):
            from .task_corpus import pin
            dataset = pin(b.corpus.split(":", 1)[1])
        else:
            raise ValueError(f"unknown corpus {b.corpus!r}")
        ns = NAMESPACE + (f"-ns{b.reseed}" if b.reseed else "")
        return CalibrationSpec(dataset=dataset, train_sequences=b.n_train, selection_prompts=b.n_select,
                               sequence_length=b.context_len, capture_stride=b.stride, scan_limit=b.scan_limit,
                               namespace=ns, dedupe=b.dedupe, chat_wrap=b.chat_wrap, tag=self.tag(),
                               draw_length=b.draw_len,
                               extra_pool=b.extra_pool, token_cap=b.token_cap)

    def calib_key(self) -> str:
        return self.calibration_spec().key()

    def _core(self) -> dict[str, Any]:
        """Every run-defining field (no provenance, no derived keys)."""
        core = {"method": self.method, "base": _base_dict(self.base),
                "learned_kind": type(self.learned).__name__ if self.learned else None,
                "learned": _learned_dict(self.learned) if self.learned else None,
                "ridge_lambda": self.ridge_lambda, "k_candidates": list(self.k_candidates),
                "kv_nu": self.kv_nu, "kv_center_ridge": self.kv_center_ridge}
        if self.kv_layer_override is not None:  # only when set: existing run hashes unchanged
            core["kv_layer_override"] = _canon_override(self.kv_layer_override)
        if self.legacy_v1_doc_order:  # different documents than a current fit -> a different run
            core["legacy_v1_doc_order"] = True
        if self.seed is not None:  # only when set: legacy (unseeded) run hashes are unchanged
            core["seed"] = self.seed
        return core

    def run_hash(self) -> str:
        """Hash of every run-defining field (method, base, learned, lambda, k grid, KVLingo base knobs)."""
        return hashlib.sha256(json.dumps(self._core(), sort_keys=True).encode()).hexdigest()[:12]

    # -- presentation ----------------------------------------------------------------------------------------
    def slug(self) -> str:
        name = {"ridge": "ridge", "rwridge": "rwridge", "heterofold": "heterofold",
                "ridge_distill": "kvlingo"}[self.method]
        parts = [name, self.base.slug()]
        if self.method in ("ridge", "rwridge"):
            parts.append(f"lambda{self.ridge_lambda:g} k{','.join(map(str, self.k_candidates))}")
        if self.method == "ridge_distill":
            parts.append(f"base nu{self.kv_nu} {'centered' if self.kv_center_ridge else 'uncentered'}"
                         + (" layers:override" if self.kv_layer_override is not None else ""))
        if self.learned is not None:
            on = (self.learned_corpus != self.base.corpus
                  and not (isinstance(self.learned, DistillStage) and self.learned.chat_data))  # data: in the slug
            parts.append(self.learned.slug() + (f" on {self.learned_corpus}" if on else ""))
        elif self.method in ("heterofold", "ridge_distill"):
            parts.append("no learned stage")
        if self.learned is not None and self.learned.stop_slug():
            parts.append(self.learned.stop_slug())
        if self.seed is not None:
            parts.append(f"seed{self.seed}")
        if self.legacy_v1_doc_order:
            parts.append("OLD learned-stage doc order")
        return " · ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        out = {**self._core(), "store_tag": self.tag(), "legacy_id": self.legacy_id,
               "learned_corpus": self.learned_corpus,
               "legacy_v1_doc_order": self.legacy_v1_doc_order, "base_samples": self.base.samples}
        out["slug"] = self.slug()
        out["calib_key"] = self.calib_key()
        out["run_hash"] = self.run_hash()
        return out

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "RunConfig":
        learned = None
        if d.get("learned"):
            cls = CalibStage if d["learned_kind"] == "CalibStage" else DistillStage
            learned = cls(**d["learned"])
        rc = RunConfig(method=d["method"], base=BaseFit(**d["base"]), learned=learned,
                       ridge_lambda=d["ridge_lambda"], k_candidates=tuple(d["k_candidates"]),
                       kv_nu=d["kv_nu"], kv_center_ridge=d["kv_center_ridge"], store_tag=d["store_tag"],
                       kv_layer_override=d.get("kv_layer_override"),
                       legacy_id=d.get("legacy_id", ""), legacy_v1_doc_order=d.get("legacy_v1_doc_order", False),
                       seed=d.get("seed"))
        for k, got in (("calib_key", rc.calib_key()), ("run_hash", rc.run_hash())):
            if d.get(k) and d[k] != got:  # a record that no longer rebuilds to itself must never be replayed
                raise ValueError(f"run config does not rebuild: stored {k} {d[k]} != rebuilt {got} ({d.get('slug')})")
        return rc

    # -- execution -------------------------------------------------------------------------------------------
    def stage_configs(self) -> tuple[Any, Any]:
        """(AttnCalibConfig | None, DistillConfig | None) exactly as `kvt learn` would build them."""
        from .attn_calib import AttnCalibConfig
        from .distill import DistillConfig

        attn = distill = None
        if isinstance(self.learned, CalibStage):
            c = self.learned
            attn = AttnCalibConfig(rank=c.rank, lr=c.lr, weight_decay=c.weight_decay, epochs=c.epochs,
                                   grad_clip=c.grad_clip, tail_window=c.tail_window, init_std=c.init_std,
                                   key_kl_weight=c.key_kl_weight, key_out_weight=c.key_out_weight,
                                   value_eps=c.value_eps, cal_train=c.n_train, cal_heldout=c.n_heldout,
                                   cal_seq_len=c.context_len, max_train_docs=c.max_train_docs,
                                   stopping=c.stopping, es_patience=c.es_patience, es_min_delta=c.es_min_delta,
                                   es_eval_every=c.es_eval_every, es_continuation=c.es_continuation,
                                   doc_overlap=c.doc_overlap, warmup_frac=c.warmup_frac, data=c.data,
                                   trace_tokens=c.trace_tokens, item_views=c.item_views, cal_draw_len=c.draw_len)
        if self.method == "ridge_distill":
            d = self.learned
            base = DistillConfig(nu=self.kv_nu, center_ridge=self.kv_center_ridge,
                                 layer_override=_canon_override(self.kv_layer_override)
                                 if self.kv_layer_override is not None else None)
            if d is not None:
                distill = replace(base, distill_rank=d.rank, distill_init_std=d.init_std, steps=d.steps, lr=d.lr,
                                  weight_decay=d.weight_decay, warmup_frac=d.warmup_frac, grad_clip=d.grad_clip,
                                  eff_batch=d.eff_batch, distill_docs=d.n_train, heldout_docs=d.n_heldout,
                                  distill_seq_len=d.context_len,
                                  distill_draw_len=d.draw_len,
                                  continuation_len=d.continuation, teacher_topk=d.teacher_topk,
                                  eval_every=d.eval_every, train_means=d.train_means,
                                  max_train_docs=d.max_train_docs, loss_kl=d.loss_kl,
                                  loss_attn_out=d.loss_attn_out, loss_attn_map=d.loss_attn_map,
                                  loss_hidden=d.loss_hidden, loss_every=d.loss_every,
                                  lr_schedule=d.lr_schedule, stopping=d.stopping, es_patience=d.es_patience,
                                  es_min_delta=d.es_min_delta, doc_overlap=d.doc_overlap, data=d.data,
                                  trace_tokens=d.trace_tokens,
                                  onpolicy_frac=d.onpolicy_frac, onpolicy_temperature=d.onpolicy_temperature,
                                  onpolicy_top_p=d.onpolicy_top_p, onpolicy_top_k=d.onpolicy_top_k,
                                  moment_weight=d.moment_weight, base_fit=d.base_fit, optimizer=d.optimizer,
                                  anchor_tokens=d.anchor_tokens, prefix_mix=tuple(d.prefix_mix),
                                  continuation_source=d.continuation_source, chat_layout=d.chat_layout,
                                  continuation_mode=d.continuation_mode, min_response=d.min_response,
                                  trace_target=d.trace_target, trace_loss=d.trace_loss,
                                  adapter=d.adapter, pair_shuffle=d.pair_shuffle, train_roles=d.train_roles)
            else:
                distill = base
        return attn, distill

    @property
    def learned_corpus(self) -> str | None:
        """Corpus the learned stage draws its docs from (derived, never a free knob): HeteroFold calibration always
        uses the base corpus; KVLingo distillation uses the base corpus for eval-matched / domain pools and FineWeb
        otherwise (kvt/distill.py)."""
        if self.learned is None:
            return None
        if isinstance(self.learned, DistillStage) and self.learned.chat_data:  # generic chat corpus (data=reasoning:)
            return self.learned.data
        if self.method == "heterofold" or not self.base.corpus.startswith("fineweb"):
            return self.base.corpus
        return "fineweb"

    @property
    def calibrate(self) -> bool:
        """`kvt learn --no-calibrate` is the negation: run the learned stage iff one is configured."""
        return self.learned is not None


# ----------------------------------------------------------------------------------------------- resolution
def base_from_spec(spec: Any) -> BaseFit:
    """BaseFit with every field explicit, from a resolved CalibrationSpec."""
    from . import domain, evalmatched, task_corpus
    from .calibration import NAMESPACE
    from .registry import FINEWEB

    if spec.dataset == FINEWEB:
        corpus = "fineweb"
    elif domain.is_domain(spec.dataset):
        corpus = f"domain:{domain.pool_name(spec.dataset)}"
    elif evalmatched.is_evalmatched(spec.dataset):
        corpus = f"evalmatched:{evalmatched.corpus_name(spec.dataset)}"
    elif task_corpus.is_task(spec.dataset):
        corpus = f"task:{task_corpus.bench_of(spec.dataset)}"
    else:
        raise ValueError(f"unknown corpus pin {spec.dataset}")
    root = NAMESPACE
    reseed = 0
    if spec.namespace != root:
        if not spec.namespace.startswith(root + "-ns"):
            raise ValueError(f"unrecognised namespace {spec.namespace!r}")
        reseed = int(spec.namespace[len(root) + 3:])
    return BaseFit(corpus=corpus, n_train=spec.train_sequences, n_select=spec.selection_prompts,
                   context_len=spec.sequence_length, stride=spec.capture_stride,
                   draw_len=spec.draw_length,
                   scan_limit=spec.scan_limit, extra_pool=spec.extra_pool, reseed=reseed,
                   chat_wrap=spec.chat_wrap, dedupe=spec.dedupe, token_cap=spec.token_cap)


def _calib_stage(attn_cfg: Any, base: BaseFit) -> CalibStage:
    from .attn_calib import AttnCalibConfig

    c = AttnCalibConfig.resolve(attn_cfg)
    return CalibStage(n_train=c.cal_train, n_heldout=c.cal_heldout,
                      context_len=c.cal_seq_len if c.cal_seq_len is not None else base.context_len,
                      epochs=c.epochs, rank=c.rank, tail_window=c.tail_window, lr=c.lr,
                      weight_decay=c.weight_decay, grad_clip=c.grad_clip, init_std=c.init_std,
                      key_kl_weight=c.key_kl_weight, key_out_weight=c.key_out_weight, value_eps=c.value_eps,
                      max_train_docs=c.max_train_docs, stopping=c.stopping, es_patience=c.es_patience,
                      es_min_delta=c.es_min_delta, es_eval_every=c.es_eval_every,
                      es_continuation=c.es_continuation, doc_overlap=c.doc_overlap, warmup_frac=c.warmup_frac,
                      data=c.data, trace_tokens=c.trace_tokens, item_views=c.item_views, draw_len=c.cal_draw_len)


def _distill_stage(d: Any) -> DistillStage:
    return DistillStage(n_train=d.distill_docs, n_heldout=d.heldout_docs, context_len=d.distill_seq_len,
                        draw_len=d.distill_draw_len, steps=d.steps, rank=d.distill_rank,
                        continuation=d.continuation_len, eff_batch=d.eff_batch, lr=d.lr,
                        weight_decay=d.weight_decay, warmup_frac=d.warmup_frac, grad_clip=d.grad_clip,
                        init_std=d.distill_init_std, eval_every=d.eval_every, train_means=d.train_means,
                        teacher_topk=d.teacher_topk, loss_kl=d.loss_kl, loss_attn_out=d.loss_attn_out,
                        loss_attn_map=d.loss_attn_map, loss_hidden=d.loss_hidden, loss_every=d.loss_every,
                        max_train_docs=d.max_train_docs, lr_schedule=d.lr_schedule, stopping=d.stopping,
                        es_patience=d.es_patience, es_min_delta=d.es_min_delta, doc_overlap=d.doc_overlap,
                        data=d.data, trace_tokens=d.trace_tokens,
                        onpolicy_frac=d.onpolicy_frac, onpolicy_temperature=d.onpolicy_temperature,
                        onpolicy_top_p=d.onpolicy_top_p, onpolicy_top_k=d.onpolicy_top_k,
                        moment_weight=d.moment_weight, base_fit=d.base_fit, optimizer=d.optimizer,
                        anchor_tokens=d.anchor_tokens, prefix_mix=tuple(d.prefix_mix),
                        continuation_source=d.continuation_source, chat_layout=d.chat_layout,
                        continuation_mode=d.continuation_mode, min_response=d.min_response,
                        trace_target=d.trace_target, trace_loss=d.trace_loss, train_roles=d.train_roles)


def from_learn_args(map_method: str, calibration: str, flags: list[str] | tuple[str, ...] = (),
                    legacy_id: str = "") -> RunConfig:
    """RunConfig of a `kvt learn --map-method M --calibration P <flags>` command, resolved by the SAME code
    `kvt learn` uses (cli.learn_stage_configs + CALIBRATIONS), so the key is identical by construction."""
    from .cli import build_parser

    args = build_parser().parse_args(["learn", "--prefill", "A", "--decode", "B", "--map-method", map_method,
                                      "--calibration", calibration, *flags])
    return from_parsed_args(args, flags=flags, legacy_id=legacy_id)


def from_parsed_args(args: Any, *, flags: list[str] | tuple[str, ...] = (), legacy_id: str = "") -> RunConfig:
    """RunConfig of an already-parsed `kvt learn` namespace (used by the CLI to save <selection>.config.json)."""
    from .calibration import CALIBRATIONS
    from .cli import learn_stage_configs

    map_method, calibration = args.map_method, args.calibration
    spec = CALIBRATIONS[calibration]
    base = base_from_spec(spec)
    attn_cfg, distill_cfg = learn_stage_configs(args)
    learned: CalibStage | DistillStage | None = None
    nu = center = None
    if map_method == "heterofold" and args.calibrate:
        learned = _calib_stage(attn_cfg, base)
    if map_method == "ridge_distill":
        nu, center = distill_cfg.nu, distill_cfg.center_ridge
        if args.calibrate:
            learned = _distill_stage(distill_cfg)
    k_grid = (args.k,) if args.k is not None else (1, 2, 4)
    return RunConfig(method=map_method, base=base, learned=learned, k_candidates=k_grid, kv_nu=nu,
                     kv_center_ridge=center, store_tag=spec.tag, legacy_id=legacy_id,
                     _preset=calibration, _flags=tuple(flags))


def from_legacy_id(cfg: str) -> RunConfig:
    """Typed config of a campaign id such as ``kv_r16_d500_L8k_D8k_v2@fineweb-16k-s16-n200``."""
    from .legacy_ids import parse

    try:
        c = parse(cfg)
    except SystemExit as e:  # the legacy parser exits on unknown ids
        raise ValueError(str(e)) from None
    return from_learn_args(c["method"], c["calib"], c["learn"], legacy_id=cfg)


def learn_args(rc: RunConfig) -> tuple[str, str, list[str]]:
    """(map_method, calibration preset, flags) for `kvt learn`. Legacy configs replay their historical command;
    new configs go through `kvt learn --run-config <json>` (see cli)."""
    if rc._preset:
        return rc.method, rc._preset, list(rc._flags)
    raise ValueError("new-style configs are run with `kvt learn --run-config <file.json>`")


RunConfig.learn_args = learn_args  # type: ignore[attr-defined]


def with_store_tag(rc: RunConfig, tag: str | None) -> RunConfig:
    return dataclasses.replace(rc, store_tag=tag)


# ----------------------------------------------------------------------------------------------- registry
def registry_root() -> "Path":
    """Directory of registered run configs (``rc-<run_hash>.json``): $KVT_RUNCONFIG_ROOT, default
    $KVT_MAPPER_ROOT/../runconfigs."""
    import os
    from pathlib import Path

    from .store import MAPPER_ROOT

    return Path(os.environ.get("KVT_RUNCONFIG_ROOT", str(MAPPER_ROOT.parent / "runconfigs")))


def register(rc: RunConfig) -> str:
    """Save ``rc`` as ``rc-<run_hash>`` (idempotent) and return that name. The name works everywhere a calibration
    preset name does (``kvt evaluate-benchmark --calibration rc-<hash>``, store lookups, arm labels)."""
    from .artifacts import write_json_atomic

    name = f"rc-{rc.run_hash()}"
    path = registry_root() / f"{name}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, rc.to_dict())
    return name


def load_registered(name: str) -> RunConfig:
    path = registry_root() / f"{name}.json"
    if not path.exists():
        raise KeyError(f"run config {name} is not registered under {registry_root()} (kvt learn --run-config "
                       "registers it)")
    return RunConfig.from_dict(json.loads(path.read_text()))
