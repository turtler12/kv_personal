"""Device placement: how many GPUs a step needs and where its models sit (:func:`pair_layout` layer split,
:func:`tp_layout` tensor parallel), the byte-balanced device map of one model (:func:`device_map`), and the one
free-memory probe every "auto" sizer uses (:func:`free_bytes` / :func:`room`, scaled by :func:`mem_scale` after OOMs).

A step needs ``W_source + fixed + W_receiver + work`` bytes (``fixed`` = the map as the step holds it; ``work`` =
:func:`work_bytes`). Layer split: ``ceil(total / ((1 - RESERVE) M))`` GPUs, the source, map and working set on GPU 0.
Tensor parallel over ``N`` ranks: the receiver split by its :class:`TpDims`, the source replicated (or sharded, MLA),
fitting ``(1 - TP_RESERVE) M`` per rank. The layout code imports no torch until :meth:`Gpus.detect`.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from kvt import paths
from kvt.config.schema import GlobalsConfig, MethodConfig, ModelSpec, PairConfig, SelfStudyData

if TYPE_CHECKING:
    import torch
    from torch import nn
    from transformers import PretrainedConfig

    from kvt.models.base import Placement

log = logging.getLogger(__name__)

GB = 10 ** 9
RESERVE = 0.25
"""Share of each GPU a layer-split layout leaves free for what the runtime sizes from free memory."""
TP_RESERVE = 0.125
"""Share of each GPU a tensor-parallel layout leaves free (every rank's bytes are counted exactly)."""
WIDE_SHARE = 0.25
"""A stats / fit step whose receiver weights exceed this share of one GPU takes the widest TP degree that fits."""
HEADROOM = 0.1
"""Share of the available memory no runtime sizer uses (fragmentation, kernel workspaces)."""
MEM_SCALE_ENV = paths.ENV_MEM_SCALE
"""Runner -> step: 0.5 ** (OOMs of this step so far); every "auto" sizer multiplies its room by it."""
OOM_PATTERNS = ("CUDA out of memory", "OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED", "cudaErrorMemoryAllocation")


# ------------------------------------------------------------------------------------------------- layouts
class LayoutError(ValueError):
    """The models of a step do not fit the pod's GPUs."""


@dataclass(frozen=True)
class Gpus:
    """The GPUs steps are placed on: ``count`` devices of ``mem`` bytes each (the smallest when they differ).
    ``mem`` None = no CUDA on this host: a CPU run, where every local step takes one slot and runs on the CPU."""

    count: int
    mem: int | None

    def __str__(self) -> str:
        if self.mem is None:
            return f"{self.count} slots, no CUDA (CPU run: every local step takes 1 slot)"
        return f"{self.count} x {self.mem / GB:.1f} GB"

    @classmethod
    def parse(cls, text: str) -> Gpus:
        """``"<count>x<GB per GPU>"``, e.g. ``"2x288"``: a description to plan for another pod."""
        m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*(?:GB)?\s*", text, re.IGNORECASE)
        if m is None:
            raise ValueError(f"GPU description {text!r}: expected <count>x<GB per GPU>, e.g. 2x288")
        return cls(count=int(m[1]), mem=int(float(m[2]) * GB))

    @classmethod
    def detect(cls, count: int | Literal["auto"] = "auto") -> Gpus:
        """``count`` GPUs (``"auto"``: every visible CUDA device) with the smallest total memory of the visible ones.
        An explicit count describes the pod and may exceed the devices visible here (plans on a 1-GPU or CPU host); a
        step that needs more devices than it sees fails at run time (:func:`step_layout`). Without CUDA: ``count``
        slots (0 for ``"auto"``) and no memory."""
        import torch

        have = torch.cuda.device_count() if torch.cuda.is_available() else 0
        n = have if count == "auto" else count
        if have == 0:
            return cls(count=n, mem=None)
        return cls(count=n, mem=min(torch.cuda.get_device_properties(i).total_memory for i in range(have)))


@dataclass(frozen=True)
class Layout:
    """Where the models of one step sit, in device ids relative to the step's ``gpus`` contiguous devices
    (``source`` empty for a single-model step); ``note`` = the derivation, printed by ``--plan``. ``tp`` > 1: a
    tensor-parallel step of ``tp`` rank processes (one per GPU), the receiver head-sharded over all of them and the
    source replicated on each, or (``source_tp``) sharded over them too (:func:`tp_layout`)."""

    gpus: int
    source: tuple[int, ...]
    receiver: tuple[int, ...]
    first_share: float
    note: str
    tp: int = 1
    source_tp: bool = False

    def placement(self, role: Literal["source", "receiver"], device_type: str = "cuda") -> Placement:
        """The ``Placement`` of ``role``: the receiver's first device takes ``first_share``; the source equal shares.
        Tensor parallel (inside a rank process): the receiver's ``kvt.dist.shard.tp_placement()``, the source on
        this rank's device (``source_tp``: ``tp_placement()`` too)."""
        from kvt.models.base import Placement

        if self.tp > 1:
            from kvt.dist import tp
            from kvt.dist.shard import tp_placement

            if role == "receiver" or self.source_tp:
                return tp_placement()
            return Placement(devices=(str(tp.device()),))
        ids = self.source if role == "source" else self.receiver
        return Placement(devices=tuple(f"{device_type}:{i}" for i in ids),
                         first_share=self.first_share if role == "receiver" else 1.0)

    def __str__(self) -> str:
        if self.tp > 1:
            src = f"source {'sharded' if self.source_tp else 'replicated'}, " if self.source else ""
            return f"{self.gpus} GPUs: tensor parallel {self.tp}, {src}receiver head-sharded ({self.note})"
        src = f"source {list(self.source)}, " if self.source else ""
        return (f"{self.gpus} GPU{'s' * (self.gpus > 1)}: {src}receiver {list(self.receiver)}, first_share "
                f"{self.first_share:g} ({self.note})")


def kv_bytes_per_token(spec: ModelSpec, tokens: int | None = None) -> int:
    """bf16 cache bytes per token over every layer, from ``spec.geometry``: GQA keys + values (on the
    ``attention_layers`` of a hybrid such as Qwen3.5, whose DeltaNet state is fixed per sequence; Gemma-4: per layer
    type), or MLA latent + rope key (+ the indexer keys on its layers). ``tokens`` given: sliding-window layers count
    only ``window / tokens`` of a position each (a ``tokens``-long sequence holds at most ``window`` of their
    positions: stage 2's mapped prefix and eval decoders keep only that tail; capture keeps every position)."""
    g = spec.geometry
    if "global_kv_heads" in g:     # Gemma-4: the KV-owning sliding layers + full layers
        full = g["kv_layers"] - g["sliding_layers"]
        share = min(1.0, g["sliding_window"] / tokens) if tokens else 1.0
        per = 2 * (g["sliding_layers"] * g["kv_heads"] * g["head_dim"] * share
                   + full * g["global_kv_heads"] * g["global_head_dim"])
        return int(2 * per)
    elif "kv_heads" in g:
        per = g.get("attention_layers", g["layers"]) * 2 * g["kv_heads"] * g["head_dim"]
    else:
        per = g["layers"] * (g["latent"] + g["rope_k"]) + g.get("index_layers", 0) * g.get("index", 0)
    return 2 * per


def model_window(model: ModelSpec, rules: GlobalsConfig) -> int:
    """The longest eval sequence of ``model``: its ``context_max``, capped by ``runner.eval_window`` when set
    (``kvt.evals.lengths``)."""
    cap = rules.runner.eval_window
    return model.context_max if cap is None else min(model.context_max, cap)


def stage_tokens(rules: GlobalsConfig, method: MethodConfig | None = None) -> int:
    """The longest sequence a TRAINING-side step handles (controls / answers / traces; ``kvt perf``):
    ``evals.context_cap`` (every stage-2 prompt + continuation stays within it), or ``method``'s stage-1 documents when
    longer. The stats and fit steps are sized by :func:`step_need` (each by what it runs); eval steps for their own
    longest item (``kvt.pipeline.dag._Builder.eval_tokens``)."""
    return max(rules.evals.context_cap, method.stage1.docs.context_len if method is not None else 0)


def answers_tokens(rules: GlobalsConfig, data: SelfStudyData) -> int:
    """The sequence an answers step generates at for self-study ``data``: its prompts (<= ``prompt_cap``) + the
    answer cap, or the stage-2 ``context_len``, never below :func:`stage_tokens` (``evals.context_cap``): every
    current prompt set fits that, so their answers steps are sized as before; a longer stage 2 sizes its own."""
    return max(stage_tokens(rules), data.prompt_cap + data.answers_cap, data.context_len)


Work = bool | Literal["capture"]
"""A step's working-set kind (:func:`work_bytes`): True = a training step (stage 2 / controls), False = inference
(evals, answers; the fit's held-out pass), ``"capture"`` = the stage-1 capture (stats)."""


def work_bytes(tokens: int, s: float, t: float, train: Work, s_all: float | None = None,
               t_all: float | None = None) -> float:
    """The working set of a step at ``tokens`` (``s`` / ``t`` = source / receiver KV bytes per token on one rank, as a
    ``tokens``-long sequence keeps them: sliding-window layers count their window share, :func:`kv_bytes_per_token`;
    ``s_all`` / ``t_all`` = every position kept, default ``s`` / ``t``): training ``tokens * (s + max(s, 3 t))`` (the
    stage-2 prefix peak, ``kvt.train.batching.Footprint``); inference ``tokens * (s + 2 t)`` (both caches + one
    transient copy of the receiver's); capture ``tokens * (s_all + t_all)`` (the source and the receiver prefill one
    after the other on a growing cache that keeps every position, ``kvt.stats.capture``: one doc's caches, whose
    strided slots are a 1/stride share; the fp64 moment sums are NOT counted: under ``moments_device = "cpu"`` they
    live on the host)."""
    if train == "capture":
        return tokens * ((s if s_all is None else s_all) + (t if t_all is None else t_all))
    return tokens * (s + (max(s, 3 * t) if train else 2 * t))


def step_need(rules: GlobalsConfig, method: MethodConfig, source: ModelSpec, receiver: ModelSpec, *,
              step: Literal["stats", "fit"], stats: bool = True) -> tuple[int, Work]:
    """(tokens, work kind) the ``stats`` or ``fit`` step of ``method`` is sized for (plan and step body alike):

    * ``stats``: the stage-1 capture of the train docs at ``stage1.docs.context_len`` (``"capture"``);
    * ``fit``: the largest working set among what the fit itself runs (by :func:`work_bytes` at TP 1): stage 2 at
      ``max(evals.context_cap, stage2.data.context_len)`` (training), the held-out pass over ``n_select`` stage-1 docs
      at the stage-1 length (inference), and, when the stage-1 statistics are not a ``stats`` node's (``stats`` False:
      a captures method), the capture itself. A stage-1-only fit on stored moments with no held-out docs runs no
      sequence: (0, False), the weights alone.

    So a 262,144-token stage 1 with a short stage 2 sizes its fit by the stage 2, its stats by the capture.

    The stats size leaves out the fp64 moment sums (:func:`moment_sums_bytes`, ~49.7 GB for Ministral-3B ->
    Mistral-128B at any doc length): right with ``speed.moments_device = "cpu"`` (the sums on the host; TP: sharded
    over the ranks' hosts), which every long-capture pipeline sets (configs/pipelines/archive/mistral-longdoc.toml); the plan
    warns on a stats step longer than ``evals.context_cap`` under any other moments_device
    (``kvt.pipeline.dag._Builder.check_moments_device``)."""
    l1 = method.stage1.docs.context_len
    if step == "stats":
        return l1, "capture"
    needs: list[tuple[int, Work]] = []
    if method.stage2 is not None:
        needs.append((max(rules.evals.context_cap, method.stage2.data.context_len), True))
    if method.stage1.docs.n_select > 0:
        needs.append((l1, False))
    if not stats:
        needs.append((l1, "capture"))
    return _largest(needs, source, receiver)


def moment_sums_bytes(source: ModelSpec, receiver: ModelSpec) -> int:
    """Estimated float64 bytes of a stage-1 capture's moment sums in the relative-depth layout (every source K / V
    feature of every layer against itself and every receiver K / V feature): ``2 (K, V) x 8 x (S^2 + S T)`` with S, T
    the per-token K features of source and receiver (``kv_bytes_per_token / 4``). Sizing text only (the exact count is
    ``kvt.stats.moments.accumulator_bytes`` of the method's groups and routing)."""
    s, t = kv_bytes_per_token(source) // 4, kv_bytes_per_token(receiver) // 4
    return 2 * 8 * (s * s + s * t)


def _largest(needs: Sequence[tuple[int, Work]], source: ModelSpec, receiver: ModelSpec) -> tuple[int, Work]:
    if not needs:
        return 0, False
    s = kv_bytes_per_token(source)
    t = kv_bytes_per_token(receiver)
    return max(needs, key=lambda n: work_bytes(n[0], s, t, n[1]))


def perf_need(rules: GlobalsConfig, method: MethodConfig, source: ModelSpec, receiver: ModelSpec) -> tuple[int, Work]:
    """``kvt perf``'s size: one load times the capture and stage 2, so the larger of the stats and fit needs."""
    return _largest([step_need(rules, method, source, receiver, step=s) for s in ("stats", "fit")], source, receiver)


def map_gpu_bytes(pair: PairConfig, arm: object) -> float:
    """GPU bytes of a mapped arm's map (its fp32 ``map.safetensors`` on hot at the arm's ``map_dtype``); 0 for other
    arms or before the map exists."""
    if getattr(arm, "kind", None) != "mapped" or arm.map_run_key is None:   # type: ignore[attr-defined]
        return 0.0
    try:
        size = paths.hot(paths.map_file_rel(pair.name, arm.map_run_key)).stat().st_size   # type: ignore[attr-defined]
    except (OSError, paths.RootNotSet):
        return 0.0
    return size * (2 if arm.map_dtype == "bf16" else 4) / 4   # type: ignore[attr-defined]


def pair_layout(source: ModelSpec | None, receiver: ModelSpec, gpus: Gpus, tokens: int, *, train: Work,
                fixed: float = 0.0, spread: bool = False) -> Layout:
    """The layer-split layout of ``source`` (None: ``receiver`` alone), ``fixed`` bytes next to it (the map) and
    ``receiver`` at ``tokens`` (module doc); ``spread`` = over all of ``gpus`` (a step's own allocation). Raises
    :class:`LayoutError` when the pod has too few GPUs."""
    if gpus.mem is None:
        return Layout(1, (0,) if source else (), (0,), 1.0, "CPU run")
    ws = (source.weight_gb * GB if source else 0.0) + fixed
    wr = receiver.weight_gb * GB
    s = kv_bytes_per_token(source, tokens) if source else 0
    t = kv_bytes_per_token(receiver, tokens)
    s_all = kv_bytes_per_token(source) if source else 0
    work = work_bytes(tokens, s, t, train, s_all, kv_bytes_per_token(receiver))
    cap = (1 - RESERVE) * gpus.mem
    total = ws + wr + work
    who = f"{source.name} -> {receiver.name}" if source else receiver.name
    note = _held(source, ws - fixed, wr, fixed) + (
        f", working set {work / GB:.1f} GB at {tokens} tokens; {cap / GB:.1f} GB usable per GPU")
    if ws + work > cap:
        raise LayoutError(f"{who}: the source weights + working set do not fit one GPU ({note})")
    n = gpus.count if spread else max(1, math.ceil(total / cap))
    r0 = total / n - ws - work                     # receiver bytes on GPU 0 for equal totals
    share = r0 * (n - 1) / (wr - r0) if n > 1 else 1.0
    if n == 1:
        recv = (0,)
    elif share >= 0.01:
        recv, share = tuple(range(n)), round(min(1.0, share), 2)
    else:                                          # the source + working set fill GPU 0's share
        n = max(n, 1 + math.ceil(wr / cap))
        recv, share = tuple(range(1, n)), 1.0
    if n > gpus.count:
        raise LayoutError(f"{who} needs {n} GPUs of {gpus.mem / GB:.1f} GB ({note}); the pod has {gpus.count}")
    return Layout(n, (0,) if source else (), recv, share, note)


def _held(source: ModelSpec | None, ws: float, wr: float, fixed: float) -> str:
    """``weights <source> + <receiver> GB[, map <fixed> GB]`` for a layout note."""
    w = f"weights {ws / GB:.1f} + {wr / GB:.1f} GB" if source else f"weights {wr / GB:.1f} GB"
    return w + (f", map {fixed / GB:.1f} GB" if fixed else "")


SOURCE_TP_ENV = paths.ENV_TP_SOURCE_SHARDED
"""Set by the runner for a tensor-parallel step's rank processes: ``1`` = the plan shards the source over the ranks,
``0`` = replicated (``Layout.source_tp``). Unset (a hand-launched ``torchrun kvt step`` / ``kvt perf``): every rank
re-derives it (:func:`rank_source_tp`)."""
_MLA_TYPES = frozenset({"glm4_moe_lite", "glm_moe_dsa", "deepseek_v2", "deepseek_v3", "deepseek_v32"})
EXPERT_ONLY_TYPES: frozenset[str] = frozenset({"glm4_moe_lite"})
"""Text model types whose sharded loader can split the experts over a world that does NOT split the attention heads
(attention whole on every rank: :class:`TpDims` ``"experts"`` mode, e.g. GLM-4.7-Flash's 20 heads on 8 ranks:
``kvt.dist.mla.mla_mode``). Inference only (a source, an eval receiver): :func:`tp_layout` never plans a training
receiver this way. ``kvt.dist.shard`` (GQA) requires the heads to split."""
_EXPERT_FIELDS = ("moe_num_experts", "n_routed_experts", "num_experts", "num_local_experts")


@dataclass(frozen=True)
class TpDims:
    """How one model splits over ``n`` tensor-parallel ranks, from its HF config (:func:`tp_dims`).

    ``heads`` = (what, query-like heads, KV-like heads) groups that must split: the query-like heads evenly, the KV-like
    heads evenly or (``n`` a multiple of them) replicated whole (GQA attention; Qwen3.5 adds the DeltaNet value / key
    heads; MLA its heads with themselves). ``widths`` = other counts ``n`` must divide (dense-MLP widths). ``experts`` =
    routed experts (0: dense), whole experts per rank, so ``n`` must divide them. ``replicated_bytes`` = what every rank
    holds whole (embedding + untied head; MLA down-projections, indexer, routers); ``attention_bytes`` = the
    head-sharded attention. ``kv_heads`` = the heads the KV cache splits by (None: MLA, whose latent cache every rank
    holds whole). Modes (:meth:`mode`): ``"heads"`` when everything splits (heads, widths, experts); ``"experts"``
    when only the heads do not and the loader supports it (``expert_only``, :data:`EXPERT_ONLY_TYPES`: experts and
    widths split, attention replicated, e.g. GLM-4.7-Flash's 20 heads on 8 ranks); else None (:meth:`why`)."""

    n_q: int
    replicated_bytes: float = 0.0
    attention_bytes: float = 0.0
    heads: tuple[tuple[str, int, int], ...] = ()
    widths: tuple[tuple[str, int], ...] = ()
    experts: int = 0
    kv_heads: int | None = None
    expert_only: bool = False

    def _bad_heads(self, n: int) -> str | None:
        for what, q, kv in self.heads:
            if q % n or q % kv or (kv % n and n % kv):
                return f"{what} {q} query / {kv} KV heads"
        return None

    def _bad_rest(self, n: int) -> str | None:
        for what, w in self.widths:
            if w % n:
                return f"{what} {w}"
        return f"{self.experts} experts" if self.experts and self.experts % n else None

    def mode(self, n: int) -> Literal["heads", "experts"] | None:
        """How ``n`` ranks split the model (class doc); ``"heads"`` at ``n`` = 1."""
        if n == 1 or (self._bad_heads(n) is None and self._bad_rest(n) is None):
            return "heads"
        return "experts" if self.expert_only and self.experts and self._bad_rest(n) is None else None

    def why(self, n: int) -> str:
        """Why ``n`` ranks cannot split the model (empty when they can)."""
        if self.mode(n) is not None:
            return ""
        return f"does not split {self._bad_rest(n) or self._bad_heads(n)}"

    def rank_bytes(self, weight: float, n: int) -> float:
        """Bytes one of ``n`` ranks holds of a model of ``weight`` bytes (:meth:`mode`; ``weight`` itself at 1)."""
        mode = self.mode(n)
        if n == 1 or mode is None:
            return weight
        whole = self.replicated_bytes + (self.attention_bytes if mode == "experts" else 0.0)
        return whole + (weight - whole) / n

    def shards_as_source(self, n: int) -> bool:
        """Whether a SOURCE of these dims may be sharded over ``n`` ranks: it splits (:meth:`mode`) and its slots are
        the whole model's on every rank (MLA: the latent is replicated, ``kv_heads`` None), since the map, the
        stage-2 bridge and the eval bridge read whole source slots (a GQA source's head shard would need a gather
        there)."""
        return self.mode(n) is not None and self.kv_heads is None

    def kv_share(self, n: int) -> float:
        """The share of the model's KV bytes per token one of ``n`` ranks holds: ``max(1, kv / n) / kv`` of a
        head-split GQA cache, the whole cache for MLA or attention replicated (``"experts"`` mode)."""
        if n == 1 or self.kv_heads is None or self.mode(n) != "heads":
            return 1.0
        return max(1, self.kv_heads // n) / self.kv_heads


def tp_dims(hf_config: PretrainedConfig, weights: str = "bf16") -> TpDims:
    """The :class:`TpDims` of a model config (no torch; bytes counted as :func:`module_bytes` does: embedding and head
    at 2 B per parameter, decoder layers at 1 B for ``fp8_native`` weights, else 2). Families by the text config's
    ``model_type``: MLA (GLM-4.7-Flash, GLM-5.3: query / KV up-projections and o_proj by head, the down-projections,
    indexer and router whole), Qwen3.5 (attention + DeltaNet heads), any other one GQA (dense: an MoE GQA block is refused by ``kvt.dist.shard``)."""
    get = getattr(hf_config, "get_text_config", None)
    text = get(decoder=True) if get is not None else hf_config

    def val(name: str, default: int = 0) -> int:
        v = getattr(text, name, None)
        return default if v is None else int(v)

    hidden, layers, n_q = val("hidden_size"), val("num_hidden_layers"), val("num_attention_heads")
    per = 1.0 if weights == "fp8_native" else 2.0
    table = 2.0 * val("vocab_size") * hidden * (1 if getattr(text, "tie_word_embeddings", False) else 2)
    experts = next((val(f) for f in _EXPERT_FIELDS if val(f)), 0)
    widths: tuple[tuple[str, int], ...] = (("MLP width", val("intermediate_size")),) if val("intermediate_size") else ()
    if experts and val("n_shared_experts"):                               # MLA MoE: shared experts column / row cut
        widths += (("shared-expert width", val("n_shared_experts") * val("moe_intermediate_size")),)
    router = experts * hidden * per * layers                              # upper bound: every layer routed
    mt = str(getattr(text, "model_type", "") or "")
    if mt in _MLA_TYPES:
        q_lora, kv_lora, rope = val("q_lora_rank"), val("kv_lora_rank"), val("qk_rope_head_dim")
        nope, v_dim = val("qk_nope_head_dim"), val("v_head_dim")
        q_down = hidden * q_lora if q_lora else 0
        q_up = (q_lora or hidden) * n_q * (nope + rope)
        index = 0
        if val("index_n_heads"):
            ih, idim = val("index_n_heads"), val("index_head_dim")
            index = (q_lora or hidden) * ih * idim + hidden * idim + hidden * ih
        whole = q_down + hidden * (kv_lora + rope) + index
        sharded = q_up + kv_lora * n_q * (nope + v_dim) + n_q * v_dim * hidden
        return TpDims(n_q=n_q, replicated_bytes=table + layers * whole * per + router,
                      attention_bytes=layers * sharded * per, heads=(("MLA", n_q, n_q),), widths=widths,
                      experts=experts, kv_heads=None, expert_only=mt in EXPERT_ONLY_TYPES)
    if mt == "gemma4_text":                   # per-layer head geometry (the global attributes are refused)
        return _gemma4_dims(text, val, table, widths, per)
    n_kv = val("num_key_value_heads", n_q)
    hd = val("head_dim") or (hidden // max(n_q, 1))
    heads: tuple[tuple[str, int, int], ...] = (("attention", n_q, n_kv),)
    attn_layers = layers
    if val("linear_num_value_heads"):                                     # Qwen3.5: DeltaNet layers
        heads += (("DeltaNet", val("linear_num_value_heads"), val("linear_num_key_heads")),)
        kinds = list(getattr(text, "layer_types", None) or ())
        attn_layers = sum(k == "full_attention" for k in kinds) if kinds else layers
    attention = attn_layers * per * hidden * hd * (2 * n_q + 2 * n_kv)
    return TpDims(n_q=n_q, replicated_bytes=table + router, attention_bytes=attention, heads=heads, widths=widths,
                  experts=experts, kv_heads=n_kv, expert_only=mt in EXPERT_ONLY_TYPES)


def _gemma4_dims(text: Any, val: Callable[..., int], table: float, widths: tuple[tuple[str, int], ...],
                 per: float) -> TpDims:
    """Gemma-4 (``gemma4_text``, ``kvt.models.gemma4.shard_gemma4_model``): the query heads split once, the KV heads
    per layer type (each type's ``per_layer_config[i]`` KV heads x head dim, as the attention modules are built; no
    v_proj on full layers under ``attention_k_eq_v``), each evenly or replicated (31B: 16
    sliding / 4 full KV heads, so TP 8 replicates the full layers' heads). The MLP width splits (double-wide on an
    E2B's KV-shared layers: twice the same width). Replicated: the embedding (tied head) and the per-layer-input
    embedding / projection (E2B). ``kv_heads`` = the smaller KV head count (the full layers' cache, the one that grows
    with the context, splits by it: a conservative ``kv_share``)."""
    hidden, layers, n_q = val("hidden_size"), val("num_hidden_layers"), val("num_attention_heads")
    kinds = list(text.layer_types)
    geo: dict[str, set[tuple[int, int]]] = {"sliding_attention": set(), "full_attention": set()}
    for i, kind in enumerate(kinds):
        c = text.per_layer_config[i]
        geo[kind].add((int(c.num_key_value_heads), int(c.head_dim)))
    if any(len(g) != 1 for g in geo.values()):
        raise LayoutError(f"gemma4_text: KV geometry per layer type {geo}: need one per type")
    (n_kv, hd), (n_kv_g, hd_g) = next(iter(geo["sliding_attention"])), next(iter(geo["full_attention"]))
    full = sum(k == "full_attention" for k in kinds)
    own = layers - val("num_kv_shared_layers")
    own_full = sum(k == "full_attention" for k in kinds[:own])
    kv_proj = 1 if getattr(text, "attention_k_eq_v", False) else 2
    attention = per * hidden * ((layers - full) * 2 * n_q * hd + full * 2 * n_q * hd_g
                                + (own - own_full) * 2 * n_kv * hd + own_full * kv_proj * n_kv_g * hd_g)
    ple = val("hidden_size_per_layer_input")
    per_layer = (2.0 * val("vocab_size_per_layer_input") * layers * ple + per * hidden * layers * ple) if ple else 0.0
    heads = (("sliding attention", n_q, n_kv), ("full attention", n_q, n_kv_g))
    return TpDims(n_q=n_q, replicated_bytes=table + per_layer, attention_bytes=attention, heads=heads, widths=widths,
                  kv_heads=min(n_kv, n_kv_g))


Degree = int | Literal["auto", "off"]


def tp_layout(source: ModelSpec | None, receiver: ModelSpec, gpus: Gpus, tokens: int, *, train: Work,
              degree: Degree = "auto", fixed: float = 0.0,
              hf_config: Callable[[ModelSpec], PretrainedConfig] | None = None, dims: TpDims | None = None,
              source_dims: TpDims | Callable[[], TpDims] | None = None, widest: bool = False) -> Layout:
    """The layout a step is planned and launched with (``SpeedConfig.tensor_parallel`` = ``degree``): ``"off"`` (or a
    CPU run) = the layer split; ``"auto"`` = the layer split when it fits one GPU, else the smallest power-of-2 degree
    that splits the receiver and fits, else the layer split; an int = that degree (clamped to the pod's GPUs, logged),
    an error when it does not split or fit. ``widest`` (``"auto"``, a receiver over :data:`WIDE_SHARE` of one GPU):
    the widest degree that splits and fits first. ``dims`` / ``source_dims`` default to :func:`tp_dims` of
    ``hf_config`` (read only when tensor parallelism is considered). ``fixed`` = the map's bytes (sharded with the
    receiver)."""
    if degree == "off" or gpus.mem is None:
        return pair_layout(source, receiver, gpus, tokens, train=train, fixed=fixed)
    widest = widest and degree == "auto" and receiver.weight_gb * GB > WIDE_SHARE * gpus.mem
    if degree == "auto":
        if not widest:
            try:
                return pair_layout(source, receiver, Gpus(1, gpus.mem), tokens, train=train, fixed=fixed)
            except LayoutError:
                pass
    elif degree > gpus.count:
        log.warning("%s: tensor_parallel %d clamped to the pod's %d GPUs", receiver.name, degree, gpus.count)
        degree = 1 << (gpus.count.bit_length() - 1)
        if degree == 1:
            return pair_layout(source, receiver, gpus, tokens, train=train, fixed=fixed)
    if dims is None:
        if hf_config is None:
            from kvt.models.registry import hf_config as read_config

            hf_config = read_config
        dims = tp_dims(hf_config(receiver), receiver.weights)
    if source_dims is None and source is not None and hf_config is not None:
        cfg, src = hf_config, source
        source_dims = lambda: tp_dims(cfg(src), src.weights)   # noqa: E731
    try:
        return _tp_search(source, receiver, gpus, tokens, train=train, degree=degree, fixed=fixed, dims=dims,
                          source_dims=source_dims, widest=widest)
    except LayoutError:
        if degree != "auto":
            raise
    return pair_layout(source, receiver, gpus, tokens, train=train, fixed=fixed)


def _tp_search(source: ModelSpec | None, receiver: ModelSpec, gpus: Gpus, tokens: int, *, train: Work,
               degree: int | Literal["auto"], fixed: float, dims: TpDims,
               source_dims: TpDims | Callable[[], TpDims] | None, widest: bool = False) -> Layout:
    """The smallest (``widest``: largest) tensor-parallel degree (``"auto"``: powers of 2 up to the pod; else
    ``degree``) that splits and fits; ``"auto"`` tries the layer split's reserve first, then the leaner
    :data:`TP_RESERVE`; last (logged) the reserve itself, up to the whole GPU."""
    if degree == "auto":
        candidates = [2 ** i for i in range(1, gpus.count.bit_length())][::-1 if widest else 1]
    else:
        if dims.mode(degree) is None:
            raise LayoutError(f"{receiver.name}: tensor_parallel {degree} {dims.why(degree)}")
        if train and dims.mode(degree) == "experts":
            raise LayoutError(f"{receiver.name}: tensor_parallel {degree} does not split its {dims.n_q} heads (an "
                              "expert-only split serves inference only, not a training step)")
        candidates = [degree]
    ws = source.weight_gb * GB if source else 0.0
    wr = receiver.weight_gb * GB
    s = kv_bytes_per_token(source, tokens) if source else 0
    t = kv_bytes_per_token(receiver, tokens)
    s_all = kv_bytes_per_token(source) if source else 0
    t_all = kv_bytes_per_token(receiver)
    cap = (1 - TP_RESERVE) * gpus.mem   # type: ignore[operator]
    who = f"{source.name} -> {receiver.name}" if source else receiver.name
    src_dims: list[TpDims | None] = []

    def sdims() -> TpDims | None:
        if not src_dims:
            src_dims.append(source_dims() if callable(source_dims) else source_dims)
        return src_dims[0]

    tried = []
    limits = ((1 - RESERVE) * gpus.mem, cap, gpus.mem) if degree == "auto" else (cap, gpus.mem)   # type: ignore[operator]
    for limit in limits:
        for n in candidates:
            if dims.mode(n) is None:
                tried.append(f"TP {n}: {dims.why(n)}")
                continue
            if train and dims.mode(n) == "experts":       # attention whole: no stage-2 receiver (EXPERT_ONLY_TYPES)
                tried.append(f"TP {n}: the receiver's heads do not split (expert-only: inference only)")
                continue
            wr_n, t_n = dims.rank_bytes(wr, n), t * dims.kv_share(n)
            fixed_n = fixed * dims.kv_share(n)
            alone = wr_n + fixed_n + work_bytes(tokens, 0, t_n, train, 0, t_all * dims.kv_share(n))
            for sharded in (False, True) if limit <= cap else (True, False):   # into the reserve: the leaner first
                if sharded:                                 # the source's config is read only here
                    sd = sdims() if source is not None and source_dims is not None and alone <= limit else None
                    if sd is None or not sd.shards_as_source(n):
                        continue
                    ws_n, s_n = sd.rank_bytes(ws, n), s * sd.kv_share(n)
                else:
                    ws_n, s_n = ws, s
                s_full = s_all * (s_n / s if s else 1.0)              # the sharded source's every-position bytes
                work = work_bytes(tokens, s_n, t_n, train, s_full, t_all * dims.kv_share(n))
                per = ws_n + wr_n + fixed_n + work
                if limit == cap:
                    tried.append(f"TP {n}{' (source sharded)' if sharded else ''}: {per / GB:.1f} GB per GPU")
                if per <= limit and n <= gpus.count:
                    whole = [f"{who_} expert-only (attention whole per rank)" for who_, d in
                             (("source", sdims() if sharded else None), ("receiver", dims))
                             if d is not None and d.mode(n) == "experts"]
                    held = _held(source, ws_n, wr_n, fixed_n)
                    note = "; ".join([*whole, f"per GPU: {held}, working set {work / GB:.1f} GB at {tokens} tokens; "
                                      f"{min(limit, cap) / GB:.1f} GB usable"])
                    if limit > cap:
                        note += f", OVER the {TP_RESERVE:.1%} reserve"
                        log.warning("%s: tensor parallel %d uses the memory reserve (%s)", who, n, note)
                    ids = tuple(range(n))
                    return Layout(n, ids if source else (), ids, 1.0, note, tp=n, source_tp=sharded)
    raise LayoutError(f"{who}: no tensor-parallel degree fits {gpus} ({'; '.join(tried) or 'no candidate degree'}; "
                      f"{cap / GB:.1f} GB usable per GPU, {dims.n_q} query heads)")


def step_layout(source: ModelSpec | None, receiver: ModelSpec, tokens: int, *, train: Work,
                fixed: float = 0.0) -> Layout:
    """:func:`pair_layout` on this process's visible GPUs (``fixed`` = the map's bytes beside the source), in a
    runner-launched step (:data:`MEM_SCALE_ENV` set) spread over all of them: its allocation, which an OOM may have
    widened. Logged once per call. In a
    tensor-parallel rank process (``kvt.dist.tp`` joined, world > 1): the tensor-parallel layout of the group
    (``Layout.placement``: the receiver head-sharded, the source on this rank's device, or sharded too as the plan
    decided: :data:`SOURCE_TP_ENV` from the runner, else :func:`rank_source_tp`)."""
    from kvt.dist import tp

    if tp.active:
        ids = tuple(range(tp.world))
        planned = paths.tp_source_sharded()
        shard = source is not None and (planned if planned is not None else
                                        rank_source_tp(source, receiver, tokens, train=train, world=tp.world))
        lay = Layout(tp.world, ids if source else (), ids, 1.0, f"rank {tp.rank} of {tp.world}", tp=tp.world,
                     source_tp=shard)
        if tp.is_main:
            log.info("layout %s%s: %s", f"{source.name} -> " if source else "", receiver.name, lay)
        return lay
    lay = pair_layout(source, receiver, Gpus.detect(), tokens, train=train, fixed=fixed,
                      spread=paths.mem_scale() is not None)
    log.info("layout %s%s: %s", f"{source.name} -> " if source else "", receiver.name, lay)
    return lay


def rank_source_tp(source: ModelSpec, receiver: ModelSpec, tokens: int, *, train: Work, world: int,
                   gpus: Gpus | None = None,
                   hf_config: Callable[[ModelSpec], PretrainedConfig] | None = None) -> bool:
    """Whether a tensor-parallel step of ``world`` ranks shards its source too: the plan's rule (:func:`tp_layout` at
    degree ``world`` on ``gpus``, default this process's visible GPUs) recomputed in the rank process, so every rank
    decides alike without communication. When the rule finds no fit (the plan was made for another pod description),
    the source is sharded iff it splits over ``world``; without CUDA it stays replicated."""
    gpus = Gpus.detect() if gpus is None else gpus
    if gpus.mem is None or world == 1:
        return False
    if hf_config is None:
        from kvt.models.registry import hf_config as read

        hf_config = read
    dims = tp_dims(hf_config(receiver), receiver.weights)

    def sdims() -> TpDims:
        return tp_dims(hf_config(source), source.weights)

    try:
        lay = tp_layout(source, receiver, Gpus(max(world, gpus.count), gpus.mem), tokens, train=train, degree=world,
                        dims=dims, source_dims=sdims)
    except LayoutError:
        return sdims().shards_as_source(world)
    return lay.source_tp


# ------------------------------------------------------------------------------------------------- byte map
@dataclass(frozen=True)
class ModuleBytes:
    """Parameter bytes of a causal LM's placeable modules. ``layers_prefix`` = the decoder-layer ModuleList path
    (``model.layers``); ``first`` / ``last`` = the other top-level modules by placement side (name -> bytes)."""

    layers_prefix: str
    layers: tuple[float, ...]
    first: tuple[tuple[str, float], ...]
    last: tuple[tuple[str, float], ...]


_LAST = ("norm", "lm_head")   # module leaf names placed with the last decoder layer


def module_bytes(model: nn.Module, weights: Literal["bf16", "fp8_dequant", "fp8_native"]) -> ModuleBytes:
    """Per-module parameter bytes of ``model`` (typically a meta-device build; tied parameters counted once, on the
    first module that owns them). The decoder layers are the longest ``nn.ModuleList`` whose path ends in
    ``layers``; the other children of its parent and of the root are placed first (embedding, rotary, anything
    parameter-free) or last (``norm``, ``lm_head``). Unknown parameter-carrying modules raise."""
    from torch import nn

    lists = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.ModuleList) and n.split(".")[-1] == "layers"]
    if not lists:
        raise ValueError(f"{type(model).__name__}: no decoder-layer ModuleList named 'layers'")
    prefix, layers = max(lists, key=lambda nm: len(nm[1]))
    seen: set[int] = set()

    def nbytes(mod: nn.Module, per: float) -> float:
        total = 0.0
        for p in mod.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel() * per
        return total

    layer_per = 1.0 if weights == "fp8_native" else 2.0
    first: list[tuple[str, float]] = []
    last: list[tuple[str, float]] = []
    parent = prefix.rpartition(".")[0]
    scopes = [parent] if parent == "" else [parent, ""]
    sized: dict[str, float] = {}
    for scope in scopes:   # the layers' parent first: embeddings are found before a tied lm_head
        root = model.get_submodule(scope) if scope else model
        for name, child in root.named_children():
            path = f"{scope}.{name}" if scope else name
            if path == prefix or prefix.startswith(path + "."):
                continue
            sized[path] = nbytes(child, 2.0)
    layer_bytes = tuple(nbytes(layer, layer_per) for layer in layers)
    for path, b in sized.items():
        leaf = path.split(".")[-1]
        if leaf in _LAST:
            last.append((path, b))
        elif leaf.startswith(("embed", "per_layer")) or b == 0.0:   # per_layer_*: Gemma-4-E2B's per-layer inputs
            first.append((path, b))
        else:
            raise ValueError(f"{type(model).__name__}: no placement rule for top-level module {path!r} ({b:.0f} B)")
    return ModuleBytes(layers_prefix=prefix, layers=layer_bytes, first=tuple(first), last=tuple(last))


def balanced_map(sizes: Sequence[float], devices: Sequence[str], *, first_share: float = 1.0,
                 first_bytes: float = 0.0, last_bytes: float = 0.0, layers_prefix: str = "model.layers",
                 first_modules: Sequence[str] = ("model.embed_tokens", "model.rotary_emb"),
                 last_modules: Sequence[str] = ("model.norm", "lm_head")) -> dict[str, str]:
    """Module -> device: layer ``j`` (``sizes[j]`` bytes) goes to the first device whose cumulative budget (weights
    ``first_share`` for device 0 when there are several, else 1; total = first + layers + last bytes) is not
    exceeded by the layer's byte midpoint. ``first_modules`` go to devices[0], ``last_modules`` to devices[-1]."""
    if not devices:
        raise ValueError("no devices")
    if not 0 < first_share <= 1:
        raise ValueError(f"first_share must be in (0, 1], got {first_share}")
    n = len(devices)
    weights = [first_share if (i == 0 and n > 1) else 1.0 for i in range(n)]
    total = first_bytes + float(sum(sizes)) + last_bytes
    bounds, acc = [], 0.0
    for w in weights:
        acc += w / sum(weights)
        bounds.append(acc * total)
    dmap = {m: devices[0] for m in first_modules}
    at, dev = first_bytes, 0
    for j, b in enumerate(sizes):
        while dev < n - 1 and at + b / 2 > bounds[dev]:
            dev += 1
        dmap[f"{layers_prefix}.{j}"] = devices[dev]
        at += b
    dmap.update({m: devices[-1] for m in last_modules})
    return dmap


def meta_model(hf_config: PretrainedConfig, spec: ModelSpec) -> nn.Module:
    """``AutoModelForCausalLM.from_config`` of the TEXT config on the meta device (no memory, no weights), with
    ``spec.skip_modules`` absent by construction (multimodal configs build their text model only)."""
    import torch
    from transformers import AutoModelForCausalLM

    cfg = hf_config.get_text_config() if hasattr(hf_config, "get_text_config") else hf_config
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(cfg)


def device_map(spec: ModelSpec, placement: Placement, hf_config: PretrainedConfig) -> dict[str, str]:
    """The byte-balanced contiguous device map of ``spec`` over ``placement`` (every module explicit, also on one
    device), from a meta-device build of ``hf_config``."""
    mb = module_bytes(meta_model(hf_config, spec), spec.weights)
    return balanced_map(mb.layers, placement.devices, first_share=placement.first_share,
                        first_bytes=sum(b for _, b in mb.first), last_bytes=sum(b for _, b in mb.last),
                        layers_prefix=mb.layers_prefix, first_modules=[m for m, _ in mb.first],
                        last_modules=[m for m, _ in mb.last])


def module_device(dmap: dict[str, str], name: str) -> str:
    """Device of parameter / module ``name`` under ``dmap`` (longest matching module prefix; ``""`` matches all)."""
    best: tuple[str, str] | None = None
    for mod, dev in dmap.items():
        if (mod == "" or name == mod or name.startswith(mod + ".")) and (best is None or len(mod) > len(best[0])):
            best = (mod, dev)
    if best is None:
        raise KeyError(f"{name} is not covered by the device map")
    return best[1]


def layer_devices(dmap: dict[str, str], n_layers: int, layers_prefix: str = "model.layers") -> tuple[str, ...]:
    """Device of each decoder layer under ``dmap``."""
    return tuple(module_device(dmap, f"{layers_prefix}.{j}") for j in range(n_layers))


def sync_all(devices: Iterable[str] | None = None) -> None:
    """Synchronise the CUDA ``devices`` (None = every GPU this process uses) before ``torch.cuda.empty_cache()`` after
    freeing tensors that cross-device copies may still be reading: with expandable segments ``empty_cache`` unmaps
    freed memory, and an in-flight peer copy then faults ("illegal memory access", not reproducible under
    CUDA_LAUNCH_BLOCKING). Non-CUDA devices are skipped. None means every visible GPU in a one-process step, but ONLY
    this rank's device in a tensor-parallel rank process: every rank sees all the step's GPUs, and a synchronize on
    another ordinal opens a CUDA context there (about 0.5 GB on a GPU the other rank has filled: an OOM)."""
    import torch

    if not torch.cuda.is_available():
        return
    if devices is None:
        from kvt.dist import tp

        if tp.active:
            torch.cuda.synchronize(tp.device())
            return
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
        return
    for d in devices:
        dev = torch.device(d)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)


def host_copy(t: torch.Tensor, *, pin: bool, into: torch.Tensor | None = None) -> torch.Tensor:
    """A detached host copy of ``t``, written into ``into`` when given (else a new buffer, page-locked when ``pin``, so
    copies to and from the GPU run at DMA speed)."""
    import torch

    if into is None:
        into = torch.empty(t.shape, dtype=t.dtype, pin_memory=pin)
    return into.copy_(t.detach())


def on_device(t: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    """``t`` on ``device`` without a host wait: a host tensor bound for a GPU is page-locked, then copied
    non-blocking (a pageable ``non_blocking`` copy still syncs); anything else is a plain ``.to``."""
    import torch

    device = torch.device(device)
    if t.device.type == "cpu" and device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def mem_scale() -> float:
    """The runner's ``0.5 ** OOMs`` of this step (``kvt.paths.mem_scale``; 1 when unset)."""
    return paths.mem_scale() or 1.0


def free_bytes(device: str | torch.device) -> int:
    """Free bytes on ``device`` now: a CUDA device's free memory times :func:`mem_scale` (0 without CUDA); for
    ``"cpu"`` the host's ``MemAvailable``, capped by the cgroup's ``memory.max - memory.current``. Sizing only."""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            return 0
        free, _total = torch.cuda.mem_get_info(dev)
        return int(free * mem_scale())
    if dev.type != "cpu":
        raise ValueError(f"free_bytes: unsupported device type {dev.type!r}")
    host = _mem_available()
    limit = cgroup_free()
    return host if limit is None else min(host, limit)


def _mem_available() -> int:
    """``MemAvailable`` of ``/proc/meminfo`` (the ``SC_AVPHYS_PAGES`` page count where that file is missing)."""
    import os

    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return 0


CGROUP = "/sys/fs/cgroup"


def cgroup_free(root: str = CGROUP) -> int | None:
    """``memory.max - memory.current`` of this process's cgroup (v2), not counting reclaimable page cache
    (``inactive_file``); None when unlimited or unreadable."""
    try:
        with open(f"{root}/memory.max") as fh:
            limit = fh.read().strip()
        with open(f"{root}/memory.current") as fh:
            used = int(fh.read().strip())
    except (OSError, ValueError):
        return None
    if not limit.isdigit():
        return None
    try:
        with open(f"{root}/memory.stat") as fh:
            cache = next((int(v) for k, _, v in (ln.partition(" ") for ln in fh) if k == "inactive_file"), 0)
    except (OSError, ValueError):
        cache = 0
    return max(0, int(limit) - (used - cache))


def oom_kills(root: str = CGROUP) -> int | None:
    """The cgroup's ``oom_kill`` count (``memory.events``), None when unreadable."""
    try:
        with open(f"{root}/memory.events") as fh:
            for line in fh:
                name, _, value = line.partition(" ")
                if name == "oom_kill":
                    return int(value)
    except (OSError, ValueError):
        pass
    return None


def room(device: str | torch.device, free: int | None = None) -> int:
    """What a sizer may use on ``device``: free memory plus the caching allocator's unused reserve (CUDA), times
    :func:`mem_scale`, less :data:`HEADROOM` (``free`` overrides the probe, for tests). Local to this rank."""
    import torch

    dev = torch.device(device)
    if free is None:
        cached = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev) if dev.type == "cuda" else 0
        free = free_bytes(dev) + int(cached * mem_scale())
    return int((1 - HEADROOM) * free)


def is_oom(exc: BaseException) -> bool:
    """Whether ``exc`` is a GPU out-of-memory error (torch's, or a CUDA / cuBLAS allocation failure)."""
    return type(exc).__name__ == "OutOfMemoryError" or any(p in str(exc) for p in OOM_PATTERNS)
