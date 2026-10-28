"""Device placement: how many GPUs a step needs and where its models sit (:func:`pair_layout` layer split,
:func:`tp_layout` tensor parallel), a model's byte-balanced device map (:func:`device_map`), and the one free-memory
probe every "auto" sizer uses (:func:`free_bytes` / :func:`room`, scaled by :func:`kvt.paths.mem_scale` after OOMs).
A step needs ``W_source + fixed + W_receiver + work`` bytes. No torch import until :meth:`Gpus.detect`.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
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
HEADROOM = 0.1
"""Share of the available memory no runtime sizer uses (fragmentation, kernel workspaces)."""
OOM_PATTERNS = ("CUDA out of memory", "OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED", "cudaErrorMemoryAllocation")


# ---- layouts
class LayoutError(ValueError):
    """The models of a step do not fit the pod's GPUs."""


@dataclass(frozen=True)
class Gpus:
    """``count`` GPUs of ``mem`` bytes each (the smallest); ``mem`` None = no CUDA (CPU run, one slot per step)."""

    count: int
    mem: int | None

    def __str__(self) -> str:
        if self.mem is None:
            return f"{self.count} slots, no CUDA (CPU run: every local step takes 1 slot)"
        return f"{self.count} x {self.mem / GB:.1f} GB"

    @classmethod
    def parse(cls, text: str) -> Gpus:
        """``"<count>x<GB per GPU>"``, e.g. ``"2x288"``: plan for another pod."""
        m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*(?:GB)?\s*", text, re.IGNORECASE)
        if m is None:
            raise ValueError(f"GPU description {text!r}: expected <count>x<GB per GPU>, e.g. 2x288")
        return cls(count=int(m[1]), mem=int(float(m[2]) * GB))

    @classmethod
    def detect(cls, count: int | Literal["auto"] = "auto") -> Gpus:
        """``count`` GPUs (``"auto"``: every visible CUDA device) with the smallest visible total memory; an explicit
        count may exceed the visible devices (plan-only hosts). Without CUDA: ``count`` slots and no memory.
        """
        import torch

        have = torch.cuda.device_count() if torch.cuda.is_available() else 0
        n = have if count == "auto" else count
        if have == 0:
            return cls(count=n, mem=None)
        return cls(count=n, mem=min(torch.cuda.get_device_properties(i).total_memory for i in range(have)))


@dataclass(frozen=True)
class Layout:
    """Where one step's models sit, in device ids relative to its ``gpus`` contiguous devices; ``note`` is printed
    by ``--plan``. ``tp`` > 1: one rank process per GPU, receiver head-sharded, source replicated (or ``source_tp`` sharded).
    """

    gpus: int
    source: tuple[int, ...]
    receiver: tuple[int, ...]
    first_share: float
    note: str
    tp: int = 1
    source_tp: bool = False
    alts: tuple[Layout, ...] = ()
    """Narrower fitting layouts (TP 1 and TP degrees) a moldable fit may launch with instead, smallest first."""
    two_phase: bool = False
    """The step holds one model at a time (:func:`two_phase_layout`); ``source`` = the source's own devices."""

    def placement(self, role: Literal["source", "receiver"], device_type: str = "cuda") -> Placement:
        """The ``Placement`` of ``role`` (layer split, or this rank's TP placement inside a rank process)."""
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
        if self.two_phase:
            par = f" tensor parallel {self.tp}" if self.tp > 1 else ""
            return f"{self.gpus} GPU{'s' * (self.gpus > 1)}: TWO-PHASE{par} ({self.note})"
        if self.tp > 1:
            src = f"source {'sharded' if self.source_tp else 'replicated'}, " if self.source else ""
            return f"{self.gpus} GPUs: tensor parallel {self.tp}, {src}receiver head-sharded ({self.note})"
        src = f"source {list(self.source)}, " if self.source else ""
        return (f"{self.gpus} GPU{'s' * (self.gpus > 1)}: {src}receiver {list(self.receiver)}, first_share "
                f"{self.first_share:g} ({self.note})")


def kv_bytes_per_token(spec: ModelSpec, tokens: int | None = None) -> int:
    """bf16 KV cache bytes per token over every layer (GQA, hybrid, Gemma-4 or MLA). ``tokens`` given:
    sliding-window layers count only ``window / tokens`` of a position each.
    """
    g = spec.geometry
    if "global_kv_heads" in g:     # Gemma-4: the KV-owning sliding layers + full layers
        full = g["kv_layers"] - g["sliding_layers"]
        share = min(1.0, g["sliding_window"] / tokens) if tokens else 1.0
        per = 2 * (g["sliding_layers"] * g["kv_heads"] * g["head_dim"] * share
                   + full * g["global_kv_heads"] * g["global_head_dim"])
        return int(2 * per)
    elif "csa_layers" in g:        # DeepSeek-V4: per-token slots as kvt holds them (blocks per token, windowed tails)
        win = (lambda w: min(1.0, w / tokens)) if tokens else (lambda w: 1.0)
        hd, ix, csa, hca = g["head_dim"], g["index"], g["csa_layers"], g["hca_layers"]
        per = int(hd * g["layers"] * win(g["window"]) + (hd + ix) * csa + hd * hca
                  + 4 * (hd + ix) * csa * win(2 * g["csa_rate"]) + 2 * hd * hca * win(g["hca_rate"]))
    elif "kv_heads" in g:
        per = g.get("attention_layers", g["layers"]) * 2 * g["kv_heads"] * g["head_dim"]
    else:
        per = g["layers"] * (g["latent"] + g["rope_k"]) + g.get("index_layers", 0) * g.get("index", 0)
    return 2 * per


def model_window(model: ModelSpec, rules: GlobalsConfig) -> int:
    """The longest eval sequence of ``model``: ``context_max``, capped by ``runner.eval_window`` when set."""
    cap = rules.runner.eval_window
    return model.context_max if cap is None else min(model.context_max, cap)


def stage_tokens(rules: GlobalsConfig, method: MethodConfig | None = None) -> int:
    """The longest sequence a TRAINING-side step handles: ``evals.context_cap``, or the stage-1 doc length when longer."""
    return max(rules.evals.context_cap, method.stage1.docs.context_len if method is not None else 0)


def answers_tokens(rules: GlobalsConfig, data: SelfStudyData) -> int:
    """The sequence an answers step generates at: prompts + answer cap or stage-2 ``context_len``, never below :func:`stage_tokens`."""
    return max(stage_tokens(rules), data.prompt_cap + data.answers_cap, data.context_len)


Work = bool | Literal["capture"]
"""A step's working-set kind (:func:`work_bytes`): True = a training step (stage 2 / controls), False = inference
(evals, answers; the fit's held-out pass), ``"capture"`` = the stage-1 capture (stats)."""


def work_bytes(tokens: int, s: float, t: float, train: Work, s_all: float | None = None,
               t_all: float | None = None) -> float:
    """Working set of a step at ``tokens`` (``s`` / ``t`` = source / receiver KV bytes per token on one rank):
    training ``tokens*(s+max(s,3t))``, inference ``tokens*(s+2t)``, capture ``tokens*(s_all+t_all)`` (fp64 moment sums excluded).
    """
    if train == "capture":
        return tokens * ((s if s_all is None else s_all) + (t if t_all is None else t_all))
    return tokens * (s + (max(s, 3 * t) if train else 2 * t))


def step_need(rules: GlobalsConfig, method: MethodConfig, source: ModelSpec, receiver: ModelSpec, *,
              step: Literal["stats", "fit"], stats: bool = True) -> tuple[int, Work]:
    """(tokens, work kind) the ``stats`` or ``fit`` step of ``method`` is sized for: stats = the stage-1 capture;
    fit = the largest of stage 2, the held-out pass and (captures methods) the capture. Excludes fp64 moment sums
    (right with ``moments_device = "cpu"``; the plan warns otherwise).
    """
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
    """Estimated float64 bytes of a stage-1 capture's moment sums, ``2 x 8 x (S^2 + S T)``; sizing text only."""
    s, t = kv_bytes_per_token(source) // 4, kv_bytes_per_token(receiver) // 4
    return 2 * 8 * (s * s + s * t)


def _largest(needs: Sequence[tuple[int, Work]], source: ModelSpec, receiver: ModelSpec) -> tuple[int, Work]:
    if not needs:
        return 0, False
    s = kv_bytes_per_token(source)
    t = kv_bytes_per_token(receiver)
    return max(needs, key=lambda n: work_bytes(n[0], s, t, n[1]))


def perf_need(rules: GlobalsConfig, method: MethodConfig, source: ModelSpec, receiver: ModelSpec) -> tuple[int, Work]:
    """``kvt perf``'s size: the larger of the stats and fit needs."""
    return _largest([step_need(rules, method, source, receiver, step=s) for s in ("stats", "fit")], source, receiver)


def map_gpu_bytes(pair: PairConfig, arm: object) -> float:
    """GPU bytes of a mapped arm's map at its ``map_dtype``; 0 for other arms or before the map exists."""
    if getattr(arm, "kind", None) != "mapped" or arm.map_run_key is None:   # type: ignore[attr-defined]
        return 0.0
    try:
        size = paths.hot(paths.map_file_rel(pair.name, arm.map_run_key)).stat().st_size   # type: ignore[attr-defined]
    except (OSError, paths.RootNotSet):
        return 0.0
    return size * (2 if arm.map_dtype == "bf16" else 4) / 4   # type: ignore[attr-defined]


def pair_layout(source: ModelSpec | None, receiver: ModelSpec, gpus: Gpus, tokens: int, *, train: Work,
                fixed: float = 0.0, spread: bool = False, held: bool = True) -> Layout:
    """Layer-split layout of ``source`` (None: ``receiver`` alone) + ``fixed`` bytes (the map) + ``receiver`` at
    ``tokens``; ``spread`` = over all of ``gpus``; ``held`` False = the source's slots without its weights. Raises
    :class:`LayoutError` when the pod has too few GPUs.
    """
    if gpus.mem is None:
        return Layout(1, (0,) if source else (), (0,), 1.0, "CPU run")
    ws = (source.weight_gb * GB if source and held else 0.0) + fixed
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
    """How one model splits over ``n`` TP ranks (:func:`tp_dims`): ``heads`` groups, ``widths`` and ``experts`` that ``n``
    must divide, ``replicated_bytes`` held whole per rank, ``kv_heads`` the KV cache split (None: MLA). :meth:`mode` is
    ``"heads"``, ``"experts"`` (attention replicated, :data:`EXPERT_ONLY_TYPES`) or None (:meth:`why`).
    """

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
        """How ``n`` ranks split the model; ``"heads"`` at ``n`` = 1."""
        if n == 1 or (self._bad_heads(n) is None and self._bad_rest(n) is None):
            return "heads"
        return "experts" if self.expert_only and self.experts and self._bad_rest(n) is None else None

    def why(self, n: int) -> str:
        """Why ``n`` ranks cannot split the model (empty when they can)."""
        if self.mode(n) is not None:
            return ""
        return f"does not split {self._bad_rest(n) or self._bad_heads(n)}"

    def rank_bytes(self, weight: float, n: int) -> float:
        """Bytes one of ``n`` ranks holds of a model of ``weight`` bytes."""
        mode = self.mode(n)
        if n == 1 or mode is None:
            return weight
        whole = self.replicated_bytes + (self.attention_bytes if mode == "experts" else 0.0)
        return whole + (weight - whole) / n

    def shards_as_source(self, n: int) -> bool:
        """Whether a SOURCE may be sharded over ``n`` ranks: it splits and its slots are whole on every rank (MLA only)."""
        return self.mode(n) is not None and self.kv_heads is None

    def kv_share(self, n: int) -> float:
        """Share of the model's KV bytes per token one of ``n`` ranks holds."""
        if n == 1 or self.kv_heads is None or self.mode(n) != "heads":
            return 1.0
        return max(1, self.kv_heads // n) / self.kv_heads


def tp_dims(hf_config: PretrainedConfig, weights: str = "bf16") -> TpDims:
    """The :class:`TpDims` of a model config (no torch; bytes counted as :func:`module_bytes` does)."""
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
    if mt == "deepseek_v4":                   # one K=V head + compressors replicated; q / o-groups / indexer split
        q_lora, hd, groups = val("q_lora_rank"), val("head_dim"), val("o_groups")
        ih, idim, o_rank = val("index_n_heads"), val("index_head_dim"), val("o_lora_rank")
        whole = hidden * (q_lora + hd) + 2 * hidden * 4 * (hd + idim) + val("hc_mult") ** 2 * hidden * 8
        sharded = q_lora * n_q * hd + n_q * hd * o_rank + q_lora * ih * idim + hidden * ih
        return TpDims(n_q=n_q, replicated_bytes=table + layers * whole * per + router,
                      attention_bytes=layers * sharded * per,
                      heads=(("attention", n_q, n_q), ("indexer", ih, ih)),
                      widths=(*widths, ("output groups", groups)), experts=experts, kv_heads=None)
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
    """Gemma-4 dims: query heads split once, KV heads per layer type (evenly or replicated), MLP width splits;
    ``kv_heads`` = the smaller KV head count (a conservative ``kv_share``).
    """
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
              source_dims: TpDims | Callable[[], TpDims] | None = None, widest: bool = False, held: bool = True,
              strict: bool = False) -> Layout:
    """The layout a step is planned and launched with for ``degree``: ``"off"`` = layer split; ``"auto"`` = layer split
    if it fits one GPU, else the smallest fitting power-of-2 TP degree; an int = that degree (error if it cannot split or fit).
    ``widest`` (an "auto" fit): the widest fitting degree, every narrower fitting one (TP 1 included) as ``alts``.
    ``held`` False: the source's slots without its weights; ``strict``: never into the :data:`TP_RESERVE`.
    """
    if degree == "off" or gpus.mem is None:
        return pair_layout(source, receiver, gpus, tokens, train=train, fixed=fixed, held=held)
    widest = widest and degree == "auto"
    one: Layout | None = None
    if degree == "auto":
        try:
            one = pair_layout(source, receiver, Gpus(1, gpus.mem), tokens, train=train, fixed=fixed, held=held)
        except LayoutError:
            pass
        if one is not None and (not widest or gpus.count == 1):
            return one
    elif degree > gpus.count:
        log.warning("%s: tensor_parallel %d clamped to the pod's %d GPUs", receiver.name, degree, gpus.count)
        degree = 1 << (gpus.count.bit_length() - 1)
        if degree == 1:
            return pair_layout(source, receiver, gpus, tokens, train=train, fixed=fixed, held=held)
    if dims is None:
        if hf_config is None:
            from kvt.models.registry import hf_config as read_config

            hf_config = read_config
        try:
            dims = tp_dims(hf_config(receiver), receiver.weights)
        except (OSError, ValueError):
            if one is None:
                raise
            return one
    if source_dims is None and source is not None and hf_config is not None:
        cfg, src = hf_config, source
        source_dims = lambda: tp_dims(cfg(src), src.weights)   # noqa: E731
    try:
        lay = _tp_search(source, receiver, gpus, tokens, train=train, degree=degree, fixed=fixed, dims=dims,
                         source_dims=source_dims, widest=widest, held=held, strict=strict)
    except LayoutError:
        if degree != "auto":
            raise
        return one or pair_layout(source, receiver, gpus, tokens, train=train, fixed=fixed, held=held)
    return replace(lay, alts=(one, *lay.alts)) if one is not None else lay


def _tp_search(source: ModelSpec | None, receiver: ModelSpec, gpus: Gpus, tokens: int, *, train: Work,
               degree: int | Literal["auto"], fixed: float, dims: TpDims,
               source_dims: TpDims | Callable[[], TpDims] | None, widest: bool = False, held: bool = True,
               strict: bool = False) -> Layout:
    """The smallest (``widest``: largest, narrower fits as ``alts``) TP degree that splits and fits, trying the leaner :data:`TP_RESERVE` after the default."""
    if degree == "auto":
        candidates = [2 ** i for i in range(1, gpus.count.bit_length())][::-1 if widest else 1]
    else:
        if dims.mode(degree) is None:
            raise LayoutError(f"{receiver.name}: tensor_parallel {degree} {dims.why(degree)}")
        if train and dims.mode(degree) == "experts":
            raise LayoutError(f"{receiver.name}: tensor_parallel {degree} does not split its {dims.n_q} heads (an "
                              "expert-only split serves inference only, not a training step)")
        candidates = [degree]
    ws = source.weight_gb * GB if source and held else 0.0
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
    if strict:
        limits = limits[:-1]
    for limit in limits:
        fits: list[Layout] = []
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
                if sharded and not held:
                    continue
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
                    lay = Layout(n, ids if source else (), ids, 1.0, note, tp=n, source_tp=sharded)
                    if not widest:
                        return lay
                    fits.append(lay)
                    break
        if fits:
            return replace(fits[0], alts=tuple(reversed(fits[1:])))
    raise LayoutError(f"{who}: no tensor-parallel degree fits {gpus} ({'; '.join(tried) or 'no candidate degree'}; "
                      f"{cap / GB:.1f} GB usable per GPU, {dims.n_q} query heads)")


TwoPhase = bool | Literal["auto"]


def pair_step_layout(source: ModelSpec, receiver: ModelSpec, gpus: Gpus, tokens: int, *, train: Work,
                     two_phase: TwoPhase = False, **kw: Any) -> Layout:
    """A stats / fit step's layout: both models together; two-phase when ``two_phase`` is true, or "auto" and they fit
    only apart (else the joint layout, into the reserve when that fits). ``kw`` as :func:`tp_layout`."""
    if two_phase is True:
        return two_phase_layout(source, receiver, gpus, tokens, train=train, **kw)
    if two_phase is False:
        return tp_layout(source, receiver, gpus, tokens, train=train, **kw)
    try:
        return tp_layout(source, receiver, gpus, tokens, train=train, strict=True, **kw)
    except LayoutError:
        try:
            return two_phase_layout(source, receiver, gpus, tokens, train=train, **kw)
        except LayoutError:
            return tp_layout(source, receiver, gpus, tokens, train=train, **kw)


def two_phase_layout(source: ModelSpec, receiver: ModelSpec, gpus: Gpus, tokens: int, *, train: Work,
                     degree: Degree = "auto", fixed: float = 0.0,
                     hf_config: Callable[[ModelSpec], PretrainedConfig] | None = None, dims: TpDims | None = None,
                     source_dims: TpDims | Callable[[], TpDims] | None = None, widest: bool = False) -> Layout:
    """The receiver alone (beside the source's slots, read from scratch), then the source alone on the same GPUs at the
    same TP degree; :class:`LayoutError` when either does not fit within the reserve."""
    beside = None if train == "capture" else source        # a capture's receiver phase holds no source slots
    recv = tp_layout(beside, receiver, gpus, tokens, train=train, degree=degree, fixed=fixed, hf_config=hf_config,
                     dims=dims, source_dims=source_dims, widest=widest, held=False, strict=True)
    if gpus.mem is None:
        return replace(recv, two_phase=True, note=f"{recv.note}, two-phase")
    if source_dims is None and hf_config is not None:
        cfg = hf_config
        source_dims = lambda: tp_dims(cfg(source), source.weights)   # noqa: E731
    kind: Work = "capture" if train == "capture" else False      # the source phase: a capture or no-grad prefills
    out = []
    for lay in (*recv.alts, replace(recv, alts=())):
        got = _source_alone(source, gpus, tokens, kind, lay, source_dims)
        if got is not None:
            out.append(got)
    if not out:
        raise LayoutError(f"{source.name} -> {receiver.name}: two-phase: the receiver fits alone ({recv}) but the "
                          f"source does not fit alone beside it on {gpus}")
    return replace(out[-1], alts=tuple(out[:-1]))


def _source_alone(source: ModelSpec, gpus: Gpus, tokens: int, kind: Work, recv: Layout,
                  source_dims: TpDims | Callable[[], TpDims] | None) -> Layout | None:
    """``recv`` (the receiver phase) as a two-phase layout when the source fits alone on it (None: it does not)."""
    assert gpus.mem is not None
    cap = (1 - TP_RESERVE) * gpus.mem
    ws, s, s_all = source.weight_gb * GB, kv_bytes_per_token(source, tokens), kv_bytes_per_token(source)
    if recv.tp > 1:
        n = recv.tp
        sd = source_dims() if callable(source_dims) else source_dims
        for sharded in (False, True):
            if sharded and (sd is None or not sd.shards_as_source(n)):
                continue
            share = sd.kv_share(n) if sharded and sd is not None else 1.0
            w = sd.rank_bytes(ws, n) if sharded and sd is not None else ws
            work = work_bytes(tokens, s * share, 0, kind, s_all * share, 0)
            if w + work <= cap:
                note = (f"receiver phase: {recv.note}; source phase: {'sharded' if sharded else 'replicated'} "
                        f"{w / GB:.1f} GB + working set {work / GB:.1f} GB per GPU")
                return replace(recv, source=recv.receiver, source_tp=sharded, two_phase=True, note=note, alts=())
        return None
    try:
        alone = pair_layout(None, source, gpus, tokens, train=kind)
    except LayoutError:
        return None
    n = max(recv.gpus, alone.gpus)
    note = f"receiver phase: {recv.note}; source phase on GPUs {list(alone.receiver)}: {alone.note}"
    return replace(recv, gpus=n, source=alone.receiver, two_phase=True, note=note, alts=())


def step_layout(source: ModelSpec | None, receiver: ModelSpec, tokens: int, *, train: Work,
                fixed: float = 0.0) -> Layout:
    """:func:`pair_layout` on this process's visible GPUs (spread over all of them in a runner-launched step); in a
    TP rank process, the group's TP layout with the plan's source sharding.
    """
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
    """Whether a TP step of ``world`` ranks shards its source too, recomputed per rank from the plan's rule (no
    communication); with no fit, sharded iff it splits; without CUDA, replicated.
    """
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


# ---- byte map
@dataclass(frozen=True)
class ModuleBytes:
    """Parameter bytes of a causal LM's placeable modules: decoder layers plus ``first`` / ``last`` modules."""

    layers_prefix: str
    layers: tuple[float, ...]
    first: tuple[tuple[str, float], ...]
    last: tuple[tuple[str, float], ...]


FP4_BYTES = 0.5 + 1 / 32
"""Bytes per routed-expert parameter of an ``expert_dtype = "fp4"`` checkpoint: packed e2m1 + a ue8m0 scale per 32."""
_LAST = ("norm", "lm_head", "hc_head")   # module leaf names placed with the last decoder layer (hc_head: mHC)


def module_bytes(model: nn.Module, weights: Literal["bf16", "fp8_dequant", "fp8_native"]) -> ModuleBytes:
    """Per-module parameter bytes of ``model`` (tied parameters counted once; FP4 routed experts at
    :data:`FP4_BYTES`). Decoder layers = the longest ``nn.ModuleList`` ending in ``layers``; unknown
    parameter-carrying modules raise.
    """
    from torch import nn

    lists = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.ModuleList) and n.split(".")[-1] == "layers"]
    if not lists:
        raise ValueError(f"{type(model).__name__}: no decoder-layer ModuleList named 'layers'")
    prefix, layers = max(lists, key=lambda nm: len(nm[1]))
    seen: set[int] = set()
    fp4 = weights == "fp8_native" and getattr(getattr(model, "config", None), "expert_dtype", None) == "fp4"

    def nbytes(mod: nn.Module, per: float) -> float:
        total = 0.0
        for name, p in mod.named_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel() * (FP4_BYTES if fp4 and ".experts." in f".{name}" else per)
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
    """Module -> device: layer ``j`` goes to the first device whose cumulative byte budget its midpoint does not
    exceed (device 0 weighted by ``first_share``); first / last modules on the first / last device.
    """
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
    """Meta-device ``from_config`` of the TEXT config (no weights), without ``spec.skip_modules``."""
    import torch
    from transformers import AutoModelForCausalLM

    cfg = hf_config.get_text_config() if hasattr(hf_config, "get_text_config") else hf_config
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(cfg)


def device_map(spec: ModelSpec, placement: Placement, hf_config: PretrainedConfig) -> dict[str, str]:
    """The byte-balanced contiguous device map of ``spec`` over ``placement`` (every module explicit); a tied
    ``lm_head`` sits with the embeddings it shares."""
    mb = module_bytes(meta_model(hf_config, spec), spec.weights)
    dmap = balanced_map(mb.layers, placement.devices, first_share=placement.first_share,
                        first_bytes=sum(b for _, b in mb.first), last_bytes=sum(b for _, b in mb.last),
                        layers_prefix=mb.layers_prefix, first_modules=[m for m, _ in mb.first],
                        last_modules=[m for m, _ in mb.last])
    text = hf_config.get_text_config() if hasattr(hf_config, "get_text_config") else hf_config
    embed = [m for m, _ in mb.first if m.split(".")[-1].startswith("embed")]
    if getattr(text, "tie_word_embeddings", False) and "lm_head" in dmap and embed:
        dmap["lm_head"] = dmap[embed[0]]
    return dmap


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
    """Synchronise CUDA ``devices`` before ``empty_cache()`` so in-flight peer copies don't fault on unmapped memory.
    None = every visible GPU, but ONLY this rank's device in a TP rank (syncing another ordinal opens a context there).
    """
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
    """A detached host copy of ``t`` (into ``into`` when given, else a new buffer, page-locked when ``pin``)."""
    import torch

    if into is None:
        into = torch.empty(t.shape, dtype=t.dtype, pin_memory=pin)
    return into.copy_(t.detach())


def on_device(t: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    """``t`` on ``device`` without a host wait (host tensors are page-locked, then copied non-blocking)."""
    import torch

    device = torch.device(device)
    if t.device.type == "cpu" and device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def free_bytes(device: str | torch.device) -> int:
    """Free bytes on ``device`` now: CUDA free memory times :func:`kvt.paths.mem_scale` (0 without CUDA); ``"cpu"``: host available, cgroup-capped."""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            return 0
        free, _total = torch.cuda.mem_get_info(dev)
        free = max(0, free - int(paths.free_reserve_gb() * GB))   # a vLLM server's headroom beside this step
        return int(free * (paths.mem_scale() or 1.0))
    if dev.type != "cpu":
        raise ValueError(f"free_bytes: unsupported device type {dev.type!r}")
    host = _mem_available()
    limit = cgroup_free()
    return host if limit is None else min(host, limit)


def _mem_available() -> int:
    """``MemAvailable`` of ``/proc/meminfo`` (fallback: ``SC_AVPHYS_PAGES``)."""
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
    """``memory.max - memory.current`` of this cgroup (v2), excluding reclaimable page cache; None when unlimited or unreadable."""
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
    """What a sizer may use on ``device``: free memory plus the allocator's unused reserve, times :func:`kvt.paths.mem_scale`,
    less :data:`HEADROOM` (``free`` overrides the probe). Local to this rank.
    """
    import torch

    dev = torch.device(device)
    if free is None:
        cached = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev) if dev.type == "cuda" else 0
        free = free_bytes(dev) + int(cached * (paths.mem_scale() or 1.0))
    return int((1 - HEADROOM) * free)


def is_oom(exc: BaseException) -> bool:
    """Whether ``exc`` is a GPU out-of-memory error (torch's, or a CUDA / cuBLAS allocation failure)."""
    return type(exc).__name__ == "OutOfMemoryError" or any(p in str(exc) for p in OOM_PATTERNS)
