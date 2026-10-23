"""Stage-2 loss terms (``LossConfig.terms`` -> the ``LOSS_TERMS`` registry) and the held-out selection KL. Pure tensor
math (no models).

Inputs are PACKED over supervised rows: ``student.logits`` / ``teacher.logits`` [N, V] (any float dtype; every KL is
computed on ``float()`` log-softmaxes, as the old ``distill.full_forward_kl``), ``student.example`` [N] = the example
of each supervised row (every example 0..n-1 has at least one), kept on the host (page-locked on CUDA) so the example
count and the segment sums never wait on the device. A term returns one value per example [n]; the loss of an
example = sum over ``LossConfig.terms`` of weight x value, and :func:`reduce_weights` turns ``LossConfig.reduce`` into
the per-example weights of a step.

Terms (a new kind = one ``@register_term`` function + its schema arm; an absent term is off):

* ``kl``: mean over the example's rows of the forward ``KL(teacher || student)`` = ``sum p_t (log p_t - log p_s)``
  (``divergence = "forward"``) or the reverse ``KL(student || teacher)``. With ``teacher_topk`` the teacher is its
  renormalised top-K support (``topk_values`` / ``topk_indices`` [N, K]) and the row value is the BIASED old
  ``topk_forward_kl``: ``sum_K q (log(q + 1e-9) - log p_s[idx])`` (forward only).
* per-layer terms (``trace`` set on both sides, packed per layer: ``attn_out`` / ``hidden`` [N, d], ``attn_probs``
  [N, H, K] over the example's real keys in sequence order, zero beyond), on every ``layer_every``-th traced layer plus
  the last: ``attn_out`` / ``hidden`` = ``sum ||s - t||^2 / (sum ||t||^2 + 1e-6)`` over the example's rows;
  ``attn_map`` = the mean over (rows, heads) of ``sum_k t (log t - log s)``, both clamped at 1e-12; each averaged over
  its layers (old ``distill.PerLayerCapture.loss``).

Checkpoint selection always uses the forward KL (exact, or top-K for a top-K teacher, as the old held-out check),
whatever the divergence: :func:`selection_kl_per_example` (``GlobalsConfig.stage2.heldout_metric = "forward_kl"``).

Copy-weighted KL (``KLTerm.copy_weight`` > 0): ``student.copy`` [N] marks the copy rows (:func:`copy_rows`, built on
the host from token ids by ``PairObjective``, no forward); the ``kl`` term and the selection KL become the weighted
mean over the example's rows with weight ``1 + copy_weight`` on copy rows (:func:`weighted_mean`). ``copy_weight = 0``
takes the old :func:`segment_mean` path (bitwise).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from kvt.config.schema import KLTerm, LossConfig, LossTermConfig
from kvt.models.base import Capability
from kvt.train.base import StudentOut, TeacherOut

if TYPE_CHECKING:
    from kvt.data.base import Example

TOPK_EPS = 1e-9
REL_MSE_EPS = 1e-6
PROB_FLOOR = 1e-12


# ------------------------------------------------------------------------------------------------- row values
def forward_kl_rows(teacher_logits: Tensor, student_logits: Tensor) -> Tensor:
    """[N] exact forward KL(teacher || student) per row (fp32)."""
    tp = torch.log_softmax(teacher_logits.float(), dim=-1)
    sp = torch.log_softmax(student_logits.float(), dim=-1)
    return (tp.exp() * (tp - sp)).sum(-1)


def reverse_kl_rows(teacher_logits: Tensor, student_logits: Tensor) -> Tensor:
    """[N] exact reverse KL(student || teacher) per row (fp32)."""
    return forward_kl_rows(student_logits, teacher_logits)


def topk_kl_rows(topk_indices: Tensor, topk_values: Tensor, student_logits: Tensor) -> Tensor:
    """[N] biased top-K forward KL per row (teacher renormalised over its top K)."""
    logp = torch.log_softmax(student_logits.float(), dim=-1)
    s = torch.gather(logp, -1, topk_indices.to(logp.device).long())
    q = topk_values.to(logp.device, torch.float32)
    return (q * (torch.log(q + TOPK_EPS) - s)).sum(-1)


def segment_sum(values: Tensor, example: Tensor, n: int) -> Tensor:
    return values.new_zeros(n).index_add(0, example.to(values.device, non_blocking=True), values)


def segment_mean(values: Tensor, example: Tensor, n: int) -> Tensor:
    """[n] mean of ``values`` [N] over the rows of each example."""
    return segment_sum(values, example, n) / segment_sum(torch.ones_like(values), example, n)


def weighted_mean(values: Tensor, example: Tensor, n: int, copy: Tensor, copy_weight: float) -> Tensor:
    """[n] per-example weighted mean of ``values`` [N], weight ``1 + copy_weight`` on rows where ``copy`` [N] is true
    and 1 elsewhere."""
    w = 1.0 + copy_weight * copy.to(values.device, torch.float32, non_blocking=True)
    return segment_sum(values * w, example, n) / segment_sum(w, example, n)


def row_mean(values: Tensor, student: StudentOut, copy_weight: float) -> Tensor:
    """[n] per-example row mean: :func:`segment_mean` (``copy_weight = 0``: the old path) or the copy-weighted
    :func:`weighted_mean`."""
    n = n_examples_of(student)
    if copy_weight == 0:
        return segment_mean(values, student.example, n)
    if student.copy is None:
        raise ValueError("copy_weight > 0 needs StudentOut.copy (PairObjective(copy_ngram=...))")
    return weighted_mean(values, student.example, n, student.copy, copy_weight)


def copy_rows(prefix: Sequence[int], cont: Sequence[int], ngram: int) -> list[bool]:
    """One flag per continuation row: row j (the distribution after ``cont[j]``) predicts ``cont[j + 1]``; it is a
    copy row when the ``ngram`` tokens ``seq[p + j + 2 - ngram .. p + j + 1]`` of ``seq = prefix + cont`` (the
    predicted token and its ``ngram - 1`` predecessors, which may start inside the prefix; ``p = len(prefix)``) occur
    contiguously somewhere in ``prefix``. The last row predicts past the continuation: never a copy row; a row whose
    n-gram would start before the sequence is not one either."""
    p, seq = len(prefix), (*prefix, *cont)
    grams = {tuple(prefix[i:i + ngram]) for i in range(p - ngram + 1)}
    out = []
    for j in range(len(cont)):
        end = p + j + 2                          # exclusive end: the predicted token is seq[p + j + 1]
        out.append(end <= len(seq) and end - ngram >= 0 and tuple(seq[end - ngram:end]) in grams)
    return out


def n_examples_of(student: StudentOut) -> int:
    return int(student.example.max()) + 1


def _topk_rows(teacher: TeacherOut, student: StudentOut) -> Tensor:
    if teacher.topk_values is None or teacher.topk_indices is None:
        raise ValueError("TeacherOut has neither exact logits nor a top-K support")
    return topk_kl_rows(teacher.topk_indices, teacher.topk_values, student.logits)


def selection_kl_per_example(student: StudentOut, teacher: TeacherOut, copy_weight: float = 0.0) -> Tensor:
    """[n] the held-out selection KL: exact forward KL, or the top-K forward KL for a top-K teacher; the row mean is
    copy-weighted with the KL term's ``copy_weight`` (:func:`row_mean`; 0 = the old unweighted mean)."""
    if teacher.logits is None:
        rows = _topk_rows(teacher, student)
    else:
        rows = forward_kl_rows(teacher.logits.to(student.logits.device), student.logits)
    return row_mean(rows, student, copy_weight)


# ------------------------------------------------------------------------------------------------- the registry
@dataclass(frozen=True)
class LossTerm:
    """A loss term: ``fn(term_cfg, student, teacher) -> [n]``; ``trace`` = the ``PerLayerTrace`` field it reads on
    both sides (None: final logits only); ``requires`` = the receiver capability that trace needs."""

    fn: Callable[[LossTermConfig, StudentOut, TeacherOut], Tensor]
    trace: str | None = None
    requires: Capability = Capability.NONE


LOSS_TERMS: dict[str, LossTerm] = {}


def register_term(kind: str, *, trace: str | None = None,
                  requires: Capability = Capability.NONE) -> Callable[[Callable], Callable]:
    def deco(fn: Callable) -> Callable:
        if kind in LOSS_TERMS:
            raise ValueError(f"loss term {kind!r} registered twice")
        LOSS_TERMS[kind] = LossTerm(fn, trace, requires)
        return fn
    return deco


def kl_copy(cfg: LossConfig) -> tuple[float, int]:
    """(copy_weight, copy_ngram) of ``cfg``'s ``kl`` term ((0.0, 2) without one: off)."""
    kl = cfg.terms.get("kl")
    return (0.0, 2) if kl is None else (kl.copy_weight, kl.copy_ngram)  # type: ignore[union-attr]


def teacher_topk(cfg: LossConfig) -> int | None:
    """The top-K teacher setting of ``cfg`` (the ``kl`` term's; None = exact)."""
    kl = cfg.terms.get("kl")
    return None if kl is None else kl.teacher_topk  # type: ignore[union-attr]


def traced(cfg: LossConfig) -> frozenset[str]:
    """The ``PerLayerTrace`` fields the terms of ``cfg`` read (empty: no per-layer capture)."""
    return frozenset(t for k in cfg.terms if (t := LOSS_TERMS[k].trace) is not None)


@register_term("kl")
def kl_term(cfg: KLTerm, student: StudentOut, teacher: TeacherOut) -> Tensor:
    if teacher.logits is None:
        if cfg.divergence != "forward":
            raise NotImplementedError("a top-K teacher supports the forward KL only")
        rows = _topk_rows(teacher, student)
    else:
        t = teacher.logits.to(student.logits.device)
        rows = (forward_kl_rows if cfg.divergence == "forward" else reverse_kl_rows)(t, student.logits)
    return row_mean(rows, student, cfg.copy_weight)


def _rel_mse(s: Tensor, t: Tensor, example: Tensor, n: int) -> Tensor:
    s, t = s.float(), t.float().to(s.device)
    return segment_sum(((s - t) ** 2).sum(-1), example, n) / (segment_sum((t ** 2).sum(-1), example, n) + REL_MSE_EPS)


ATTN_KL_ROWS = 128      # rows per checkpointed chunk of the attention KL (memory only: each row its own reduction)


def _attn_kl_rows(s: Tensor, t: Tensor) -> Tensor:
    """[R] per row of ``s`` / ``t`` [R, H, K]: ``sum_k t (log t - log s)`` (both clamped), mean over heads (fp32)."""
    t = t.float().to(s.device).clamp_min(PROB_FLOOR)
    s = s.float().clamp_min(PROB_FLOOR)
    return (t * (t.log() - s.log())).sum(-1).mean(-1)   # sum over keys, mean over heads


def _attn_kl(s: Tensor, t: Tensor, example: Tensor, n: int) -> Tensor:
    """Per example the row mean of :func:`_attn_kl_rows`. With a gradient, ``ATTN_KL_ROWS`` rows at a time under
    non-reentrant checkpointing: backward re-runs a chunk's fp32 terms instead of keeping them (at 1024 rows x 32
    heads x 9216 keys one fp32 copy is 1.2 GB, and the plain graph keeps about three per traced layer); the same
    values per row."""
    if not (torch.is_grad_enabled() and s.requires_grad) or s.shape[0] <= ATTN_KL_ROWS:
        return segment_mean(_attn_kl_rows(s, t), example, n)
    from torch.utils.checkpoint import checkpoint

    rows = [checkpoint(_attn_kl_rows, s[a:a + ATTN_KL_ROWS], t[a:a + ATTN_KL_ROWS], use_reentrant=False)
            for a in range(0, s.shape[0], ATTN_KL_ROWS)]
    return segment_mean(torch.cat(rows), example, n)


def _per_layer(field: str, dist: Callable[[Tensor, Tensor, Tensor, int], Tensor]) -> Callable[..., Tensor]:
    def term(cfg: LossTermConfig, student: StudentOut, teacher: TeacherOut) -> Tensor:
        if student.trace is None or teacher.trace is None:
            raise ValueError(f"loss term {cfg.kind!r} needs a trace on both the student and the teacher")
        s_map, t_map = getattr(student.trace, field), getattr(teacher.trace, field)
        if not s_map or sorted(s_map) != sorted(t_map):
            raise ValueError(f"{field}: student layers {sorted(s_map)} != teacher layers {sorted(t_map)}")
        keys = sorted(s_map)          # every traced layer; the last one is every term's last
        layers = [i for i in keys if (i + 1) % cfg.layer_every == 0 or i == keys[-1]]  # type: ignore[union-attr]
        n = n_examples_of(student)
        return torch.stack([dist(s_map[i], t_map[i], student.example, n) for i in layers]).mean(0)
    return term


register_term("attn_out", trace="attn_out", requires=Capability.ATTENTION_PROBS)(_per_layer("attn_out", _rel_mse))
register_term("hidden", trace="hidden", requires=Capability.ATTENTION_PROBS)(_per_layer("hidden", _rel_mse))
register_term("attn_map", trace="attn_probs", requires=Capability.ATTENTION_PROBS)(_per_layer("attn_probs", _attn_kl))


# ------------------------------------------------------------------------------------------------- the loss
def compute_loss(cfg: LossConfig, student: StudentOut, teacher: TeacherOut) -> Tensor:
    """[n] per-example loss = sum over the terms of weight x term value."""
    return sum(t.weight * LOSS_TERMS[k].fn(t, student, teacher) for k, t in cfg.terms.items())  # type: ignore[return-value]


def reduce_weights(reduce: str, examples: Sequence[Example]) -> list[float]:
    """Per-example weights of one step, summing to 1: ``example_mean`` = equal; ``token_mean`` = by supervised rows
    (a mean over every supervised row of the step for row-mean terms)."""
    w = [1.0 if reduce == "example_mean" else float(sum(e.mask)) for e in examples]
    total = sum(w)
    return [x / total for x in w]
