"""Stage-2 loss terms (``LossConfig.terms`` -> the ``LOSS_TERMS`` registry) and the held-out selection KL. Pure tensor
math (no models).

Inputs are PACKED over supervised rows: ``student.logits`` / ``teacher.logits`` [N, V] (any float dtype; every KL is
computed on ``float()`` log-softmaxes, as the old ``distill.full_forward_kl``), ``student.example`` [N] = the batch row
of each supervised row (every row 0..n-1 has at least one). A term returns one value per example [n]; the loss of an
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
    return values.new_zeros(n).index_add(0, example.to(values.device), values)


def segment_mean(values: Tensor, example: Tensor, n: int) -> Tensor:
    """[n] mean of ``values`` [N] over the rows of each example."""
    counts = torch.bincount(example.to(values.device), minlength=n).to(values.dtype)
    return segment_sum(values, example, n) / counts


def n_examples_of(student: StudentOut) -> int:
    return int(student.example.max()) + 1


def _topk_rows(teacher: TeacherOut, student: StudentOut) -> Tensor:
    if teacher.topk_values is None or teacher.topk_indices is None:
        raise ValueError("TeacherOut has neither exact logits nor a top-K support")
    return topk_kl_rows(teacher.topk_indices, teacher.topk_values, student.logits)


def selection_kl_per_example(student: StudentOut, teacher: TeacherOut) -> Tensor:
    """[n] the held-out selection KL: exact forward KL, or the top-K forward KL for a top-K teacher."""
    if teacher.logits is None:
        rows = _topk_rows(teacher, student)
    else:
        rows = forward_kl_rows(teacher.logits.to(student.logits.device), student.logits)
    return segment_mean(rows, student.example, n_examples_of(student))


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
    return segment_mean(rows, student.example, n_examples_of(student))


def _rel_mse(s: Tensor, t: Tensor, example: Tensor, n: int) -> Tensor:
    s, t = s.float(), t.float().to(s.device)
    return segment_sum(((s - t) ** 2).sum(-1), example, n) / (segment_sum((t ** 2).sum(-1), example, n) + REL_MSE_EPS)


def _attn_kl(s: Tensor, t: Tensor, example: Tensor, n: int) -> Tensor:
    t = t.float().to(s.device).clamp_min(PROB_FLOOR)
    s = s.float().clamp_min(PROB_FLOOR)
    return segment_mean((t * (t.log() - s.log())).sum(-1).mean(-1), example, n)   # sum over keys, mean over heads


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
def compute_loss(cfg: LossConfig, student: StudentOut, teacher: TeacherOut) -> tuple[Tensor, dict[str, float]]:
    """([n] per-example loss = sum of weight x term, {term: batch mean of its unweighted value})."""
    values = {k: LOSS_TERMS[k].fn(term, student, teacher) for k, term in cfg.terms.items()}
    total = sum(cfg.terms[k].weight * v for k, v in values.items())
    return total, {k: float(v.detach().mean()) for k, v in values.items()}  # type: ignore[return-value]


def reduce_weights(reduce: str, examples: Sequence[Example]) -> list[float]:
    """Per-example weights of one step, summing to 1: ``example_mean`` = equal; ``token_mean`` = by supervised rows
    (a mean over every supervised row of the step for row-mean terms)."""
    w = [1.0 if reduce == "example_mean" else float(sum(e.mask)) for e in examples]
    total = sum(w)
    return [x / total for x in w]
