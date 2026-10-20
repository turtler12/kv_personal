"""``compute_loss(LossConfig, StudentOut, TeacherOut)``: the stage-2 training loss, plus the per-example forward KL
used for held-out checkpoint selection. Pure tensor math (no models).

Inputs are PACKED over supervised rows: ``student.logits`` / ``teacher.logits`` [N, V] (any float dtype; every KL is
computed on ``float()`` log-softmaxes, as the old ``distill.full_forward_kl``), ``student.example`` [N] = the batch row
of each supervised row (every row 0..n-1 has at least one). Per example a term is the MEAN over its supervised rows
and the batch loss the MEAN over examples (old recipe: a short turn weighs as much as a capped one).

Terms (weights from ``LossConfig``):

* ``kl``: forward ``KL(teacher || student)`` per row = ``sum p_t (log p_t - log p_s)`` (``divergence = "forward"``),
  or reverse ``KL(student || teacher)`` (``"reverse"``, training only). With ``teacher_topk`` the teacher is its
  renormalised top-K support (``topk_values`` / ``topk_indices`` [N, K]) and the row value is the BIASED old
  ``topk_forward_kl``: ``sum_K q (log(q + 1e-9) - log p_s[idx])``.
* per-layer terms (``trace`` set on both sides, packed per layer: ``attn_out`` / ``hidden`` [N, d], ``attn_probs``
  [N, H, K] over the example's real keys in sequence order, zero beyond): ``attn_out`` / ``hidden`` = per example
  ``sum ||s - t||^2 / (sum ||t||^2 + 1e-6)``; ``attn_map`` = per example the mean over (rows, heads) of
  ``sum_k t (log t - log s)`` with both clamped at 1e-12; each averaged over the traced layers (old
  ``distill.PerLayerCapture.loss``).

Checkpoint selection always uses the forward KL (exact, or top-K when the teacher is top-K: the old held-out check
scored the same top-K teacher), whatever ``divergence`` is: :func:`selection_kl_per_example`.
"""

from __future__ import annotations

import torch
from torch import Tensor

from kvt.config.schema import LossConfig
from kvt.train.base import StudentOut, TeacherOut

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
    tp = torch.log_softmax(teacher_logits.float(), dim=-1)
    sp = torch.log_softmax(student_logits.float(), dim=-1)
    return (sp.exp() * (sp - tp)).sum(-1)


def topk_kl_rows(topk_indices: Tensor, topk_values: Tensor, student_logits: Tensor) -> Tensor:
    """[N] biased top-K forward KL per row (teacher renormalised over its top K)."""
    logp = torch.log_softmax(student_logits.float(), dim=-1)
    s = torch.gather(logp, -1, topk_indices.to(logp.device).long())
    q = topk_values.to(logp.device, torch.float32)
    return (q * (torch.log(q + TOPK_EPS) - s)).sum(-1)


def segment_mean(values: Tensor, example: Tensor, n_examples: int) -> Tensor:
    """[n_examples] mean of ``values`` [N] over the rows of each example."""
    example = example.to(values.device)
    sums = values.new_zeros(n_examples).index_add(0, example, values)
    counts = torch.bincount(example, minlength=n_examples).to(values.dtype)
    return sums / counts


def segment_sum(values: Tensor, example: Tensor, n_examples: int) -> Tensor:
    return values.new_zeros(n_examples).index_add(0, example.to(values.device), values)


def forward_kl_per_example(student_logits: Tensor, teacher_logits: Tensor, example: Tensor, n_examples: int) -> Tensor:
    """[n_examples] mean forward KL over each example's supervised positions (held-out selection metric)."""
    rows = forward_kl_rows(teacher_logits.to(student_logits.device), student_logits)
    return segment_mean(rows, example, n_examples)


def n_examples_of(student: StudentOut) -> int:
    return int(student.example.max()) + 1


def selection_kl_per_example(student: StudentOut, teacher: TeacherOut) -> Tensor:
    """[n] the held-out selection KL: exact forward KL, or the top-K forward KL for a top-K teacher."""
    n = n_examples_of(student)
    if teacher.logits is not None:
        return forward_kl_per_example(student.logits, teacher.logits, student.example, n)
    _need_topk(teacher)
    rows = topk_kl_rows(teacher.topk_indices, teacher.topk_values, student.logits)
    return segment_mean(rows, student.example, n)


def _need_topk(teacher: TeacherOut) -> None:
    if teacher.topk_values is None or teacher.topk_indices is None:
        raise ValueError("TeacherOut has neither exact logits nor a top-K support")


# ------------------------------------------------------------------------------------------------- per-layer
def _rel_mse(s: Tensor, t: Tensor, example: Tensor, n: int) -> Tensor:
    s, t = s.float(), t.float().to(s.device)
    num = segment_sum(((s - t) ** 2).sum(-1), example, n)
    den = segment_sum((t ** 2).sum(-1), example, n)
    return num / (den + REL_MSE_EPS)


def _attn_kl(s: Tensor, t: Tensor, example: Tensor, n: int) -> Tensor:
    t = t.float().to(s.device).clamp_min(PROB_FLOOR)
    s = s.float().clamp_min(PROB_FLOOR)
    per_row = (t * (t.log() - s.log())).sum(-1).mean(-1)          # [N]: sum over keys, mean over heads
    return segment_mean(per_row, example, n)


def per_layer_terms(cfg: LossConfig, student: StudentOut, teacher: TeacherOut) -> dict[str, Tensor]:
    """Per-example weighted per-layer terms {name: [n]} (only the terms whose weight is > 0)."""
    if student.trace is None or teacher.trace is None:
        raise ValueError("per-layer loss terms need a trace on both the student and the teacher")
    n, ex = n_examples_of(student), student.example
    st, tt = student.trace, teacher.trace
    out: dict[str, Tensor] = {}
    for name, weight, s_map, t_map, fn in (("attn_out", cfg.attn_out, st.attn_out, tt.attn_out, _rel_mse),
                                           ("hidden", cfg.hidden, st.hidden, tt.hidden, _rel_mse),
                                           ("attn_map", cfg.attn_map, st.attn_probs, tt.attn_probs, _attn_kl)):
        if weight <= 0:
            continue
        layers = sorted(s_map)
        if not layers or sorted(t_map) != layers:
            raise ValueError(f"{name}: student layers {sorted(s_map)} != teacher layers {sorted(t_map)}")
        out[name] = weight * torch.stack([fn(s_map[i], t_map[i], ex, n) for i in layers]).mean(0)
    return out


# ------------------------------------------------------------------------------------------------- the loss
def kl_per_example(cfg: LossConfig, student: StudentOut, teacher: TeacherOut) -> Tensor:
    """[n] the training-divergence KL per example (forward / reverse exact, or top-K forward)."""
    n = n_examples_of(student)
    if teacher.logits is None:
        _need_topk(teacher)
        if cfg.divergence != "forward":
            raise NotImplementedError("a top-K teacher supports the forward KL only")
        rows = topk_kl_rows(teacher.topk_indices, teacher.topk_values, student.logits)
    else:
        t = teacher.logits.to(student.logits.device)
        rows = forward_kl_rows(t, student.logits) if cfg.divergence == "forward" else reverse_kl_rows(t, student.logits)
    return segment_mean(rows, student.example, n)


def compute_loss(cfg: LossConfig, student: StudentOut, teacher: TeacherOut) -> tuple[Tensor, dict[str, float]]:
    """(scalar loss = mean over examples of ``kl * KL_e + per-layer terms_e``, {term: batch mean value})."""
    kl = kl_per_example(cfg, student, teacher)
    total = cfg.kl * kl if cfg.kl > 0 else torch.zeros_like(kl)
    terms = {"kl": kl.detach()}
    if cfg.per_layer:
        for name, val in per_layer_terms(cfg, student, teacher).items():
            total = total + val
            terms[name] = val.detach()
    loss = total.mean()
    out = {k: float(v.mean()) for k, v in terms.items()}
    out["loss"] = float(loss.detach())
    return loss, out
