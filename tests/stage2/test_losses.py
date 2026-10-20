"""Loss terms: every term finite and zero at identity, per-example values, old formulas, the reduce weights."""

from __future__ import annotations

import pytest
import torch

from kvt.data.base import Example
from kvt.models.base import PerLayerTrace
from kvt.train.base import StudentOut, TeacherOut
from kvt.train.loss_terms import (
    LOSS_TERMS,
    compute_loss,
    forward_kl_rows,
    reduce_weights,
    segment_mean,
    selection_kl_per_example,
    topk_kl_rows,
)
from tests.stage2.conftest import loss_cfg, with_rows

N, V, H, K, D = 7, 13, 2, 5, 4
EXAMPLE = torch.tensor([0, 0, 0, 1, 1, 2, 2])


def _probs(g: torch.Generator) -> torch.Tensor:
    return torch.softmax(torch.randn(N, H, K, generator=g), -1)


def _trace(g: torch.Generator) -> PerLayerTrace:
    return PerLayerTrace(attn_out={1: torch.randn(N, D, generator=g), 2: torch.randn(N, D, generator=g)},
                         attn_probs={1: _probs(g), 2: _probs(g)},
                         hidden={1: torch.randn(N, D, generator=g), 2: torch.randn(N, D, generator=g)})


def _pair(same: bool, *, topk: int | None = None):  # noqa: ANN202
    g = torch.Generator().manual_seed(0)
    s_logits = torch.randn(N, V, generator=g)
    t_logits = s_logits.clone() if same else torch.randn(N, V, generator=g)
    s_tr = _trace(g)
    t_tr = s_tr if same else _trace(g)
    student = StudentOut(logits=s_logits, example=EXAMPLE, trace=s_tr)
    if topk is None:
        teacher = TeacherOut(logits=t_logits, topk_values=None, topk_indices=None, trace=t_tr)
    else:
        p = torch.softmax(t_logits, -1)
        v, i = torch.topk(p, topk, -1)
        teacher = TeacherOut(logits=None, topk_values=v / v.sum(-1, keepdim=True), topk_indices=i, trace=t_tr)
    return student, teacher


TERMS = [dict(), dict(divergence="reverse"), dict(attn_out=0.5), dict(hidden=0.25), dict(attn_map=0.3, layer_every=2),
         dict(attn_out=0.5, hidden=0.25, attn_map=0.3)]


@pytest.mark.parametrize("kw", TERMS)
def test_terms_finite_and_zero_at_identity(kw: dict) -> None:
    cfg = loss_cfg(**kw)
    loss, terms = compute_loss(cfg, *_pair(same=True))
    assert loss.shape == (3,) and set(terms) == set(cfg.terms)
    assert torch.isfinite(loss).all() and float(loss.abs().max()) < 1e-6, terms
    loss2, _ = compute_loss(cfg, *_pair(same=False))
    assert torch.isfinite(loss2).all() and float(loss2.mean()) > 1e-3
    assert all(abs(v) < 1e-6 for v in terms.values())


def test_topk_zero_at_identity_on_support() -> None:
    # a teacher whose whole mass is on its top K equals the student there -> only the eps offset remains
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(N, V, generator=g)
    logits[:, 3:] = -1e4
    s = StudentOut(logits=logits, example=EXAMPLE, trace=None)
    p = torch.softmax(logits, -1)
    v, i = torch.topk(p, 3, -1)
    t = TeacherOut(logits=None, topk_values=v / v.sum(-1, keepdim=True), topk_indices=i, trace=None)
    loss, _ = compute_loss(loss_cfg(teacher_topk=3), s, t)
    assert float(loss.abs().max()) < 1e-6
    assert torch.allclose(selection_kl_per_example(s, t), torch.zeros(3), atol=1e-6)
    with pytest.raises(NotImplementedError):
        compute_loss(loss_cfg(teacher_topk=3, divergence="reverse"), s, t)


def test_per_example_mean_matches_old_formulas() -> None:
    s, t = _pair(same=False)
    tp, sp = torch.log_softmax(t.logits, -1), torch.log_softmax(s.logits, -1)
    rows = (tp.exp() * (tp - sp)).sum(-1)
    want = torch.stack([rows[EXAMPLE == e].mean() for e in range(3)])
    got = segment_mean(forward_kl_rows(t.logits, s.logits), EXAMPLE, 3)
    assert torch.allclose(got, want, atol=1e-6)
    loss, terms = compute_loss(loss_cfg(), s, t)
    assert torch.allclose(loss, want, atol=1e-6)
    # per-layer: old PerLayerCapture.loss per example, then mean over examples
    cfg = loss_cfg(attn_out=0.5, hidden=0.25, attn_map=0.3)
    loss_pl, _ = compute_loss(cfg, s, t)

    def rel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return ((a - b) ** 2).sum() / ((b ** 2).sum() + 1e-6)

    per_ex = []
    for e in range(3):
        m = EXAMPLE == e
        ao = sum(rel(s.trace.attn_out[i][m], t.trace.attn_out[i][m]) for i in (1, 2)) / 2
        hs = sum(rel(s.trace.hidden[i][m], t.trace.hidden[i][m]) for i in (1, 2)) / 2
        am = 0.0
        for i in (1, 2):
            tt = t.trace.attn_probs[i][m].permute(1, 0, 2).clamp_min(1e-12)
            ss = s.trace.attn_probs[i][m].permute(1, 0, 2).clamp_min(1e-12)
            am = am + (tt * (tt.log() - ss.log())).sum(-1).mean()
        per_ex.append(want[e] + 0.5 * ao + 0.25 * hs + 0.3 * am / 2)
    assert torch.allclose(loss_pl, torch.stack(per_ex), atol=1e-5)


def test_topk_row_formula() -> None:
    g = torch.Generator().manual_seed(2)
    sl, tl = torch.randn(4, V, generator=g), torch.randn(4, V, generator=g)
    p = torch.softmax(tl, -1)
    v, i = torch.topk(p, 4, -1)
    q = v / v.sum(-1, keepdim=True)
    logp = torch.log_softmax(sl, -1)
    want = (q * (torch.log(q + 1e-9) - torch.gather(logp, -1, i))).sum(-1)
    assert torch.allclose(topk_kl_rows(i, q, sl), want)


def test_registry_and_reduce_weights() -> None:
    assert set(LOSS_TERMS) == {"kl", "attn_out", "attn_map", "hidden"}
    assert LOSS_TERMS["kl"].trace is None and LOSS_TERMS["attn_map"].trace == "attn_probs"
    a = Example(id="a", prefix=(1,), cont=(1, 2, 3, 4), thinking=None, group="a")
    b = with_rows(Example(id="b", prefix=(1,), cont=(1, 2, 3, 4), thinking=None, group="b"), 3)
    assert reduce_weights("example_mean", [a, b]) == [0.5, 0.5]
    assert reduce_weights("token_mean", [a, b]) == [0.8, 0.2]
