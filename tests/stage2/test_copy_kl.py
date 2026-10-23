"""Copy-weighted KL (KLTerm.copy_weight / copy_ngram): the copy-row rule on toy token ids, the weighted per-example
mean, copy_weight = 0 bitwise the old loss and held-out KL, and the PairObjective path (training + selection)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from kvt.config.keys import plain
from kvt.config.schema import ConfigError, KLTerm, LossConfig
from kvt.data.base import Example
from kvt.maps.trainable import TrainableMap
from kvt.train.base import StudentOut, TeacherOut
from kvt.train.batching import PairObjective, Stage2Speed
from kvt.train.loss_terms import (
    compute_loss,
    copy_rows,
    forward_kl_rows,
    kl_copy,
    segment_mean,
    selection_kl_per_example,
    weighted_mean,
)
from kvt.train.teacher import TeacherCache
from tests.stage2.conftest import distill_cfg, loss_cfg, toy_examples, toy_map, toy_pair, with_rows

SPEED = Stage2Speed(recompute=False, src_cache_bytes=0)


def _copy_cfg(weight: float, ngram: int = 2) -> LossConfig:
    return LossConfig(terms={"kl": KLTerm(weight=1.0, divergence="forward", teacher_topk=None, copy_weight=weight,
                                          copy_ngram=ngram)}, reduce="example_mean")


# ------------------------------------------------------------------------------------------------- the rule
def test_copy_rows_definition() -> None:
    prefix, cont = (5, 6, 7, 8, 6, 7), (9, 6, 7, 8, 1, 7)
    # row j predicts cont[j + 1]; 2-gram = (cont[j], cont[j + 1]); prefix bigrams {56, 67, 78, 86}; last row never
    assert copy_rows(prefix, cont, 2) == [False, True, True, False, False, False]
    # 1-gram: the predicted token itself occurs in the prefix
    assert copy_rows(prefix, cont, 1) == [True, True, True, False, True, False]
    # 3-gram: (cont[j-1], cont[j], cont[j+1]); row 0's starts in the prefix: (7, 9, 6)
    assert copy_rows(prefix, cont, 3) == [False, False, True, False, False, False]
    # an n-gram straddling the prefix / continuation boundary counts: (2, 3, 1) is a prefix trigram
    assert copy_rows((1, 2, 3, 1, 2), (3, 1), 3) == [True, False]
    # an n-gram that would start before the sequence is not a copy
    assert copy_rows((4,), (4, 4), 4) == [False, False]


def test_weighted_mean_is_per_example() -> None:
    v = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    ex = torch.tensor([0, 0, 0, 1, 1])
    copy = torch.tensor([False, True, False, True, True])
    got = weighted_mean(v, ex, 2, copy, 20.0)
    assert torch.allclose(got, torch.tensor([(1 + 21 * 2 + 3) / 23, (21 * 4 + 21 * 5) / 42]), atol=0, rtol=1e-7)


def test_knob_spelling_and_keys() -> None:
    old = KLTerm(weight=1.0, divergence="forward", teacher_topk=None)
    assert plain(old) == plain(KLTerm(weight=1.0, divergence="forward", teacher_topk=None, copy_weight=0.0,
                                      copy_ngram=2))                       # defaults: key-neutral
    assert "copy_weight" in plain(replace(old, copy_weight=20.0))
    assert kl_copy(_copy_cfg(20.0, 3)) == (20.0, 3) and kl_copy(loss_cfg()) == (0.0, 2)
    with pytest.raises(ConfigError):
        KLTerm(weight=1.0, divergence="forward", teacher_topk=None, copy_weight=-1.0)


# ------------------------------------------------------------------------------------------------- loss values
def _pair(copy: torch.Tensor | None):  # noqa: ANN202
    g = torch.Generator().manual_seed(0)
    s, t = torch.randn(7, 13, generator=g), torch.randn(7, 13, generator=g)
    ex = torch.tensor([0, 0, 0, 1, 1, 2, 2])
    return StudentOut(logits=s, example=ex, trace=None, copy=copy), TeacherOut(logits=t, topk_values=None,
                                                                              topk_indices=None, trace=None)


def test_copy_weight_zero_is_the_old_loss_bitwise() -> None:
    copy = torch.tensor([True, False, True, False, False, True, True])
    for c in (None, copy):
        student, teacher = _pair(c)
        old = segment_mean(forward_kl_rows(teacher.logits, student.logits), student.example, 3)
        assert torch.equal(compute_loss(loss_cfg(), student, teacher), old)
        assert torch.equal(compute_loss(_copy_cfg(0.0), student, teacher), old)
        assert torch.equal(selection_kl_per_example(student, teacher), old)
        assert torch.equal(selection_kl_per_example(student, teacher, 0.0), old)


def test_copy_weighted_loss_and_selection() -> None:
    copy = torch.tensor([True, False, True, False, False, True, True])
    student, teacher = _pair(copy)
    rows = forward_kl_rows(teacher.logits, student.logits)
    w = 1 + 20 * copy.double()
    want = torch.stack([(rows.double()[student.example == i] * w[student.example == i]).sum() / w[student.example == i].sum()
                        for i in range(3)]).float()
    assert torch.allclose(compute_loss(_copy_cfg(20.0), student, teacher), want, rtol=1e-6, atol=0)
    assert torch.allclose(selection_kl_per_example(student, teacher, 20.0), want, rtol=1e-6, atol=0)
    with pytest.raises(ValueError, match="copy"):
        compute_loss(_copy_cfg(20.0), _pair(None)[0], teacher)


# ------------------------------------------------------------------------------------------------- the objective
def _obj(**copy: object):  # noqa: ANN202
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    torch.manual_seed(0)
    tm = TrainableMap(base, distill_cfg().adapter, [s.name for s in tgt.cache.slots if s.trainable])
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=None, speed=SPEED,
                        device="cpu", memo_train=True, **copy)  # type: ignore[arg-type]
    return tm, obj


def _examples() -> list[Example]:
    """Toy examples whose continuations copy prefix bigrams (so every example has copy rows), some masked."""
    out = []
    for i, e in enumerate(toy_examples(4, seed=5, cont=(6, 9))):
        cont = (*e.prefix[1:4], *e.cont[3:])
        e = replace(e, cont=cont)
        out.append(with_rows(e, 1) if i % 2 else e)
    return out


def test_objective_copy_weight_zero_bitwise() -> None:
    ex = _examples()
    tm, plain_obj = _obj()
    _, zero = _obj(copy_weight=0.0, copy_ngram=3)
    cfg_old, cfg_zero = loss_cfg(), _copy_cfg(0.0, 3)
    for e in ex:                                             # the fakes cannot pack: one example per forward
        assert torch.equal(plain_obj.losses([e], tm, cfg_old), zero.losses([e], tm, cfg_zero))
    assert plain_obj.heldout_kls(ex, tm) == zero.heldout_kls(ex, tm)


def test_objective_copy_weighted_matches_rows() -> None:
    ex = _examples()
    tm, obj = _obj(copy_weight=20.0, copy_ngram=2)
    cfg = _copy_cfg(20.0, 2)
    got, want, n_copy, n_rows = [], [], 0, 0
    with torch.no_grad():
        for e in ex:                                         # the fakes cannot pack: one example per forward
            got.append(float(obj.losses([e], tm, cfg)[0]))
            student, _ = obj.student([e], tm, map_dtype=None, heldout=False)
            teacher = obj._teacher_pack([e], [obj.teacher_hidden(e, heldout=False)])
            assert student.copy is not None
            flags = [f for f, m in zip(copy_rows(e.prefix, e.cont, 2), e.mask, strict=True) if m]
            assert student.copy.tolist() == flags
            n_copy, n_rows = n_copy + sum(flags), n_rows + len(flags)
            rows = forward_kl_rows(teacher.logits, student.logits).double()
            w = 1 + 20 * student.copy.double()
            want.append(float((rows * w).sum() / w.sum()))
    assert 0 < n_copy < n_rows
    assert got == pytest.approx(want, rel=1e-5)
    assert obj.heldout_kls(ex, tm) == pytest.approx(want, rel=1e-5)          # the selection KL: same weights
    unweighted = _obj()[1].heldout_kls(ex, tm)
    assert unweighted != pytest.approx(want, rel=1e-3)
