"""kl_distill.train end to end on toy pairs: selection, resume == uninterrupted, student rollouts, traces path."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.config.schema import SpeedConfig
from kvt.methods import kl_distill
from kvt.methods.base import stage2_plugin
from kvt.methods.kl_distill import KLDistill
from kvt.train.loop import TrainingPaused
from tests.stage2.conftest import ScriptedStop, distill_cfg, make_ctx, toy_examples, toy_map, toy_pair, with_rows


def _data():  # noqa: ANN202
    return toy_examples(6, seed=11), toy_examples(3, seed=12, tag="h")


def _tensors(m):  # noqa: ANN001, ANN202
    return [t for layer in m.layers for t in layer.tensors().values()]


def test_registered() -> None:
    assert stage2_plugin("kl_distill") is KLDistill


@pytest.mark.parametrize("family", ["gqa", "mla_dsa"])
def test_trains_and_selects(family: str, tmp_path: Path) -> None:
    src, tgt = toy_pair(family)
    base = toy_map(src, tgt)
    train, held = _data()
    ctx = make_ctx(src, tgt, train, held, root=tmp_path)
    cfg = distill_cfg(steps=6, rule="early_stop", patience=3, lr=5e-2)
    out, rec = KLDistill().train(cfg, base, ctx)
    curve = dict(rec["curve"])
    assert sorted(curve) == [0, 2, 4, 6] and rec["best_kl"] == min(curve.values())
    assert rec["best_step"] > 0 and curve[rec["best_step"]] < curve[0]      # training lowers the held-out KL
    assert out.digest() != base.digest() and out.target_slots() == base.target_slots()
    if family == "mla_dsa":                                                 # index slot frozen
        for m in out.layers:
            if m.target_slot == "index":
                assert torch.equal(m.W, base.layer(m.target_layer, "index").W)


def test_base_returned_when_step0_wins(tmp_path: Path) -> None:
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    train, held = _data()
    cfg = distill_cfg(steps=4, rule="early_stop", patience=1, lr=50.0)      # absurd lr: every step is worse
    out, rec = KLDistill().train(cfg, base, make_ctx(src, tgt, train, held, root=tmp_path))
    assert rec["best_step"] == 0 and rec["stopped_at"] == 2 and not rec["improved"]
    for a, b in zip(_tensors(out), _tensors(base), strict=True):
        assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("batch", [1, 4])
def test_resume_equals_uninterrupted(batch: int, tmp_path: Path) -> None:
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    train, held = _data()
    cfg = distill_cfg(steps=7, rule="fixed_best", lr=3e-2)
    speed = SpeedConfig(train_batch=batch, heldout_batch=batch, heldout_src_cache_gb=0.0, recompute=False)
    ref, ref_rec = KLDistill().train(cfg, base, make_ctx(src, tgt, train, held, root=tmp_path / "a", speed=speed))
    with pytest.raises(TrainingPaused):
        KLDistill().train(cfg, base, make_ctx(src, tgt, train, held, root=tmp_path / "b", speed=speed,
                                              stop=ScriptedStop(at=3)))
    got, rec = KLDistill().train(cfg, base, make_ctx(src, tgt, train, held, root=tmp_path / "b", speed=speed))
    assert [s for s, _ in rec["curve"]] == [s for s, _ in ref_rec["curve"]] and rec["best_step"] == ref_rec["best_step"]
    assert [k for _, k in rec["curve"]] == pytest.approx([k for _, k in ref_rec["curve"]], abs=1e-6)
    for a, b in zip(_tensors(got), _tensors(ref), strict=True):
        assert torch.allclose(a, b, atol=1e-6, rtol=0)


def test_batched_training_matches_unbatched(tmp_path: Path) -> None:
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    train, held = _data()
    cfg = distill_cfg(steps=4, rule="fixed_best", lr=3e-2)
    outs = []
    for b in (1, 3):
        speed = SpeedConfig(train_batch=b, heldout_batch=b, heldout_src_cache_gb=1.0, recompute=False)
        outs.append(KLDistill().train(cfg, base, make_ctx(src, tgt, train, held, root=tmp_path / str(b),
                                                          speed=speed)))
    assert [k for _, k in outs[0][1]["curve"]] == pytest.approx([k for _, k in outs[1][1]["curve"]], abs=1e-5)
    for a, b in zip(_tensors(outs[0][0]), _tensors(outs[1][0]), strict=True):
        assert torch.allclose(a, b, atol=1e-5)


def test_student_rollouts_sampled_once_and_restored(tmp_path: Path) -> None:
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    train, held = _data()
    calls: list[int] = []

    def rollout(m, prompts):  # noqa: ANN001, ANN202
        assert all(not p.cont for p in prompts) and m.digest() == base.digest()
        calls.append(len(prompts))
        return tuple(replace(p, cont=tuple((sum(p.prefix) + j) % 50 + 5 for j in range(4 + len(p.prefix) % 3)))
                     for p in prompts)

    cfg = distill_cfg(steps=4, rule="fixed_best", cont_source="student")
    ctx = make_ctx(src, tgt, train, held, root=tmp_path, rollout=rollout, stop=ScriptedStop(at=1))
    with pytest.raises(TrainingPaused):
        KLDistill().train(cfg, base, ctx)
    assert calls == [6, 3]

    def boom(m, prompts):  # noqa: ANN001, ANN202
        raise AssertionError("rollouts must be restored from the checkpoint")

    out, rec = KLDistill().train(cfg, base, make_ctx(src, tgt, train, held, root=tmp_path, rollout=boom))
    assert rec["stopped_at"] == 4

    held_only = distill_cfg(steps=2, rule="fixed_best", heldout_source="student")
    calls.clear()
    KLDistill().train(held_only, base, make_ctx(src, tgt, train, held, root=tmp_path / "h", rollout=rollout))
    assert calls == [3]


def test_rollouts_resume_mid_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rollouts are saved every ROLLOUT_CHUNK examples (masks included): a crash redoes only the unsaved chunk."""
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    train, _held = _data()
    monkeypatch.setattr(kl_distill, "ROLLOUT_CHUNK", 2)
    calls: list[list[str]] = []

    def rollout(m, prompts):  # noqa: ANN001, ANN202
        calls.append([p.id for p in prompts])
        if len(calls) == 2:
            raise RuntimeError("crash")
        return tuple(with_rows(replace(p, cont=(5, 6, 7, 8)), 1) for p in prompts)

    ctx = make_ctx(src, tgt, train, (), root=tmp_path, rollout=rollout)
    with pytest.raises(RuntimeError):
        kl_distill.rollouts(ctx, base, train, "rollouts.train")
    got = kl_distill.rollouts(make_ctx(src, tgt, train, (), root=tmp_path, rollout=rollout), base, train,
                              "rollouts.train")
    assert calls == [["ex0", "ex1"], ["ex2", "ex3"], ["ex2", "ex3"], ["ex4", "ex5"]]
    assert [e.id for e in got] == [e.id for e in train] and all(e.mask == (False, True, True, True) for e in got)


def test_traces_eval_path_and_rows(tmp_path: Path) -> None:
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    train, held = _data()
    rows = lambda ex: tuple(with_rows(e, 1) for e in ex)  # noqa: E731
    cfg = distill_cfg(steps=4, rule="early_stop", patience=2, traces=True, length=8)    # question rows unsupervised
    out, rec = KLDistill().train(cfg, base, make_ctx(src, tgt, rows(train), rows(held), root=tmp_path))
    assert rec["selection"] == "eval_dtype" and dict(rec["curve"])[0] > 0


def test_per_layer_and_mlp_adapter(tmp_path: Path) -> None:
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    train, held = _data()
    cfg = distill_cfg(steps=2, rule="fixed_best", adapter="mlp", attn_out=0.5, hidden=0.2, attn_map=0.1)
    out, rec = KLDistill().train(cfg, base, make_ctx(src, tgt, train, held, root=tmp_path))
    assert all(m.mlp is not None for m in out.layers) and len(rec["curve"]) == 2


def test_rejects_overlong_continuation(tmp_path: Path) -> None:
    src, tgt = toy_pair("gqa")
    train, held = _data()
    with pytest.raises(ValueError, match="supervised rows vs cont.length"):
        KLDistill().train(distill_cfg(length=5), toy_map(src, tgt), make_ctx(src, tgt, train, held, root=tmp_path))
