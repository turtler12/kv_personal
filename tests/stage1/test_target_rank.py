"""Reduced-rank targets (ReldepthRidgeConfig.target_rank): key-neutral when unset, the projector keeps RoPE dims and
a rank-r basis of the rest, full rank equals the canonical solve, rank r caps the non-RoPE part's rank, and the folded
SlotMap keeps the canonical shapes with a deterministic digest that survives save / load."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from stage1_helpers import context, docset, gqa_pair, mla_pair

from kvt.config.keys import plain
from kvt.config.schema import ConfigError, DocSetConfig, ReldepthRidgeConfig
from kvt.maps.artifact import SlotMap
from kvt.methods.base import target_cov
from kvt.methods.reldepth_ridge import _solve, joint_fold, joint_grams, project_targets, rope_dims, target_projector
from kvt.models.base import RopeSpec, Slot

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)
CFG = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"})


def test_config_is_key_neutral_and_checked() -> None:
    assert plain(CFG) == plain(replace(CFG, target_rank=None, target_basis="pca"))
    assert "target_rank" not in plain(CFG) and "target_basis" not in plain(CFG)
    assert plain(replace(CFG, target_rank=8))["target_rank"] == 8
    assert not target_cov(CFG) and target_cov(replace(CFG, target_rank=8))
    for bad in ({"target_rank": 0}, {"target_rank": 8, "k_gain": "variance"}):
        with pytest.raises(ConfigError):
            replace(CFG, **bad)
    with pytest.raises(NotImplementedError, match="query second moments"):
        replace(CFG, target_rank=8, target_basis="query")


def test_rope_dims_are_the_rotated_half_split_pairs() -> None:
    freq = (1.0, 0.5, 0.0, 0.0)                 # rotary_dim 8, the last two pairs zero-frequency (HF proportional)
    rope = RopeSpec(convention="half", rotary_dim=8, theta=1e4, scaling=None, inv_freq=freq)
    got = rope_dims(Slot("k", 2 * 12, 2, rope, (0,))).reshape(2, 12)
    want = torch.zeros(12, dtype=torch.bool)
    want[[0, 1, 4, 5]] = True
    assert torch.equal(got, want.expand(2, 12))
    assert not rope_dims(Slot("v", 24, 2, None, (0,))).any()


def test_projector_keeps_rope_dims_and_a_rank_r_basis() -> None:
    g = torch.Generator().manual_seed(0)
    y = torch.randn(200, 10, generator=g, dtype=torch.float64) * torch.linspace(3, 0.1, 10, dtype=torch.float64)
    yy = y.T @ y
    rope = torch.zeros(10, dtype=torch.bool)
    rope[[0, 5]] = True
    full, kept, total = target_projector(yy, rope, 10)
    assert torch.allclose(full, torch.eye(10, dtype=torch.float64), atol=1e-12) and kept == pytest.approx(total)
    P, kept, total = target_projector(yy, rope, 3)
    free = ~rope
    assert torch.allclose(P @ P, P, atol=1e-12) and torch.allclose(P, P.T, atol=1e-12)
    assert torch.equal(P[rope][:, rope], torch.eye(2, dtype=torch.float64))
    assert not P[rope][:, free].any() and not P[free][:, rope].any()
    assert int(torch.linalg.matrix_rank(P[free][:, free])) == 3
    vals = torch.linalg.eigvalsh(yy[free][:, free])                       # the basis keeps the top-3 energy
    assert kept == pytest.approx(float(vals[-3:].sum())) and total == pytest.approx(float(vals.sum()))
    W, ym = torch.randn(7, 10, generator=g), torch.randn(10, generator=g)
    W2, xm, ym2 = project_targets((W, None, ym), P)
    assert xm is None and torch.allclose(W2.double(), W.double() @ P, atol=1e-6)
    assert torch.allclose(ym2.double(), ym.double() @ P, atol=1e-6)


@pytest.mark.parametrize("pair", ["gqa", "mla"])
def test_full_rank_is_canonical_and_rank_r_caps_the_non_rope_part(pair: str, tmp_path: Path) -> None:
    src, tgt = gqa_pair() if pair == "gqa" else mla_pair()
    ctx = context(src, tgt, docset(4, 2), tmp_path, target_cov=True)
    canon = _solve(CFG, ctx, every_choice=False)
    widest = max(s.width for s in tgt.cache.mapped_slots)
    full = _solve(replace(CFG, target_rank=widest), ctx, every_choice=False)
    assert "target_rank" not in canon.rec and full.rec["target_rank"]["rank"] == widest   # type: ignore[index]
    for a, b in zip(canon.base, full.base, strict=True):
        assert (a.target_layer, a.target_slot, a.inputs) == (b.target_layer, b.target_slot, b.inputs)
        assert torch.allclose(a.W, b.W, rtol=1e-5, atol=1e-6)
    r = 1
    low = _solve(replace(CFG, target_rank=r), ctx, every_choice=False)
    reduced = 0
    for a, b in zip(canon.base, low.base, strict=True):
        rope = rope_dims(tgt.cache.slot(a.target_slot))
        assert b.W.shape == a.W.shape
        assert torch.allclose(a.W[:, rope], b.W[:, rope], rtol=1e-5, atol=1e-6)    # RoPE dims full rank, untouched
        if (~rope).sum() > r:
            assert int(torch.linalg.matrix_rank(b.W[:, ~rope].double(), rtol=1e-5)) <= r     # W is float32
            reduced += 1
    assert reduced > 0
    rec = low.rec["target_rank"]                                                # type: ignore[index]
    for name, s in rec["slots"].items():                                        # type: ignore[union-attr]
        assert s["rope_dims"] + s["reduced_dims"] == tgt.cache.slot(name).width and 0 < s["energy_kept"] <= 1


def test_folded_map_shapes_and_digest(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    ctx = context(src, tgt, docset(4, 2), tmp_path, target_cov=True)
    canon = _solve(CFG, ctx, every_choice=False).map(ctx, frozenset())
    low = _solve(replace(CFG, target_rank=2), ctx, every_choice=False).map(ctx, frozenset())
    again = _solve(replace(CFG, target_rank=2), ctx, every_choice=False).map(ctx, frozenset())
    assert [(m.target_layer, m.target_slot, m.inputs, m.W.shape, m.heads) for m in low.layers] == \
        [(m.target_layer, m.target_slot, m.inputs, m.W.shape, m.heads) for m in canon.layers]
    assert low.digest() == again.digest() and low.digest() != canon.digest()
    low.save(tmp_path / "low.safetensors")
    assert SlotMap.load(tmp_path / "low.safetensors").digest() == low.digest()


def test_rank_needs_target_cov_moments(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    ctx = context(src, tgt, docset(4, 2), tmp_path, target_cov=False)
    with pytest.raises(ValueError, match="target_cov"):
        _solve(replace(CFG, target_rank=2), ctx, every_choice=False)


def test_slot_mapping_reduces_exactly_the_named_slots(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    ctx = context(src, tgt, docset(4, 2), tmp_path, target_cov=True)
    names = [s.name for s in tgt.cache.mapped_slots]
    pick = names[-1]
    for bad in ({}, {pick: 0}):
        with pytest.raises(ConfigError):
            replace(CFG, target_rank=bad)
    assert plain(replace(CFG, target_rank={pick: 1}))["target_rank"] == {pick: 1}
    with pytest.raises(ValueError, match="does not fit"):
        _solve(replace(CFG, target_rank={"nope": 1}), ctx, every_choice=False)
    canon = _solve(CFG, ctx, every_choice=False)
    low = _solve(replace(CFG, target_rank={pick: 1}), ctx, every_choice=False)
    assert set(low.rec["target_rank"]["slots"]) == {pick}                       # type: ignore[index]
    for a, b in zip(canon.base, low.base, strict=True):
        if a.target_slot != pick:
            assert torch.allclose(a.W, b.W, rtol=1e-5, atol=1e-6)
        else:
            rope = rope_dims(tgt.cache.slot(pick))
            assert int(torch.linalg.matrix_rank(b.W[:, ~rope].double(), rtol=1e-5)) <= 1


def test_joint_fold_is_one_rank_r_code_over_the_concatenated_slots() -> None:
    g = torch.Generator().manual_seed(1)
    z = torch.randn(300, 9, generator=g, dtype=torch.float64) * torch.linspace(4, 0.1, 9, dtype=torch.float64)
    G = z.T @ z
    f1 = torch.tensor([True, True, False, True, True])           # dim 2 = a RoPE dim, kept full
    f2 = torch.ones(5, dtype=torch.bool)
    W1, W2 = torch.randn(6, 5, generator=g), torch.randn(6, 5, generator=g)
    [(o1, y1), (o2, y2)], kept, total, k = joint_fold([(W1, None), (W2, None)], [f1, f2], G, 3)
    assert k == 3 and y1 is None and y2 is None and 0 < kept <= total
    assert torch.equal(o1[:, 2], W1[:, 2])
    joint = torch.cat([o1[:, f1], o2[:, f2]], 1).double()
    assert int(torch.linalg.matrix_rank(joint, rtol=1e-5)) <= 3
    full, *_ = joint_fold([(W1, None), (W2, None)], [f1, f2], G, 9)
    assert torch.allclose(full[0][0], W1, atol=1e-5) and torch.allclose(full[1][0], W2, atol=1e-5)


def test_joint_grams_sum_the_concatenated_free_dims(tmp_path: Path) -> None:
    _, tgt = gqa_pair()
    docs = docset(2, 1)
    k, v = tgt.cache.slot("k"), tgt.cache.slot("v")
    free = {"k": ~rope_dims(k), "v": ~rope_dims(v)}
    got = joint_grams(tgt, list(docs.train), [(0, ("k", "v"))], free, chunk=8)[(0, ("k", "v"))]
    want = torch.zeros_like(got)
    for d in docs.train:
        s = tgt.capture_slots(torch.tensor([list(d.ids)]))
        z = torch.cat([s["k"][0][..., free["k"]], s["v"][0][..., free["v"]]], -1).reshape(-1, int(want.shape[0]))
        want += z.float().T @ z.float()
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-3)


def test_joint_basis_needs_no_target_cov_and_caps_each_group(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    ctx = context(src, tgt, docset(4, 2), tmp_path, target_cov=False)
    cfg = replace(CFG, target_rank={"k": 1, "v": 1}, target_basis="joint", target_basis_docs=2)
    assert not target_cov(cfg) and target_cov(replace(CFG, target_rank=2))
    canon = _solve(CFG, ctx, every_choice=False)
    low = _solve(cfg, ctx, every_choice=False)
    groups = low.rec["target_rank"]["joint"]["groups"]                          # type: ignore[index]
    assert {tuple(g["slots"]) for g in groups} == {("v",)}       # k is full-RoPE here; k, v read different inputs
    for a, b in zip(canon.base, low.base, strict=True):
        rope = rope_dims(tgt.cache.slot(a.target_slot))
        assert torch.allclose(a.W[:, rope], b.W[:, rope], rtol=1e-5, atol=1e-6)
        assert int(torch.linalg.matrix_rank(b.W[:, ~rope].double(), rtol=1e-5)) <= 1
