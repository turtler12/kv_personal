"""Streaming capture: equals a manual per-doc accumulation; a mid-pass crash + resume equals the uninterrupted pass
bitwise; batched equal-length docs equal one doc per forward; rwridge's hot capture set resumes per doc."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
from stage1_helpers import SPEED, docset, gqa_pair, groups_of, mla_pair, strided

from kvt.stats.capture import capture_moments, capture_set
from kvt.stats.moments import MomentAccumulator
from kvt.store.checkpoint import Checkpoint


def run(src, tgt, docs, root: Path, speed=SPEED, stride: int = 2, target_cov: bool = True):  # noqa: ANN001, ANN201
    route, groups = groups_of(src, tgt)
    return capture_moments(src, tgt, docs, route, groups, stride=stride, target_cov=target_cov,
                           ckpt=Checkpoint("mom", {"f": 1}, root=root), speed=speed, log=lambda s: None)


def tensors(m) -> dict[str, torch.Tensor]:  # noqa: ANN001
    out = {}
    for g, gm in m.groups.items():
        out[f"{g}.G"], out[f"{g}.xs"] = gm.G, gm.xs
        for s in gm.C:
            out[f"{g}.C.{s}"], out[f"{g}.ys.{s}"], out[f"{g}.yy.{s}"] = gm.C[s], gm.ys[s], gm.yy_diag[s]
            if gm.yy_block is not None:
                out[f"{g}.yyb.{s}"] = gm.yy_block[s]
    return out


@pytest.mark.parametrize("family", ["gqa", "mla"])
def test_capture_equals_manual_accumulation(tmp_path: Path, family: str) -> None:
    src, tgt = gqa_pair() if family == "gqa" else mla_pair()
    docs = docset(5, 0)
    m = run(src, tgt, docs, tmp_path)
    route, groups = groups_of(src, tgt)
    acc = MomentAccumulator(groups, route, tgt.cache, target_cov=True, device=torch.device("cpu"))
    for s, t in zip(strided(src, docs, 2), strided(tgt, docs, 2), strict=True):
        acc.add(s, t)
    ref = acc.result(docs_sha=docs.sha, stride=2, n_docs=5)
    assert m.docs_sha == docs.sha and m.n_docs == 5 and m.stride == 2
    for name, t in tensors(ref).items():
        assert torch.equal(t, tensors(m)[name]), name
    expected = sum(len(range(0, len(d.ids), 2)) for d in docs.train)
    assert all(gm.n == expected for gm in m.groups.values())


def test_mid_pass_resume_equals_uninterrupted(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    docs = docset(7, 0)
    whole = run(src, tgt, docs, tmp_path / "a")
    calls = {"n": 0}
    real = tgt.prefill

    def crashing(*a, **kw):  # noqa: ANN002, ANN003, ANN202
        calls["n"] += 1
        if calls["n"] == 6:
            raise RuntimeError("simulated crash in doc 6")
        return real(*a, **kw)

    tgt.prefill = crashing  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated crash"):
        run(src, tgt, docs, tmp_path / "b")
    tgt.prefill = real  # type: ignore[method-assign]
    saved = Checkpoint("mom", {"f": 1}, root=tmp_path / "b").load("moments")
    assert saved is not None and saved[1]["docs_done"] == 4      # checkpoints every 2 docs
    seen = []
    resumed = capture_moments(src, tgt, docs, *groups_of(src, tgt), stride=2, target_cov=True,
                              ckpt=Checkpoint("mom", {"f": 1}, root=tmp_path / "b"), speed=SPEED, log=seen.append)
    assert any("resumed after 4/7" in s for s in seen)
    for name, t in tensors(whole).items():
        assert torch.equal(t, tensors(resumed)[name]), name


def test_batched_equal_length_docs_match_single(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    docs = docset(6, 0, lengths=(32,))
    one = run(src, tgt, docs, tmp_path / "a")
    many = run(src, tgt, docs, tmp_path / "b", speed=dataclasses.replace(SPEED, capture_docs_per_forward=3))
    for name, t in tensors(one).items():
        torch.testing.assert_close(tensors(many)[name], t, rtol=1e-10, atol=1e-8)


def test_bf16_receiver_capture_runs(tmp_path: Path) -> None:
    src, tgt = gqa_pair(dtype_bits=16)
    m = run(src, tgt, docset(3, 0), tmp_path, target_cov=False)
    assert all(bool(torch.isfinite(gm.G).all()) for gm in m.groups.values())


def test_capture_set_writes_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    src, tgt = gqa_pair()
    docs = docset(3, 0)
    cs = capture_set(src, tgt, docs, stride=2, query_every=4, min_gap=8, sinks=1, speed=SPEED, log=lambda s: None)
    assert len(cs) == 3 and cs.doc_ids() == tuple(d.id for d in docs.train)
    s0, t0 = cs.source(0), cs.target(0)
    ref = strided(tgt, docs, 2)[0]
    assert s0["k"][0].shape == (1, 20, 16) and t0["v"][2].dtype == torch.bfloat16
    assert torch.equal(t0["k"][1], ref["k"][1].to(torch.bfloat16))
    mass = cs.attention_mass(0)
    want = tgt.attention_mass(torch.tensor([list(docs.train[0].ids)]), query_every=4, min_gap=8, sinks=1, stride=2,
                              query_block=256)
    torch.testing.assert_close(mass, want.float())

    def no_calls(*a, **kw):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("doc recaptured")

    monkeypatch.setattr(tgt, "attention_mass", no_calls)
    again = capture_set(src, tgt, docs, stride=2, query_every=4, min_gap=8, sinks=1, speed=SPEED, log=lambda s: None)
    assert again.root == cs.root
