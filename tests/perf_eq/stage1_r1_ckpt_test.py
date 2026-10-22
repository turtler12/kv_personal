"""Speedup round 1, stage 1: background moment checkpoints (pinned host snapshot, written by a thread, none after the
last doc) keep the sums and the resume state bit-identical; cached moments loaded onto the moments device solve to the
same maps as the in-memory ones; ``capture_docs_per_forward = "auto"`` is one doc per forward."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.config.schema import SpeedConfig
from kvt.methods.ridge import ridge_from_moments
from kvt.models.base import input_order
from kvt.stats.capture import capture_moments, docs_per_forward
from kvt.stats.moments import MomentAccumulator, load_moments, moment_tensors, save_moments
from kvt.store import atomic
from kvt.store.checkpoint import Checkpoint
from tests.stage1.stage1_helpers import SPEED, docset, gqa_pair, groups_of, strided

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def run(src, tgt, docs, root: Path):  # noqa: ANN001, ANN201
    return capture_moments(src, tgt, docs, *groups_of(src, tgt), stride=2, target_cov=True,
                           ckpt=Checkpoint("mom", {"f": 1}, root=root), speed=SPEED, log=lambda s: None)


def manual(src, tgt, docs, n: int) -> dict[str, torch.Tensor]:  # noqa: ANN001
    route, groups = groups_of(src, tgt)
    acc = MomentAccumulator(groups, route, tgt.cache, target_cov=True, device=torch.device("cpu"))
    for s, t in list(zip(strided(src, docs, 2), strided(tgt, docs, 2), strict=True))[:n]:
        acc.add(s, t)
    return acc.state()[0]


def test_background_checkpoints_hold_exact_snapshots(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    docs = docset(5, 0)
    m = run(src, tgt, docs, tmp_path)
    for name, t in manual(src, tgt, docs, 5).items():
        assert torch.equal(moment_tensors(m.groups)[name], t), name
    tensors, state = Checkpoint("mom", {"f": 1}, root=tmp_path).load("moments")  # type: ignore[misc]
    assert state["docs_done"] == 4                  # saves at 2 and 4; none after the last doc
    for name, t in manual(src, tgt, docs, 4).items():
        assert torch.equal(tensors[name], t), name
    older, _ = atomic.load_safetensors(tmp_path / "moments" / "A" / "tensors.safetensors")   # the doc-2 save
    for name, t in manual(src, tgt, docs, 2).items():
        assert torch.equal(older[name], t), name     # the reused snapshot buffer was not overwritten mid-write


def test_crash_after_background_save_resumes_bitwise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, tgt = gqa_pair()
    docs = docset(5, 0)
    whole = run(src, tgt, docs, tmp_path / "a")
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot-b"))     # an empty slot cache: the crash run prefills
    calls, real = {"n": 0}, tgt.prefill

    def crashing(*a, **kw):  # noqa: ANN002, ANN003, ANN202
        calls["n"] += 1
        if calls["n"] == 5:                          # right after the doc-4 save was handed to the writer
            raise RuntimeError("simulated crash in doc 5")
        return real(*a, **kw)

    tgt.prefill = crashing  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated crash"):
        run(src, tgt, docs, tmp_path / "b")
    tgt.prefill = real  # type: ignore[method-assign]
    resumed = run(src, tgt, docs, tmp_path / "b")
    for name, t in moment_tensors(whole.groups).items():
        assert torch.equal(moment_tensors(resumed.groups)[name], t), name


def test_failed_background_save_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(self, *a, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        raise OSError("disk full")

    monkeypatch.setattr(Checkpoint, "save", broken)
    src, tgt = gqa_pair()
    with pytest.raises(OSError, match="disk full"):
        run(src, tgt, docset(5, 0), tmp_path)


@pytest.mark.parametrize("device", DEVICES)
def test_cached_moments_on_device_solve_like_in_memory(tmp_path: Path, device: str) -> None:
    from kvt.config.load import load_globals

    src, tgt = gqa_pair()
    m = run(src, tgt, docset(4, 0), tmp_path / "ck")
    path = tmp_path / "moments.safetensors"
    save_moments(path, m, source=src.spec, receiver=tgt.spec, context_len=44,
                 slot_schemes={"source": "s", "receiver": "s"}, rules=load_globals(), tgt=tgt.cache)
    back = load_moments(path, device=torch.device(device))
    _, groups = groups_of(src, tgt)
    inputs = input_order(("k",), (1, 0))
    for center, intercept in ((False, False), (True, False), (False, True)):
        args = dict(width=8, lam=0.01, center=center, intercept=intercept, solve_dtype="float32")
        want = ridge_from_moments(m.groups["k"], groups[0].index(inputs), "k", 1, **args)
        got = ridge_from_moments(back.groups["k"], groups[0].index(inputs).to(device), "k", 1, **args)
        for w, g in zip(want, got, strict=True):
            assert (w is None) == (g is None)
            if w is not None:
                assert g.device.type == device
                assert float((g.cpu() - w).norm() / w.norm()) < 1e-4     # fp32 solves on two devices


def test_auto_docs_per_forward_is_one() -> None:
    assert docs_per_forward(SpeedConfig()) == 1
    assert docs_per_forward(SpeedConfig(capture_docs_per_forward=3)) == 3
