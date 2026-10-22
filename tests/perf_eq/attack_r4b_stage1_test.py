"""Round-4 adversarial checks of the stage-1 changes (CPU): the per-model slot cache (``kvt.stats.slot_cache`` via
``kvt.stats.capture.Lookup``) and the chunked long-context capture / lockstep held-out pass.

* Real tiny adapters of every family (GQA: Qwen3, Ministral-3, ERNIE, ERNIE-MoE; MLA: GLM-4.7-Flash, GLM-5.3 with the
  DSA indexer) in their load dtype: every slot is in the adapter dtype (the cache file is written with it), a hit is
  ``torch.equal`` to the miss that wrote it, whole and in pieces; ``capture_chunks`` equals a chunked
  ``capture_slots``.
* An entry evicted (another process's ``_make_room``) between two pieces of a chunked read is a miss, not a crash.
* A capture killed mid-run and resumed with half its docs in the cache gives the uninterrupted run's moments bitwise.
* Duplicate docs inside one batched forward and an MLA pair through the chunked lockstep held-out pass.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.data.base import Doc, DocSet
from kvt.methods import nrmse
from kvt.methods.nrmse import heldout_pass
from kvt.models import registry
from kvt.models.base import Placement
from kvt.stats import capture, slot_cache
from kvt.stats.capture import Lookup, capture_moments, join_writes
from kvt.stats.moments import MomentAccumulator, moment_tensors
from kvt.store.checkpoint import Checkpoint
from tests.fixtures.tiny_models import build
from tests.perf_eq.stage1_r4_test import candidates
from tests.stage1.stage1_helpers import SPEED, context, docset, gqa_pair, groups_of

CPU = Placement(devices=("cpu",))
FAMILIES = ("qwen3", "mistral3", "ernie4_5", "ernie4_5_moe", "glm4_moe_lite", "glm_moe_dsa")
_LOADED: dict[str, object] = {}


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("attack_r4_tiny")


def _adapter(name: str, root: Path, dtype: torch.dtype | None = None):  # noqa: ANN202
    key = f"{name}-{dtype}"
    if key not in _LOADED:
        fx = build(name, root)
        cls = registry.adapter_class(fx.spec.adapter)
        if dtype is not None and fx.spec.adapter == "gqa":
            from kvt.models.gqa import load_text_model

            model, dmap = load_text_model(fx.spec, CPU, dtype=dtype)
            a = cls.from_model(fx.spec, model, dmap, CPU)
        else:
            a = cls.load(fx.spec, CPU)
            if dtype is not None:
                a.model.to(dtype)               # MLA: dtype follows the embedding
        _LOADED[key] = (a, fx)
    return _LOADED[key]


def _equal(a: dict, b: dict) -> None:  # noqa: ANN001
    assert set(a) == set(b)
    for s, per in a.items():
        for layer, (x, y) in enumerate(zip(per, b[s], strict=True)):
            assert (x is None) == (y is None), (s, layer)
            if x is not None:
                assert x.dtype == y.dtype and torch.equal(x, y), (s, layer)


def _cat(pieces: list[dict]) -> dict:
    return {s: [None if t is None else torch.cat([p[s][i] for p in pieces], dim=1) for i, t in enumerate(per)]
            for s, per in pieces[0].items()}


# ------------------------------------------------------------------------------------------------- real adapters
@pytest.mark.parametrize("name", FAMILIES)
def test_real_adapter_slot_cache_roundtrip(name: str, tiny_root: Path) -> None:
    a, fx = _adapter(name, tiny_root)
    d = Doc(id="d", ids=tuple(int(v) for v in fx.ids(40, 5)), family=None)
    cold = Lookup(a, 2).slots([d])[0]
    join_writes()
    for s, per in cold.items():
        for t in per:
            assert t is None or t.dtype == a.dtype, (s, t.dtype, a.dtype)   # the file is written in a.dtype
    warm_look = Lookup(a, 2)
    warm = warm_look.slots([d])[0]
    assert warm_look.hits == 1
    _equal(warm, cold)
    pieces = list(Lookup(a, 2).pieces(d.ids, 16))                          # a hit read in pieces of 16 tokens
    assert len(pieces) == 3
    _equal(_cat(pieces), cold)


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("stride", [1, 4])
def test_real_capture_chunks_equal_chunked_capture(name: str, stride: int, tiny_root: Path) -> None:
    a, fx = _adapter(name, tiny_root)
    ids = fx.ids(37, 2)[None]
    with torch.no_grad():
        whole = a.capture_slots(ids, stride=stride, chunk=8)
        pieces = list(a.capture_chunks(ids, stride=stride, chunk=8))
    assert len(pieces) == 5
    _equal(_cat(pieces), whole)


# ------------------------------------------------------------------------------------------------- robustness
@pytest.fixture(scope="module")
def tiny_qwen_fp32(tiny_root: Path):  # noqa: ANN201
    return _adapter("qwen3", tiny_root, torch.float32)[0]


def test_entry_evicted_between_pieces_is_a_miss(tiny_qwen_fp32, tmp_path: Path,  # noqa: ANN001
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    a = tiny_qwen_fp32
    docs = docset(3, 2, lengths=(60, 53), vocab=90)
    cands = candidates(context(a, a, docs, tmp_path / "fit"))
    monkeypatch.setattr(nrmse, "capture_chunk", lambda *args, **kw: 16)
    cold = heldout_pass(cands, context(a, a, docs, tmp_path / "cold"), tag="t", nll=True)
    join_writes()
    real = slot_cache.SlotCache.read

    def evicting(self, path, layout, r0, r1):  # noqa: ANN001, ANN202
        out = real(self, path, layout, r0, r1)
        if r0 == 0:
            path.unlink(missing_ok=True)          # another process's _make_room evicts it mid-doc
        return out

    monkeypatch.setattr(slot_cache.SlotCache, "read", evicting)
    warm = heldout_pass(cands, context(a, a, docs, tmp_path / "warm"), tag="t", nll=True)
    for k in cands:
        assert warm[k].sums == cold[k].sums and warm[k].nlls == cold[k].nlls, k


def test_crash_and_resume_with_cached_docs_equals_uninterrupted(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    src, tgt = gqa_pair()
    docs = docset(7, 0)
    route, groups = groups_of(src, tgt)

    def run(root: Path):  # noqa: ANN202
        m = capture_moments(src, tgt, docs, route, groups, stride=2, target_cov=True,
                            ckpt=Checkpoint("mom", {"f": 1}, root=root), speed=SPEED, log=lambda s: None)
        join_writes()
        return moment_tensors(m.groups)

    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot-ref"))
    ref = run(tmp_path / "ref")
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot-crash"))
    real = MomentAccumulator.add
    calls = {"n": 0}

    def dying(self, s, t):  # noqa: ANN001, ANN202
        calls["n"] += 1
        if calls["n"] == 6:
            raise RuntimeError("killed")
        return real(self, s, t)

    monkeypatch.setattr(MomentAccumulator, "add", dying)
    with pytest.raises(RuntimeError, match="killed"):
        run(tmp_path / "crash")
    join_writes()
    monkeypatch.setattr(MomentAccumulator, "add", real)
    got = run(tmp_path / "crash")                          # resumes from the docs-4 checkpoint, docs 0-5 cached
    for k, t in ref.items():
        assert torch.equal(got[k], t), k


def test_duplicate_docs_in_one_batched_forward(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    src, tgt = gqa_pair()
    base = docset(2, 0, lengths=(40,))
    d0, d1 = base.train
    docs = DocSet.of("pool:test", [d0, Doc(id="dup", ids=d0.ids, family=None), d1, d0], [])
    route, groups = groups_of(src, tgt)
    speed = replace(SPEED, capture_docs_per_forward=2)

    def run(tag: str):  # noqa: ANN202
        m = capture_moments(src, tgt, docs, route, groups, stride=2, target_cov=False,
                            ckpt=Checkpoint("mom", {"f": 1}, root=tmp_path / tag), speed=speed, log=lambda s: None)
        join_writes()
        return moment_tensors(m.groups)

    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    cold, warm = run("a"), run("b")
    monkeypatch.setattr(capture, "Lookup", _NoCache)
    plain = run("c")
    for k, t in plain.items():
        assert torch.equal(cold[k], t) and torch.equal(warm[k], t), k


class _NoCache(Lookup):
    """A Lookup that never hits and never writes (the uncached reference)."""

    def prefetch(self, ids, chunk=None) -> None:  # noqa: ANN001
        return None

    def slots(self, docs):  # noqa: ANN001, ANN201
        return [capture.row(capture.doc_slots(self.adapter, torch.tensor([list(d.ids)]), stride=self.stride), 0)
                for d in docs]


# ------------------------------------------------------------------------------------------------- MLA held-out
def test_mla_pair_chunked_lockstep_heldout_pass(tiny_root: Path, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    src = _adapter("glm4_moe_lite", tiny_root, torch.float32)[0]
    tgt = _adapter("glm_moe_dsa", tiny_root, torch.float32)[0]
    docs = docset(3, 2, lengths=(50, 41), vocab=60)
    cands = candidates(context(src, tgt, docs, tmp_path / "fit"))
    whole = heldout_pass(cands, context(src, tgt, docs, tmp_path / "whole"), tag="t", nll=True)
    join_writes()
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot-chunked"))
    monkeypatch.setattr(nrmse, "capture_chunk", lambda *args, **kw: 16)
    chunked = heldout_pass(cands, context(src, tgt, docs, tmp_path / "chunked"), tag="t", nll=True)
    join_writes()
    again = heldout_pass(cands, context(src, tgt, docs, tmp_path / "again"), tag="t", nll=True)
    for k in cands:
        assert again[k].sums == chunked[k].sums and again[k].nlls == chunked[k].nlls, k
        for s, (err, ref) in whole[k].sums.items():
            assert chunked[k].sums[s][0] == pytest.approx(err, rel=1e-4), (k, s)
            assert chunked[k].sums[s][1] == pytest.approx(ref, rel=1e-4), (k, s)
        assert chunked[k].nlls == pytest.approx(whole[k].nlls, rel=1e-4)
