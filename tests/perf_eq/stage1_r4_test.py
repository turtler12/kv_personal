"""Stage-1 round 4 equivalence (CPU): (1) the per-model slot cache (``kvt.stats.slot_cache`` via
``kvt.stats.capture.Lookup``): moments and held-out sums / NLLs from cached slots are ``torch.equal`` / ``==`` to
uncached ones, a second model's entries serve another pair, eviction keeps the newest entries within the budget, and a
bad entry is a miss; (2) long context: ``capture_chunk`` sizes from free memory, ``GqaAdapter.capture_chunks``
streams exactly the slots of a chunked ``capture_slots``, and the lockstep chunked held-out pass agrees with the
one-piece pass at float tolerance (and a cached chunked pass equals its uncached run bitwise)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.methods import nrmse
from kvt.methods.nrmse import heldout_pass
from kvt.models.base import Placement
from kvt.stats import capture, slot_cache
from kvt.stats.capture import Lookup, capture_chunk, capture_moments, doc_slots, join_writes
from kvt.stats.moments import moment_tensors
from kvt.store.checkpoint import Checkpoint
from tests.stage1.stage1_helpers import SPEED, context, docset, gqa_pair, groups_of, mla_pair
from kvt.maps.artifact import SlotMap
from kvt.methods.ridge import fit_layers, relative_depth_band, ridge_from_moments


def moments(src, tgt, docs, root: Path):  # noqa: ANN001, ANN201
    m = capture_moments(src, tgt, docs, *groups_of(src, tgt), stride=2, target_cov=True,
                        ckpt=Checkpoint("mom", {"f": 1}, root=root), speed=SPEED, log=lambda s: None)
    join_writes()
    return moment_tensors(m.groups)


def candidates(ctx) -> dict[str, SlotMap]:  # noqa: ANN001
    """Two stage-1 maps (band nu 1 and 2) from the context's moments."""
    m = ctx.moments()
    out = {}
    for nu in (1, 2):
        layers = fit_layers(m, ctx.routing, ctx.groups, ctx.tgt_cache, lambda t, nu=nu: relative_depth_band(
                            t, ctx.src_cache.n_layers, ctx.tgt_cache.n_layers, nu),
                            ridge_from_moments, lambda s: {"lam": 0.01, "center": True, "intercept": False,
                                                          "solve_dtype": "float32"})
        out[str(nu)] = SlotMap(source=ctx.src_spec.identity(), receiver=ctx.tgt_spec.identity(),
                               n_target_layers=ctx.tgt_cache.n_layers, layers=tuple(layers), meta={})
    return out


def entries() -> list[Path]:
    return sorted(slot_cache.root().glob("*/*.safetensors"))


def set_hot(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    monkeypatch.setenv("KVT_HOT", str(path))


# ------------------------------------------------------------------------------------------------- slot cache
@pytest.mark.parametrize("pair", [gqa_pair, mla_pair])
def test_cached_moments_equal_uncached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pair) -> None:  # noqa: ANN001
    src, tgt = pair()
    docs = docset(5, 0)
    cold = moments(src, tgt, docs, tmp_path / "a")
    assert len(entries()) == 2 * 5                       # both models, every doc
    calls = {"n": 0}
    for a in (src, tgt):
        real = a.capture_slots

        def counted(*args, _real=real, **kw):  # noqa: ANN002, ANN003, ANN202
            calls["n"] += 1
            return _real(*args, **kw)

        a.capture_slots = counted  # type: ignore[method-assign]
    warm = moments(src, tgt, docs, tmp_path / "b")
    assert calls["n"] == 0                               # every doc read back, no prefill
    for name, t in cold.items():
        assert torch.equal(warm[name], t), name
    set_hot(monkeypatch, tmp_path / "other-hot")         # a clean cache: the reference without any entry
    for a in (src, tgt):
        del a.capture_slots
    ref = moments(src, tgt, docs, tmp_path / "c")
    for name, t in ref.items():
        assert torch.equal(cold[name], t), name


def test_slot_cache_off_reads_and_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """KVT_SLOT_CACHE=off: no entry written, an existing entry not read (every doc prefilled), the same sums."""
    src, tgt = gqa_pair()
    docs = docset(3, 0)
    monkeypatch.setenv("KVT_SLOT_CACHE", "off")
    off = moments(src, tgt, docs, tmp_path / "a")
    assert entries() == []
    monkeypatch.setenv("KVT_SLOT_CACHE", "on")
    on = moments(src, tgt, docs, tmp_path / "b")
    assert len(entries()) == 2 * 3
    monkeypatch.setenv("KVT_SLOT_CACHE", "off")
    calls = {"n": 0}
    for a in (src, tgt):
        real = a.capture_slots

        def counted(*args, _real=real, **kw):  # noqa: ANN002, ANN003, ANN202
            calls["n"] += 1
            return _real(*args, **kw)

        a.capture_slots = counted  # type: ignore[method-assign]
    again = moments(src, tgt, docs, tmp_path / "c")
    assert calls["n"] > 0                                # the entries exist but are not read
    for name, t in on.items():
        assert torch.equal(off[name], t) and torch.equal(again[name], t), name


def test_shared_model_is_prefilled_once_across_pairs(tmp_path: Path) -> None:
    from tests.fakes.fake_adapter import FakeAdapter, FakeConfig

    src, tgt = gqa_pair()
    other = FakeAdapter.build(FakeConfig(family="gqa", layers=2, hidden=24, heads=2, kv_heads=2, head_dim=8, seed=21),
                              name="src2-gqa")
    docs = docset(4, 0)
    moments(src, tgt, docs, tmp_path / "a")
    calls = {"tgt": 0}
    real = tgt.capture_slots

    def counted(*args, **kw):  # noqa: ANN002, ANN003, ANN202
        calls["tgt"] += 1
        return real(*args, **kw)

    tgt.capture_slots = counted  # type: ignore[method-assign]
    moments(other, tgt, docs, tmp_path / "b")             # the second pair reads the receiver's entries
    assert calls["tgt"] == 0
    assert len(entries()) == 3 * 4


def test_strides_and_models_key_apart(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    ids = docset(1, 0).train[0].ids
    paths = {Lookup(a, s).cache.path(ids) for a in (src, tgt) for s in (1, 2)}
    assert len(paths) == 4
    assert Lookup(src, 2).cache.path(ids) == Lookup(src, 2).cache.path(tuple(ids))


def test_heldout_sums_cached_equal_uncached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, tgt = gqa_pair()
    docs = docset(4, 3)
    cands = candidates(context(src, tgt, docs, tmp_path / "fit"))
    for nll in (False, True):
        set_hot(monkeypatch, tmp_path / f"hot-{nll}")
        cold = heldout_pass(cands, context(src, tgt, docs, tmp_path / f"a{nll}"), tag="t", nll=nll)
        join_writes()
        warm = heldout_pass(cands, context(src, tgt, docs, tmp_path / f"b{nll}"), tag="t", nll=nll)
        for k in cands:
            assert warm[k].sums == cold[k].sums and warm[k].nlls == cold[k].nlls, k
            assert warm[k].digest == cold[k].digest


def test_eviction_keeps_newest_within_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, tgt = gqa_pair()
    docs = docset(6, 0, lengths=(40,))
    one = Lookup(src, 2)
    one.slots(docs.train[:1])
    join_writes()
    size = entries()[0].stat().st_size
    cap = {"bytes": 3 * size}                              # a disk of 3 entries: free = cap - what the cache holds
    monkeypatch.setattr(slot_cache.shutil, "disk_usage", lambda p: type("U", (), {
        "free": cap["bytes"] - sum(e.stat().st_size for e in entries())})())
    monkeypatch.setattr(slot_cache, "DISK_SHARE", 1.0)
    for d in docs.train[1:]:
        one.slots([d])
        join_writes()
    assert {p.name for p in entries()} == {one.cache.path(d.ids).name for d in docs.train[-3:]}   # oldest went first
    cap["bytes"] = size // 2                               # an entry larger than the whole budget: not written
    big = Lookup(tgt, 2)
    big.slots(docs.train[:1])
    join_writes()
    assert not big.cache.path(docs.train[0].ids).exists()


def test_bad_entry_is_a_miss(tmp_path: Path) -> None:
    src, _ = gqa_pair()
    d = docset(1, 0).train[0]
    lk = Lookup(src, 2)
    want = lk.slots([d])[0]
    join_writes()
    path = lk.cache.path(d.ids)
    path.write_bytes(path.read_bytes()[:100])            # torn / foreign file
    again = Lookup(src, 2)
    got = again.slots([d])[0]
    assert again.misses == 1
    assert all(torch.equal(g, w) for s in want for g, w in zip(got[s], want[s], strict=True))


# ------------------------------------------------------------------------------------------------- long context
def test_capture_chunk_sizes_from_free_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    src, _ = gqa_pair()
    monkeypatch.setattr(src, "capture_bytes", lambda: (100, 1000))
    free = {"b": 10**12}
    monkeypatch.setattr(capture, "available_bytes", lambda d: free["b"])
    assert capture_chunk([src], (1, 4096), 16) == 4096                  # fits: one forward
    free["b"] = int((4096 * 100 * (1 + 1 / 16) + 1000 * 1000) / capture.CAPTURE_SHARE) + 1
    c = capture_chunk([src], (1, 4096), 16)
    assert c % 16 == 0 and 900 <= c <= 1000                            # what the activations leave, stride-aligned
    assert capture_chunk([src, src], (1, 4096), 16) < c                 # two caches side by side
    src.prefill_chunk = 256
    assert capture_chunk([src], (1, 4096), 16) == 256
    monkeypatch.setattr(src, "capture_bytes", lambda: (100, 0))           # unknown activations: prefill_chunk only
    src.prefill_chunk = None
    free["b"] = 0
    assert capture_chunk([src], (1, 4096), 16) == 4096


@pytest.fixture(scope="module")
def tiny_gqa(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    from kvt.models.gqa import GqaAdapter, load_text_model
    from tests.fixtures.tiny_models import build

    cpu = Placement(devices=("cpu",))
    fx = build("qwen3", tmp_path_factory.mktemp("tiny"))
    model, dmap = load_text_model(fx.spec, cpu, dtype=torch.float32)
    return GqaAdapter.from_model(fx.spec, model, dmap, cpu), fx


@pytest.mark.parametrize("stride", [1, 4])
def test_gqa_capture_chunks_stream_the_chunked_capture(tiny_gqa, stride: int) -> None:  # noqa: ANN001
    a, fx = tiny_gqa
    ids = fx.ids(70, 3)[None]
    whole = a.capture_slots(ids, stride=stride, chunk=16)
    pieces = list(a.capture_chunks(ids, stride=stride, chunk=16))
    assert len(pieces) == 5
    for s, per in whole.items():
        for layer, t in enumerate(per):
            assert torch.equal(torch.cat([p[s][layer] for p in pieces], dim=1), t), (s, layer)
    one = doc_slots(a, ids, stride=stride)                       # one forward (free memory allows it)
    for s, per in whole.items():
        for t, u in zip(per, one[s], strict=True):
            torch.testing.assert_close(t, u, rtol=1e-4, atol=1e-5)  # chunked prefill: float noise only


def test_lockstep_chunked_heldout_pass(tiny_gqa, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    a, _fx = tiny_gqa
    docs = docset(3, 2, lengths=(60, 53), vocab=90)
    cands = candidates(context(a, a, docs, tmp_path / "fit"))
    whole = heldout_pass(cands, context(a, a, docs, tmp_path / "whole"), tag="t", nll=True)
    join_writes()
    set_hot(monkeypatch, tmp_path / "hot-chunked")         # an empty cache: the chunked pass prefills
    monkeypatch.setattr(nrmse, "capture_chunk", lambda *args, **kw: 16)
    calls = {"n": 0}
    real = a.forward

    def counted(*args, **kw):  # noqa: ANN002, ANN003, ANN202
        calls["n"] += 1
        return real(*args, **kw)

    a.forward = counted  # type: ignore[method-assign]
    try:
        chunked = heldout_pass(cands, context(a, a, docs, tmp_path / "chunked"), tag="t", nll=True)
        join_writes()
        cold = calls["n"]
        again = heldout_pass(cands, context(a, a, docs, tmp_path / "again"), tag="t", nll=True)   # read in pieces
    finally:
        del a.forward
    assert cold - (calls["n"] - cold) == 2 * 2 * 4         # 2 docs x 2 models x 4 pieces, prefilled cold only
    for k in cands:
        assert again[k].sums == chunked[k].sums and again[k].nlls == chunked[k].nlls, k
        for s, (err, ref) in whole[k].sums.items():
            assert chunked[k].sums[s][0] == pytest.approx(err, rel=1e-5), (k, s)
            assert chunked[k].sums[s][1] == pytest.approx(ref, rel=1e-5), (k, s)
        assert chunked[k].nlls == pytest.approx(whole[k].nlls, rel=1e-5)
