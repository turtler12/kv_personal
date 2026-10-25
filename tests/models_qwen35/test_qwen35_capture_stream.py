"""The held-out pass's pieces do not accumulate (4B -> 27B TP2 held-out OOM on GPU 0, 2026-10-24):

* ``Qwen35Adapter.capture_chunks`` streams: each piece equals the chunked whole capture's slice (bitwise), its tensors
  live in storage of ONE chunk (not views of the whole doc's recording) and the cache's DeltaNet recording is empty
  after every piece (the base default captured the whole doc and sliced it);
* the held-out NRMSE of a fit is bitwise the one with the old (whole-then-sliced) pieces.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.config.schema import DocSetConfig, ReldepthRidgeConfig
from kvt.methods import nrmse
from kvt.methods.base import stage1_plugin
from kvt.models.base import ModelAdapter
from kvt.models.qwen3_5 import INPUTS_ATTR, Qwen35Adapter
from kvt.stats.capture import join_writes
from tests.models_qwen35.q35_tiny import tiny_adapter
from tests.stage1.stage1_helpers import context, docset

T, CHUNK = 37, 8


@pytest.fixture(scope="module")
def ad(tmp_path_factory: pytest.TempPathFactory) -> Qwen35Adapter:
    return tiny_adapter(tmp_path_factory.mktemp("q35"))


def _ids(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(16, 97, (1, n), generator=g)


@pytest.mark.parametrize("stride", [1, 2])
def test_capture_chunks_stream(ad: Qwen35Adapter, stride: int, monkeypatch: pytest.MonkeyPatch) -> None:
    ids = _ids(T, 3).to(ad.input_device)
    whole = ad.capture_slots(ids, stride=stride, chunk=CHUNK)
    caches = []
    real = ad.new_cache
    monkeypatch.setattr(ad, "new_cache", lambda b=1: caches.append(real(b)) or caches[-1])
    widest = max(ad.cache.slot("q_pre").width * 2 + ad.cache.slot("v_pre").width, ad.cache.slot("h").width)
    pieces = []
    for p in ad.capture_chunks(ids, stride=stride, chunk=CHUNK):
        rec = getattr(caches[0], INPUTS_ATTR)
        assert all(not parts for per in rec.parts.values() for parts in per.values())   # the recording left the cache
        for per in p.values():
            for t in per:
                if t is not None:     # one chunk's storage, not a view of the whole doc's recording
                    assert t.untyped_storage().nbytes() <= CHUNK * widest * t.element_size()
        pieces.append(p)
    assert len(pieces) == -(-T // CHUNK)
    for s, per in whole.items():
        for layer, t in enumerate(per):
            if t is None:
                assert all(p[s][layer] is None for p in pieces)
            else:
                assert torch.equal(torch.cat([p[s][layer] for p in pieces], dim=1), t), (s, layer)


DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)


def test_heldout_nrmse_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tiny_adapter(tmp_path, blocks=2, hidden=48, seed=1, name="tiny-q35-src")
    tgt = tiny_adapter(tmp_path, blocks=3, hidden=64, seed=2, name="tiny-q35-tgt")
    docs = docset(4, 2, vocab=97)
    monkeypatch.setattr(nrmse, "capture_chunk", lambda *args, **kw: CHUNK)     # several pieces per select doc
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=1, lam=0.01, center=False, intercept={"*": "none"})
    got = {}
    for name in ("stream", "sliced"):
        if name == "sliced":            # the old pieces: the base default (whole capture, sliced)
            monkeypatch.setattr(Qwen35Adapter, "capture_chunks", ModelAdapter.capture_chunks)
        join_writes()
        _m, rec = stage1_plugin("reldepth_ridge")().fit(cfg, context(src, tgt, docs, tmp_path / name))
        got[name] = rec["nrmse"]
    join_writes()
    assert got["stream"] == got["sliced"]
