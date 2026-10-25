"""Stage-1 round 4 equivalence (CPU), long context: ``capture_chunk`` sizes from free memory,
``GqaAdapter.capture_chunks`` streams exactly the slots of a chunked ``capture_slots``, and the lockstep chunked
held-out pass agrees with the one-piece pass at float tolerance."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.methods import nrmse
from kvt.methods.nrmse import heldout_pass
from kvt.models.base import Placement
from kvt.stats import capture
from kvt.stats.capture import capture_chunk, doc_slots, join_writes
from tests.stage1.stage1_helpers import context, docset, gqa_pair
from kvt.maps.artifact import SlotMap
from kvt.methods.ridge import fit_layers, relative_depth_band, ridge_from_moments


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
    monkeypatch.setattr(nrmse, "capture_chunk", lambda *args, **kw: 16)
    chunked = heldout_pass(cands, context(a, a, docs, tmp_path / "chunked"), tag="t", nll=True)
    join_writes()
    for k in cands:
        for s, (err, ref) in whole[k].sums.items():
            assert chunked[k].sums[s][0] == pytest.approx(err, rel=1e-5), (k, s)
            assert chunked[k].sums[s][1] == pytest.approx(ref, rel=1e-5), (k, s)
        assert chunked[k].nlls == pytest.approx(whole[k].nlls, rel=1e-5)
