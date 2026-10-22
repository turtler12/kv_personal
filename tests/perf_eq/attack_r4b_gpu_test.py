"""Round-4 adversarial GPU checks (skipped without CUDA): the side-stream host copies must not race the compute
stream's reuse of freed memory.

* ``reldepth_ridge._Spill``: device results are dropped right after ``spill`` and the allocator is pushed to reuse
  their memory (no host sync anywhere); the host copies still equal a recomputation.
* Slot cache writes (``kvt.stats.capture._host`` on a side stream, then the background writer): a tiny Qwen3 on the
  GPU, the fresh slots dropped at once and their memory overwritten; the entry read back equals a recomputed capture
  (the inference forward is deterministic), whole and in pieces, and a chunked held-out pass from the cache equals
  its cold run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.data.base import Doc
from kvt.methods import nrmse
from kvt.methods import reldepth_ridge as rr
from kvt.methods.nrmse import heldout_pass
from kvt.models.base import Placement
from kvt.stats.capture import Lookup, doc_slots, join_writes
from tests.fixtures.tiny_models import build
from tests.perf_eq.stage1_r4_test import candidates
from tests.stage1.stage1_helpers import context, docset

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA side-stream copies")


def _trash(n: int = 6) -> None:
    """Allocate and overwrite device memory (the blocks just freed are reused first) without a host sync."""
    junk = [torch.full((1 << 22,), float("nan"), device="cuda") for _ in range(n)]
    for j in junk:
        j.mul_(3.0)
    del junk


def test_spill_survives_immediate_reuse() -> None:
    g = torch.Generator(device="cuda").manual_seed(0)
    xs = [torch.randn(2048, 1024, device="cuda", generator=g) for _ in range(6)]
    spill, got = rr._Spill(), []
    for x in xs:
        w = x @ x.T                    # produced on the compute stream, never synced
        got.append(spill(w))
        del w
        _trash()
    spill.join()
    for x, h in zip(xs, got, strict=True):
        assert torch.equal(h, (x @ x.T).cpu())


@pytest.fixture(scope="module")
def gpu_qwen(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    from kvt.models.gqa import GqaAdapter, load_text_model

    gpu = Placement(devices=("cuda:0",))
    fx = build("qwen3", tmp_path_factory.mktemp("tiny"))
    model, dmap = load_text_model(fx.spec, gpu, dtype=torch.bfloat16)
    return GqaAdapter.from_model(fx.spec, model, dmap, gpu), fx


def _cpu(slots: dict) -> dict:
    return {s: [None if t is None else t.cpu() for t in per] for s, per in slots.items()}


def test_slot_cache_write_survives_immediate_reuse(gpu_qwen) -> None:  # noqa: ANN001
    a, fx = gpu_qwen
    docs = [Doc(id=f"d{i}", ids=tuple(int(v) for v in fx.ids(300 + 17 * i, i)), family=None) for i in range(4)]
    look = Lookup(a, 2)
    for d in docs:
        look.slots([d])                                  # dropped at once: only the side copy holds them
        _trash()
    join_writes()
    warm = Lookup(a, 2)
    for d in docs:
        got = _cpu(warm.slots([d])[0])
        want = _cpu(doc_slots(a, torch.tensor([list(d.ids)]), stride=2))
        for s, per in want.items():
            for x, y in zip(per, got[s], strict=True):
                assert torch.equal(x, y), (d.id, s)
        pieces = [_cpu(p) for p in Lookup(a, 2).pieces(d.ids, 64)]
        for s, per in want.items():
            for layer, x in enumerate(per):
                assert torch.equal(torch.cat([p[s][layer] for p in pieces], dim=1), x), (d.id, s, layer)
    assert warm.hits == len(docs)


def test_gpu_chunked_heldout_pass_cached_equals_cold(gpu_qwen, tmp_path: Path,  # noqa: ANN001
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    a, _fx = gpu_qwen
    docs = docset(3, 3, lengths=(160, 131, 97), vocab=90)
    cands = candidates(context(a, a, docs, tmp_path / "fit"))
    monkeypatch.setattr(nrmse, "capture_chunk", lambda *args, **kw: 32)
    cold = heldout_pass(cands, context(a, a, docs, tmp_path / "cold"), tag="t", nll=True)
    join_writes()
    warm = heldout_pass(cands, context(a, a, docs, tmp_path / "warm"), tag="t", nll=True)
    for k in cands:
        assert warm[k].sums == cold[k].sums and warm[k].nlls == cold[k].nlls, k
