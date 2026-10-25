"""Round-4 adversarial checks on CUDA (skipped elsewhere): the slot cache's pinned reads, side-stream host copies and
prefetch on a real bf16 GPU adapter, and the GPU paged engine with prefixes built in pieces.

* capture_moments on the GPU: a warm run (every doc a hit, read through pinned buffers and non-blocking copies) is
  ``torch.equal`` to the cold run that wrote the entries while the GPU kept computing (side-stream copies);
* the chunked lockstep held-out pass on the GPU: cached == uncached exactly; chunked vs one piece at bf16 noise;
* engine on the GPU (CUDA graphs on): a mapped document prefix built in small pieces draws the greedy rows of the
  whole-prefix run, at bf16 noise (token agreement).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.models.base import Placement

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
GPU = Placement(devices=("cuda:0",))


@pytest.fixture(scope="module")
def qwen(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    from kvt.models.gqa import GqaAdapter, load_text_model
    from tests.fixtures.tiny_models import build

    fx = build("qwen3", tmp_path_factory.mktemp("tiny_gpu"))
    model, dmap = load_text_model(replace(fx.spec, context_max=1024), GPU)
    return GqaAdapter.from_model(replace(fx.spec, context_max=1024), model, dmap, GPU)


def test_gpu_cached_moments_equal_cold(qwen, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    from kvt.config.schema import SpeedConfig
    from kvt.stats.capture import capture_moments, join_writes
    from kvt.stats.moments import moment_tensors
    from kvt.store.checkpoint import Checkpoint
    from tests.stage1.stage1_helpers import docset, groups_of

    docs = docset(6, 0, lengths=(300, 257), vocab=90)
    route, groups = groups_of(qwen, qwen)
    speed = SpeedConfig(moments_device="cuda:0", moments_checkpoint_docs=2)

    def run(tag: str):  # noqa: ANN202
        m = capture_moments(qwen, qwen, docs, route, groups, stride=2, target_cov=False,
                            ckpt=Checkpoint("mom", {"f": 1}, root=tmp_path / tag), speed=speed, log=lambda s: None)
        join_writes()
        return {k: v.cpu() for k, v in moment_tensors(m.groups).items()}

    cold, warm = run("a"), run("b")
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot2"))
    again = run("c")
    for k, t in cold.items():
        assert torch.equal(warm[k], t), k
        assert torch.equal(again[k], t), k             # the GPU prefill is deterministic run to run


def test_gpu_chunked_heldout_cached_equals_uncached(qwen, tmp_path: Path,  # noqa: ANN001
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.methods import nrmse
    from kvt.methods.nrmse import heldout_pass
    from kvt.stats.capture import join_writes
    from tests.perf_eq.stage1_r4_test import candidates
    from tests.stage1.stage1_helpers import context, docset

    docs = docset(3, 3, lengths=(300, 211), vocab=90)
    cands = {k: m.to("cuda:0") for k, m in candidates(context(qwen, qwen, docs, tmp_path / "fit")).items()}
    whole = heldout_pass(cands, context(qwen, qwen, docs, tmp_path / "whole"), tag="t", nll=True)
    join_writes()
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot-chunked"))
    monkeypatch.setattr(nrmse, "capture_chunk", lambda *a, **k: 64)
    cold = heldout_pass(cands, context(qwen, qwen, docs, tmp_path / "cold"), tag="t", nll=True)
    join_writes()
    warm = heldout_pass(cands, context(qwen, qwen, docs, tmp_path / "warm"), tag="t", nll=True)
    for k in cands:
        assert warm[k].sums == cold[k].sums and warm[k].nlls == cold[k].nlls, k
        for s, (err, ref) in whole[k].sums.items():
            assert cold[k].sums[s][1] == pytest.approx(ref, rel=2e-2), (k, s)
            assert cold[k].sums[s][0] == pytest.approx(err, rel=5e-2), (k, s)
        assert cold[k].nlls == pytest.approx(whole[k].nlls, rel=5e-2, abs=5e-2)


def test_gpu_engine_mapped_prefix_in_pieces(qwen, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    from kvt.config.load import load_globals
    from kvt.config.schema import SpeedConfig
    from kvt.engine import padded
    from kvt.evals.arms import MappedPrefix
    from tests.perf_eq.attack_r4_engine_test import _req, identity_map

    g = torch.Generator().manual_seed(7)
    vocab = int(qwen.model.get_output_embeddings().weight.shape[0])
    doc = torch.randint(22, vocab, (333,), generator=g).tolist()
    pre = MappedPrefix("doc", tuple(doc), source=qwen, slot_map=identity_map(qwen), map_dtype="bf16")
    tails = [torch.randint(22, vocab, (2 + 3 * i,), generator=g).tolist() for i in range(6)]
    reqs = [_req(f"q{i}", doc + t, 16, pre) for i, t in enumerate(tails)]

    def run() -> dict[str, list[int]]:
        from kvt.gen.local import LocalGenerator

        gen = LocalGenerator.from_adapter(qwen, speed=SpeedConfig(cuda_graphs=True), loop=load_globals().loop)
        out: dict[str, list[int]] = {}
        gen.run(reqs, lambda r: out.__setitem__(r.row_id, list(r.ids)), done=frozenset())
        gen.close()
        return out

    want = run()
    monkeypatch.setattr(padded, "fill_limits", lambda a: (40, 10 ** 9))
    got = run()
    agree = sum(x == y for k in want for x, y in zip(want[k], got[k], strict=False))
    total = sum(len(v) for v in want.values())
    assert agree >= 0.8 * total, (agree, total)
    assert all(got[k][:2] == want[k][:2] for k in want)
