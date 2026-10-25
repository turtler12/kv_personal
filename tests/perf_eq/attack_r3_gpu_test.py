"""Round-3 adversarial checks on CUDA (skipped elsewhere): the paths the CPU suites cannot reach.

* stage-2 packing: flash varlen (``_packed_attention``) vs an fp32 per-segment lower-right-causal reference, ragged
  segments (1-token queries, queries shorter than keys, GQA), forward AND input gradients;
* stage-2 packing end to end on a bf16 tiny Qwen3 on the GPU: packed losses / grads / held-out KLs == one example per
  forward up to bf16 noise;
* gen paged decode: the Triton kernels with the shared-prefix (cascade) groups forced on == groups off == a full
  forward, prefixes page-aligned and not, with an evict + ``move`` compaction between steps;
* fused element-wise forwards (``fuse_elementwise``): repeatable bit for bit (the teacher memo relies on it) across
  interleaved shapes, and close to the eager model.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEV = "cuda:0"


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


# ------------------------------------------------------------------------------------------------- packed attention
def _reference(q, k, v, ql, kl, scale):  # noqa: ANN001, ANN202
    outs, a, b = [], 0, 0
    grp = q.shape[1] // k.shape[1]
    for nq, nk in zip(ql, kl, strict=True):
        qs = q[0, :, a:a + nq].float()
        ks = k[0, :, b:b + nk].float().repeat_interleave(grp, 0)
        vs = v[0, :, b:b + nk].float().repeat_interleave(grp, 0)
        s = qs @ ks.transpose(-1, -2) * scale
        keep = torch.arange(nk, device=q.device)[None, :] <= torch.arange(nq, device=q.device)[:, None] + (nk - nq)
        s = s.masked_fill(~keep, float("-inf"))
        outs.append((s.softmax(-1) @ vs).transpose(0, 1))
        a, b = a + nq, b + nk
    return torch.cat(outs, 0)[None]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_packed_attention_matches_per_segment_reference(dtype: torch.dtype) -> None:
    from kvt.models.gqa import _packed_attention, _Packing

    ql, kl = [1, 7, 64, 3, 200, 1, 130], [1, 30, 64, 500, 200, 129, 130]
    hq, hk, d = 8, 2, 128
    g = torch.Generator(device=DEV).manual_seed(0)
    q = torch.randn(1, hq, sum(ql), d, device=DEV, generator=g).to(dtype).requires_grad_()
    k = torch.randn(1, hk, sum(kl), d, device=DEV, generator=g).to(dtype).requires_grad_()
    v = torch.randn(1, hk, sum(kl), d, device=DEV, generator=g).to(dtype).requires_grad_()

    def cu(lens: list[int]) -> torch.Tensor:
        return torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device=DEV)

    pk = _Packing(tuple(ql), tuple(kl), cu(ql), cu(kl))
    scale = d ** -0.5
    out = _packed_attention(SimpleNamespace(is_causal=True, num_key_value_groups=hq // hk), q, k, v, pk, scale)[0]
    q32, k32, v32 = (t.detach().float().requires_grad_() for t in (q, k, v))
    want = _reference(q32, k32, v32, ql, kl, scale)
    assert out.shape == want.shape
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    assert _rel(out, want) < tol
    w = torch.randn(want.shape, device=DEV, generator=g)
    (out.float() * w).sum().backward()
    (want * w).sum().backward()
    for got, ref in ((q, q32), (k, k32), (v, v32)):
        assert got.grad is not None and _rel(got.grad, ref.grad) < 3 * tol, (_rel(got.grad, ref.grad))


# ------------------------------------------------------------------------------------------------- packed stage 2
def _pair(tmp: Path, dtype: torch.dtype):  # noqa: ANN202
    from kvt.models.base import Placement
    from kvt.models.gqa import GqaAdapter
    from tests.fixtures.tiny_models import build

    tiny = build("qwen3", tmp / "tiny")
    pl = Placement((DEV,))
    return (GqaAdapter.from_model(tiny.spec, tiny.reference(dtype).to(DEV), {"": DEV}, pl),
            GqaAdapter.from_model(tiny.spec, tiny.reference(dtype).to(DEV), {"": DEV}, pl, train=True))


def test_packed_stage2_on_gpu_equals_one_example_per_forward(tmp_path: Path) -> None:
    from kvt.maps.trainable import TrainableMap
    from kvt.train.batching import PairObjective, Stage2Speed
    from kvt.train.teacher import TeacherCache
    from tests.stage2.conftest import distill_cfg, loss_cfg, toy_examples, toy_map, with_rows

    src, tgt = _pair(tmp_path, torch.bfloat16)
    ex = toy_examples(6, seed=6, vocab=97, prefix=(1, 60), cont=(4, 40))
    ex = (with_rows(ex[0], 2), ex[1], with_rows(ex[2], 1, 3), *ex[3:])
    one = Stage2Speed(recompute=False, src_cache_bytes=0)
    res = []
    for speed in (one, replace(one, pack_bytes=10 ** 15)):
        torch.manual_seed(0)
        tm = TrainableMap(toy_map(src, tgt), distill_cfg().adapter, [s.name for s in tgt.cache.slots if s.trainable],
                          device=DEV)
        g = torch.Generator().manual_seed(9)
        with torch.no_grad():
            for p in tm.parameters():
                p.add_((torch.randn(p.shape, generator=g) * 0.05).to(p.device))
        cfg = loss_cfg()
        obj = PairObjective(src, tgt, TeacherCache(gpu_gb=1, host_gb=1, disk_dir=None, device=DEV), teacher_topk=None,
                            speed=speed, device=DEV, memo_train=True)
        packs = obj.packs(ex)
        assert len(packs) == (len(ex) if speed is one else 1)
        with tgt.grad_context():
            vals = torch.cat([obj.losses([ex[i] for i in p], tm, cfg) for p in packs])
            vals.sum().backward()
        held = obj.heldout_kls(ex, tm)
        res.append((vals.detach().float().cpu(), [p.grad.float().cpu() for p in tm.parameters() if p.grad is not None],
                    torch.tensor(held)))
    (v1, g1, h1), (v2, g2, h2) = res
    assert _rel(v2, v1) < 3e-2, (v1, v2)
    assert _rel(h2, h1) < 3e-2, (h1, h2)
    assert len(g1) == len(g2) > 0
    for a, b in zip(g1, g2, strict=True):
        assert _rel(b, a) < 5e-2


# ------------------------------------------------------------------------------------------------- paged decode
@pytest.fixture(scope="module")
def qwen3_cuda(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    from kvt.models.base import Placement
    from kvt.models.gqa import GqaAdapter, load_text_model
    from tests.fixtures.tiny_models import build

    pl = Placement(devices=(DEV,))
    fx = build("qwen3", tmp_path_factory.mktemp("tiny"))
    model, dmap = load_text_model(fx.spec, pl, dtype=torch.float32)
    return GqaAdapter.from_model(replace(fx.spec, context_max=4096), model, dmap, pl)


def _decode(a, L: int, cascade: bool, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN001, ANN202
    """5 slots share a document prefix of ``L`` tokens, tails of 1..13 tokens, 4 fixed-input steps with an evict of slot
    1 and a move 4 -> 1 after step 2. Returns (per step the logits of each live row by row name, the full sequences,
    whether groups ran)."""
    from kvt.models import gqa_decode

    monkeypatch.setattr(gqa_decode, "CASCADE_L2", 0 if cascade else 10 ** 9)
    v = int(a.model.get_output_embeddings().weight.shape[0])
    g = torch.Generator().manual_seed(L)
    doc = torch.randint(22, v, (L + 3,), generator=g).tolist()
    tails = [torch.randint(22, v, (1 + 3 * s,), generator=g).tolist() for s in range(5)]
    feed = torch.randint(22, v, (4, 6), generator=g)
    ds = a.new_decode_state(6, 8 * 128, pool_pages=64)
    seqs = {f"r{s}": doc[:L] + tails[s] for s in range(5)}
    at = {f"r{s}": s for s in range(5)}            # row -> slot
    out: list[dict[str, torch.Tensor]] = []
    grouped = False
    with torch.no_grad():
        ds.insert(5, a.prefill(torch.tensor([doc[:L]], device=DEV)).cache, L)
        ds.adopt(5, "doc")   # slot 5's pages become the shared prefix
        for s in range(5):
            assert ds.share(s, "doc") == L
        fill = ds.fill(list(range(5)), [torch.tensor(t) for t in tails], L)
        out.append({f"r{s}": fill[s].cpu() for s in range(5)})
        for t in range(4):
            if t == 2:
                ds.evict(at.pop("r1"))
                ds.move([4], [1])
                at["r4"] = 1
            ids = torch.zeros(6, dtype=torch.long)
            active = torch.zeros(6, dtype=torch.bool)
            for r, s in at.items():
                ids[s] = int(feed[t, s])
                active[s] = True
                assert ds.reserve(s, len(seqs[r]) + 1)
                seqs[r] = seqs[r] + [int(feed[t, s])]
            logits = ds.step(ids.to(DEV), active.to(DEV))
            grouped |= ds._groups > 0
            out.append({r: logits[s].cpu() for r, s in at.items()})
    return out, seqs, grouped


@pytest.mark.parametrize("L", [3 * 128, 3 * 128 + 1, 3 * 128 - 1, 128])
def test_cascade_decode_equals_plain_and_a_full_forward(L: int, qwen3_cuda, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    on, seqs, grouped = _decode(qwen3_cuda, L, True, monkeypatch)
    off, seqs2, grouped2 = _decode(qwen3_cuda, L, False, monkeypatch)
    assert grouped and not grouped2 and seqs == seqs2
    for a, b in zip(on, off, strict=True):
        assert a.keys() == b.keys()
        for r in a:
            assert _rel(a[r], b[r]) < 1e-4, (r, _rel(a[r], b[r]))
    with torch.no_grad():
        for r, seq in seqs.items():
            if r in on[-1]:
                want = qwen3_cuda.model(torch.tensor([seq], device=DEV)).logits[0, -1].float().cpu()
                assert _rel(on[-1][r], want) < 1e-3, (r, _rel(on[-1][r], want))


# ------------------------------------------------------------------------------------------------- fused forwards
def test_fused_forward_is_repeatable_and_close_to_eager(tmp_path: Path) -> None:
    from kvt.models.base import Placement
    from kvt.models.gqa import GqaAdapter
    from tests.fixtures.tiny_models import build

    tiny = build("qwen3", tmp_path / "tiny")
    pl = Placement((DEV,))
    fused = GqaAdapter.from_model(tiny.spec, tiny.reference(torch.bfloat16).to(DEV), {"": DEV}, pl)
    eager = tiny.reference(torch.bfloat16).to(DEV)
    g = torch.Generator().manual_seed(2)
    a_ids = torch.randint(22, 90, (1, 333), generator=g).to(DEV)
    b_ids = torch.randint(22, 90, (1, 97), generator=g).to(DEV)
    with torch.no_grad():
        first = fused.prefill(a_ids, logits_to_keep=333).logits
        fused.prefill(b_ids, logits_to_keep=97)
        again = fused.prefill(a_ids, logits_to_keep=333).logits
        ref = eager(a_ids).logits
        ref32 = tiny.reference(torch.float32).to(DEV)(a_ids).logits
    assert torch.equal(first, again)
    assert _rel(first, ref32) <= max(1.5 * _rel(ref, ref32), 1e-3), (_rel(first, ref32), _rel(ref, ref32))
