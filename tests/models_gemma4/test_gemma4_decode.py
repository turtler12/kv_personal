"""Gemma-4 paged decode (``kvt/models/gemma4_decode.py``, the window / ring kernels of ``kvt/models/paged.py``) on the
tiny random Gemma-4 text models of ``test_gemma4.py`` (sliding window 8), CPU float32 against HF's own forward (sdpa,
its own causal / sliding masks); plus, on a CUDA device, the Triton window / ring / wide-head kernels against the
reference and a CUDA-graph-captured step against HF.

Checks: the reference window / ring attention equals dense masked attention; fills of different lengths and 290
teacher-forced steps (the sliding window crossed, the 2-page ring wrapped twice, an idle row) equal HF at every
position; a document prefix built from token pieces and from mapped cache pieces (positions not starting at 0, sliding
tails only), shared into two slots with one multi-row tail fill, re-shared after its building slot was reused, and a
row moved to another slot, all equal HF.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from tests.models_gemma4.test_gemma4 import CONFIGS, W, _ids, _model, _rel, _spec, tiny_adapter

TOL = 1e-4


@pytest.fixture(params=list(CONFIGS))
def adapter(tmp_path: Path, request: pytest.FixtureRequest):  # noqa: ANN201
    return tiny_adapter(tmp_path, request.param)


def _hf_all(a, toks: list[int]) -> torch.Tensor:  # noqa: ANN001
    """HF's own forward (sdpa, its own masks, no cache) of ``toks``: soft-capped logits [T, V] fp32."""
    from kvt.models.gqa import _attn_impl

    dev = a.input_device
    with torch.no_grad(), _attn_impl(a.model, "sdpa"):
        return a.model(input_ids=torch.tensor([toks], device=dev), use_cache=False).logits[0].float()


# ------------------------------------------------------------------------------------------------- kernel reference
def _dense(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """q [Hq, D] on k / v [n_kv, n, D]: plain softmax attention, fp32."""
    hk = k.shape[0]
    s = (q.reshape(hk, -1, q.shape[-1]) @ k.transpose(1, 2)) * scale
    return (torch.softmax(s, -1) @ v).reshape(q.shape)


@pytest.mark.parametrize(("window", "ring_on"), [(0, False), (40, False), (40, True)])
def test_reference_window_ring(window: int, ring_on: bool) -> None:
    """The reference path with a sliding window (and a circular page table) equals dense attention on each slot's
    last ``window`` tokens (lengths 1, 39, 41, 300: inside, at and past the window, past the ring's 2 pages)."""
    from kvt.models.paged import PAGE, _reference, ring

    gen = torch.Generator().manual_seed(0)
    hk, g, d, lens = 2, 3, 16, (1, 39, 41, 300)
    r = ring(window) if ring_on else 0
    cols = r or -(-max(lens) // PAGE)
    pool_k, pool_v = (torch.randn(1 + len(lens) * cols, hk, PAGE, d, generator=gen) for _ in range(2))
    meta = torch.zeros(len(lens), 2 + cols, dtype=torch.int32)
    seqs = []
    for b, n in enumerate(lens):
        meta[b, 0] = n
        meta[b, 2:] = torch.arange(1 + b * cols, 1 + (b + 1) * cols)
        kk, vv = torch.randn(hk, n, d, generator=gen), torch.randn(hk, n, d, generator=gen)
        for t in range(n):                       # write token t where the layout puts it (later tokens overwrite)
            j = t // PAGE
            page = int(meta[b, 2 + (j % r if r else j)])
            pool_k[page, :, t % PAGE], pool_v[page, :, t % PAGE] = kk[:, t], vv[:, t]
        seqs.append((kk, vv))
    q = torch.randn(len(lens), hk * g, d, generator=gen)
    got = _reference(q, pool_k, pool_v, meta, 0.25, window, r)
    for b, n in enumerate(lens):
        lo = max(0, n - window) if window else 0
        kk, vv = seqs[b]
        ref = _dense(q[b], kk[:, lo:n], vv[:, lo:n], 0.25)
        assert _rel(got[b], ref) < 1e-5, (b, n)


# ------------------------------------------------------------------------------------------------- state vs HF
def _steps(st, a, seqs: dict[int, list[int]], held: dict[int, int], n_slots: int, n: int,  # noqa: ANN001
           refs: dict[int, torch.Tensor]) -> None:
    """``n`` teacher-forced steps: slot s feeds ``seqs[s][held[s]]`` (rows without a sequence idle); each output row
    equals HF's logits at that position (``refs[s]`` = HF over the whole sequence)."""
    for _ in range(n):
        active = torch.tensor([s in seqs and held[s] < len(seqs[s]) for s in range(n_slots)])
        tok = torch.tensor([seqs[s][held[s]] if bool(active[s]) else 0 for s in range(n_slots)])
        for s in range(n_slots):
            if bool(active[s]):
                assert st.reserve(s, held[s] + 1)
        out = st.step(tok.to(a.input_device), active.to(a.input_device))
        for s in range(n_slots):
            if bool(active[s]):
                assert _rel(out[s], refs[s][held[s]]) < TOL, (s, held[s])
                held[s] += 1


def test_long_rows_match_hf(adapter) -> None:  # noqa: ANN001
    """Two rows (prompts of 140 and 5 tokens) filled in one forward and stepped to 300 tokens, a third slot idle:
    every logit row equals HF's forward (the window W = 8 crossed, the 2-page sliding ring wrapped)."""
    st = adapter.new_decode_state(3, 320, pool_pages=8)
    seqs = {0: _ids(300, 20).tolist(), 1: _ids(300, 21).tolist()}
    refs = {s: _hf_all(adapter, seqs[s]) for s in seqs}
    held = {0: 140, 1: 5}
    got = st.fill([0, 1], [torch.tensor(seqs[0][:140]), torch.tensor(seqs[1][:5])])
    for j, s in enumerate((0, 1)):
        assert _rel(got[j], refs[s][held[s] - 1]) < TOL
    _steps(st, adapter, seqs, held, 3, 295, refs)
    assert st.lengths().tolist()[:2] == [300, 300]


@dataclass
class _IdsPrefix:
    key: str
    ids: tuple[int, ...]

    @property
    def length(self) -> int:
        return len(self.ids)

    def pieces(self, receiver, chunk: int):  # noqa: ANN001, ANN201
        yield from torch.tensor(self.ids, dtype=torch.long).split(chunk)

    def build_bytes(self, receiver) -> dict:  # noqa: ANN001
        return {}


@dataclass
class _CachePrefix:
    """Identity-mapped native slots of ``ids``, as cache pieces of 6, 14 and the rest positions (``from_slots`` at
    positions that do not start at 0: full layers whole, sliding layers their last W - 1)."""

    key: str
    ids: tuple[int, ...]

    @property
    def length(self) -> int:
        return len(self.ids)

    def pieces(self, receiver, chunk: int):  # noqa: ANN001, ANN201
        s = receiver.to_slots(receiver.prefill(torch.tensor([self.ids])).cache)
        mapped = {x.name: s[x.name] for x in receiver.cache.slots if x.mapped}
        for a, b in ((0, 6), (6, 20), (20, len(self.ids))):
            sub = {k: [None if t is None else t[:, a:b] for t in v] for k, v in mapped.items()}
            yield receiver.from_slots(sub, positions=torch.arange(a, b), dtype=receiver.dtype, frozen=False)


@pytest.mark.parametrize("kind", ["ids", "cache"])
def test_shared_prefix_matches_hf(adapter, kind: str) -> None:  # noqa: ANN001
    """A 30-token document prefix built into slot 0 (token pieces of 8, or mapped cache pieces), shared into slots 1
    and 2 with one multi-row fill of their tails (5 and 9 tokens), 12 steps; then slot 0 (its ring set given to the
    prefix) shares it again after an eviction, and slot 2 moves to slot 3: every logit row equals HF's forward."""
    st = adapter.new_decode_state(4, 96, pool_pages=12)
    pre = tuple(_ids(30, 30).tolist())
    prov = _IdsPrefix("doc", pre) if kind == "ids" else _CachePrefix("doc", pre)
    st.build_prefix(0, prov, 8)
    assert st.has_prefix("doc")
    tails = {1: _ids(5, 31).tolist(), 2: _ids(9, 32).tolist()}
    seqs = {s: list(pre) + tails[s] + _ids(20, 40 + s).tolist() for s in tails}
    refs = {s: _hf_all(adapter, seqs[s]) for s in seqs}
    for s in tails:
        assert st.share(s, "doc") == 30
    got = st.fill([1, 2], [torch.tensor(tails[1]), torch.tensor(tails[2])], 30)
    held = {s: 30 + len(tails[s]) for s in tails}
    for j, s in enumerate((1, 2)):
        assert _rel(got[j], refs[s][held[s] - 1]) < TOL
    _steps(st, adapter, seqs, held, 4, 12, refs)
    # slot 0 again: a fresh share of the cached prefix (its ring set is the one slot 0 built it in)
    st.evict(0)
    seqs[0] = list(pre) + _ids(15, 50).tolist()
    refs[0] = _hf_all(adapter, seqs[0])
    st.share(0, "doc")
    held[0] = 30 + 3
    assert _rel(st.extend(0, torch.tensor(seqs[0][30:33])), refs[0][32]) < TOL
    # slot 2 moves to the free slot 3 (the engine's compaction moves rows to lower slots; any free slot works)
    st.move([2], [3])
    seqs[3], refs[3], held[3] = seqs.pop(2), refs.pop(2), held.pop(2)
    _steps(st, adapter, seqs, held, 4, 8, refs)


def test_ring_sets_run_short(adapter) -> None:  # noqa: ANN001
    """2 slots = 3 ring sets: prefix A built in slot 0 and shared into slot 1, then prefix B built in slot 0 takes A's
    ring (A, still read by slot 1, is no longer shareable); slot 1 keeps decoding exactly; A is built again after
    slot 1 left (the retired entry is dropped) and shared."""
    st = adapter.new_decode_state(2, 96, pool_pages=8)
    pa, pb = tuple(_ids(20, 80).tolist()), tuple(_ids(25, 81).tolist())
    st.build_prefix(0, _IdsPrefix("A", pa), 8)
    seqs = {1: list(pa) + _ids(20, 82).tolist()}
    refs = {1: _hf_all(adapter, seqs[1])}
    st.share(1, "A")
    held = {1: 20}
    _steps(st, adapter, seqs, held, 2, 4, refs)
    st.build_prefix(0, _IdsPrefix("B", pb), 8)
    assert st.has_prefix("B") and not st.has_prefix("A")
    seqs[0] = list(pb) + _ids(10, 83).tolist()
    refs[0] = _hf_all(adapter, seqs[0])
    st.share(0, "B")
    held[0] = 25
    _steps(st, adapter, seqs, held, 2, 8, refs)
    st.evict(1)
    st.build_prefix(1, _IdsPrefix("A", pa), 8)
    assert st.has_prefix("A")
    st.share(1, "A")
    seqs[1], held[1] = list(pa) + _ids(10, 84).tolist(), 20
    refs[1] = _hf_all(adapter, seqs[1])
    _steps(st, adapter, seqs, held, 2, 8, refs)


def test_insert_tail_cache(adapter) -> None:  # noqa: ANN001
    """``insert`` of a decoder cache (sliding layers hold only their last W - 1 tokens) at length 20, then steps."""
    st = adapter.new_decode_state(2, 64)
    seq = _ids(40, 60).tolist()
    ref = _hf_all(adapter, seq)
    adapter.record_inputs = False
    try:
        cache = adapter.prefill(torch.tensor([seq[:20]])).cache
    finally:
        adapter.record_inputs = True
    assert int(cache.layers[0].keys.shape[2]) == W - 1
    st.insert(1, cache, 20)
    _steps(st, adapter, {1: seq}, {1: 20}, 2, 20, {1: ref})


# ------------------------------------------------------------------------------------------------- engine
@pytest.mark.parametrize("slots", ["auto", 2])
def test_engine_greedy_matches_hf(adapter, slots: object) -> None:  # noqa: ANN001
    """The engine (``kvt.engine.padded`` paged path: pool sized from ``decode_bytes``, refills, a shared document
    prefix for two requests) decodes 24 greedy tokens per request; every token is HF's argmax after the request's
    prompt and the tokens before it (near ties allowed)."""
    from tests.gen.test_gen_engine import _req, _run

    pre = _ids(20, 90).tolist()
    prompts = [_ids(5, 91).tolist(), _ids(17, 92).tolist(), pre + _ids(4, 93).tolist(), pre + _ids(9, 94).tolist(),
               _ids(30, 95).tolist()]
    prefix = _IdsPrefix("doc", tuple(pre))
    reqs = [_req(f"r{i}", p, 24, prefix=prefix if p[:20] == pre else None) for i, p in enumerate(prompts)]
    res = _run(adapter, reqs, slots=slots)
    for i, p in enumerate(prompts):
        r = res[f"r{i}"]
        assert r.gen_tokens == 24, r
        ref = _hf_all(adapter, p + list(r.ids))
        for j, t in enumerate(r.ids):
            row = ref[len(p) - 1 + j]
            assert float(row.max() - row[t]) <= 1e-4 * float(row.abs().max()), (i, j)


# ------------------------------------------------------------------------------------------------- CUDA
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@cuda
def test_triton_window_ring_kernels() -> None:
    """The Triton own-pages kernel with a window over a ring (head dim 256) and with 512-wide heads equals the
    reference (``_check_wide``), and the plain GQA check still passes."""
    from kvt.models.paged import _check, _check_wide, _triton

    if _triton() is None:
        pytest.skip("no triton")
    dev = torch.device("cuda")
    assert _check_wide(dev) is None
    assert _check(dev) is None


@cuda
@pytest.mark.parametrize("name", list(CONFIGS))
def test_cuda_graph_step_matches_hf(tmp_path: Path, name: str) -> None:
    """A tiny model on CUDA (fp32: the kernels' IEEE path): eager steps, then the step captured as a CUDA graph and
    replayed across the window and the ring wrap; every logit row equals HF's forward on the same device."""
    from kvt.models.base import Placement
    from kvt.models.gemma4 import Gemma4Adapter

    a = Gemma4Adapter.from_model(_spec(tmp_path, name), _model(name).cuda(), {"": "cuda:0"},
                                 Placement(("cuda:0",)))
    st = a.new_decode_state(2, 320, pool_pages=6)
    assert st.graphable
    seq = _ids(300, 70).tolist()
    ref = _hf_all(a, seq)
    held = {0: 20}
    got = st.fill([0], [torch.tensor(seq[:20])])
    assert _rel(got[0], ref[19]) < 1e-3
    _steps(st, a, {0: seq}, held, 2, 3, {0: ref})                    # eager (also warms every kernel)
    feed = torch.zeros(2, dtype=torch.long, device="cuda")
    act = torch.tensor([True, False], device="cuda")
    assert st.reserve(0, 300)
    st.prepare()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        st.step(torch.zeros(2, dtype=torch.long, device="cuda"), torch.zeros(2, dtype=torch.bool, device="cuda"))
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = st.step(feed, act)
    for t in range(held[0], 300):
        feed[0] = seq[t]
        g.replay()
        assert _rel(out[0], ref[t]) < 1e-3, t
    assert int(st.lengths()[0]) == 300
