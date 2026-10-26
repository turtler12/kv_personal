"""Round 4 gen-eval: decode-state sizes from free memory, prefixes built straight into pages, long fills in pieces.

fp32 tiny Qwen3 on CPU (``GqaDecodeState`` pages, the gathered-keys reference path):

* a native or mapped prefix written into pages piece by piece (``PrefixProvider.pieces``, 7 / 64 / all tokens at a
  time) == the whole prefix cache copied in: the logits of the questions' fill and 3 greedy steps (rel 1e-5); an
  identity-mapped prefix == the native one;
* the engine with a mapped prefix never builds the whole mapped cache (the source prefills in pieces) and draws the
  same greedy rows as the plain prompts; long prompts and prefixes split into pieces of the fill limit draw the same
  rows as one forward;
* the pool and the "auto" slot count follow the room the shared helper reports, less the step's logits and a mapped
  build's source cache.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest
import torch

from kvt.config.load import load_globals
from kvt.config.schema import SpeedConfig
from kvt.engine import padded
from kvt.engine.base import item_seed
from kvt.evals.arms import MappedPrefix, NativePrefix
from kvt.gen.base import GenRequest
from kvt.gen.local import LocalGenerator
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models.base import ModelAdapter, Placement
from kvt.models.paged import PAGE
from tests.fixtures.tiny_models import build

CPU = Placement(devices=("cpu",))


@pytest.fixture(scope="module")
def qwen3(tmp_path_factory: pytest.TempPathFactory) -> ModelAdapter:
    from kvt.models.gqa import GqaAdapter, load_text_model

    fx = build("qwen3", tmp_path_factory.mktemp("tiny"))
    model, dmap = load_text_model(fx.spec, CPU, dtype=torch.float32)
    return GqaAdapter.from_model(replace(fx.spec, context_max=1024), model, dmap, CPU)


def identity_map(a: ModelAdapter) -> SlotMap:
    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=torch.eye(s.width), x_mean=None, y_mean=None) for s in a.cache.slots for t in s.layers]
    ident = a.spec.identity()
    return SlotMap(source=ident, receiver=ident, n_target_layers=a.cache.n_layers, layers=tuple(layers), meta={})


def _ids(g: torch.Generator, n: int, a: ModelAdapter) -> list[int]:
    return torch.randint(22, int(a.model.get_output_embeddings().weight.shape[0]), (n,), generator=g).tolist()


def _req(rid: str, prompt: list[int], max_new: int, prefix: object = None) -> GenRequest:
    return GenRequest(row_id=rid, prompt_ids=tuple(prompt), messages=None, thinking=False, max_new=max_new,
                      sampling=None, seed=item_seed(0, rid), stop_ids=frozenset(), prefix=prefix)  # type: ignore[arg-type]


def _run(a: ModelAdapter, reqs: list[GenRequest], slots: int | str = "auto") -> dict[str, list[int]]:
    gen = LocalGenerator.from_adapter(a, speed=SpeedConfig(ring_slots=slots, cuda_graphs=False),
                                      loop=load_globals().loop)
    out: dict[str, list[int]] = {}
    gen.run(reqs, lambda r: out.__setitem__(r.row_id, list(r.ids)), done=frozenset())
    gen.close()
    return out


def _decode(a: ModelAdapter, put, qs: list[list[int]], length: int) -> list[torch.Tensor]:  # noqa: ANN001
    """A prefix written into slot 3 by ``put(state)`` and kept, shared by slots 0..2; their questions' fill and three
    greedy steps."""
    ds = a.new_decode_state(4, length + 64, pool_pages=4 * ((length + 64) // PAGE + 2))
    with torch.no_grad():
        put(ds)
        for s in range(3):
            assert ds.share(s, "doc") == length
        logits = ds.fill([0, 1, 2], [torch.tensor(q) for q in qs], length)
        out = [logits]
        for _ in range(3):
            logits = ds.step(logits.argmax(-1), torch.ones(3, dtype=torch.bool))
            out.append(logits)
    return out


def _close(x: list[torch.Tensor], y: list[torch.Tensor], rel: float) -> None:
    for a, b in zip(x, y, strict=True):
        assert float((a - b).abs().max()) <= rel * float(b.abs().max())


def test_prefix_pieces_equal_one_build(qwen3: ModelAdapter) -> None:
    g = torch.Generator().manual_seed(1)
    doc = _ids(g, 2 * PAGE + 37, qwen3)
    qs = [_ids(g, 3 + 4 * i, qwen3) for i in range(3)]
    native = NativePrefix("doc", tuple(doc))
    mapped = MappedPrefix("doc", tuple(doc), source=qwen3, slot_map=identity_map(qwen3), map_dtype="fp32")

    def whole(pre):  # noqa: ANN001, ANN202
        def put(ds):  # noqa: ANN001, ANN202
            ds.insert(3, pre.build(qwen3), len(doc))
            ds.adopt(3, "doc")
        return put

    ref = _decode(qwen3, whole(native), qs, len(doc))
    _close(_decode(qwen3, whole(mapped), qs, len(doc)), ref, 1e-5)   # identity map == native prefill
    for pre in (native, mapped):
        want = _decode(qwen3, whole(pre), qs, len(doc))
        for chunk in (7, 64, 10 ** 6):
            _close(_decode(qwen3, lambda ds, c=chunk, p=pre: ds.build_prefix(3, p, c), qs, len(doc)), want, 1e-5)


def test_pieces_hold_the_prefix_once(qwen3: ModelAdapter) -> None:
    """A built prefix takes exactly its own pages; the builder slot is free again."""
    doc = _ids(torch.Generator().manual_seed(2), 3 * PAGE + 5, qwen3)
    ds = qwen3.new_decode_state(2, 8 * PAGE, pool_pages=12)
    with torch.no_grad():
        ds.build_prefix(1, NativePrefix("doc", tuple(doc)), 50)
    assert ds.has_prefix("doc") and ds.available() == 12 and len(ds._free) == 8 and not ds._slots[1].pages


def test_engine_builds_mapped_prefixes_in_pieces(qwen3: ModelAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine's mapped prefixes go through the source's streamed capture in pieces of about the fill limit (never
    the whole mapped cache) and draw the greedy rows of the plain prompts; long prompts fill in pieces too."""
    from kvt.evals import arms
    from kvt.models.gqa import GqaAdapter
    from kvt.models.gqa_decode import GqaDecodeState

    g = torch.Generator().manual_seed(3)
    doc = _ids(g, 150, qwen3)
    pre = MappedPrefix("doc", tuple(doc), source=qwen3, slot_map=identity_map(qwen3), map_dtype="fp32")
    tails = [_ids(g, 2 + 3 * i, qwen3) for i in range(4)]
    plain = [_req(f"q{i}", doc + t, 12) for i, t in enumerate(tails)] + [_req("long", _ids(g, 140, qwen3), 9)]
    shared = [_req(f"q{i}", doc + t, 12, pre) for i, t in enumerate(tails)] + [plain[-1]]
    want = _run(qwen3, plain)

    chunks: list[int] = []
    extends: list[int] = []
    capture, extend = GqaAdapter.capture_chunks, GqaDecodeState.extend
    monkeypatch.setattr(padded, "fill_limits", lambda a: (24, 10 ** 9))
    monkeypatch.setattr(arms, "mapped_prefix", lambda *a, **k: pytest.fail("whole mapped prefix built"))
    monkeypatch.setattr(GqaAdapter, "capture_chunks",
                        lambda self, ids, *, stride, chunk: chunks.append(chunk) or capture(self, ids, stride=stride,
                                                                                         chunk=chunk))
    monkeypatch.setattr(GqaDecodeState, "extend",
                        lambda self, slot, ids: extends.append(len(ids)) or extend(self, slot, ids))
    assert _run(qwen3, shared) == want
    assert chunks and max(chunks) <= 24 and extends and max(extends) <= 24 and sum(extends) == 140


def test_pool_and_slots_follow_the_room(qwen3: ModelAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    """Twice the room -> twice the pages and slots (rows of one page each); the step's logits and a mapped build's
    source cache come out of the pool."""
    eng = padded.PaddedEngine(qwen3, loop=None)
    run = [_req(f"r{i}", [30] * 100, 20) for i in range(64)]   # one page per row
    t = qwen3.cache.bytes_per_token()
    v = int(qwen3.model.get_output_embeddings().weight.shape[0])
    step = v * (qwen3.dtype.itemsize + 8)
    got = {}
    for pages in (16, 32):
        monkeypatch.setattr(padded, "room", lambda d, p=pages: p * PAGE * t + 64 * step)
        got[pages] = eng._pool(run, 1024, None, None)
    assert got[16] == (16, 16 + (64 - 16) * step // (PAGE * t)) and got[32][0] == 32
    pre = MappedPrefix("doc", tuple([30] * 90), source=qwen3, slot_map=identity_map(qwen3), map_dtype="bf16")
    held = 90 * qwen3.capture_bytes()[0]
    assert pre.build_bytes(qwen3) == {torch.device("cpu"): held}
    plain = padded.kv_budget_bytes(qwen3, run, 8)
    assert padded.kv_budget_bytes(qwen3, [*run, _req("m", [30] * 100, 4, pre)], 8) == plain - held
    assert padded.kv_budget_bytes(qwen3, run, 16) == plain - 8 * step


def test_pieces_of_a_native_prefix_are_its_ids(qwen3: ModelAdapter) -> None:
    pre = NativePrefix("d", tuple(range(30, 60)))
    parts: Iterator[torch.Tensor] = pre.pieces(qwen3, 7)   # type: ignore[assignment]
    assert [p.tolist() for p in parts] == [list(range(a, min(a + 7, 60))) for a in range(30, 60, 7)]
    assert pre.build_bytes(qwen3) == {}
