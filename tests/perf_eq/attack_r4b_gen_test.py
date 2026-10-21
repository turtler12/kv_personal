"""Round-4 adversarial checks of the gen-eval changes (CPU, fp32 tiny Qwen3, paged ``GqaDecodeState``).

The engine under pool pressure: three documents (a whole number of pages, under one page, a ragged multi-page one)
with native or identity-mapped prefixes built straight into pages in pieces of a small fill limit, a pool of a few
pages so cached prefixes are reclaimed and rebuilt and rows are preempted, mixed with prefix-free prompts. Greedy rows
must equal the plain prompts decoded with an ample pool, for "auto" and fixed slot counts.
"""

from __future__ import annotations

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


def _identity(a: ModelAdapter) -> SlotMap:
    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=torch.eye(s.width), x_mean=None, y_mean=None) for s in a.cache.slots for t in s.layers]
    ident = a.spec.identity()
    return SlotMap(source=ident, receiver=ident, n_target_layers=a.cache.n_layers, layers=tuple(layers), meta={})


def _req(rid: str, prompt: list[int], max_new: int, prefix: object = None) -> GenRequest:
    return GenRequest(row_id=rid, prompt_ids=tuple(prompt), messages=None, thinking=False, max_new=max_new,
                      sampling=None, seed=item_seed(0, rid), stop_ids=frozenset(), prefix=prefix)  # type: ignore[arg-type]


def _run(a: ModelAdapter, reqs: list[GenRequest], slots: int | str) -> dict[str, list[int]]:
    gen = LocalGenerator.from_adapter(a, speed=SpeedConfig(ring_slots=slots, cuda_graphs=False),
                                      loop=load_globals().loop)
    out: dict[str, list[int]] = {}
    gen.run(reqs, lambda r: out.__setitem__(r.row_id, list(r.ids)), done=frozenset())
    gen.close()
    return out


@pytest.mark.parametrize("kind", ["native", "mapped"])
@pytest.mark.parametrize("slots", ["auto", 4])
def test_engine_under_pool_pressure_equals_plain(qwen3: ModelAdapter, monkeypatch: pytest.MonkeyPatch, kind: str,
                                                 slots: int | str) -> None:
    g = torch.Generator().manual_seed(7)
    vocab = int(qwen3.model.get_output_embeddings().weight.shape[0])

    def ids(n: int) -> list[int]:
        return torch.randint(22, vocab, (n,), generator=g).tolist()

    docs = {"a": ids(2 * PAGE), "b": ids(PAGE - 3), "c": ids(3 * PAGE + 5)}
    pre = {k: (NativePrefix(f"doc-{k}", tuple(d)) if kind == "native" else
               MappedPrefix(f"doc-{k}", tuple(d), source=qwen3, slot_map=_identity(qwen3), map_dtype="fp32"))
           for k, d in docs.items()}
    plain, shared = [], []
    for i in range(9):
        k = "abc"[i % 3]
        tail = ids(1 + 3 * i)
        plain.append(_req(f"{k}{i}", docs[k] + tail, 14))
        shared.append(_req(f"{k}{i}", docs[k] + tail, 14, pre[k]))
    free = [_req(f"free{i}", ids(5 + 40 * i), 10) for i in range(3)]
    want = _run(qwen3, plain + free, "auto")

    t = qwen3.cache.bytes_per_token()
    step = vocab * (qwen3.dtype.itemsize + 8)
    build = max(sum(p.build_bytes().values()) for p in pre.values())       # a mapped build's source cache
    monkeypatch.setattr(padded, "room_bytes", lambda d: 9 * PAGE * t + 16 * step + build)   # ~9 pages
    monkeypatch.setattr(padded, "fill_limits", lambda a: (40, 10 ** 9))
    eng_stats: list[dict] = []
    real_close = LocalGenerator.close

    def close(self):  # noqa: ANN001, ANN202
        eng = getattr(self, "_engine", None) or getattr(self, "engine", None)
        if eng is not None:
            eng_stats.append(dict(getattr(eng, "stats", {})))
        return real_close(self)

    monkeypatch.setattr(LocalGenerator, "close", close)
    got = _run(qwen3, shared + free, slots)
    assert got == want
    st = eng_stats[0]
    assert st["prefix_builds"] > 3 or st["preempted"] > 0, st     # the pool really ran short
