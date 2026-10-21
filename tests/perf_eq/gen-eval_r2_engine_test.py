"""Round 2 gen-eval: the device-side decode loop (per-slot sampling on the device, one step of host lookahead, refills
written straight into the slot by ``extend``) draws the same tokens as the round-1 engine (host ``pick`` per step,
batch-1 ``prefill`` + ``insert`` per refill).

fp32 tiny Qwen3 (ring engine, ``GqaDecodeState``) and the fake MLA adapter (padded engine): sampled rows of two
profiles mixed with greedy rows, stop ids, different budgets, refills, document-prefix requests, slot counts 1 / 3 / 8
and the reversed request order. Every scenario must reproduce the token ids and finish reasons that the round-1 engine
produced (``tests/golden/gen-eval_r2/engine.json``, written by running this file as a script before the change)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from kvt.config.load import load_globals
from kvt.config.schema import Sampling, SpeedConfig
from kvt.engine.base import item_seed
from kvt.gen.base import GenRequest
from kvt.gen.local import LocalGenerator
from kvt.models.base import ModelAdapter, NativeCache, Placement
from tests.fakes.fake_adapter import FakeConfig, FakeMlaAdapter
from tests.fixtures.tiny_models import build

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "gen-eval_r2" / "engine.json"
CPU = Placement(devices=("cpu",))
THINK = Sampling(temperature=0.6, top_p=0.95, top_k=20)
NOTHINK = Sampling(temperature=0.7, top_p=0.8, top_k=12)
STOP = frozenset({20, 21})


@dataclass
class _Prefix:
    key: str
    length: int
    ids: tuple[int, ...]

    def build(self, receiver: ModelAdapter) -> NativeCache:
        return receiver.prefill(torch.tensor([self.ids], device=receiver.input_device)).cache


def _qwen3(tmp: Path) -> ModelAdapter:
    from kvt.models.gqa import GqaAdapter, load_text_model

    fx = build("qwen3", tmp)
    model, dmap = load_text_model(fx.spec, CPU, dtype=torch.float32)
    return GqaAdapter.from_model(fx.spec, model, dmap, CPU)


def _requests(vocab: int) -> list[GenRequest]:
    g = torch.Generator().manual_seed(11)

    def ids(n: int) -> list[int]:
        return torch.randint(22, vocab, (n,), generator=g).tolist()

    doc = ids(40)
    prefix = _Prefix("doc", len(doc), tuple(doc))
    profiles = (THINK, None, NOTHINK)
    out = []
    for i, (n, m) in enumerate([(5, 24), (17, 9), (3, 30), (28, 2), (11, 1), (8, 40), (13, 17), (21, 6)]):
        out.append(GenRequest(row_id=f"r{i}", prompt_ids=tuple(ids(n)), messages=None, thinking=False, max_new=m,
                              sampling=profiles[i % 3], seed=item_seed(0, str(i)),
                              stop_ids=STOP if i % 2 else frozenset()))
    for j in range(4):
        out.append(GenRequest(row_id=f"d{j}", prompt_ids=tuple(doc + ids(3 + 2 * j)), messages=None, thinking=False,
                              max_new=10 + 5 * j, sampling=profiles[j % 3], seed=item_seed(0, f"d{j}"),
                              stop_ids=STOP, prefix=prefix))
    return out


def _run(adapter: ModelAdapter, reqs: list[GenRequest], slots: int) -> dict[str, list]:
    gen = LocalGenerator.from_adapter(adapter, speed=SpeedConfig(ring_slots=slots, cuda_graphs=False),
                                      loop=load_globals().loop)
    out: dict[str, list] = {}
    gen.run(reqs, lambda r: out.__setitem__(r.row_id, [list(r.ids), r.finish]), done=frozenset())
    gen.close()
    return out


def _adapters(tmp: Path) -> dict[str, ModelAdapter]:
    return {"qwen3": _qwen3(tmp), "fake_mla": FakeMlaAdapter.build(FakeConfig(family="mla_dsa", seed=3, vocab=61))}


@pytest.mark.parametrize("name", ["qwen3", "fake_mla"])
def test_engine_tokens_match_round1(name: str, tmp_path: Path) -> None:
    want = json.loads(GOLDEN.read_text())[name]
    a = _adapters(tmp_path)[name]
    vocab = int(a.model.get_output_embeddings().weight.shape[0]) if name == "qwen3" else a.cfg.vocab
    reqs = _requests(vocab)
    for slots, order in ((3, reqs), (1, reqs), (8, reqs), (3, list(reversed(reqs)))):
        assert _run(a, order, slots) == want, f"{name}: slots {slots}"


@pytest.mark.parametrize("family", ["qwen3", "ernie4_5"])
def test_fill_equals_full_forward(family: str, tmp_path: Path) -> None:
    """``GqaDecodeState.fill``: k right-padded prompts in one forward, written over a used slot, give each prompt's
    full-forward logits; the next step on the filled slots sees exactly their prompts."""
    from kvt.models.gqa import GqaAdapter, load_text_model
    from tests.models_gqa.conftest import rel

    fx = build(family, tmp_path)
    model, dmap = load_text_model(fx.spec, CPU, dtype=torch.float32)
    a = GqaAdapter.from_model(fx.spec, model, dmap, CPU)
    ds = a.new_decode_state(4, 64)
    ds.insert(1, a.prefill(fx.ids(20, 4)[None]).cache, 20)       # slot 1 is in use before the fill replaces it
    prompts = {0: fx.ids(9, 1), 1: fx.ids(30, 2), 3: fx.ids(1, 3)}
    got = ds.fill(list(prompts), list(prompts.values()))
    ref = fx.reference(torch.float32)
    feed = torch.tensor([21, 22, 0, 23])
    step = ds.step(feed, torch.tensor([True, True, False, True]))
    with torch.no_grad():
        for b, (slot, p) in enumerate(prompts.items()):
            assert rel(got[b], ref(input_ids=p[None]).logits[0, -1]) <= 1e-5, (family, slot)
            nxt = ref(input_ids=torch.cat([p, feed[slot:slot + 1]])[None]).logits[0, -1]
            assert rel(step[slot], nxt) <= 1e-5, (family, slot)
    assert ds.lengths().tolist() == [10, 31, 0, 2]
    # tails after one document prefix inserted into several slots (questions of one document)
    doc = fx.ids(40, 5)
    cache = a.prefill(doc[None]).cache
    tails = {2: fx.ids(7, 6), 0: fx.ids(3, 7), 3: fx.ids(12, 8)}
    for slot in tails:
        ds.insert(slot, cache, 40)
    got = ds.fill(list(tails), list(tails.values()), 40)
    with torch.no_grad():
        for b, (slot, t) in enumerate(tails.items()):
            assert rel(got[b], ref(input_ids=torch.cat([doc, t])[None]).logits[0, -1]) <= 1e-5, (family, slot)
    assert ds.lengths().tolist() == [43, 31, 47, 52]
    one = ds.extend(1, fx.ids(4, 9))                                 # one row on top of slot 1's own columns
    with torch.no_grad():
        full = ref(input_ids=torch.cat([prompts[1], feed[1:2], fx.ids(4, 9)])[None]).logits[0, -1]
    assert rel(one, full) <= 1e-5


@pytest.mark.parametrize("name", ["glm4_moe_lite", "glm_moe_dsa"])
def test_mla_fill_equals_native_prefill(name: str, tmp_path: Path) -> None:
    """``MlaDecodeState.fill``: k right-padded prompts (or tails after one inserted document prefix) in one forward,
    written over a used slot, give each prompt's native-prefill logits; ``extend`` is a one-row fill."""
    from tests.models_mla.mla_helpers import load, rel

    fx = build(name, tmp_path)
    a = load(fx, fp32=True)
    ds = a.new_decode_state(4, 64)
    with torch.no_grad():
        ds.insert(1, a.prefill(fx.ids(20, 4)[None]).cache, 20)    # slot 1 is in use before the fill replaces it
        prompts = {0: fx.ids(9, 1), 1: fx.ids(30, 2), 3: fx.ids(1, 3)}
        got = ds.fill(list(prompts), list(prompts.values()))
        for b, p in enumerate(prompts.values()):
            assert rel(got[b], a.prefill(p[None]).logits[0, -1].float()) <= 1e-4, (name, b)
        assert ds.lengths().tolist() == [9, 30, 0, 1]
        doc = fx.ids(40, 5)
        cache = a.prefill(doc[None]).cache
        tails = {2: fx.ids(7, 6), 0: fx.ids(3, 7), 3: fx.ids(12, 8)}
        for slot in tails:
            ds.insert(slot, cache, 40)
        got = ds.fill(list(tails), list(tails.values()), 40)
        for b, t in enumerate(tails.values()):
            assert rel(got[b], a.prefill(torch.cat([doc, t])[None]).logits[0, -1].float()) <= 1e-4, (name, b)
        one = ds.extend(2, fx.ids(4, 9))
        full = a.prefill(torch.cat([doc, tails[2], fx.ids(4, 9)])[None]).logits[0, -1].float()
        assert rel(one, full) <= 1e-4
    assert ds.lengths().tolist() == [43, 30, 51, 52]


def test_fill_groups() -> None:
    from kvt.engine.padded import fill_groups

    lim = (100, 1000)                                               # (new tokens, rows x keys)
    assert fill_groups([5, 3, 9], 0, lim) == [[1, 0, 2]]
    assert fill_groups([101, 10], 0, lim) == [[1], [0]]
    assert fill_groups([50, 50, 50], 0, lim) == [[0, 1], [2]]
    assert fill_groups([10, 10, 10], 490, lim) == [[0, 1], [2]]    # two rows of a long prefix per forward


def test_fill_limits_follow_free_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The refill limits scale with the free memory the shared probe reports (portable: no H200 constant)."""
    from kvt.engine import padded

    a = FakeMlaAdapter.build(FakeConfig(family="mla_dsa", seed=3, vocab=61))
    monkeypatch.setattr(padded, "free_bytes", lambda d: 1 << 30)
    small = padded.fill_limits(a)
    monkeypatch.setattr(padded, "free_bytes", lambda d: 8 << 30)
    big = padded.fill_limits(a)
    assert big[1] == pytest.approx(8 * small[1], rel=1e-3) and big[0] >= small[0] >= 1


if __name__ == "__main__":   # write the goldens with the engine BEFORE the change
    import tempfile

    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    gd = {}
    with tempfile.TemporaryDirectory() as d:
        for name, a in _adapters(Path(d)).items():
            vocab = int(a.model.get_output_embeddings().weight.shape[0]) if name == "qwen3" else a.cfg.vocab
            gd[name] = _run(a, _requests(vocab), 3)
    GOLDEN.write_text(json.dumps(gd))
    print({k: sum(len(v[0]) for v in rows.values()) for k, rows in gd.items()},
          {k: sum(v[1] == "stop" for v in rows.values()) for k, rows in gd.items()})
    sys.exit(0)
