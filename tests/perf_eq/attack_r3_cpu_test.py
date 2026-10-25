"""Round-3 adversarial checks (CPU): caches keyed on everything their value depends on, exact round trips, and the
paged engine under shared prefixes + preemption.

* ``step0_key`` must change when only the SOURCE prefix of a held-out example changes (corpus ``pair_shuffle =
  "cross_doc"`` null-map control: same docs, same base, only ``source_prefix`` differs; the step-0 KL differs);
* the stage-2 example cache round-trips every ``Example`` field and the data's sha / notes;
* the teacher memo's hidden rows give the forward's logits under a chunked prefill (``logits_to_keep`` > chunk);
* page-aligned / unaligned shared prefixes with a pool so small that rows are preempted == an ample pool == no prefix.
"""

from __future__ import annotations

import io
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kvt.data.base import Example
from kvt.evals.arms import NativePrefix


# ------------------------------------------------------------------------------------------------- stage 2: step 0
def _ctx() -> SimpleNamespace:
    spec = SimpleNamespace(identity=lambda: {"hf_id": "tiny", "revision": "0" * 40})
    return SimpleNamespace(ckpt=SimpleNamespace(fields={"base": "0123456789abcdef"}), src=SimpleNamespace(spec=spec),
                           tgt=SimpleNamespace(spec=spec))


def _held() -> list[Example]:
    return [Example(id=f"d{i}", prefix=tuple(range(10 + i, 30 + i)), cont=tuple(range(40, 48)), thinking=None,
                    group=f"d{i}") for i in range(3)]


def test_step0_key_changes_with_the_mask() -> None:
    from kvt.methods.kl_distill import step0_key
    from tests.stage2.conftest import distill_cfg, with_rows

    cfg, held = distill_cfg(), _held()
    other = [with_rows(held[0], 2), *held[1:]]
    assert step0_key(cfg, None, held, _ctx(), {}) != step0_key(cfg, None, other, _ctx(), {})  # type: ignore[arg-type]


def test_step0_key_changes_with_the_source_prefix() -> None:
    """The cross_doc control prefills doc (i + 1)'s prefix in the SOURCE: its step-0 held-out KL is not the plain
    run's, so it must not be served from the plain run's ``step0-<key>.json``."""
    from kvt.methods.kl_distill import step0_key
    from tests.stage2.conftest import distill_cfg

    cfg, held = distill_cfg(), _held()
    shuffled = [replace(e, source_prefix=held[(i + 1) % len(held)].prefix[: len(e.prefix)])
                for i, e in enumerate(held)]
    assert [e.source_ids for e in shuffled] != [e.source_ids for e in held]
    assert step0_key(cfg, None, held, _ctx(), {}) != step0_key(cfg, None, shuffled, _ctx(), {})  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------- iteration: examples
def test_stage2_examples_round_trip_every_field() -> None:
    import numpy as np

    from kvt.fit import _examples_npz, _read_examples
    from kvt.train.base import Stage2Data

    def ex(i: int, **kw: object) -> Example:
        return Example(id=f"e{i}", prefix=tuple(range(i, i + 3 + i)), cont=tuple(range(100 + i, 101 + 2 * i)),
                       thinking=kw.pop("thinking", None), group=f"g{i % 2}", **kw)  # type: ignore[arg-type]

    train = (ex(0), ex(1, thinking=True, loss_rows=(False, True)), ex(2, thinking=False),
             ex(3, source_prefix=(7, 7, 7, 7, 7, 7)), ex(4, loss_rows=(True, False, False, False, True)))
    held = (ex(5, source_prefix=tuple(range(50, 58)), loss_rows=(True,) + (False,) * 5), ex(6))
    data = Stage2Data(kind="corpus", train=train, heldout=held, inputs_key="k", sha="0123456789abcdef",
                      notes={"train": 5, "heldout": 2, "prefix_mix": [1, 2], "pair_shuffle": "cross_doc",
                             "drop": {"unclosed": ["a", "b"]}})
    back = _read_examples(np.load(io.BytesIO(_examples_npz(data))))
    assert back == data
    assert all(type(t) is int for e in back.train for t in e.prefix)
    assert all(type(b) is bool for e in back.train if e.loss_rows for b in e.loss_rows)


# ------------------------------------------------------------------------------------------------- stage 2: teacher
@pytest.mark.parametrize("chunk", [5, 13])
def test_teacher_hidden_under_a_chunked_prefill(chunk: int, tmp_path: Path) -> None:
    """The memo keeps the head inputs fed chunk by chunk; with ``c`` larger than the last chunk the rows must still be
    the last ``c`` positions in order (their logits == an unchunked forward's)."""
    from kvt.models.base import Placement
    from kvt.models.gqa import GqaAdapter
    from kvt.train.batching import PairObjective, Stage2Speed
    from kvt.train.teacher import TeacherCache
    from tests.fixtures.tiny_models import build

    tiny = build("qwen3", tmp_path / "tiny")
    cpu = Placement(("cpu",))
    tgt = GqaAdapter.from_model(tiny.spec, tiny.reference(torch.float32), {"": "cpu"}, cpu, prefill_chunk=chunk)
    obj = PairObjective(tgt, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=None,
                        speed=Stage2Speed(recompute=False, src_cache_bytes=0), device="cpu", memo_train=True)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(20, 90, (40,), generator=g).tolist()
    ex = Example(id="x", prefix=tuple(ids[:21]), cont=tuple(ids[21:]), thinking=None, group="x")
    got = obj.teacher_out(ex, heldout=True).logits
    with torch.no_grad():
        want = tgt.model(torch.tensor([ids])).logits[0, 21:]
    assert got is not None and got.shape == want.shape
    torch.testing.assert_close(got.float(), want.float(), atol=1e-4, rtol=1e-4)


# ------------------------------------------------------------------------------------------------- gen: paged engine
@pytest.fixture(scope="module")
def qwen3(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    from kvt.models.base import Placement
    from kvt.models.gqa import GqaAdapter, load_text_model
    from tests.fixtures.tiny_models import build

    cpu = Placement(devices=("cpu",))
    fx = build("qwen3", tmp_path_factory.mktemp("tiny"))
    model, dmap = load_text_model(fx.spec, cpu, dtype=torch.float32)
    return GqaAdapter.from_model(replace(fx.spec, context_max=2048), model, dmap, cpu)


class _Pre(NativePrefix):
    def __init__(self, key: str, ids: list[int], builds: list[str]) -> None:
        super().__init__(key, tuple(ids))
        self.builds = builds

    def build(self, receiver, chunk=None):  # noqa: ANN001, ANN201
        self.builds.append(self.key)
        return super().build(receiver, chunk)

    def pieces(self, receiver, chunk):  # noqa: ANN001, ANN201
        self.builds.append(self.key)
        return super().pieces(receiver, chunk)


def _gen(a, reqs, slots):  # noqa: ANN001, ANN202
    from kvt.config.load import load_globals
    from kvt.config.schema import SpeedConfig
    from kvt.gen.local import LocalGenerator

    gen = LocalGenerator.from_adapter(a, speed=SpeedConfig(ring_slots=slots, cuda_graphs=False),
                                      loop=load_globals().loop)
    out: dict[str, list] = {}
    gen.run(reqs, lambda r: out.__setitem__(r.row_id, [list(r.ids), r.finish]), done=frozenset())
    stats = dict(gen.engine.stats)
    gen.close()
    return out, stats


@pytest.mark.parametrize("pages", [5, 6])
def test_shared_prefixes_survive_preemption(pages: int, qwen3, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """Three documents (page-aligned, one token past a page, one short of a page), three questions each, rows that
    grow over several pages; on a pool too small for all of them rows are preempted and prefixes reclaimed and
    rebuilt. Every row must equal the ample-pool run and the run without prefix sharing."""
    from kvt.config.schema import Sampling
    from kvt.engine import padded
    from kvt.engine.base import item_seed
    from kvt.gen.base import GenRequest
    from kvt.models.paged import PAGE

    v = int(qwen3.model.get_output_embeddings().weight.shape[0])
    g = torch.Generator().manual_seed(11)
    rnd = lambda n: torch.randint(22, v, (n,), generator=g).tolist()   # noqa: E731
    builds: list[str] = []
    docs = {f"doc{j}": rnd(n) for j, n in enumerate((2 * PAGE, 2 * PAGE + 1, PAGE - 1))}
    pres = {k: _Pre(k, d, builds) for k, d in docs.items()}
    samp = Sampling(temperature=0.8, top_p=0.95, top_k=20)

    def reqs(shared: bool) -> list[GenRequest]:
        out = []
        for k, d in docs.items():
            for q in range(3):
                rid = f"{k}q{q}"
                out.append(GenRequest(row_id=rid, prompt_ids=tuple(d + rnd(1 + 7 * q)), messages=None,
                                      thinking=False, max_new=90 + 70 * q, sampling=samp, seed=item_seed(0, rid),
                                      stop_ids=frozenset(), prefix=pres[k] if shared else None))
        return out

    state = g.get_state()
    plain_reqs = reqs(False)
    g.set_state(state)
    shared_reqs = reqs(True)
    assert [r.prompt_ids for r in plain_reqs] == [r.prompt_ids for r in shared_reqs]
    plain, _ = _gen(qwen3, plain_reqs, 4)
    ample, _ = _gen(qwen3, shared_reqs, 4)
    assert ample == plain
    page_bytes = qwen3.cache.bytes_per_token() * PAGE
    monkeypatch.setattr(padded, "kv_budget_bytes", lambda a, reqs, slots: pages * page_bytes)
    builds.clear()
    tight, stats = _gen(qwen3, shared_reqs, 4)
    assert stats["preempted"] > 0, stats
    assert tight == ample
