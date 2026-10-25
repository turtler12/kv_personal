"""In-process OOM recovery of the decode engine (``kvt.engine.padded``, one GPU): an out-of-memory error in a refill,
a decode step or a choice fill drops the state, requeues the unfinished rows and halves the memory scale; every row
is streamed once with the same tokens as a run without the OOM. Below ``MIN_SCALE`` the OOM is raised."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from kvt.config.load import load_globals
from kvt.config.schema import Sampling
from kvt.engine import padded
from kvt.engine.base import item_seed
from kvt.gen.base import GenRequest, GenResult
from kvt.models.base import ModelAdapter, Placement
from tests.fakes.fake_adapter import FakeAdapter, FakeConfig
from tests.fixtures.tiny_models import build

LOOP = load_globals().loop
THINK = Sampling(temperature=0.6, top_p=0.95, top_k=20)
CPU = Placement(devices=("cpu",))


def _reqs(a: ModelAdapter, n: int, vocab: int) -> list[GenRequest]:
    g = torch.Generator().manual_seed(1)
    return [GenRequest(row_id=f"r{i}", prompt_ids=tuple(torch.randint(4, vocab, (3 + i % 5,), generator=g).tolist()),
                       messages=None, thinking=False, max_new=8, sampling=THINK if i % 2 else None,
                       seed=item_seed(0, str(i)), stop_ids=frozenset(), prefix=None) for i in range(n)]


def _failing(a: ModelAdapter, method: str, at: set[int], mp: pytest.MonkeyPatch) -> None:
    """Make the adapter's decode states raise an OOM on the ``at``-th calls (counted over states) of ``method``."""
    calls = [0]
    make = a.new_decode_state

    def new_state(*args: Any, **kw: Any) -> Any:
        st = make(*args, **kw)
        inner = getattr(st, method)

        def wrapped(*a2: Any, **k2: Any) -> Any:
            calls[0] += 1
            if calls[0] in at:
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB (fake)")
            return inner(*a2, **k2)

        setattr(st, method, wrapped)
        return st

    mp.setattr(a, "new_decode_state", new_state)


def _generate(a: ModelAdapter, reqs: list[GenRequest], slots: int | str) -> tuple[padded.PaddedEngine, list[GenResult]]:
    eng = padded.PaddedEngine(a, loop=LOOP, slots=slots, cuda_graphs=False)   # type: ignore[arg-type]
    out: list[GenResult] = []
    eng.generate(reqs, out.append, done=frozenset())
    return eng, out


def _ids(out: list[GenResult]) -> dict[str, tuple[int, ...]]:
    return {r.row_id: r.ids for r in out}


@pytest.mark.parametrize("method,at", [("step", {3}), ("fill", {2}), ("step", {1, 7})])
def test_fixed_state_oom_requeues_rows(method: str, at: set[int], monkeypatch: pytest.MonkeyPatch) -> None:
    a = FakeAdapter.build(FakeConfig(seed=5))
    reqs = _reqs(a, 9, a.cfg.vocab)
    _, want = _generate(a, reqs, 4)
    _failing(a, method, at, monkeypatch)
    eng, got = _generate(a, reqs, 4)
    assert sorted(r.row_id for r in got) == sorted(r.row_id for r in want)   # every row streamed once
    assert _ids(got) == _ids(want)
    assert eng.scale == 0.5 ** len(at) and eng.stats["oom_retries"] == len(at)


def test_oom_gives_up_below_min_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    a = FakeAdapter.build(FakeConfig(seed=5))
    _failing(a, "step", set(range(1, 1000)), monkeypatch)
    with pytest.raises(torch.OutOfMemoryError):
        _generate(a, _reqs(a, 3, a.cfg.vocab), 2)


def test_non_oom_errors_propagate() -> None:
    a = FakeAdapter.build(FakeConfig(seed=5))
    make = a.new_decode_state

    def broken(*args: Any, **kw: Any) -> Any:
        st = make(*args, **kw)
        st.step = lambda *_a, **_k: (_ for _ in ()).throw(ValueError("boom"))   # type: ignore[method-assign]
        return st

    a.new_decode_state = broken   # type: ignore[method-assign]
    with pytest.raises(ValueError, match="boom"):
        _generate(a, _reqs(a, 3, a.cfg.vocab), 2)


@pytest.fixture(scope="module")
def qwen3(tmp_path_factory: pytest.TempPathFactory) -> ModelAdapter:
    from kvt.models.gqa import GqaAdapter, load_text_model

    fx = build("qwen3", tmp_path_factory.mktemp("tiny"))
    model, dmap = load_text_model(fx.spec, CPU, dtype=torch.float32)
    return GqaAdapter.from_model(replace(fx.spec, context_max=1024), model, dmap, CPU)


def _vocab(a: ModelAdapter) -> int:
    return int(a.model.get_output_embeddings().weight.shape[0])   # type: ignore[attr-defined]


@pytest.mark.parametrize("method,at", [("step", {4}), ("fill", {1})])
def test_paged_state_oom_requeues_rows(qwen3: ModelAdapter, method: str, at: set[int],
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    reqs = _reqs(qwen3, 7, _vocab(qwen3))
    _, want = _generate(qwen3, reqs, "auto")
    _failing(qwen3, method, at, monkeypatch)
    eng, got = _generate(qwen3, reqs, "auto")
    assert sorted(r.row_id for r in got) == sorted(r.row_id for r in want)
    assert _ids(got) == _ids(want)
    assert eng.scale == 0.5 and eng.stats["oom_retries"] == 1


def test_next_logprobs_oom_requeues_rows(qwen3: ModelAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    reqs = [replace(r, max_new=1, sampling=None) for r in _reqs(qwen3, 6, _vocab(qwen3))]

    def run(a: ModelAdapter) -> tuple[padded.PaddedEngine, dict[str, torch.Tensor]]:
        eng = padded.PaddedEngine(a, loop=None, slots=2, cuda_graphs=False)
        out: dict[str, torch.Tensor] = {}
        eng.next_logprobs(reqs, lambda r: [5, 6, 7], lambda r, lp: out.__setitem__(r.row_id, lp))
        return eng, out

    _, want = run(qwen3)
    _failing(qwen3, "fill", {2}, monkeypatch)
    eng, got = run(qwen3)
    assert got.keys() == want.keys()
    for k in want:
        torch.testing.assert_close(got[k], want[k])
    assert eng.scale == 0.5
