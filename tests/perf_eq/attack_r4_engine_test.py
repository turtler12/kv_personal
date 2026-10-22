"""Round-4 adversarial checks of the eval engine sized from memory (CPU, fp32 tiny models).

* A starved device (a pool of a few pages, refill forwards of one token): one-token prefix pieces (native and mapped),
  one-token prompt extends, a single "auto" slot and preemption still draw the greedy rows of a roomy run.
* Empty and single-request calls.
* The fixed-capacity (MLA) path with a shared document prefix (``_Fixed.build_prefix``) draws the plain prompts' rows,
  and its slot count is no longer capped (a roomy device): rows stay independent of the width.
* ``next_logprobs`` (choice scoring) with a shared prefix on a starved pool equals a roomy one.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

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
from kvt.models import registry
from kvt.models.base import ModelAdapter, Placement
from kvt.models.paged import PAGE
from tests.fixtures.tiny_models import build

CPU = Placement(devices=("cpu",))


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("attack_r4_engine")


@pytest.fixture(scope="module")
def qwen3(root: Path) -> ModelAdapter:
    from kvt.models.gqa import GqaAdapter, load_text_model

    fx = build("qwen3", root)
    model, dmap = load_text_model(fx.spec, CPU, dtype=torch.float32)
    return GqaAdapter.from_model(replace(fx.spec, context_max=512), model, dmap, CPU)


@pytest.fixture(scope="module")
def glm(root: Path) -> ModelAdapter:
    fx = build("glm4_moe_lite", root)
    a = registry.adapter_class(fx.spec.adapter).load(replace(fx.spec, context_max=512), CPU)
    a.model.to(torch.float32)
    return a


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


def _workload(a: ModelAdapter, mapped: bool) -> tuple[list[GenRequest], list[GenRequest]]:
    g = torch.Generator().manual_seed(5)
    doc = _ids(g, PAGE + 9, a)
    pre = (MappedPrefix("doc", tuple(doc), source=a, slot_map=identity_map(a), map_dtype="fp32") if mapped
           else NativePrefix("doc", tuple(doc)))
    tails = [_ids(g, 1 + 2 * i, a) for i in range(3)]
    other = [_req("solo", _ids(g, 21, a), 7), _req("short", _ids(g, 2, a), 5)]
    plain = [_req(f"q{i}", doc + t, 6 + i) for i, t in enumerate(tails)] + other
    shared = [_req(f"q{i}", doc + t, 6 + i, pre) for i, t in enumerate(tails)] + other
    return plain, shared


def _starve(monkeypatch: pytest.MonkeyPatch, a: ModelAdapter, pages: int, tokens: int) -> None:
    """A pool of ``pages`` KV pages and refill forwards of ``tokens`` new tokens (signature-agnostic patches)."""
    monkeypatch.setattr(padded, "kv_budget_bytes", lambda *args, **kw: pages * PAGE * a.cache.bytes_per_token())
    monkeypatch.setattr(padded, "fill_limits", lambda *args, **kw: (tokens, 10 ** 9))


@pytest.mark.parametrize("mapped", [False, True])
def test_starved_device_draws_the_roomy_rows(qwen3: ModelAdapter, mapped: bool,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    plain, shared = _workload(qwen3, mapped)
    want = _run(qwen3, plain)
    assert _run(qwen3, shared) == want
    _starve(monkeypatch, qwen3, 4, 1)          # the prefix (2 pages), one row's tail copy and its growth page
    assert _run(qwen3, shared) == want
    assert _run(qwen3, plain) == want


@pytest.mark.xfail(strict=True, reason="pre-existing (HEAD too, not round 4): the open check counts need_of pages "
                   "but a prefixed row also takes a private copy of the prefix's partial last page")
def test_pool_of_exactly_the_longest_row_with_a_prefix(qwen3: ModelAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    """The open check passes a pool of the longest row's pages, but a row on a shared prefix also takes a private copy
    of the prefix's partial last page (one page more): the engine must either refuse up front or run."""
    plain, shared = _workload(qwen3, False)
    want = _run(qwen3, plain)
    longest = max(len(r.prompt_ids) + r.max_new for r in shared)
    _starve(monkeypatch, qwen3, -(-(longest + 1) // PAGE), 4)
    try:
        got = _run(qwen3, shared)
    except RuntimeError as e:
        assert "fewer than the longest request needs" in str(e), e
    else:
        assert got == want


def test_empty_and_single_request(qwen3: ModelAdapter) -> None:
    assert _run(qwen3, []) == {}
    plain, _ = _workload(qwen3, False)
    want = _run(qwen3, plain)
    assert _run(qwen3, plain[:1]) == {plain[0].row_id: want[plain[0].row_id]}


@pytest.mark.parametrize("mapped", [False, True])
def test_fixed_capacity_mla_prefix_and_width(glm: ModelAdapter, mapped: bool) -> None:
    plain, shared = _workload(glm, mapped)
    want = _run(glm, plain)
    assert _run(glm, shared) == want
    assert _run(glm, shared, slots=1) == want
    assert _run(glm, shared, slots=8) == want


def test_next_logprobs_starved_equals_roomy(qwen3: ModelAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    _, shared = _workload(qwen3, True)
    reqs = [replace(r, max_new=1) for r in shared]

    def score() -> dict[str, torch.Tensor]:
        eng = padded.PaddedEngine(qwen3, loop=None)
        out: dict[str, torch.Tensor] = {}
        eng.next_logprobs(reqs, lambda r: [5, 9, 30], lambda r, x: out.__setitem__(r.row_id, x))
        return out

    want = score()
    _starve(monkeypatch, qwen3, 4, 3)
    got = score()
    assert set(got) == set(want)
    for k, x in want.items():
        torch.testing.assert_close(got[k], x, rtol=1e-5, atol=1e-5)
