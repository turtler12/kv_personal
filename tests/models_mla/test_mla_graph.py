"""Graph-ready MLA decode steps, CPU, tiny GLM fixtures: window sizes, engine-tracked steps (no host sync) equal to
hand-driven ones and to HF generate, the capturable experts paths equal transformers' loop, the engine's fixed-state
hooks."""

from __future__ import annotations

import pytest
import torch
from mla_helpers import assert_greedy, greedy_decode, load, tiny

from kvt.config.schema import LoopConfig
from kvt.engine.padded import PaddedEngine, _Fixed
from kvt.gen.base import GenRequest
from kvt.models import mla_dsa, moe_decode
from kvt.models.mla_dsa import MlaDsaAdapter, window_for, window_grain
from tests.fixtures.tiny_models import TinyModel

GLM = ("glm4_moe_lite", "glm_moe_dsa_sparse")


@pytest.fixture(scope="module", autouse=True)
def roots(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    base = tmp_path_factory.mktemp("kvt_roots")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TinyModel]:
    root = tmp_path_factory.mktemp("tiny")
    return {n: tiny(n, root) for n in GLM}


_ADAPTERS: dict[str, MlaDsaAdapter] = {}


def adapter(fixtures: dict[str, TinyModel], name: str) -> MlaDsaAdapter:
    if name not in _ADAPTERS:
        _ADAPTERS[name] = load(fixtures[name], fp32=True)
    return _ADAPTERS[name]


@pytest.fixture
def small_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows of 4-column grains, so tiny decodes cross several window sizes."""
    monkeypatch.setattr(mla_dsa, "WINDOW_MIN", 4)
    monkeypatch.setattr(mla_dsa, "WINDOW_STEPS", 4)


def ids(n: int, seed: int) -> list[int]:
    return torch.randint(16, 97, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def test_window_sizes() -> None:
    for cap in (1, 7, 255, 256, 9_000, 131_200, 190_000):
        g = window_grain(cap)
        assert g >= mla_dsa.WINDOW_MIN and g & (g - 1) == 0 and g * mla_dsa.WINDOW_STEPS >= cap + 1
        sizes = {window_for(n, cap) for n in range(0, cap + 2, max(1, cap // 997))}
        assert len(sizes) <= mla_dsa.WINDOW_STEPS + 1
        for n in range(1, cap + 2, max(1, cap // 89)):
            w = window_for(n, cap)
            assert n <= w <= cap + 1 and (w == cap + 1 or w % g == 0) and w - n < g


class _NoSync:
    """Raise on any device-to-host read of a tensor (what a CUDA-graph capture cannot hold)."""

    def __init__(self, mp: pytest.MonkeyPatch) -> None:
        self.on = False
        for name in ("item", "tolist", "__bool__", "__int__", "__float__", "nonzero", "cpu", "__index__"):
            orig = getattr(torch.Tensor, name)
            mp.setattr(torch.Tensor, name, self._guard(orig, name))

    def _guard(self, orig, name: str):  # noqa: ANN001, ANN202
        def call(t, *a, **kw):  # noqa: ANN001, ANN202
            if self.on:
                raise AssertionError(f"host read Tensor.{name} inside a decode step")
            return orig(t, *a, **kw)
        return call


@pytest.mark.parametrize("name", GLM)
def test_tracked_step_has_no_host_reads(fixtures: dict[str, TinyModel], name: str, monkeypatch: pytest.MonkeyPatch,
                                        small_windows: None) -> None:
    """With every live slot reserved (the engine), a step reads nothing back from the device: no ``.item()``,
    ``.tolist()``, ``bool()`` / ``int()`` of a tensor, no ``nonzero`` (the experts' per-expert loop)."""
    a = adapter(fixtures, name)
    ds = a.new_decode_state(3, 24)
    with torch.no_grad():
        for s, n in ((0, 7), (2, 11)):
            ds.fill([s], [torch.tensor(ids(n, s))])
    guard = _NoSync(monkeypatch)
    feed, act = torch.tensor([20, 0, 21]), torch.tensor([True, False, True])
    for _ in range(5):
        lens = ds.lengths().tolist()
        for s in (0, 2):
            assert ds.reserve(s, lens[s] + 1)
        mode = ds.mode
        guard.on = True
        with torch.no_grad():
            logits = ds.step(feed, act)
        guard.on = False
        assert mode == window_for(max(lens) + 1, ds.capacity)
        feed = logits.argmax(-1)
    assert ds.lengths().tolist() == [12, 0, 16]


@pytest.mark.parametrize("name", GLM)
def test_windowed_steps_equal_generate(fixtures: dict[str, TinyModel], name: str, small_windows: None) -> None:
    """fp32: hand-driven greedy decoding over windows of several sizes (refills, extend tails) = HF generate."""
    from transformers import GenerationConfig

    a = adapter(fixtures, name)
    ref = fixtures[name].reference(torch.float32)
    prompts = [ids(n, 40 + n) for n in (9, 23, 5)]
    budgets = [12, 6, 14]
    got = greedy_decode(a, prompts, budgets, slots=2, tail=2)
    for j, (p, b) in enumerate(zip(prompts, budgets, strict=True)):
        gc = GenerationConfig(do_sample=False, max_new_tokens=b, min_new_tokens=b, output_logits=True,
                              return_dict_in_generate=True, pad_token_id=0)
        with torch.no_grad():
            o = ref.generate(torch.tensor([p]), generation_config=gc)
        assert_greedy(got[j], o.sequences[0, len(p):].tolist(), torch.cat(o.logits).float(), torch.float32,
                      f"{name} job {j}")


@pytest.mark.parametrize("name", GLM)
def test_engine_tracked_equals_hand_driven(fixtures: dict[str, TinyModel], name: str, small_windows: None) -> None:
    """The engine (windows from its reservations, no length reads) gives the hand-driven greedy tokens."""
    a = adapter(fixtures, name)
    prompts = [ids(n, 60 + n) for n in (9, 17, 4, 12)]
    budgets = [10, 5, 13, 7]
    want = greedy_decode(a, prompts, budgets, slots=2)
    reqs = [GenRequest(row_id=f"r{j}", prompt_ids=tuple(p), messages=None, thinking=False, max_new=b, sampling=None,
                       seed=j, stop_ids=frozenset()) for j, (p, b) in enumerate(zip(prompts, budgets, strict=True))]
    got: dict[str, list[int]] = {}
    loop = LoopConfig(min_period=1, max_period=4, repeats=99, check_every=8, stop=False)
    PaddedEngine(a, loop=loop, slots=2, cuda_graphs=False).generate(
        reqs, lambda r: got.__setitem__(r.row_id, list(r.ids)), done=frozenset())
    assert [got[f"r{j}"] for j in range(len(prompts))] == want


def test_fixed_wrapper_forwards_state_hooks(fixtures: dict[str, TinyModel]) -> None:
    """The engine's fixed-state wrapper exposes the MLA state's graph hooks; a state without them keeps the defaults."""
    a = adapter(fixtures, "glm4_moe_lite")
    ds = a.new_decode_state(2, 40)
    f = _Fixed(ds, a)
    assert f.graphable is False                     # a CPU state
    assert f.reserve(0, 20) and f.mode == window_for(20, ds.capacity) and not f.reserve(1, ds.capacity + 1)

    class Plain:
        n_slots, capacity = 2, 8

    p = _Fixed(Plain(), a)
    assert (p.graphable, p.mode, p.reserve(0, 8), p.reserve(0, 9)) == (False, False, True, False)
    p.prepare()


@pytest.mark.parametrize("tokens", [1, 2, 5])
@pytest.mark.parametrize("sentinel", [False, True])
def test_decode_experts_equal_the_loop(fixtures: dict[str, TinyModel], tokens: int, sentinel: bool) -> None:
    """fp32: the batched and dense experts paths = transformers' per-expert loop, the expert-parallel sentinel
    (index = num_experts, weight 0) included."""
    a = adapter(fixtures, "glm4_moe_lite")
    m = next(x for x in a.model.modules() if moe_decode.is_experts(x))
    moe_decode.install(a.model)
    E, d = m.num_experts, m.gate_up_proj.shape[-1]
    g = torch.Generator().manual_seed(tokens)
    x = torch.randn(tokens, d, generator=g)
    k = min(2, E)
    index = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(tokens)])
    w = torch.rand(tokens, k, generator=g)
    if sentinel:
        index[0, 0], w[0, 0] = E, 0.0
        m._is_expert_parallel = True
    try:
        with torch.no_grad():
            ref = m._kvt_experts_orig(x, index, w)
            got = [moe_decode.dense(m, x, index, w)]
            with moe_decode.decode():
                got.append(m(x, index, w))
            from transformers.integrations.moe import batched_mm_experts_forward

            got.append(batched_mm_experts_forward(m, x, index, w))
    finally:
        m._is_expert_parallel = False
    for y in got:
        assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)
    assert moe_decode.install(a.model) == 0          # idempotent
