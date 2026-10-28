"""The ModelAdapter contract (``kvt/models/base.py``), parametrized over every registered adapter x every tiny family
it serves (``tests/fixtures/tiny_models.py``) plus the FakeAdapter (``tests/fakes/fake_adapter.py``) in fp32 / bf16,
GQA / MLA.

Each case checks:

1. ``cache_spec_for`` / ``adapter.cache`` match the model (slot names and order, widths, heads, layers, trainable,
   RoPE convention / rotary dims / theta / yarn scaling, inverse frequencies equal to the model's rotary module);
   ``to_slots`` shapes and stride.
2. ``to_slots`` -> ``from_slots`` -> ``to_slots`` round trip ([T] and [B, T] positions).
3. An identity SlotMap (``SlotMap.apply`` then ``from_slots(frozen=False)``) reproduces the native next-token logits;
   the adapter's native prefill reproduces the reference (HF model / a fresh fake).
4. ``from_slots(frozen=True)`` carries gradients to every trainable slot input; the frozen prefix is not modified and
   gives the same logits as ``frozen=False``.
5. A left-padded batched prefill (and one decode step on its cache) equals each sequence alone (adapters with
   ``left_padded_batches``); its ``to_slots(positions=...)`` equals each row's slots alone, and ``to_slots`` without
   positions refuses it (DECISIONS #24 B2).
6. Chunked prefill equals one pass (logits, slots, the next decode step; unbatched and left-padded).
7. Greedy decoding through ``new_decode_state`` (insert, extend, step with an idle slot and a mid-flight refill, evict)
   equals HF ``generate`` greedy (fake: an argmax loop over full forwards), with near-tie divergence allowed.
8. Capability methods raise CapabilityError when the class lacks the capability; present ones return the documented
   shapes and semantics (the probe's o equals softmax(q k) v W_o; the mass ignores ``query_block``; the capture
   matches ``hidden_layers``).

Adapters land in phase 2: a case whose adapter raises NotImplementedError SKIPS with the reason. Fixtures with
discrete top-k routing (``TinyRecipe.discrete``) skip the checks that compare logits across numeric paths
(see ROUTING in tiny_models). Tolerances: ``tiny_models.REL_TOL`` (logits), ``SLOT_TOL`` (slot tensors).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
from torch import Tensor

from kvt.config.schema import ModelSpec
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models import registry
from kvt.models.base import CacheSpec, Capability, CapabilityError, ModelAdapter, Placement, Slots
from kvt.models.rope import RotaryCodec
from tests.fakes.fake_adapter import N_FAKE_SPECIAL, FakeAdapter, FakeConfig, FakeMlaAdapter, fake_spec
from tests.fixtures.tiny_models import RECIPES, REL_TOL, TINY, TinyModel, build, rel_err

SLOT_TOL: dict[torch.dtype, float] = {torch.float32: 1e-5, torch.bfloat16: 0.02}
CPU = Placement(devices=("cpu",))

FAKES: dict[str, FakeConfig] = {
    "fake-gqa-fp32": FakeConfig(family="gqa", seed=0),
    "fake-gqa-bf16": FakeConfig(family="gqa", dtype_bits=16, seed=1),
    "fake-mla-fp32": FakeConfig(family="mla_dsa", seed=2),
    "fake-mla-noindex-bf16": FakeConfig(family="mla_dsa", index=0, dtype_bits=16, seed=3),
}
CASES = [f"tiny:{n}" for n in TINY] + list(FAKES)


# ------------------------------------------------------------------------------------------------- environment
@contextmanager
def phase2(what: str) -> Iterator[None]:
    """Skip (not fail) while the adapter is a phase-2 stub."""
    try:
        yield
    except NotImplementedError as e:
        pytest.skip(f"{what}: not implemented yet ({e})")


@dataclass
class Env:
    """One contract case: the adapter class, its spec, what the cache must look like and a reference model."""

    id: str
    cls: type[ModelAdapter]
    spec: ModelSpec
    expected: CacheSpec
    hf_config: Callable[[], object]
    ids: Callable[[int, int], Tensor]                       # (n, seed) -> [n] int64, non-special
    discrete: bool = False
    inv_freq: Tensor | None = None                          # the model's rotary inv_freq (HF fixtures)
    attention_scaling: float | None = None
    tiny: TinyModel | None = None
    _adapters: dict[tuple[bool, int | None], ModelAdapter] = field(default_factory=dict)
    _refs: dict[torch.dtype, object] = field(default_factory=dict)

    def adapter(self, *, train: bool = False, prefill_chunk: int | None = None) -> ModelAdapter:
        key = (train, prefill_chunk)
        if key not in self._adapters:
            with phase2(f"{self.cls.__name__}.load"):
                self._adapters[key] = self.cls.load(self.spec, CPU, train=train, prefill_chunk=prefill_chunk)
        return self._adapters[key]

    def dtype(self, a: ModelAdapter) -> torch.dtype:
        return next(a.model.parameters()).dtype

    def _ref(self, dtype: torch.dtype) -> object:
        if dtype not in self._refs:
            if self.tiny is not None:
                self._refs[dtype] = self.tiny.reference(dtype)
            else:
                self._refs[dtype] = self.cls.load(self.spec, CPU)
        return self._refs[dtype]

    def ref_logits(self, ids: Tensor, dtype: torch.dtype) -> Tensor:
        """Reference logits [B, T, V] fp32 of unpadded ``ids`` [B, T] in one full pass."""
        ref = self._ref(dtype)
        with torch.no_grad():
            if self.tiny is not None:
                return ref(input_ids=ids).logits.float()
            out = ref.forward(ids, ref.new_cache(ids.shape[0]), position_ids=torch.arange(ids.shape[1])[None],
                              logits_to_keep=0)
            return out.logits.float()

    def ref_greedy(self, prompt: Tensor, n: int, dtype: torch.dtype) -> tuple[list[int], Tensor]:
        """(greedy tokens, their step logits [n, V] fp32): HF ``generate`` for tiny models (no eos stop), an argmax
        loop over full forwards for fakes."""
        ref = self._ref(dtype)
        if self.tiny is not None:
            from transformers import GenerationConfig

            ref.generation_config = GenerationConfig(eos_token_id=None, pad_token_id=self.tiny.pad_id)  # never stop
            gc = GenerationConfig(do_sample=False, max_new_tokens=n, min_new_tokens=0, output_logits=True,
                                  return_dict_in_generate=True, pad_token_id=self.tiny.pad_id)
            with torch.no_grad():
                out = ref.generate(prompt[None], generation_config=gc)
            assert out.sequences.shape[1] == prompt.numel() + n, "reference generate stopped early"
            return out.sequences[0, prompt.numel():].tolist(), torch.cat(out.logits).float()
        seq, toks, logits = prompt[None], [], []
        for _ in range(n):
            last = self.ref_logits(seq, dtype)[0, -1]
            toks.append(int(last.argmax()))
            logits.append(last)
            seq = torch.cat([seq, torch.tensor([[toks[-1]]])], dim=1)
        return toks, torch.stack(logits)


@pytest.fixture(scope="module")
def roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """KVT_HOT / KVT_DURABLE on tmp dirs (adapters resolve weight caches through kvt.paths)."""
    base = tmp_path_factory.mktemp("kvt_roots")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


_ENVS: dict[str, Env] = {}


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny_models")


@pytest.fixture(params=CASES)
def env(request: pytest.FixtureRequest, roots: Path, tiny_root: Path) -> Env:
    case: str = request.param
    if case not in _ENVS:
        _ENVS[case] = _make_env(case, tiny_root)
    return _ENVS[case]


def _make_env(case: str, tiny_root: Path) -> Env:
    if case.startswith("tiny:"):
        fx = build(case.removeprefix("tiny:"), tiny_root)
        cls = registry.adapter_class(fx.spec.adapter)
        return Env(id=case, cls=cls, spec=fx.spec, expected=fx.expected,
                   hf_config=lambda: registry.hf_config(fx.spec, cache_dir=tiny_root), ids=fx.ids,
                   discrete=fx.recipe.discrete, inv_freq=fx.inv_freq, attention_scaling=fx.attention_scaling, tiny=fx)
    cfg = FAKES[case]
    cls = FakeAdapter if cfg.family == "gqa" else FakeMlaAdapter
    spec = fake_spec(cfg, case)

    def ids(n: int, seed: int) -> Tensor:
        g = torch.Generator().manual_seed(seed + 7919 * cfg.seed)
        return torch.randint(N_FAKE_SPECIAL, cfg.vocab, (n,), generator=g)

    return Env(id=case, cls=cls, spec=spec, expected=cfg.cache_spec(), hf_config=lambda: cfg, ids=ids)


def _continuous(env: Env) -> None:
    if env.discrete:
        pytest.skip(f"{env.id}: discrete top-k routing turns bf16 path noise into logit jumps (tiny_models ROUTING)")


def _close(got: Tensor, ref: Tensor, dtype: torch.dtype, what: str, tol: dict[torch.dtype, float] = REL_TOL) -> None:
    err = rel_err(got, ref)
    assert err <= tol[dtype], f"{what}: relative error {err:.3g} > {tol[dtype]} ({dtype})"


def _slots_close(got: Slots, ref: Slots, spec: CacheSpec, dtype: torch.dtype, what: str) -> None:
    assert set(got) == set(ref) == set(spec.slot_names), what
    for s in spec.slots:
        for layer in range(spec.n_layers):
            g, r = got[s.name][layer], ref[s.name][layer]
            if layer not in s.layers:
                assert g is None and r is None, f"{what}: {s.name} on layer {layer} must be None"
                continue
            assert g.shape == r.shape, f"{what}: {s.name}[{layer}] shape {tuple(g.shape)} != {tuple(r.shape)}"
            _close(g, r, dtype, f"{what}: {s.name}[{layer}]", SLOT_TOL)


def _identity_map(a: ModelAdapter) -> SlotMap:
    layers = tuple(SlotLayerMap(target_layer=layer, target_slot=s.name, inputs=((layer, s.name),), heads=s.heads,
                                W=torch.eye(s.width), x_mean=None, y_mean=None)
                   for s in a.cache.slots for layer in s.layers)
    return SlotMap(source=a.spec.identity(), receiver=a.spec.identity(), n_target_layers=a.cache.n_layers,
                   layers=layers, meta={})


def _positions(n: int, start: int = 0) -> Tensor:
    return torch.arange(start, start + n)[None]


def _left_pad(seqs: list[Tensor], pad: int) -> tuple[Tensor, Tensor]:
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad, dtype=torch.long)
    mask = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = s
        mask[i, T - len(s):] = 1
    return ids, mask


def _pad_id(env: Env) -> int:
    return env.tiny.pad_id if env.tiny is not None else 0


# ------------------------------------------------------------------------------------------------- 0. coverage
OWN_CONTRACT = {"qwen3_5": "tests/models_qwen35", "gemma4": "tests/models_gemma4", "gemma4_kv": "tests/models_gemma4",
                "dsv4": "tests/models_dsv4"}
"""Adapters checked by their own suite instead (no tiny recipe / fake family here yet)."""


def test_every_registered_adapter_has_a_tiny_family() -> None:
    assert {RECIPES[n].adapter for n in TINY} == set(registry.ADAPTERS) - set(OWN_CONTRACT)
    assert {c.family for c in FAKES.values()} == set(registry.ADAPTERS) - set(OWN_CONTRACT)


# ------------------------------------------------------------------------------------------------- 1. cache spec
def test_cache_spec_matches_model(env: Env) -> None:
    with phase2(f"{env.cls.__name__}.cache_spec_for"):
        spec = env.cls.cache_spec_for(env.spec, env.hf_config())
    exp = env.expected
    assert spec.n_layers == exp.n_layers
    assert spec.slot_names == exp.slot_names, "slot order: GQA (k, v); MLA (rope_k, latent[, index])"
    for got, want in zip(spec.slots, exp.slots, strict=True):
        where = f"slot {got.name}"
        assert (got.width, got.heads, got.layers, got.trainable) == (want.width, want.heads, want.layers,
                                                                      want.trainable), where
        assert (got.rope is None) == (want.rope is None), where
        if want.rope is None:
            continue
        assert (got.rope.convention, got.rope.rotary_dim) == (want.rope.convention, want.rope.rotary_dim), where
        assert got.rope.theta == pytest.approx(want.rope.theta), where
        assert got.rope.attention_scaling == pytest.approx(want.rope.attention_scaling, rel=1e-6), where
        head = got.head_dim if got.name != "index" else got.width
        codec = RotaryCodec(got.rope, head)
        if env.inv_freq is not None and got.rope.rotary_dim == env.inv_freq.numel() * 2:
            assert torch.allclose(codec.inv_freq, env.inv_freq, rtol=1e-6, atol=0), f"{where}: inv_freq"
            assert got.rope.attention_scaling == pytest.approx(env.attention_scaling, rel=1e-6), where
    a = env.adapter()
    assert a.cache == spec and a.kind == env.spec.adapter == env.cls.kind
    assert len(a.decoder_layers()) == len(a.layer_devices) == spec.n_layers
    T = 11
    with phase2(f"{env.cls.__name__} prefill / to_slots"), torch.no_grad():
        out = a.prefill(env.ids(T, 0)[None])
        slots = a.to_slots(out.cache)
        strided = a.to_slots(out.cache, stride=3)
    for s in spec.slots:
        assert len(slots[s.name]) == spec.n_layers
        for layer in range(spec.n_layers):
            t = slots[s.name][layer]
            if layer not in s.layers:
                assert t is None, f"{s.name}[{layer}] must be None"
                continue
            assert tuple(t.shape) == (1, T, s.width), f"{s.name}[{layer}] {tuple(t.shape)}"
            assert torch.equal(strided[s.name][layer], t[:, ::3]), f"{s.name}[{layer}] stride 3"


# ------------------------------------------------------------------------------------------------- 2. round trip
def test_slot_round_trip(env: Env) -> None:
    a = env.adapter()
    T = 23
    with phase2(f"{env.cls.__name__} slots"), torch.no_grad():
        ids = torch.stack([env.ids(T, 1), env.ids(T, 2)])
        slots = a.to_slots(a.prefill(ids).cache)
        dt = env.dtype(a)
        for pos in (torch.arange(T), torch.arange(T).expand(2, T)):
            back = a.to_slots(a.from_slots(slots, positions=pos, dtype=dt, frozen=False))
            _slots_close(back, slots, a.cache, dt, f"round trip, positions {tuple(pos.shape)}")


# ------------------------------------------------------------------------------------------------- 3. identity map
def test_identity_map_gives_native_logits(env: Env) -> None:
    _continuous(env)
    a = env.adapter()
    dt, T, tail = env.dtype(a), 40, 3
    seq = env.ids(T, 3)[None]
    ref = env.ref_logits(seq, dt)[0]
    with phase2(f"{env.cls.__name__} prefill / slots / forward"), torch.no_grad():
        native = a.prefill(seq, logits_to_keep=4).logits[0]
        _close(native, ref[-4:], dt, "adapter native prefill vs reference")
        pre = a.prefill(seq[:, :T - tail])
        mapped = _identity_map(a).apply(a.to_slots(pre.cache), dtype=torch.float32)
        cache = a.from_slots(mapped, positions=torch.arange(T - tail), dtype=dt, frozen=False)
        out = a.forward(seq[:, T - tail:], cache, position_ids=_positions(tail, T - tail), logits_to_keep=tail)
    _close(out.logits[0], ref[-tail:], dt, "identity SlotMap -> from_slots -> forward vs native")


# ------------------------------------------------------------------------------------------------- 4. frozen grads
def test_frozen_prefix_carries_grads(env: Env) -> None:
    a = env.adapter(train=True)
    dt, P, tail = env.dtype(a), 17, 4
    seq = env.ids(P + tail, 4)[None]
    with phase2(f"{env.cls.__name__} frozen prefix"):
        with torch.no_grad():
            slots = a.to_slots(a.prefill(seq[:, :P]).cache)
        leaves = {s: [None if t is None else t.detach().float().clone().requires_grad_(True) for t in per]
                  for s, per in slots.items()}
        before = {s: [None if t is None else t.detach().clone() for t in per] for s, per in leaves.items()}
        cache = a.from_slots(leaves, positions=torch.arange(P), dtype=dt, frozen=True)
        with a.grad_context():
            out = a.forward(seq[:, P:], cache, position_ids=_positions(tail, P), logits_to_keep=tail)
            logits = out.logits[0].float()
            w = torch.randn(logits.shape, generator=torch.Generator().manual_seed(0))
            (logits * w).sum().backward()
        with torch.no_grad():
            detached = {s: [None if t is None else t.detach() for t in per] for s, per in leaves.items()}
            cache = a.from_slots(detached, positions=torch.arange(P), dtype=dt, frozen=False)
            plain = a.forward(seq[:, P:], cache, position_ids=_positions(tail, P), logits_to_keep=tail)
    _close(logits.detach(), plain.logits[0], dt, "frozen=True vs frozen=False logits")
    for s in a.cache.slots:
        for layer in s.layers:
            t = leaves[s.name][layer]
            assert torch.equal(t.detach(), before[s.name][layer]), f"{s.name}[{layer}]: frozen prefix was modified"
            if not s.trainable:
                continue
            assert t.grad is not None, f"{s.name}[{layer}]: no gradient reached the slot input"
            assert torch.isfinite(t.grad).all(), f"{s.name}[{layer}]: non-finite gradient"
            assert t.grad.abs().sum() > 0, f"{s.name}[{layer}]: zero gradient"


# ------------------------------------------------------------------------------------------------- 5. left padding
def _needs_left_padding(env: Env) -> None:
    if not env.cls.left_padded_batches:
        pytest.skip(f"{env.cls.__name__}.left_padded_batches is False (batched callers fall back to batch 1)")


def test_left_padded_batch_equals_unbatched(env: Env) -> None:
    _continuous(env)
    _needs_left_padding(env)
    a = env.adapter()
    dt = env.dtype(a)
    seqs = [env.ids(21, 5), env.ids(14, 6)]
    nxt = [env.ids(1, 7), env.ids(1, 8)]
    ids, mask = _left_pad(seqs, _pad_id(env))
    with phase2(f"{env.cls.__name__} padded prefill"), torch.no_grad():
        out = a.prefill(ids, attention_mask=mask, logits_to_keep=1)
        lengths = mask.sum(1)
        mask2 = torch.cat([mask, torch.ones(2, 1, dtype=mask.dtype)], dim=1)
        step = a.forward(torch.cat(nxt)[:, None], out.cache, position_ids=lengths[:, None], attention_mask=mask2)
    for i, s in enumerate(seqs):
        ref = env.ref_logits(torch.cat([s, nxt[i]])[None], dt)[0]
        _close(out.logits[i, -1], ref[-2], dt, f"padded prefill row {i}")
        _close(step.logits[i, -1], ref[-1], dt, f"padded decode step row {i}")


def test_left_padded_slots_need_positions(env: Env) -> None:
    """B2: ``to_slots(cache, positions=...)`` of a left-padded batch strips each row at its own token positions (=
    the row alone); without ``positions`` a cache the adapter knows is left-padded is refused."""
    _needs_left_padding(env)
    if "positions" not in inspect.signature(env.cls.to_slots).parameters:
        pytest.xfail(f"{env.cls.__name__}.to_slots has no positions argument yet (B2, R2 adapter agents)")
    a = env.adapter()
    dt = env.dtype(a)
    seqs = [env.ids(13, 21), env.ids(8, 22)]
    ids, mask = _left_pad(seqs, _pad_id(env))
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    with phase2(f"{env.cls.__name__} padded slots"), torch.no_grad():
        cache = a.prefill(ids, attention_mask=mask).cache
        padded = a.to_slots(cache, positions=pos)
        with pytest.raises(ValueError, match="positions"):
            a.to_slots(cache)
        for i, seq in enumerate(seqs):
            alone = a.to_slots(a.prefill(seq[None]).cache)
            T = ids.shape[1]
            row = {sl: [None if t is None else t[i:i + 1, T - len(seq):] for t in per] for sl, per in padded.items()}
            _slots_close(row, alone, a.cache, dt, f"left-padded row {i} vs alone")


# ------------------------------------------------------------------------------------------------- 6. chunked
def test_chunked_prefill_equals_one_pass(env: Env) -> None:
    _continuous(env)
    a, ac = env.adapter(), env.adapter(prefill_chunk=5)
    dt, T, keep = env.dtype(a), 23, 7
    seq = env.ids(T, 9)[None]
    nxt = env.ids(1, 10)[None]
    with phase2(f"{env.cls.__name__} chunked prefill"), torch.no_grad():
        full, ch = a.prefill(seq, logits_to_keep=keep), ac.prefill(seq, logits_to_keep=keep)
        assert ch.logits.shape == full.logits.shape
        _close(ch.logits, full.logits, dt, "chunked vs one-pass logits")
        _slots_close(ac.to_slots(ch.cache), a.to_slots(full.cache), a.cache, dt, "chunked vs one-pass slots")
        s_full = a.forward(nxt, full.cache, position_ids=_positions(1, T))
        s_ch = ac.forward(nxt, ch.cache, position_ids=_positions(1, T))
        _close(s_ch.logits, s_full.logits, dt, "decode step after chunked vs one-pass prefill")
        ids, mask = _left_pad([env.ids(19, 11), env.ids(12, 12)], _pad_id(env))
        pf, pc = a.prefill(ids, attention_mask=mask, logits_to_keep=3), ac.prefill(ids, attention_mask=mask,
                                                                                   logits_to_keep=3)
        _close(pc.logits[:, -1], pf.logits[:, -1], dt, "left-padded chunked vs one-pass")


# ------------------------------------------------------------------------------------------------- 7. decode state
def _assert_greedy(got: list[int], ref: list[int], ref_logits: Tensor, dtype: torch.dtype, what: str) -> None:
    """Equal tokens, except that the sequences may part at a near-tie of the reference (then stop comparing)."""
    assert len(got) == len(ref), what
    for i, (g, r) in enumerate(zip(got, ref, strict=True)):
        if g == r:
            continue
        row = ref_logits[i]
        margin = float(row[r] - row[g])
        assert margin <= REL_TOL[dtype] * float(row.abs().max()), \
            f"{what}: step {i} chose {g}, reference {r} leads by {margin:.4g} (got {got}, reference {ref})"
        return


def test_greedy_decode_state_equals_generate(env: Env) -> None:
    _continuous(env)
    a = env.adapter()
    dt, N, tail = env.dtype(a), 10, 2
    prompts = {0: env.ids(19, 13), 2: env.ids(13, 14), 1: env.ids(9, 15)}
    cap = max(len(p) for p in prompts.values()) + N + 4
    toks: dict[int, list[int]] = {}
    with phase2(f"{env.cls.__name__} decode state"), torch.no_grad():
        ds = a.new_decode_state(3, cap)
        assert ds.n_slots == 3 and ds.capacity >= cap
        assert ds.lengths().tolist() == [0, 0, 0]

        def start(slot: int) -> None:
            p = prompts[slot]
            pre = a.prefill(p[None, :-tail])
            ds.insert(slot, pre.cache, len(p) - tail)
            logits = ds.extend(slot, p[-tail:])
            assert int(ds.lengths()[slot]) == len(p)
            toks[slot] = [int(logits.float().argmax())]

        start(0)
        start(2)
        for t in range(3 * N):
            if t == 3:
                start(1)          # refill the idle slot mid-flight
            active = torch.tensor([s in toks and len(toks[s]) < N for s in range(3)])
            if not active.any():
                break
            before = ds.lengths()
            ids = torch.tensor([toks[s][-1] if s in toks else 0 for s in range(3)])
            logits = ds.step(ids, active)
            assert logits.shape[0] == 3
            after = ds.lengths()
            for s in range(3):
                assert int(after[s]) == int(before[s]) + int(active[s]), f"slot {s} length after step"
                if active[s]:
                    toks[s].append(int(logits[s].float().argmax()))
        ds.evict(0)
        assert int(ds.lengths()[0]) == 0
    for s, p in prompts.items():
        ref, ref_logits = env.ref_greedy(p, N, dt)
        _assert_greedy(toks[s], ref, ref_logits, dt, f"slot {s} greedy")


# ------------------------------------------------------------------------------------------------- 8. capabilities
_CAP_METHODS = {
    Capability.ATTENTION_OUTPUT: lambda a, ids: a.attention_probe(ids, (0,), torch.tensor([ids.shape[1] - 1])),
    Capability.ATTENTION_SCORES: lambda a, ids: a.attention_mass(ids, query_every=2, min_gap=3, sinks=1, stride=2,
                                                                 query_block=4),
    Capability.ATTENTION_PROBS: lambda a, ids: a.per_layer_capture((0,), attn_out=True, attn_probs=True,
                                                                   hidden=True).__enter__(),
}


def test_absent_capabilities_raise(env: Env) -> None:
    try:
        a = env.cls.load(env.spec, CPU)
    except NotImplementedError:
        a = env.cls.__new__(env.cls)        # stub: the base-class refusals need no loaded model
    ids = env.ids(12, 16)[None]
    absent = [c for c in _CAP_METHODS if not env.cls.has(c)]
    for cap in absent:
        with pytest.raises(CapabilityError) as e:
            _CAP_METHODS[cap](a, ids)
        assert e.value.capability == cap
    if not absent:
        pytest.skip(f"{env.cls.__name__} has every capability")


def test_attention_probe(env: Env) -> None:
    if not env.cls.has(Capability.ATTENTION_OUTPUT):
        pytest.skip(f"{env.cls.__name__} lacks ATTENTION_OUTPUT")
    _continuous(env)
    a = env.adapter()
    dt, T = env.dtype(a), 20
    ids = env.ids(T, 17)[None]
    layers = (0, a.cache.n_layers - 1)
    qpos = torch.tensor([5, T - 1])
    with phase2(f"{env.cls.__name__}.attention_probe"):
        p = a.attention_probe(ids, layers, qpos)
    assert p.layers == layers and torch.equal(p.q_positions.cpu(), qpos)
    for j in range(len(layers)):
        q, k, v, o, w_o = (x.float() for x in (p.q[j], p.k[j], p.v[j], p.o[j], p.w_o[j]))
        H, n_kv = q.shape[0], k.shape[0]
        assert q.shape[1] == len(qpos) and k.shape[1] == v.shape[1] == T and o.shape[0] == len(qpos)
        assert w_o.shape[1] == H * v.shape[2]
        kk, vv = k.repeat_interleave(H // n_kv, 0), v.repeat_interleave(H // n_kv, 0)
        scores = torch.einsum("hqd,htd->hqt", q, kk) * p.scaling
        causal = torch.arange(T)[None, :] <= qpos[:, None]
        probs = torch.softmax(scores.masked_fill(~causal[None], float("-inf")), -1)
        attn = torch.einsum("hqt,htd->qhd", probs, vv).reshape(len(qpos), -1)
        _close(attn @ w_o.T, o, dt, f"layer {layers[j]}: o != softmax(q k * scaling) v W_o")


def test_attention_mass(env: Env) -> None:
    if not env.cls.has(Capability.ATTENTION_SCORES):
        pytest.skip(f"{env.cls.__name__} lacks ATTENTION_SCORES")
    _continuous(env)
    a = env.adapter()
    T, stride, min_gap = 20, 2, 3
    ids = env.ids(T, 18)[None]
    kw = dict(query_every=2, min_gap=min_gap, sinks=1, stride=stride)
    with phase2(f"{env.cls.__name__}.attention_mass"):
        m = a.attention_mass(ids, query_block=4, **kw)
        m1 = a.attention_mass(ids, query_block=1, **kw)
    heads = a.cache.slots[0].heads if a.kind == "gqa" else 1
    assert m.shape == (a.cache.n_layers, heads, -(-T // stride)) and m.dtype == torch.float32
    assert torch.isfinite(m).all() and (m >= 0).all() and m.sum() > 0
    assert (m[..., -1] == 0).all(), "keys t > T - 1 - min_gap get no mass"
    _close(m1, m, torch.float32, "query_block is a memory knob, not a result knob", {torch.float32: 1e-4})


def test_per_layer_capture(env: Env) -> None:
    if not env.cls.has(Capability.ATTENTION_PROBS):
        pytest.skip(f"{env.cls.__name__} lacks ATTENTION_PROBS")
    a = env.adapter()
    T = 15
    ids = env.ids(T, 19)[None]
    layers = (0, a.cache.n_layers - 1)
    with phase2(f"{env.cls.__name__}.per_layer_capture"), torch.no_grad():
        with a.per_layer_capture(layers, attn_out=True, attn_probs=True, hidden=True) as tr:
            out = a.forward(ids, a.new_cache(1), position_ids=_positions(T), hidden_layers=layers)
        o_in = a.o_proj_inputs(ids, a.new_cache(1), layers)
    for j, layer in enumerate(layers):
        assert tr.attn_out[layer].shape[:2] == (1, T)
        probs = tr.attn_probs[layer].float()
        assert probs.shape[0] == 1 and probs.shape[-2:] == (T, T)
        assert torch.allclose(probs.sum(-1), torch.ones(()), atol=1e-2)
        assert torch.equal(tr.hidden[layer], out.hidden[j])
        assert o_in[j].ndim == 2 and o_in[j].shape[0] == 1
