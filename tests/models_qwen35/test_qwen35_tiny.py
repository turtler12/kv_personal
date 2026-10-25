"""Qwen35Adapter on a tiny random hybrid (fp32; tests/models_qwen35/q35_tiny.py): slot geometry, the to_slots ->
from_slots rebuild against the native cache (conv state, S, K / V, continuation logits and greedy tokens), striding,
the frozen prefix (immutable, equal logits, gradients reach exactly the inputs the cache depends on), left padding
and clone_cache."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.models.base import is_shifted
from tests.models_qwen35.q35_tiny import tiny_adapter

T = 37


@pytest.fixture(scope="module")
def ad(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    return tiny_adapter(tmp_path_factory.mktemp("q35"))


def _ids(n: int, seed: int, batch: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(16, 97, (batch, n), generator=g)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12))


def _greedy(ad, cache, first: torch.Tensor, start: int, steps: int) -> tuple[torch.Tensor, list[int]]:  # noqa: ANN001
    ids, toks, logits0 = first.to(ad.input_device), [], None
    for i in range(steps):
        lg = ad.forward(ids, cache, position_ids=torch.tensor([[start + i]])).logits[0, -1].float()
        logits0 = lg if logits0 is None else logits0
        toks.append(int(lg.argmax()))
        ids = torch.tensor([[toks[-1]]], device=ad.input_device)
    return logits0, toks


def test_cache_spec(ad) -> None:  # noqa: ANN001
    c = ad.cache
    assert c.slot_names == ("k", "v", "q_pre", "k_pre", "v_pre", "a", "b", "h")
    assert [s.name for s in c.mapped_slots] == ["k", "v", "q_pre", "k_pre", "v_pre", "a", "b"]
    assert (c.slot("h").width, c.slot("h").layers, c.slot("h").trainable) == (64, c.slot("a").layers, False)
    assert c.slot("k").layers == (3, 7) and c.slot("a").layers == (0, 1, 2, 4, 5, 6)
    assert (c.slot("k").width, c.slot("k").rope.rotary_dim) == (64, 8)
    assert [c.slot(s).width for s in ("q_pre", "k_pre", "v_pre", "a", "b")] == [32, 32, 64, 4, 4]
    assert ad.ROUTES == {"k": ("k",), "v": ("v",), **{s: ("h",) for s in ("q_pre", "k_pre", "v_pre", "a", "b")}}
    assert ad.rope_provenance["slots"]["k"]["shift_err"] < 1e-5


def test_rebuild_equals_native(ad) -> None:  # noqa: ANN001
    ids = _ids(T + 1, 1)
    native = ad.prefill(ids[:, :T].to(ad.input_device)).cache
    slots = ad.to_slots(native)
    for s, layers in (("k", (3, 7)), ("q_pre", (0, 1, 2, 4, 5, 6))):
        assert [i for i, t in enumerate(slots[s]) if t is not None] == list(layers)
    rebuilt = ad.from_slots(slots, positions=torch.arange(T), dtype=ad.dtype, frozen=False)
    assert not is_shifted(rebuilt) and rebuilt.get_seq_length() == T
    for i in ad.delta_layers:
        assert torch.equal(rebuilt.layers[i].conv_states[0], native.layers[i].conv_states[0])
        assert _rel(rebuilt.layers[i].recurrent_states[0], native.layers[i].recurrent_states[0]) < 1e-6
        assert rebuilt.has_previous_state(i)
    for i in ad.attn_layers:
        assert _rel(rebuilt.layers[i].keys, native.layers[i].keys) < 1e-5
        assert torch.equal(rebuilt.layers[i].values, native.layers[i].values)
    # a multi-token continuation (chunk kernel + conv over the state) and a greedy decode (1-token kernels)
    cont = _ids(5, 2).to(ad.input_device)
    pos = torch.arange(T, T + 5)[None]
    a = ad.forward(cont, ad.clone_cache(native), position_ids=pos, logits_to_keep=5).logits
    b = ad.forward(cont, ad.clone_cache(rebuilt), position_ids=pos, logits_to_keep=5).logits
    assert _rel(b, a) < 1e-4
    la, ta = _greedy(ad, native, ids[:, T:], T, 8)
    lb, tb = _greedy(ad, rebuilt, ids[:, T:], T, 8)
    assert ta == tb and _rel(lb, la) < 1e-4
    # the mapped slots round-trip through the rebuilt cache (recorded inputs = the given slots); it has no h
    back = ad.to_slots(ad.from_slots({s: v for s, v in slots.items() if s != "h"}, positions=torch.arange(T),
                                     dtype=ad.dtype, frozen=False))
    assert back["h"] == [None] * ad.cache.n_layers
    for s, per in slots.items():
        for x, y in zip(per, back[s], strict=True):
            assert s == "h" or ((x is None) == (y is None) and (x is None or _rel(y, x) < 1e-5))


def test_h_spans_every_deltanet_slot(ad) -> None:  # noqa: ANN001
    """``h`` = the projections' input: every DeltaNet slot is exactly its own linear image of h (the routed feature)."""
    slots = ad.to_slots(ad.prefill(_ids(T, 6).to(ad.input_device)).cache)
    kd = ad.cache.slot("k_pre").width
    for i in ad.delta_layers:
        la = ad.model.model.layers[i].linear_attn
        h = slots["h"][i]
        assert h.shape == (1, T, 64)
        qkv = h @ la.in_proj_qkv.weight.T
        for s, want in (("q_pre", qkv[..., :kd]), ("k_pre", qkv[..., kd:2 * kd]), ("v_pre", qkv[..., 2 * kd:]),
                        ("a", h @ la.in_proj_a.weight.T), ("b", h @ la.in_proj_b.weight.T)):
            assert _rel(slots[s][i], want) < 1e-5, (s, i)
    assert all(slots["h"][i] is None for i in ad.attn_layers)


def test_stride(ad) -> None:  # noqa: ANN001
    cache = ad.prefill(_ids(T, 3).to(ad.input_device)).cache
    full, every = ad.to_slots(cache), ad.to_slots(cache, stride=4)
    for s, per in full.items():
        for x, y in zip(per, every[s], strict=True):
            assert (x is None and y is None) or torch.allclose(y, x[:, ::4], atol=1e-5, rtol=0)


def _frozen_forward(ad, slots, cont: torch.Tensor):  # noqa: ANN001, ANN202
    """A train-mode forward of ``cont`` on a frozen cache of ``slots``: (cache, logits)."""
    ad.train_mode = True
    try:
        frozen = ad.from_slots(slots, positions=torch.arange(T), dtype=ad.dtype, frozen=True)
        out = ad.forward(cont, frozen, position_ids=torch.arange(T, T + cont.shape[1])[None],
                         logits_to_keep=cont.shape[1])
    finally:
        ad.train_mode = False
    return frozen, out.logits


def test_frozen_prefix(ad) -> None:  # noqa: ANN001
    """Equal logits to the plain cache and nothing stored by the forward (twice: the same logits)."""
    native = ad.prefill(_ids(T, 4).to(ad.input_device)).cache
    slots = ad.to_slots(native)
    cont = _ids(4, 5).to(ad.input_device)
    frozen, lf = _frozen_forward(ad, slots, cont)
    before = {i: (frozen.layers[i].conv_states[0].clone(), frozen.layers[i].recurrent_states[0].clone())
              for i in ad.delta_layers}
    assert frozen.get_seq_length() == T and ad.to_slots(frozen)["a"][0].shape[1] == T
    plain = ad.from_slots(slots, positions=torch.arange(T), dtype=ad.dtype, frozen=False)
    lp = ad.forward(cont, plain, position_ids=torch.arange(T, T + 4)[None], logits_to_keep=4).logits
    assert _rel(lf.detach(), lp) < 1e-4
    with torch.no_grad():
        again = ad.forward(cont, frozen, position_ids=torch.arange(T, T + 4)[None], logits_to_keep=4).logits
    assert torch.equal(again, lf.detach()) and frozen.get_seq_length() == T
    for i, (cols, state) in before.items():
        assert torch.equal(frozen.layers[i].conv_states[0], cols)
        assert torch.equal(frozen.layers[i].recurrent_states[0], state)


def test_frozen_prefix_gradients(ad) -> None:  # noqa: ANN001
    """The continuation's gradient reaches k / v at every prefix token, k_pre / v_pre (through S) at least at the
    recent ones, the gates a / b somewhere, and q_pre exactly at the last kernel - 1 = 3 tokens (the conv state: S
    never reads q). Calls that need a gradient run whichever kernel ``kvt.models.gated_delta`` picks."""
    native = ad.prefill(_ids(T, 4).to(ad.input_device)).cache

    def run() -> dict[str, list[torch.Tensor | None]]:
        slots = {s: [None if t is None else t.detach().clone().requires_grad_(True) for t in per]
                 for s, per in ad.to_slots(native).items()}
        _, lf = _frozen_forward(ad, slots, _ids(4, 5).to(ad.input_device))
        lf.float().pow(2).sum().backward()
        return slots

    slots = run()
    for s in ("k", "v", "k_pre", "v_pre", "a", "b"):
        for t in slots[s]:
            if t is not None:   # S forgets old tokens (random gates decay fast): early gradients may underflow
                assert t.grad is not None and bool(torch.isfinite(t.grad).all()), s
                live = t.grad.abs().sum(-1)[0] > 0
                want = {"k": live[1:].all(), "v": live[1:].all(), "k_pre": live[-4:].all(), "v_pre": live[-4:].all()}
                assert bool(want.get(s, live.any())), s
    for t in slots["q_pre"]:
        if t is not None:
            nz = t.grad.abs().sum(-1)[0] > 0
            assert bool(nz[-3:].all()) and not bool(nz[:-3].any())


def test_left_padding(ad) -> None:  # noqa: ANN001
    """A left-padded batch strips (positions) to each row's own slots, and from_slots ignores whatever the pad
    columns of the slots hold (S equals the row alone). Batched vs single-row kernels (TF32 inside fla's Triton
    kernels on fp32 inputs) differ by ~2e-4 relative, hence 1e-3."""
    n1 = T - 9
    ids = _ids(T, 6, batch=2)
    mask = torch.ones(2, T, dtype=torch.long)
    mask[1, : T - n1] = 0
    ids[1, : T - n1] = 0
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    dev = ad.input_device
    padded = ad.prefill(ids.to(dev), attention_mask=mask.to(dev), position_ids=pos.to(dev)).cache
    assert is_shifted(padded)
    with pytest.raises(ValueError, match="positions"):
        ad.to_slots(padded)
    got = ad.to_slots(padded, positions=pos)
    alone = ad.prefill(ids[1:, T - n1:].to(dev)).cache
    want = ad.to_slots(alone)
    for s, per in want.items():
        for x, y in zip(per, got[s], strict=True):
            assert (x is None) == (y is None) and (x is None or _rel(y[1:, T - n1:], x) < 1e-3), s
    junk = {s: [None if t is None else t.clone() for t in per] for s, per in got.items()}
    for per in junk.values():
        for t in per:
            if t is not None:
                t[1, : T - n1] = 3.0
    rebuilt = ad.from_slots(junk, positions=pos, dtype=ad.dtype, frozen=False)
    for i in ad.delta_layers:
        assert _rel(rebuilt.layers[i].recurrent_states[0][1:], alone.layers[i].recurrent_states[0]) < 1e-3
        assert _rel(rebuilt.layers[i].recurrent_states[0][:1], padded.layers[i].recurrent_states[0][:1]) < 1e-5


def test_clone_cache_repeats_rows(ad) -> None:  # noqa: ANN001
    cache = ad.prefill(_ids(T, 7).to(ad.input_device)).cache
    two = ad.clone_cache(cache, 2)
    for i in ad.delta_layers:
        assert torch.equal(two.layers[i].recurrent_states[0][1], cache.layers[i].recurrent_states[0][0])
    s1, s2 = ad.to_slots(cache), ad.to_slots(two)
    assert torch.equal(s2["v_pre"][0][1], s1["v_pre"][0][0]) and torch.equal(s2["k"][3][1], s1["k"][3][0])


def test_o_proj_inputs(ad, tmp_path: Path) -> None:  # noqa: ANN001
    cache = ad.prefill(_ids(T, 8).to(ad.input_device)).cache
    (o,) = ad.o_proj_inputs(_ids(2, 9).to(ad.input_device), cache, [3])
    assert o.shape == (1, 4 * 32)
    with pytest.raises(ValueError, match="DeltaNet"):
        ad.o_proj_inputs(_ids(1, 9), cache, [0])
