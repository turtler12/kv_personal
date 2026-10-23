"""The native chat head of a mapped arm (``map:<name>+nativehead``; ``kvt.maps.bridge.HeadRows``) on the tiny Gemma-4
pair (``test_gemma4``: e2b ``gemma4_kv`` source -> 31b receiver, sliding window W = 8, so the sliding layers keep the
last 7 positions), CPU, float32.

Checks, each at a prefix shorter (5) and longer (17) than the sliding window: the receiver's own slots as the "map"
give the same cache with and without the swap (its native head prefill is its own prefill's first rows); with a
random map, the slots ``from_slots`` receives hold the native head slots on the head positions every slot keeps (the
full layers always, the sliding layers only while the head is inside their tail) and the map's rows everywhere else,
and the cache's head rows equal the receiver's native prefill of the head; a span whose ids leave the head early keeps
the map's rows past the match; left-padded [B, T] positions (pads clamped to 0); ``MappedPrefix.pieces`` (the paged
decode path) equals ``build``.
"""

from __future__ import annotations

import pytest
import torch

from tests.models_gemma4.test_gemma4 import W, _ids, _random_e2b_31b_map, _rel, tiny_adapter, tiny_kv_adapter

HEAD = (2, 5, 6)                    # <bos> + two "turn" ids: the receiver's constant chat head in these tests
H = len(HEAD)
LENGTHS = (5, W + 9)                # inside / beyond the sliding window (the tail keeps W - 1 = 7 positions)


def _prompt(p: int, seed: int = 3) -> torch.Tensor:
    """[1, p] ids opening with the head."""
    return torch.cat([torch.tensor(HEAD), _ids(p - H, seed)])[None]


def _mapped(a) -> list[str]:  # noqa: ANN001
    return [s.name for s in a.cache.slots if s.mapped]


def _spy(monkeypatch: pytest.MonkeyPatch, a) -> list[dict]:  # noqa: ANN001
    """Record the slots and positions ``a.from_slots`` receives (then build as usual)."""
    seen: list[dict] = []
    real = a.from_slots

    def spy(slots, *, positions, **kw):  # noqa: ANN001, ANN003, ANN202
        seen.append({"slots": {k: [None if x is None else x.clone() for x in v] for k, v in slots.items()},
                     "positions": torch.as_tensor(positions).cpu().clone()})
        return real(slots, positions=positions, **kw)

    monkeypatch.setattr(a, "from_slots", spy)
    return seen


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    root = tmp_path_factory.mktemp("nativehead")
    src, tgt = tiny_kv_adapter(root / "kv"), tiny_adapter(root, "31b")
    return src, tgt, _random_e2b_31b_map(src, tgt)


@pytest.mark.parametrize("p", LENGTHS)
def test_own_slots_as_map_are_unchanged(pair, p: int) -> None:  # noqa: ANN001
    """The receiver's own slots of the prompt as the "map": the swap changes nothing (its native head rows are its own
    prefill's first rows), the cache and the next tokens' logits."""
    from kvt.maps import bridge

    _, tgt, _ = pair
    t = p + 6
    ids = torch.cat([_prompt(p), _ids(6, 4)[None]], dim=1)
    own = tgt.to_slots(tgt.prefill(ids[:, :p]).cache)
    names = _mapped(tgt)

    def ident(s):  # noqa: ANN001, ANN202
        return {k: s[k] for k in names}

    head = bridge.head_rows(tgt, ids[:, :p], HEAD)
    assert head is not None and head.lengths.tolist() == [H]
    with torch.no_grad():
        caches = [bridge.mapped_cache(own, ident, tgt, positions=torch.arange(p), map_dtype=None, frozen=False,
                                      head=hd) for hd in (None, head)]
        for i in tgt.lay.own:
            assert _rel(caches[1].layers[i].keys, caches[0].layers[i].keys) < 1e-5, i
            assert _rel(caches[1].layers[i].values, caches[0].layers[i].values) < 1e-5, i
        logits = [tgt.forward(ids[:, p:], c, position_ids=torch.arange(p, t)[None], logits_to_keep=t - p).logits
                  for c in caches]
    assert _rel(logits[1], logits[0]) < 1e-4


@pytest.mark.parametrize("p", LENGTHS)
def test_random_map_head_rows_are_native(pair, p: int, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """A random map: the slots ``from_slots`` receives hold the native head slots (bitwise, cast) on every head
    position a slot keeps and the map's rows elsewhere; the head is in the sliding tail only when p <= W - 1. The
    built cache's head rows equal the receiver's native prefill of the head (RoPE re-applied at 0..h-1)."""
    from kvt.maps import bridge

    src, tgt, sm = pair
    ids = _prompt(p)
    slots = bridge.source_slots(src, ids)
    seen = _spy(monkeypatch, tgt)
    with torch.no_grad():
        plain = bridge.mapped_cache(slots, sm, tgt, positions=torch.arange(p), map_dtype=torch.float32, frozen=False)
        swapped = bridge.mapped_cache(slots, sm, tgt, positions=torch.arange(p), map_dtype=torch.float32,
                                      frozen=False, head=bridge.head_rows(tgt, ids, HEAD))
        native = tgt.prefill(torch.tensor([HEAD])).cache
    del plain
    native_slots = bridge.native_head_slots(tgt, HEAD)
    ref, got = seen[0]["slots"], seen[1]["slots"]
    hit = {"sliding": 0, "full": 0}
    for name in _mapped(tgt):
        for i, x in enumerate(got[name]):
            if x is None:
                continue
            n = int(x.shape[1])
            cols = torch.arange(p)[p - n:]
            is_head = cols < H
            assert torch.equal(x[:, ~is_head], ref[name][i][:, ~is_head]), (name, i)
            if is_head.any():
                want = native_slots[name][i][:, cols[is_head]].to(x.dtype)
                assert torch.equal(x[:, is_head], want), (name, i)
                assert not torch.allclose(x[:, is_head], ref[name][i][:, is_head]), (name, i)   # the swap did act
                hit["sliding" if tgt.lay.is_sliding(i) else "full"] += 1
    assert hit["full"] > 0
    assert (hit["sliding"] > 0) == (p <= W - 1)              # beyond the window the head left the sliding tail
    for i in tgt.lay.own:
        layer = swapped.layers[i]
        keep = int(layer.keys.shape[2])
        if keep < p:                                          # a sliding tail without the head
            assert tgt.lay.is_sliding(i) and p > W - 1
            continue
        assert _rel(layer.keys[:, :, :H], native.layers[i].keys) < 1e-5, i
        assert _rel(layer.values[:, :, :H], native.layers[i].values) < 1e-5, i


def test_partial_match_and_no_match(pair, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """A span that leaves the head after its first id gets the native row 0 only; one that never matches: no swap."""
    from kvt.maps import bridge

    src, tgt, sm = pair
    ids = _prompt(12)
    ids[0, 1] = 40
    head = bridge.head_rows(tgt, ids, HEAD)
    assert head is not None and head.lengths.tolist() == [1]
    other = ids.clone()
    other[0, 0] = 41
    assert bridge.head_rows(tgt, other, HEAD) is None
    assert bridge.head_rows(tgt, ids, None) is None
    seen = _spy(monkeypatch, tgt)
    slots = bridge.source_slots(src, ids)
    with torch.no_grad():
        for hd in (None, head):
            bridge.mapped_cache(slots, sm, tgt, positions=torch.arange(12), map_dtype=torch.float32, frozen=False,
                                head=hd)
    native_slots = bridge.native_head_slots(tgt, HEAD)
    for i in tgt.cache.slot("k_g").layers:
        x, r = seen[1]["slots"]["k_g"][i], seen[0]["slots"]["k_g"][i]
        assert torch.equal(x[:, 0], native_slots["k_g"][i][:, 0]) and torch.equal(x[:, 1:], r[:, 1:])


def test_left_padded_rows(pair, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """[B, T] positions of a left-padded batch (pad columns clamped to 0): row 0 unpadded with the whole head, row 1
    two pads then a 2-id head match. Only the real head columns change: row 0 columns 0..2, row 1 columns 2..3 (its
    positions 0..1), never a pad column."""
    from kvt.maps import bridge

    _, tgt, _ = pair
    t = 9
    names = _mapped(tgt)
    g = torch.Generator().manual_seed(1)
    slots = {s.name: [torch.randn(2, t, s.width, generator=g) if i in s.layers else None
                      for i in range(tgt.cache.n_layers)] for s in tgt.cache.slots if s.name in names}
    pos = torch.stack([torch.arange(t), torch.cat([torch.zeros(2, dtype=torch.long), torch.arange(t - 2)])])
    head = bridge.HeadRows(slots=bridge.native_head_slots(tgt, HEAD), lengths=torch.tensor([H, 2]))
    before = {k: [None if x is None else x.clone() for x in v] for k, v in slots.items()}
    seen = _spy(monkeypatch, tgt)
    with torch.no_grad():
        bridge.mapped_cache(slots, lambda s: s, tgt, positions=pos, map_dtype=None, frozen=False, head=head)
    got, native = seen[0]["slots"], head.slots
    for name in names:
        for i, x in enumerate(got[name]):
            if x is None:
                continue
            n = int(x.shape[1])
            want = slots[name][i][:, t - n:].clone()
            for b, cols in ((0, [0, 1, 2]), (1, [2, 3])):
                for c in cols:
                    if c >= t - n:
                        want[b, c - (t - n)] = native[name][i][0, int(pos[b, c])]
            assert torch.equal(x, want), (name, i)
    for name in names:                                                  # the caller's slots were never written
        assert all(x is None or torch.equal(x, y) for x, y in zip(slots[name], before[name], strict=True))


@pytest.mark.parametrize("p", LENGTHS)
def test_pieces_equal_build(pair, p: int, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """``MappedPrefix.pieces`` (the paged decode's path: 4-token source pieces at positions start..) swaps the same
    rows as ``build``: the full layers' k_g of the pieces, joined, equal the build's; the head rows are native."""
    from kvt.evals.arms import MappedPrefix
    from kvt.maps import bridge

    src, tgt, sm = pair
    ids = tuple(int(i) for i in _prompt(p)[0])
    pref = MappedPrefix(key="k", ids=ids, source=src, slot_map=sm, map_dtype="fp32", head=HEAD)
    seen = _spy(monkeypatch, tgt)
    monkeypatch.setattr(src, "prefill_chunk", 4)
    with torch.no_grad():
        pref.build(tgt)
        n_pieces = len(list(pref.pieces(tgt, 4)))
    assert n_pieces > 1
    whole, parts = seen[0], seen[1:]
    assert torch.equal(torch.cat([s["positions"].reshape(-1) for s in parts]), torch.arange(p))
    native_slots = bridge.native_head_slots(tgt, HEAD)
    for i in tgt.cache.slot("k_g").layers:
        joined = torch.cat([s["slots"]["k_g"][i] for s in parts], dim=1)
        assert _rel(joined, whole["slots"]["k_g"][i]) < 1e-5, i
        assert torch.equal(joined[:, :H], native_slots["k_g"][i].to(joined.dtype))


def test_packed_positions_refused(pair) -> None:  # noqa: ANN001
    from kvt.maps import bridge

    _, tgt, _ = pair
    names = _mapped(tgt)
    slots = {s.name: [torch.zeros(1, 6, s.width) if i in s.layers else None for i in range(tgt.cache.n_layers)]
             for s in tgt.cache.slots if s.name in names}
    head = bridge.HeadRows(slots=bridge.native_head_slots(tgt, HEAD), lengths=torch.tensor([H]))
    with pytest.raises(ValueError, match="packed"):
        bridge.mapped_cache(slots, lambda s: s, tgt, positions=torch.tensor([0, 1, 2, 0, 1, 2]), map_dtype=None,
                            frozen=False, head=head)


def test_native_head_slots_cached(pair) -> None:  # noqa: ANN001
    """One prefill per receiver and head: the same object back; another head, another entry."""
    from kvt.maps import bridge

    _, tgt, _ = pair
    a = bridge.native_head_slots(tgt, HEAD)
    assert bridge.native_head_slots(tgt, list(HEAD)) is a
    b = bridge.native_head_slots(tgt, HEAD[:2])
    assert b is not a and _rel(b["k_g"][2], a["k_g"][2][:, :2]) < 1e-5
    assert set(a) == set(_mapped(tgt)) and all(x.shape[1] == H for per in a.values() for x in per if x is not None)
