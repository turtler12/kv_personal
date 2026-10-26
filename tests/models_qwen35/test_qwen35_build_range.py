"""A mapped document prefix built on a Qwen3.5 fixed decode state (``MappedPrefix.build`` -> ``bridge.mapped_prefix``
-> ``from_slot_stream``): source ranges of ``build_range`` tokens, each mapped in ONE application (not token by
token); the cache equals the token-by-token map (``map_chunk=1``) up to float noise; the tracked working set of a
build stays within the range's reserve in ``build_bytes`` plus the held prefix; a native prefix prefills in
``chunk``-token forwards."""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from torch.utils._pytree import tree_leaves

pytest.importorskip("transformers")

from kvt.engine import padded  # noqa: E402
from kvt.evals.arms import BUILD_RANGE, MappedPrefix, NativePrefix  # noqa: E402
from kvt.maps import bridge  # noqa: E402

from tests.models_qwen35.q35_tiny import tiny_adapter  # noqa: E402
from tests.models_qwen35.test_qwen35_chunked_prefix import _random_map  # noqa: E402

HEAD = (5, 9, 13)
T = 37


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    root = tmp_path_factory.mktemp("q35range")
    src = tiny_adapter(root, blocks=2, hidden=48, seed=1, name="tiny-q35-src")
    tgt = tiny_adapter(root, blocks=2, hidden=48, seed=2, name="tiny-q35-tgt")
    tgt.record_inputs = False   # what kvt.evals.run sets on hybrid decoders
    return src, tgt, _random_map(src, tgt)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max()) / (float(b.float().abs().max()) or 1.0)


def _ids(seed: int, n: int = T) -> tuple[int, ...]:
    g = torch.Generator().manual_seed(seed)
    return HEAD + tuple(torch.randint(20, 97, (n - len(HEAD),), generator=g).tolist())


def _same_cache(a, b, tgt) -> None:  # noqa: ANN001
    for i in tgt.attn_layers:
        assert _rel(b.layers[i].keys, a.layers[i].keys) < 1e-5 and _rel(b.layers[i].values, a.layers[i].values) < 1e-5
    for i in tgt.delta_layers:
        assert _rel(b.layers[i].conv_states[0], a.layers[i].conv_states[0]) < 1e-5, i
        assert _rel(b.layers[i].recurrent_states[0], a.layers[i].recurrent_states[0]) < 1e-5, i


def test_range_arithmetic(pair, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """range_bytes = source capture piece + max(activations, mapped slots + one layer map); build_range capped."""
    src, tgt, sm = pair
    pre = MappedPrefix("d", _ids(1), source=src, slot_map=sm, map_dtype="fp32", head=HEAD)
    kv = src.capture_bytes()[0]
    out = sum(s.width * len(s.layers) for s in tgt.cache.mapped_slots) * 4     # fp32 map, fp32 receiver: no cast
    layer = max(m.d_in + 2 * m.d_out for m in sm.layers) * 4
    assert pre.range_bytes(tgt) == kv + max(kv, out + layer)
    assert pre.build_range(tgt) == min(T, BUILD_RANGE)
    bpt = tgt.cache.bytes_per_token()
    assert pre.build_range(tgt, 10 ** 9) == T
    assert pre.build_range(tgt, 5) == max(1, 5 * bpt // pre.range_bytes(tgt))
    monkeypatch.setattr(src, "prefill_chunk", 6)
    assert pre.build_range(tgt, 10 ** 9) == 6
    assert pre.build_bytes(tgt) == {torch.device("cpu"): src.stream_bytes(T) + 6 * pre.range_bytes(tgt)}
    monkeypatch.setattr(tgt, "paged_decode", True, raising=False)   # a paged receiver maps piece by piece
    assert pre.build_bytes(tgt) == {torch.device("cpu"): src.stream_bytes(T)}


@pytest.mark.parametrize("chunk", [10 ** 9, 40])
def test_one_map_per_range_equals_token_by_token(pair, monkeypatch: pytest.MonkeyPatch, chunk: int) -> None:  # noqa: ANN001
    """The build maps each source range in one ``map_slots`` call; the cache equals ``map_chunk=1`` (one call per
    token, the old fixed-state step) up to float noise."""
    src, tgt, sm = pair
    monkeypatch.setattr(src, "prefill_chunk", 8)
    pre = MappedPrefix("d", _ids(2), source=src, slot_map=sm, map_dtype="fp32", head=HEAD)
    c = pre.build_range(tgt, chunk)
    calls: list[int] = []
    real = bridge.map_slots

    def counted(slots, mapper, **kw):  # noqa: ANN001, ANN003, ANN202
        calls.append(int(next(x for per in slots.values() for x in per if x is not None).shape[1]))
        return real(slots, mapper, **kw)

    monkeypatch.setattr(bridge, "map_slots", counted)
    new = pre.build(tgt, chunk)
    want = [c] * (T // c) + ([T % c] if T % c else [])
    assert calls == want
    calls.clear()
    with torch.inference_mode():
        old = bridge.mapped_prefix(src, tgt, sm, torch.tensor([pre.ids]), map_dtype=torch.float32, head=HEAD,
                                   source_chunk=c, map_chunk=1)
    assert calls == [1] * T
    _same_cache(old, new, tgt)


class _Live(TorchDispatchMode):
    """Bytes of the storages op outputs allocate (views and in-place results of an input's storage excluded) while
    any tensor on them lives; ``peak`` = their largest sum."""

    def __init__(self) -> None:
        super().__init__()
        self.refs: dict[int, list[int]] = {}       # storage ptr -> [live tensors, bytes]
        self.now = self.peak = 0
        self.at = ""

    def _drop(self, key: int) -> None:
        r = self.refs[key]
        r[0] -= 1
        if not r[0]:
            self.now -= r[1]
            del self.refs[key]

    def track(self, x: torch.Tensor, inputs: frozenset[int] = frozenset(), op: str = "piece") -> None:
        key = x.untyped_storage().data_ptr()
        if not key or (key in inputs and key not in self.refs):
            return
        if key not in self.refs:
            self.refs[key] = [0, x.untyped_storage().nbytes(), op, tuple(x.shape)]
            self.now += self.refs[key][1]
            if self.now > self.peak:
                agg: dict = {}
                for r in self.refs.values():
                    agg[r[2]] = agg.get(r[2], 0) + r[1]
                self.peak, self.at = self.now, (op, tuple(x.shape), sorted(agg.items(), key=lambda kv: -kv[1])[:14])
        self.refs[key][0] += 1
        weakref.finalize(x, self._drop, key)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # noqa: ANN001, ANN204
        ins = frozenset(t.untyped_storage().data_ptr() for t in tree_leaves((args, kwargs or {}))
                        if isinstance(t, torch.Tensor))
        out = func(*args, **(kwargs or {}))
        for x in tree_leaves(out):
            if isinstance(x, torch.Tensor):
                self.track(x, ins, str(func))
        return out


def test_build_working_set_within_its_reserve(pair, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """Every tensor the build makes after the source's range forwards (the yielded capture pieces, the map, the head
    swap, the receiver's stream) stays within one range's reserve (``build_bytes`` less the source's streamed
    cache) plus the held prefix (``padded.prefix_bytes``). The source forwards run unprobed (their causal bias is a
    tensor subclass a dispatch mode cannot wrap); their activations are the ``act`` term."""
    src, tgt, sm = pair
    n = 250                                         # ranges of 96, 96, 58: per-token terms dominate
    pre = MappedPrefix("d", _ids(3, n), source=src, slot_map=sm, map_dtype="fp32", head=HEAD)
    pre.build(tgt)                                  # the native head memo, outside the probe
    monkeypatch.setattr(src, "prefill_chunk", 96)
    # the receiver folds 32 tokens at a time: the tiny model's 16-dim DeltaNet heads make the fp32 chunk kernel's
    # 64 x 64 blocks ~4x wider per token than a real model's (128-dim heads), where it fits in the freed piece
    monkeypatch.setattr(tgt, "prefill_chunk", 32)
    chunk = 10 ** 9
    c = pre.build_range(tgt, chunk)
    assert c == pre.build_range(tgt) == 96
    spy = _Live()
    real = src.capture_chunks

    def quiet(ids, **kw):  # noqa: ANN001, ANN003, ANN202
        it = real(ids, **kw)
        while True:
            with _disable_current_modes():
                part = next(it, None)
            if part is None:
                return
            for x in tree_leaves(part):
                if isinstance(x, torch.Tensor):
                    spy.track(x)
            box = [part]
            del part, x
            yield box.pop()     # hold no piece across the yield (as capture_chunks)

    monkeypatch.setattr(src, "capture_chunks", quiet)
    with spy:
        cache = pre.build(tgt, chunk)
    reserve = sum(pre.build_bytes(tgt).values()) - src.stream_bytes(n)
    assert reserve == c * pre.range_bytes(tgt)
    held = padded.prefix_bytes(tgt, n)
    assert spy.peak > c * src.capture_bytes()[0]    # the probe sees the ranges
    assert spy.peak <= reserve + held, f"{spy.peak} {reserve} {held} {spy.at}"
    assert int(cache.get_seq_length()) == n


def test_native_prefix_prefills_in_chunks(pair, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """``NativePrefix.build(receiver, chunk)`` prefills in forwards of at most ``chunk`` tokens (the receiver's
    ``prefill_chunk`` too); equal to one forward up to float noise."""
    _, tgt, _ = pair
    pre = NativePrefix("n", _ids(4))
    seen: list[int] = []
    real = tgt.forward

    def counted(ids, cache, **kw):  # noqa: ANN001, ANN003, ANN202
        seen.append(int(ids.shape[1]))
        return real(ids, cache, **kw)

    monkeypatch.setattr(tgt, "prefill_chunk", None)
    monkeypatch.setattr(tgt, "forward", counted)
    one = pre.build(tgt)
    assert seen == [T]
    seen.clear()
    pieces = pre.build(tgt, 10)
    assert seen == [10, 10, 10, 7]
    seen.clear()
    monkeypatch.setattr(tgt, "prefill_chunk", 8)
    pre.build(tgt, 10)
    assert max(seen) == 8
    _same_cache(one, pieces, tgt)
