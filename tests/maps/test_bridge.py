"""kvt.maps.bridge: the one source-prefill -> to_slots -> map -> from_slots path. Stub adapters record what they are
called with, so the order of operations, the dtypes and the positions are pinned; an identity SlotMap on a real
tiny model must reproduce the native next-token logits (skips while the tiny fixtures do not build)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.maps.bridge import map_slots, mapped_cache, mapped_prefix, source_slots, stacked
from kvt.models.base import ForwardOut


class _Src:
    """Source stub: prefill returns a marker cache; to_slots returns slot tensors from the ids."""

    input_device = torch.device("cpu")

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def prefill(self, ids, *, logits_to_keep):  # noqa: ANN001, ANN201
        self.calls.append(("prefill", ids.tolist(), logits_to_keep))
        return ForwardOut(logits=torch.zeros(1, 1, 2), cache=("cache", ids.shape[1]))

    def to_slots(self, cache, *, stride=1, positions=None):  # noqa: ANN001, ANN201
        self.calls.append(("to_slots", cache, stride, positions))
        t = cache[1]
        return {"k": [torch.arange(t * 4, dtype=torch.float32).reshape(1, t, 4)]}


class _Rcv:
    input_device = torch.device("cpu")
    dtype = torch.bfloat16

    def __init__(self, rope: bool = True) -> None:
        self.calls: list[dict] = []
        self.cache = SimpleNamespace(slots=(SimpleNamespace(name="k", rope="rope" if rope else None),))

    def from_slots(self, slots, *, positions, dtype, frozen):  # noqa: ANN001, ANN201
        self.calls.append({"slots": slots, "positions": positions, "dtype": dtype, "frozen": frozen})
        return "RCV_CACHE"


def _double_map() -> SlotMap:
    m = SlotLayerMap(target_layer=0, target_slot="k", inputs=((0, "k"),), heads=1, W=2 * torch.eye(4), x_mean=None,
                     y_mean=None)
    return SlotMap(source={}, receiver={}, n_target_layers=1, layers=(m,), meta={})


def test_mapped_prefix_order_and_dtypes() -> None:
    src, rcv = _Src(), _Rcv()
    ids = torch.tensor([[5, 6, 7]])
    out = mapped_prefix(src, rcv, _double_map(), ids, map_dtype=torch.float32)
    assert out == "RCV_CACHE"
    assert src.calls == [("prefill", [[5, 6, 7]], 1), ("to_slots", ("cache", 3), 1, None)]
    (call,) = rcv.calls
    assert call["dtype"] == torch.bfloat16 and call["frozen"] is False           # the receiver's own dtype
    assert torch.equal(call["positions"], torch.arange(3))
    got = call["slots"]["k"][0]
    assert got.dtype == torch.float32 and torch.equal(got, 2 * torch.arange(12.0).reshape(1, 3, 4))


def test_mapped_cache_with_a_callable_and_explicit_positions() -> None:
    rcv = _Rcv()
    slots = {"k": [torch.ones(2, 3, 4)]}
    pos = torch.tensor([[0, 0, 1], [0, 1, 2]])
    mapped_cache(slots, lambda s: {"k": [s["k"][0] * 3]}, rcv, positions=pos, map_dtype=None,
                 cache_dtype=torch.float32, frozen=True)
    (call,) = rcv.calls
    assert call["frozen"] is True and call["dtype"] == torch.float32 and torch.equal(call["positions"], pos)
    assert torch.equal(call["slots"]["k"][0], torch.full((2, 3, 4), 3.0))


def test_map_dtype_rules() -> None:
    slots = {"k": [torch.ones(1, 2, 4)]}
    with pytest.raises(ValueError, match="map_dtype"):
        map_slots(slots, _double_map(), map_dtype=None)
    with pytest.raises(ValueError, match="only for SlotMap"):
        map_slots(slots, lambda s: s, map_dtype=torch.float32)
    assert map_slots(slots, _double_map(), map_dtype=torch.bfloat16)["k"][0].dtype == torch.bfloat16
    with pytest.raises(ValueError, match="B, T"):
        source_slots(_Src(), torch.tensor([1, 2]))


def test_stacked_is_exact_preserves_none_and_returns_chunk_views() -> None:
    layers = [torch.full((1, 3, 4), float(i)) for i in range(5)]
    slots = {"k": [layers[0], None, layers[1], layers[2], layers[3], layers[4]]}
    got = stacked(slots, max_stack_bytes=2 * layers[0].numel() * layers[0].element_size())["k"]
    assert got[1] is None
    for actual, expected in zip((x for x in got if x is not None), layers, strict=True):
        assert torch.equal(actual, expected)
        assert actual._base is not None
    assert got[0].untyped_storage().data_ptr() == got[2].untyped_storage().data_ptr()
    assert got[3].untyped_storage().data_ptr() == got[4].untyped_storage().data_ptr()
    assert got[0].untyped_storage().data_ptr() != got[3].untyped_storage().data_ptr()


def test_stacked_mixed_shapes_and_single_live_layer_are_unchanged() -> None:
    a = torch.ones(1, 2, 3)
    b = torch.ones(1, 4, 3)
    slots = {"mixed": [a, None, b], "single": [None, a]}
    got = stacked(slots, destructive=True)
    assert got["mixed"][0] is a and got["mixed"][1] is None and got["mixed"][2] is b
    assert got["single"][0] is None and got["single"][1] is a
    assert slots["mixed"][0] is a and slots["mixed"][1] is None and slots["mixed"][2] is b
    assert slots["single"][0] is None and slots["single"][1] is a


def test_stacked_mutates_inputs_only_when_explicitly_requested() -> None:
    keep = [torch.full((1, 2, 3), float(i)) for i in range(3)]
    original = list(keep)
    stacked({"k": keep}, max_stack_bytes=keep[0].nbytes * 2)
    assert all(actual is expected for actual, expected in zip(keep, original, strict=True))

    release = [x.clone() for x in original]
    got = stacked({"k": release}, destructive=True, max_stack_bytes=release[0].nbytes * 2)["k"]
    assert release == [None, None, None]
    assert all(torch.equal(actual, expected) for actual, expected in zip(got, original, strict=True))


def test_stacked_bounds_each_torch_stack_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    real_stack = torch.stack
    allocations: list[int] = []

    def recording_stack(tensors, *args, **kwargs):  # noqa: ANN001, ANN202
        result = real_stack(tensors, *args, **kwargs)
        allocations.append(result.nbytes)
        return result

    monkeypatch.setattr(torch, "stack", recording_stack)
    layers = [torch.full((1, 4, 8), float(i)) for i in range(7)]
    cap = layers[0].nbytes * 2
    got = stacked({"k": layers}, destructive=True, max_stack_bytes=cap)["k"]
    assert allocations and max(allocations) <= cap
    assert all(torch.equal(layer, torch.full_like(layer, float(i))) for i, layer in enumerate(got))


def test_identity_map_reproduces_native_logits(tmp_path_factory: pytest.TempPathFactory,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end on the tiny Qwen3 model (fp32): the bridged prefix + one native step == the native forward."""
    try:
        from tests.fixtures.tiny_models import build

        fx = build("qwen3", Path(tmp_path_factory.mktemp("bridge_tiny")))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"tiny fixture does not build: {type(exc).__name__}: {exc}")
    from kvt.models import registry
    from kvt.models.base import Placement

    root = tmp_path_factory.mktemp("roots")
    monkeypatch.setenv("KVT_HOT", str(root / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(root / "durable"))
    a = registry.adapter_class(fx.spec.adapter).load(fx.spec, Placement(devices=("cpu",)))
    a.model.float()
    a.dtype = torch.float32
    layers = tuple(SlotLayerMap(target_layer=li, target_slot=s.name, inputs=((li, s.name),), heads=s.heads,
                                W=torch.eye(s.width), x_mean=None, y_mean=None)
                   for s in a.cache.slots for li in s.layers)
    ident = SlotMap(source={}, receiver={}, n_target_layers=a.cache.n_layers, layers=layers, meta={})
    seq = fx.ids(12, 0)[None]
    with torch.no_grad():
        native = a.prefill(seq, logits_to_keep=1).logits[0, -1]
        cache = mapped_prefix(a, a, ident, seq[:, :-1], map_dtype=torch.float32)
        step = a.forward(seq[:, -1:], cache, position_ids=torch.tensor([[11]])).logits[0, -1]
    assert (step - native).abs().max() / native.abs().max() < 1e-4


def test_rope_free_slots_reach_from_slots_in_the_cache_dtype() -> None:
    """A slot without RoPE is only cast by ``from_slots``: the bridge casts it as the map makes it (chunk by chunk);
    a RoPE slot arrives in the map dtype (the receiver rotates it)."""
    slots = {"k": [torch.arange(12.0).reshape(1, 3, 4)]}
    for rope, want in ((True, torch.float32), (False, torch.bfloat16)):
        for chunk in (None, 2):
            rcv = _Rcv(rope=rope)
            mapped_cache(slots, _double_map(), rcv, positions=torch.arange(3), map_dtype=torch.float32, frozen=False,
                         chunk=chunk)
            got = rcv.calls[0]["slots"]["k"][0]
            assert got.dtype == want and torch.equal(got.float(), 2 * slots["k"][0])


def test_put_head_refuses_a_mapped_slot_the_head_memo_lacks() -> None:
    from kvt.maps.bridge import HeadRows, _put_head

    pos = torch.arange(5)
    mapped = {"k": [torch.zeros(1, 5, 2)], "v": [torch.zeros(1, 5, 2)]}
    _put_head(mapped, [None], pos)                                       # no head: nothing to swap
    full = HeadRows(slots={"k": [torch.ones(1, 2, 2)], "v": [torch.ones(1, 2, 2)]}, length=2)
    _put_head(mapped, [full], pos)
    assert mapped["k"][0][0, :2].eq(1).all() and mapped["k"][0][0, 2:].eq(0).all()
    with pytest.raises(ValueError, match="slot v"):
        _put_head({"k": [torch.zeros(1, 5, 2)], "v": [torch.zeros(1, 5, 2)]},
                  [HeadRows(slots={"k": [torch.ones(1, 2, 2)]}, length=2)], pos)
