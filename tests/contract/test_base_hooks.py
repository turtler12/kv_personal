"""Frozen base types after the R1 refactor: slot entry layout and byte sizing, routing (adapter ``ROUTES``, cross
tables, span / state / rope_interleave validation), the ModelAdapter default hooks (capture_slots, mappable_prefix,
clone_cache, check_options), ``Example`` supervised rows / source prefix, ``Stage2Data.notes`` and ``StepKey``."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from kvt.data.base import Example
from kvt.models import base as B
from kvt.models.base import (
    CacheSpec,
    ModelAdapter,
    RopeSpec,
    Slot,
    is_shifted,
    mark_shifted,
    route_table,
    routing,
    shifted_feed,
)
from kvt.pipeline.base import StepKey
from kvt.train.base import Stage2Data

ROPE = RopeSpec("half", 16, 1e6, None)
GQA = CacheSpec(n_layers=2, slots=(Slot("k", 32, 2, ROPE, (0, 1)), Slot("v", 32, 2, None, (0, 1))))


# ------------------------------------------------------------------------------------------------- slots
def test_slot_entries_and_bytes() -> None:
    s = Slot("k", 32, 2, ROPE, (0, 1))
    assert s.per_token and s.entries(10) == 10 and (s.span, s.window, s.kind, s.mapped) == (1, None, "token", True)
    assert replace(s, span=4).entries(10) == 3 and replace(s, window=6).entries(10) == 6
    assert replace(s, kind="state").entries(10) == 1
    assert GQA.bytes_for(10) == 10 * GQA.bytes_per_token() == 10 * (32 * 2 * 2 * 2)
    assert GQA.entries("k", 7) == 7
    windowed = CacheSpec(n_layers=2, slots=(replace(GQA.slots[0], window=4), GQA.slots[1]))
    assert windowed.bytes_for(10) == (4 + 10) * 32 * 2 * 2
    with pytest.raises(ValueError, match="bytes_for"):
        windowed.bytes_per_token()


# ------------------------------------------------------------------------------------------------- routing
class _Gqa(ModelAdapter):
    kind = "gqa"
    ROUTES = {"k": ("k",), "v": ("v",)}


class _Other(ModelAdapter):
    kind = "other"
    ROUTES = {"k": ("k",), "v": ("v",)}


def test_routes_come_from_the_adapter_class() -> None:
    assert routing(_Gqa, _Gqa, GQA, GQA) == {"k": ("k",), "v": ("v",)}
    custom = type("_Swap", (_Gqa,), {"ROUTES": {"k": ("v",), "v": ("k",)}})
    assert routing(custom, custom, GQA, GQA) == {"k": ("v",), "v": ("k",)}
    assert routing("gqa", "gqa", GQA, GQA) == {"k": ("k",), "v": ("v",)}   # by kind name (registry)
    with pytest.raises(NotImplementedError, match="gqa -> other"):
        route_table(_Gqa, _Other)
    B.CROSS_ROUTES[("gqa", "other")] = {"k": ("k",), "v": ("v",)}
    try:
        assert routing(_Gqa, _Other, GQA, GQA) == {"k": ("k",), "v": ("v",)}
    finally:
        del B.CROSS_ROUTES[("gqa", "other")]


def test_routing_validates_each_route() -> None:
    blocky = CacheSpec(n_layers=2, slots=(replace(GQA.slots[0], span=4), GQA.slots[1]))
    with pytest.raises(ValueError, match="span"):
        routing(_Gqa, _Gqa, GQA, blocky)
    state = CacheSpec(n_layers=2, slots=(replace(GQA.slots[0], kind="state"), GQA.slots[1]))
    with pytest.raises(ValueError, match="state"):
        routing(_Gqa, _Gqa, GQA, state)
    inter = CacheSpec(n_layers=2, slots=(replace(GQA.slots[0], rope=replace(ROPE, rope_interleave=True)),
                                         GQA.slots[1]))
    with pytest.raises(ValueError, match="rope_interleave"):
        routing(_Gqa, _Gqa, GQA, inter)
    unmapped = CacheSpec(n_layers=2, slots=(GQA.slots[0], replace(GQA.slots[1], mapped=False)))
    assert routing(_Gqa, _Gqa, GQA, unmapped) == {"k": ("k",)}


# ------------------------------------------------------------------------------------------------- hooks
class _Stub(ModelAdapter):
    """Only what the default hooks touch."""

    kind = "gqa"

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def prefill(self, ids, **kw):  # noqa: ANN001, ANN003, ANN201
        self.calls.append(("prefill", tuple(ids.shape), kw.get("logits_to_keep")))
        return B.ForwardOut(logits=torch.zeros(1, 1, 3), cache="CACHE")

    def to_slots(self, cache, *, stride=1, positions=None):  # noqa: ANN001, ANN201
        self.calls.append(("to_slots", cache, stride, positions))
        return {"k": [torch.zeros(1, 2, 4)]}

    cache_spec_for = load = new_cache = forward = from_slots = new_decode_state = decoder_layers = None
    o_proj_inputs = None


def test_default_hooks() -> None:
    a = _Stub()
    out = a.capture_slots(torch.zeros(1, 5, dtype=torch.long), stride=2)
    assert set(out) == {"k"} and a.calls == [("prefill", (1, 5), 1), ("to_slots", "CACHE", 2, None)]
    assert a.mappable_prefix(17) == 17
    assert _Stub.left_padded_batches is True
    _Stub.check_options({})
    with pytest.raises(ValueError, match="no adapter options"):
        _Stub.check_options({"dense": True})


def test_clone_cache_is_independent() -> None:
    from transformers import DynamicCache

    c = DynamicCache()
    c.update(torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4), 0)
    a = _Stub()
    one = a.clone_cache(c)
    one.layers[0].keys.zero_()
    assert c.layers[0].keys.abs().sum() > 0
    three = a.clone_cache(c, 3)
    assert three.layers[0].keys.shape[0] == 3 and torch.equal(three.layers[0].keys[2], c.layers[0].keys[0])


# ------------------------------------------------------------------------------------------------- other base types
def test_example_mask_and_source_prefix() -> None:
    """DECISIONS #44: the loss mask is one bool per continuation row, so non-contiguous supervision is expressible."""
    e = Example(id="a", prefix=(1, 2, 3), cont=(4, 5, 6, 7), thinking=True, group="d")
    assert e.mask == (True,) * 4 and e.source_ids == (1, 2, 3)
    t = replace(e, loss_rows=(True, False, True, True), source_prefix=(9, 9, 9))   # question + trace, header unsupervised
    assert t.mask == (True, False, True, True) and t.source_ids == (9, 9, 9)
    for bad in ((True, True), (False,) * 4, (1, 0, 1, 1)):
        with pytest.raises(ValueError, match="loss_rows"):
            replace(e, loss_rows=bad)
    with pytest.raises(ValueError, match="source_prefix"):
        replace(e, source_prefix=(1, 2))


def test_stage2_data_notes_and_kind() -> None:
    d = Stage2Data(kind="selfstudy", train=(), heldout=(), inputs_key="k", sha="s")
    assert d.notes == {} and Stage2Data(kind="new_kind", train=(), heldout=(), inputs_key="k", sha="s",
                                        notes={"dropped": {"unclosed": ["r1"]}}).notes["dropped"]


def test_step_key_logical_names() -> None:
    k = StepKey("eval", "qwen3-1.7b__qwen3-8b/map:sup1k/quality_off/screen")
    assert StepKey.parse(str(k)) == k and str(k).startswith("eval-qwen3")
    assert StepKey.parse("fit-0123456789abcdef") == StepKey("fit", "0123456789abcdef")
    assert StepKey("weights", "qwen3-8b").kind == "weights"
    for bad in (("", "x"), ("a-b", "x"), ("fit", "")):
        with pytest.raises(ValueError):
            StepKey(*bad)


def test_shifted_cache_marker() -> None:
    """B2 (ifc_R2-mla #3): one marker for every adapter; left padding and off-index positions mark, right padding not."""
    import torch

    pos = torch.arange(4)[None].repeat(2, 1)
    assert not shifted_feed(0, pos, None) and shifted_feed(1, pos, None)
    right = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    left = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]])
    assert not shifted_feed(0, pos, right) and shifted_feed(0, pos, left)

    class C:
        pass

    c = C()
    assert not is_shifted(c)
    mark_shifted(c)
    assert is_shifted(c)
