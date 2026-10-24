"""The padded decode's mapped document prefix (``kvt.engine.padded._Fixed.build_prefix`` ->
``MappedPrefix.build(receiver, chunk)``) on a tiny Qwen3.5 hybrid pair (DeltaNet source AND receiver): built from the
source's capture in ranges (``source.capture_chunks``) and mapped range by range, it equals the one-prefill build (the
source's whole-prefix slots stacked, ``chunk`` None) up to the float noise of a chunked source prefill, with the D27
native head rows intact: the slots ``from_slots`` receives, and the next tokens' logits on the two caches. (The 4B ->
27B MRCR evals at ~258k tokens OOMed in the one-prefill build's ``stacked``, 2026-10-24.) Here the receiver's
``from_slot_stream`` is switched off, so the ranges are joined into one ``from_slots``."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")

from kvt.evals.arms import MappedPrefix  # noqa: E402
from kvt.maps import bridge  # noqa: E402
from kvt.maps.artifact import SlotLayerMap, SlotMap  # noqa: E402

from tests.models_qwen35.q35_tiny import tiny_adapter  # noqa: E402

HEAD = (5, 9, 13)
T = 37


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max()) / (float(b.float().abs().max()) or 1.0)


def _random_map(src, tgt) -> SlotMap:  # noqa: ANN001
    """Same-geometry pair: each mapped receiver slot from the source's same slot and layer, W = I + noise."""
    g = torch.Generator().manual_seed(0)
    layers = tuple(SlotLayerMap(target_layer=i, target_slot=s.name, inputs=((i, s.name),), heads=s.heads,
                                W=torch.eye(s.width) + 0.1 * torch.randn(s.width, s.width, generator=g),
                                x_mean=None, y_mean=0.01 * torch.randn(s.width, generator=g))
                   for s in tgt.cache.slots if s.mapped for i in s.layers)
    return SlotMap(source=src.spec.identity(), receiver=tgt.spec.identity(), n_target_layers=tgt.cache.n_layers,
                   layers=layers, meta={})


def _spy(monkeypatch: pytest.MonkeyPatch, a) -> list[dict]:  # noqa: ANN001
    seen: list[dict] = []
    real = a.from_slots

    def spy(slots, *, positions, **kw):  # noqa: ANN001, ANN003, ANN202
        seen.append({k: [None if x is None else x.clone() for x in v] for k, v in slots.items()})
        return real(slots, positions=positions, **kw)

    monkeypatch.setattr(a, "from_slots", spy)
    return seen


@pytest.mark.parametrize("head", [HEAD, ()])
def test_chunked_build_equals_one_prefill_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                head: tuple[int, ...]) -> None:
    src = tiny_adapter(tmp_path, blocks=2, hidden=48, seed=1, name="tiny-q35-src")
    tgt = tiny_adapter(tmp_path, blocks=2, hidden=48, seed=2, name="tiny-q35-tgt")
    g = torch.Generator().manual_seed(4)
    ids = HEAD + tuple(torch.randint(20, 97, (T - len(HEAD),), generator=g).tolist())
    pref = MappedPrefix(key="d", ids=ids, source=src, slot_map=_random_map(src, tgt), map_dtype="fp32", head=head)
    monkeypatch.setattr(tgt, "from_slot_stream", None)   # the joined path (the stream: test_qwen35_stream_prefix)
    seen = _spy(monkeypatch, tgt)
    ranges: list[int] = []
    real = src.capture_chunks

    def counted(i, *, stride, chunk):  # noqa: ANN001, ANN202
        for part in real(i, stride=stride, chunk=chunk):
            ranges.append(int(part["k"][src.attn_layers[0]].shape[1]))
            yield part

    monkeypatch.setattr(src, "capture_chunks", counted)
    whole = pref.build(tgt)                         # chunk None: one source prefill, its slots stacked
    assert not ranges
    monkeypatch.setattr(src, "prefill_chunk", 8)    # source ranges of at most 8 tokens
    chunked = pref.build(tgt, 4)
    assert len(ranges) > 2 and sum(ranges) == T     # several source ranges, every token once
    assert len(seen) == 2                           # one from_slots per build
    one, parts = seen
    assert one.keys() == parts.keys()
    for name, per in one.items():
        for i, (a, b) in enumerate(zip(per, parts[name], strict=True)):
            assert (a is None) == (b is None), (name, i)
            if a is not None:
                assert a.shape == b.shape and _rel(b, a) < 1e-4, (name, i)
    if head:                                        # the native head rows: the receiver's own, untouched
        native = bridge.native_head_slots(tgt, head)
        for name, per in native.items():
            for i, x in enumerate(per):
                if x is not None:
                    assert torch.equal(parts[name][i][:, :len(head)], x.to(parts[name][i].dtype)), (name, i)
    nxt = torch.randint(20, 97, (1, 5), generator=g).to(tgt.input_device)
    pos = torch.arange(T, T + 5)[None]
    with torch.inference_mode():                    # the built caches are inference tensors
        la, lb = (tgt.forward(nxt, c, position_ids=pos, logits_to_keep=5).logits for c in (whole, chunked))
    assert _rel(lb, la) < 1e-4
