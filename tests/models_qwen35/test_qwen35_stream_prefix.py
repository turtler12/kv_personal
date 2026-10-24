"""The streamed mapped prefix on a Qwen3.5 hybrid receiver (``bridge.mapped_prefix`` with ``source_chunk`` ->
``Qwen35Adapter.from_slot_stream``): each source range is mapped, its native head rows swapped in, and handed to the
receiver, whose DeltaNet layers fold it into their running state (conv columns carried) and whose attention layers
write its K / V into the cache, so the mapped slots of the whole prefix are never joined. It equals the one-shot build
(one source prefill, one ``from_slots``) up to float noise in every cache tensor (attention K / V, DeltaNet states,
conv states) and the next tokens' logits, with several ranges, a partial last one (shorter than the conv kernel too)
and fold ranges inside ranges, with and without a native head; and no full-length tensor of DeltaNet inputs (nor any
[B, T, w] slot tensor) is ever made. (The 4B -> 27B mapped MRCR / LongBench v2 prefixes at ~258k tokens OOMed a TP4
27B rank in ``from_slots`` of the joined slots, 2026-10-24.)"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from torch.utils._pytree import tree_leaves

pytest.importorskip("transformers")

from kvt.maps import bridge  # noqa: E402

from tests.models_qwen35.q35_tiny import tiny_adapter  # noqa: E402
from tests.models_qwen35.test_qwen35_chunked_prefix import _random_map  # noqa: E402

HEAD = (5, 9, 13)
T = 37      # prime and no slot width: a [B, T, w] tensor is a whole-prefix one


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    root = tmp_path_factory.mktemp("q35stream")
    src = tiny_adapter(root, blocks=2, hidden=48, seed=1, name="tiny-q35-src")
    tgt = tiny_adapter(root, blocks=2, hidden=48, seed=2, name="tiny-q35-tgt")
    return src, tgt, _random_map(src, tgt)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max()) / (float(b.float().abs().max()) or 1.0)


class _WholePrefix(TorchDispatchMode):
    """Records every op output that is a floating [B, T, w] tensor (a slot tensor of the whole prefix)."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[str, tuple[int, ...]]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # noqa: ANN001, ANN204
        out = func(*args, **(kwargs or {}))
        for x in tree_leaves(out):
            if isinstance(x, torch.Tensor) and x.is_floating_point() and x.ndim == 3 and x.shape[1] == T:
                self.seen.append((str(func), tuple(x.shape)))
        return out


def _unprobed_source(mp: pytest.MonkeyPatch, src) -> None:  # noqa: ANN001
    """The source's range forwards run outside the probe (its causal attention bias is a tensor subclass a dispatch
    mode cannot wrap; its ranges are bounded by construction): the map, the head swap and the receiver are probed."""
    real = src.capture_chunks

    def quiet(ids, **kw):  # noqa: ANN001, ANN003, ANN202
        it = real(ids, **kw)
        while True:
            with _disable_current_modes():
                part = next(it, None)
            if part is None:
                return
            yield part

    mp.setattr(src, "capture_chunks", quiet)


def _build(src, tgt, slot_map, ids, head, source_chunk):  # noqa: ANN001, ANN202
    with torch.inference_mode():
        return bridge.mapped_prefix(src, tgt, slot_map, ids, map_dtype=torch.float32, head=head,
                                    source_chunk=source_chunk)


def _ids(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.tensor([HEAD + tuple(torch.randint(20, 97, (T - len(HEAD),), generator=g).tolist())])


@pytest.mark.parametrize(("source_chunk", "fold_chunk"), [(8, 3), (6, None), (3, 2)])
@pytest.mark.parametrize("head", [HEAD, ()])
def test_stream_equals_one_shot(pair, monkeypatch: pytest.MonkeyPatch, head: tuple[int, ...], source_chunk: int,
                                fold_chunk: int | None) -> None:  # noqa: ANN001
    """Ranges of 8 (4 + a partial 5), 6 (a last range of 1 < kernel 4) or 3 (every range < kernel); receiver fold
    ranges of 3 / one per range / 2 inside them. Every cache tensor and the next logits vs the one-shot build."""
    src, tgt, slot_map = pair
    ids = _ids(4)
    whole = _build(src, tgt, slot_map, ids, head, None)               # one source prefill, one from_slots
    calls: list[int] = []
    real = tgt.from_slot_stream

    def counted(parts, **kw):  # noqa: ANN001, ANN003, ANN202
        def each():  # noqa: ANN202
            for part in parts:
                calls.append(int(part["k"][tgt.attn_layers[0]].shape[1]))
                yield part
        return real(each(), **kw)

    monkeypatch.setattr(tgt, "from_slot_stream", counted)
    monkeypatch.setattr(tgt, "from_slots", lambda *a, **k: pytest.fail("the stream must not call from_slots"))
    monkeypatch.setattr(bridge, "_joined", lambda *a, **k: pytest.fail("the stream must not join the ranges"))
    monkeypatch.setattr(tgt, "prefill_chunk", fold_chunk)
    _unprobed_source(monkeypatch, src)
    spy = _WholePrefix()
    with spy:
        streamed = _build(src, tgt, slot_map, ids, head, source_chunk)
    assert spy.seen == []                                               # no [B, T, w] tensor anywhere
    want = [source_chunk] * (T // source_chunk) + ([T % source_chunk] if T % source_chunk else [])
    assert calls == want
    for i in tgt.attn_layers:
        a, b = whole.layers[i], streamed.layers[i]
        assert a.keys.shape == b.keys.shape and a.values.shape == b.values.shape, i
        assert _rel(b.keys, a.keys) < 1e-4 and _rel(b.values, a.values) < 1e-4, i
    for i in tgt.delta_layers:
        a, b = whole.layers[i], streamed.layers[i]
        assert a.conv_states[0].shape == b.conv_states[0].shape, i
        assert _rel(b.conv_states[0], a.conv_states[0]) < 1e-4, i
        assert _rel(b.recurrent_states[0], a.recurrent_states[0]) < 1e-4, i
    assert int(streamed.get_seq_length()) == T
    g = torch.Generator().manual_seed(7)
    nxt = torch.randint(20, 97, (1, 5), generator=g).to(tgt.input_device)
    with torch.inference_mode():
        la, lb = (tgt.forward(nxt, c, position_ids=torch.arange(T, T + 5)[None], logits_to_keep=5).logits
                  for c in (whole, streamed))
    assert _rel(lb, la) < 1e-4


def test_head_rows_reach_the_stream(pair, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """The ranges the receiver folds carry the receiver's native head rows (swapped in per range: here the 3-row
    head spans two 2-token ranges), every mapped slot of every layer, bit for bit."""
    src, tgt, slot_map = pair
    ids = _ids(5)
    got: list[dict] = []
    real = tgt.from_slot_stream

    def keep(parts, **kw):  # noqa: ANN001, ANN003, ANN202
        def each():  # noqa: ANN202
            for part in parts:
                got.append({k: [None if x is None else x.clone() for x in per] for k, per in part.items()})
                yield part
        return real(each(), **kw)

    monkeypatch.setattr(tgt, "from_slot_stream", keep)
    _build(src, tgt, slot_map, ids, HEAD, 2)
    native = bridge.native_head_slots(tgt, HEAD)
    for name, per in native.items():
        for i, x in enumerate(per):
            if x is None:
                continue
            joined = torch.cat([g[name][i] for g in got[:2]], dim=1)          # positions 0..3
            assert torch.equal(joined[:, :len(HEAD)], x.to(joined.dtype)), (name, i)


def test_one_shot_build_is_seen_by_the_probe(pair) -> None:  # noqa: ANN001
    """The probe is not vacuous: the joined path (receiver stream switched off) makes whole-prefix slot tensors."""
    src, tgt, slot_map = pair
    spy = _WholePrefix()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tgt, "from_slot_stream", None)
        _unprobed_source(mp, src)
        with spy:
            _build(src, tgt, slot_map, _ids(4), HEAD, 8)
    assert spy.seen


def test_stream_refuses_grad(pair) -> None:  # noqa: ANN001
    _, tgt, _ = pair
    with torch.enable_grad(), pytest.raises(ValueError, match="without grad"):
        tgt.from_slot_stream(iter(()), length=1, dtype=tgt.dtype)
