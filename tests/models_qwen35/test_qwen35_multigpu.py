"""Qwen35Adapter over TWO devices (the 2B -> 27B ladder pair: the 27B is split over 2 x H100 by
``kvt.models.placement.pair_layout``): a tiny random hybrid (tests/models_qwen35/q35_tiny.py, 4 blocks) dispatched with
the byte-balanced device map (``placement.device_map``) over cuda:0 / cuda:1 against the same weights on one device:
native prefill logits and slots (the recording hooks), the to_slots -> from_slots rebuild (each layer's state on its
own device) and its continuation, the frozen prefix's gradient into the slots of both devices, and the decode state
(fill + steps).

Runs on a host with >= 2 GPUs. Without CUDA (and without flash-linear-attention) it runs the same code with both
"devices" = cpu, which checks the test and the dispatch path but not cross-device copies: the pod gate is the 2-GPU
run (``pytest tests/models_qwen35/test_qwen35_multigpu.py`` on the pod)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest
import torch

from kvt.models.base import Placement
from kvt.models.placement import device_map, layer_devices
from kvt.models.qwen3_5 import Qwen35Adapter
from tests.models_qwen35.q35_tiny import tiny_adapter

T = 41


def _devices() -> tuple[str, str]:
    if torch.cuda.is_available():
        if torch.cuda.device_count() < 2:
            pytest.skip("needs 2 GPUs")
        return "cuda:0", "cuda:1"
    if importlib.util.find_spec("fla") is not None:
        pytest.skip("flash-linear-attention is installed (Triton kernels) but there is no GPU")
    return "cpu", "cpu"


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    """(one-device adapter, two-device adapter) of the same weights."""
    from accelerate import dispatch_model

    devs = _devices()
    one = tiny_adapter(Path(tmp_path_factory.mktemp("q35mg")), blocks=4)
    model = copy.deepcopy(one.model).to("cpu")
    model.config.tie_word_embeddings = False                  # the 9B / 27B: untied head on the last device
    model.lm_head.weight = torch.nn.Parameter(one.model.lm_head.weight.detach().clone().cpu())
    one.model.lm_head.weight = torch.nn.Parameter(one.model.lm_head.weight.detach().clone())
    one.model.config.tie_word_embeddings = False
    placement = Placement(devices=devs, first_share=0.5)
    dmap = device_map(one.spec, placement, model.config)
    model = dispatch_model(model, device_map=dmap)
    two = Qwen35Adapter.from_model(one.spec, model, dmap, placement)
    if devs[0] != devs[1]:
        lay = layer_devices(dmap, two.cache.n_layers)
        assert set(lay) == set(devs) and lay[0] == devs[0] and lay[-1] == devs[1]
    return one, two


def _ids(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(16, 97, (1, n), generator=g)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


def _slots_close(x: dict, y: dict, tol: float) -> None:
    for s, per in x.items():
        for i, (a, b) in enumerate(zip(per, y[s], strict=True)):
            assert (a is None) == (b is None), (s, i)
            if a is not None:
                assert _rel(b, a) < tol, (s, i)


def test_prefill_and_slots(pair) -> None:  # noqa: ANN001
    one, two = pair
    ids = _ids(T, 1)
    a = one.prefill(ids.to(one.input_device), logits_to_keep=T)
    b = two.prefill(ids.to(two.input_device), logits_to_keep=T)
    assert _rel(b.logits, a.logits) < 1e-4
    sa, sb = one.to_slots(a.cache), two.to_slots(b.cache)
    _slots_close(sa, sb, 1e-4)
    for s, per in sb.items():               # each layer's slots sit on that layer's device
        for i, t in enumerate(per):
            if t is not None:
                assert t.device == torch.device(two.layer_devices[i]), (s, i)


def test_rebuild_and_continuation(pair) -> None:  # noqa: ANN001
    one, two = pair
    ids, cont = _ids(T, 2), _ids(5, 3)
    pos = torch.arange(T, T + 5)[None]
    slots = {s: [None if t is None else t.cpu() for t in per] for s, per in
             one.to_slots(one.prefill(ids.to(one.input_device)).cache).items() if s != "h"}
    ra = one.from_slots(slots, positions=torch.arange(T), dtype=one.dtype, frozen=False)
    rb = two.from_slots(slots, positions=torch.arange(T), dtype=two.dtype, frozen=False)
    for i in two.delta_layers:
        assert rb.layers[i].recurrent_states[0].device == torch.device(two.layer_devices[i])
        assert _rel(rb.layers[i].recurrent_states[0], ra.layers[i].recurrent_states[0]) < 1e-5
    for i in two.attn_layers:
        assert rb.layers[i].keys.device == torch.device(two.layer_devices[i])
    la = one.forward(cont.to(one.input_device), one.clone_cache(ra), position_ids=pos, logits_to_keep=5).logits
    lb = two.forward(cont.to(two.input_device), two.clone_cache(rb), position_ids=pos, logits_to_keep=5).logits
    assert _rel(lb, la) < 1e-4


def test_frozen_prefix_gradients(pair) -> None:  # noqa: ANN001
    """Stage 2's path: grad-carrying slots (on the map's device, the receiver's first) -> frozen prefix over both
    devices -> continuation loss; the gradients equal the one-device ones."""
    one, two = pair
    base = {s: [None if t is None else t.cpu() for t in per] for s, per in
            one.to_slots(one.prefill(_ids(T, 4).to(one.input_device)).cache).items() if s != "h"}
    cont = _ids(4, 5)
    grads = []
    for ad in (one, two):
        slots = {s: [None if t is None else t.to(ad.input_device).requires_grad_(True) for t in per]
                 for s, per in base.items()}
        with ad.grad_context():
            ad.train_mode = True
            try:
                cache = ad.from_slots(slots, positions=torch.arange(T), dtype=ad.dtype, frozen=True)
                lg = ad.forward(cont.to(ad.input_device), cache, position_ids=torch.arange(T, T + 4)[None],
                                logits_to_keep=4).logits
            finally:
                ad.train_mode = False
            lg.float().pow(2).mean().backward()
        grads.append({s: [None if t is None else t.grad for t in per] for s, per in slots.items()})
    for s in grads[0]:
        for i, (ga, gb) in enumerate(zip(grads[0][s], grads[1][s], strict=True)):
            assert (ga is None) == (gb is None), (s, i)
            if ga is not None:
                assert bool(torch.isfinite(gb).all()) and _rel(gb, ga) < 1e-3, (s, i)


def test_decode_state(pair) -> None:  # noqa: ANN001
    one, two = pair
    prompts = [_ids(23, 6)[0], _ids(11, 7)[0]]
    outs = []
    for ad in (one, two):
        ds = ad.new_decode_state(2, 64)
        logits = [torch.stack([x.float().cpu() for x in ds.fill([0, 1], prompts)])]
        feed = logits[-1].argmax(-1)
        for _ in range(6):
            logits.append(ds.step(feed.to(ad.input_device), torch.tensor([True, True])).float().cpu())
            feed = logits[-1].argmax(-1)
        outs.append(torch.stack(logits))
    assert _rel(outs[1], outs[0]) < 1e-4
