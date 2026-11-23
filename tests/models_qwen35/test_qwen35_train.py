"""Stage 2 (kl_distill) on the Qwen3.5 hybrid: the gated delta rule dispatch (kvt.models.gated_delta), the fast
kernel against transformers' torch reference (forward + every input gradient), gradients through the frozen prefix
(fold + continuation, one- and multi-token feeds) equal under the fast kernel and the reference, recompute and the
eval path equal to the training path, and kl_distill end to end on a tiny hybrid pair (2 -> 3 blocks), whose losses,
held-out curve and trained map agree between the kernels. Tiny models in float32 (q35_tiny); on CUDA with
flash-linear-attention installed the "fast" side is fla's Triton (+ tilelang) kernels."""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.maps.trainable import TrainableMap
from kvt.methods.kl_distill import KLDistill
from kvt.models import gated_delta
from kvt.models.base import input_order, routing
from kvt.train.batching import PairObjective, Stage2Speed
from kvt.train.loss_terms import teacher_topk
from kvt.train.teacher import TeacherCache
from tests.models_qwen35.q35_tiny import device, tiny_adapter
from tests.stage2.conftest import distill_cfg, loss_cfg, make_ctx, toy_examples

T = 70          # prefix tokens: one full 64-token chunk + a partial one


@pytest.fixture(autouse=True)
def kvt_roots(tmp_path: Path) -> Iterator[Path]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(tmp_path / "hot"))
        mp.setenv("KVT_DURABLE", str(tmp_path / "durable"))
        yield tmp_path


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    root = tmp_path_factory.mktemp("q35train")
    src = tiny_adapter(root, blocks=2, hidden=48, seed=1, name="tiny-q35-src")
    tgt = tiny_adapter(root, blocks=3, hidden=64, seed=2, name="tiny-q35-tgt")
    tgt.train_mode = True
    return src, tgt


def type_matched_map(src, tgt, *, seed: int = 3, scale: float = 0.6) -> SlotMap:  # noqa: ANN001
    """A random uncentered map: every mapped receiver slot reads its routed source slot(s) over 1-2 source layers of
    that slot, nearest by relative position within the slot's layers (type-matched like reldepth_ridge)."""
    g = torch.Generator().manual_seed(seed)
    route = routing(src.kind, tgt.kind, src.cache, tgt.cache)
    layers = []
    for slot in tgt.cache.slots:
        if not slot.mapped:
            continue
        feats = route[slot.name]
        s_layers = src.cache.slot(feats[0]).layers
        for j, t in enumerate(slot.layers):
            c = round(j * (len(s_layers) - 1) / max(1, len(slot.layers) - 1))
            band = tuple(sorted({s_layers[c], s_layers[min(len(s_layers) - 1, c + 1)]}))
            inputs = input_order(feats, band)
            d_in = sum(src.cache.slot(s).width for _, s in inputs)
            layers.append(SlotLayerMap(target_layer=t, target_slot=slot.name, inputs=inputs, heads=slot.heads,
                                       W=torch.randn(d_in, slot.width, generator=g) * (scale / d_in ** 0.5),
                                       x_mean=None, y_mean=None))
    return SlotMap(source=src.spec.identity(), receiver=tgt.spec.identity(), n_target_layers=tgt.cache.n_layers,
                   layers=tuple(layers), meta={"map_name": "q35-toy"})


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _fast_differs() -> bool:
    """Whether the fast kernel is a different implementation here (fla on CUDA)."""
    return torch.cuda.is_available() and importlib.util.find_spec("fla") is not None


# ------------------------------------------------------------------------------------------------- dispatch
def test_dispatch_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU always uses the reference; forced modes win; CUDA grad uses only a successfully probed fast kernel."""
    def ref(*a, **k):  # noqa: ANN002, ANN003, ANN202
        return "ref"

    def fast(*a, **k):  # noqa: ANN002, ANN003, ANN202
        return "fast"

    fast.__wrapped__ = ref  # type: ignore[attr-defined]
    d = gated_delta.Dispatch("probe-test", fast)
    x, y = torch.zeros(2), torch.zeros(2, requires_grad=True)
    monkeypatch.setitem(gated_delta._FAST_BWD, ("probe-test", "cpu"), False)
    assert d(x, x) == "ref" and d(x, initial_state=y) == "ref"
    with torch.no_grad():
        assert d(x, initial_state=y) == "ref"
    monkeypatch.setitem(gated_delta._FAST_BWD, ("probe-test", "cpu"), True)
    assert d(x, initial_state=y) == "ref"
    with gated_delta.kernel("reference"):
        assert d(x, x) == "ref"
    with gated_delta.kernel("fast"):
        monkeypatch.setitem(gated_delta._FAST_BWD, ("probe-test", "cpu"), False)
        assert d(x, initial_state=y) == "fast"


def test_install_wraps_cpu_unsafe_conv_kernels() -> None:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    gated_delta.install()
    for name in (gated_delta.CONV, gated_delta.CONV_UPDATE):
        dispatch = getattr(modeling, name)
        assert isinstance(dispatch, gated_delta.Dispatch)
        assert dispatch.pick([torch.zeros(1)]) is dispatch.ref


@pytest.mark.parametrize("tokens", [150, 1000])
def test_fast_kernel_matches_reference(tokens: int) -> None:
    """fla's chunk kernel (forward + backward, initial state, GVA-repeated heads, head dim 128) vs the torch
    reference, rms error ratios at bf16 kernel noise (fla's own test bounds: o / S 5e-3, gradients 2e-2). Prints one
    ``Q35-GDR`` line. Skips where the fast kernel cannot run a backward (auto then trains on the reference)."""
    if not _fast_differs():
        pytest.skip("needs CUDA and flash-linear-attention")
    d = gated_delta.chunk()
    if not gated_delta.fast_backward(d, torch.device("cuda:0")):
        pytest.skip("the fast chunk backward is refused / wrong here: stage 2 uses the torch reference")
    errs = gated_delta.compare(d, "cuda:0", tokens)
    print("Q35-GDR", tokens, {k: f"{v:.1e}" for k, v in errs.items()})
    assert max(errs["o"], errs["S"]) < 5e-3, errs
    assert max(v for k, v in errs.items() if k.startswith("d")) < 2e-2, errs


# ------------------------------------------------------------------------------------------------- frozen prefix
def _slot_grads(tgt, native, cont: torch.Tensor) -> dict[str, list[torch.Tensor | None]]:  # noqa: ANN001
    slots = {s: [None if t is None else t.detach().clone().requires_grad_(True) for t in per]
             for s, per in tgt.to_slots(native).items() if tgt.cache.slot(s).mapped}
    frozen = tgt.from_slots(slots, positions=torch.arange(T), dtype=tgt.dtype, frozen=True)
    n = cont.shape[1]
    out = tgt.forward(cont, frozen, position_ids=torch.arange(T, T + n)[None], logits_to_keep=n)
    out.logits.float().log_softmax(-1).pow(2).mean().backward()
    return {s: [None if t is None else t.grad for t in per] for s, per in slots.items()}


@pytest.mark.parametrize("n_cont", [1, 6])
def test_frozen_prefix_grads_fast_equals_reference(pair, n_cont: int) -> None:  # noqa: ANN001
    """Slot gradients of a frozen-prefix continuation (S from the fold, conv over the prefix's last columns; a one-
    token feed runs the recurrent kernel) are finite, reach every slot, and agree between the auto (fast where
    possible) and reference kernels. fla's kernels on these fp32 inputs are TF32-internal (~1.5e-3 per call,
    ``gated_delta.compare``); through the 12 layers of this random tiny model that noise grows with backward depth
    to ~6% on the first layers' slots (0.3-0.7% on the last ones; the reference reproduces itself to 5e-6), hence
    the loose bound here; the end-to-end gate is :func:`test_objective_grads_kernels_agree`."""
    _, tgt = pair
    g = torch.Generator().manual_seed(4)
    native = tgt.prefill(torch.randint(16, 97, (1, T), generator=g).to(tgt.input_device)).cache
    cont = torch.randint(16, 97, (1, n_cont), generator=g).to(tgt.input_device)
    auto = _slot_grads(tgt, native, cont)
    with gated_delta.kernel("reference"):
        ref = _slot_grads(tgt, native, cont)
    for s, per in ref.items():
        for a, r in zip(auto[s], per, strict=True):
            if r is None:
                assert a is None
                continue
            assert a is not None and bool(torch.isfinite(a).all()) and float(r.abs().sum()) > 0, s
            assert _rel(a, r) < (1e-1 if _fast_differs() else 1e-5), (s, _rel(a, r))


def test_final_state_checkpoint_exact() -> None:
    """The fold's reference under checkpointing (``gated_delta.final_state``) has the plain reference's state and
    input gradients."""
    d = gated_delta.chunk()
    dev = device()
    g = torch.Generator().manual_seed(5)
    q, k, v = (torch.randn(1, T, 4, 16, generator=g).to(dev) for _ in range(3))
    gate, beta = -torch.rand(1, T, 4, generator=g).to(dev), torch.rand(1, T, 4, generator=g).to(dev)
    res = []
    for ckpt in (True, False):
        xs = [x.clone().requires_grad_(True) for x in (q, k, v, gate, beta)]
        if ckpt:
            with gated_delta.kernel("reference"):
                state = gated_delta.final_state(*xs)
        else:
            state = d.ref(*xs[:3], g=xs[3], beta=xs[4], initial_state=None, output_final_state=True,
                          use_qk_l2norm_in_kernel=True)[1]
        state.pow(2).sum().backward()
        res.append([state.detach(), *(x.grad for x in xs)])
    assert res[0][1] is None and res[1][1] is None          # S never reads q
    for u, w in zip(res[0][2:], res[1][2:], strict=True):
        assert torch.allclose(u, w, atol=1e-6, rtol=1e-5)
    assert torch.allclose(res[0][0], res[1][0], atol=1e-6, rtol=1e-5)


def _fold_ckpt_run(tgt, native, cont: torch.Tensor, n: int, ckpt: bool):  # noqa: ANN001, ANN202
    """(loss, slot grads, bytes autograd saved while building the frozen prefix) with the fold checkpoint on / off."""
    saved: dict[tuple[int, int], int] = {}

    def pack(x: torch.Tensor) -> torch.Tensor:
        saved[(x.untyped_storage().data_ptr(), x.storage_offset())] = x.numel() * x.element_size()
        return x

    slots = {s: [None if t is None else t.detach().clone().requires_grad_(True) for t in per]
             for s, per in tgt.to_slots(native).items() if tgt.cache.slot(s).mapped}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(type(tgt), "fold_checkpoint", ckpt)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            frozen = tgt.from_slots(slots, positions=torch.arange(n), dtype=tgt.dtype, frozen=True)
        c = cont.shape[1]
        out = tgt.forward(cont, frozen, position_ids=torch.arange(n, n + c)[None], logits_to_keep=c)
        loss = out.logits.float().log_softmax(-1).pow(2).mean()
        loss.backward()
    return loss.detach(), {s: [None if t is None else t.grad for t in per] for s, per in slots.items()}, \
        sum(saved.values())


def test_fold_checkpoint_exact_and_lean(pair) -> None:  # noqa: ANN001
    """The checkpointed fold (``Qwen35Adapter.fold_checkpoint``: the stage-2 32k OOM fix) on a multi-chunk prefix:
    the same loss and slot gradients as the plain fold, while the prefix build saves far fewer bytes for backward
    (only the fold inputs; the plain one keeps every layer's conv output, repeated q / k, gates)."""
    _, tgt = pair
    n = 250                                    # 3 full 64-token chunks + a partial one
    g = torch.Generator().manual_seed(21)
    native = tgt.prefill(torch.randint(16, 97, (1, n), generator=g).to(tgt.input_device)).cache
    cont = torch.randint(16, 97, (1, 5), generator=g).to(tgt.input_device)
    l0, g0, b0 = _fold_ckpt_run(tgt, native, cont, n, ckpt=False)
    l1, g1, b1 = _fold_ckpt_run(tgt, native, cont, n, ckpt=True)
    assert torch.allclose(l0, l1, rtol=1e-6, atol=0)
    for s, per in g0.items():
        for a, b in zip(per, g1[s], strict=True):
            assert (a is None) == (b is None), s
            if a is not None:
                rtol = 1e-4 if a.is_cuda else 1e-5   # CUDA backward is not bitwise deterministic (H200: 3.6e-6 rel)
                assert float(a.abs().sum()) > 0 and torch.allclose(a, b, rtol=rtol, atol=1e-7), (s, _rel(b, a))
    assert b1 < 0.5 * b0, (b1, b0)


def test_frozen_conv_state_lean(pair) -> None:  # noqa: ANN001
    """The frozen prefix's conv state = the last kernel columns of the mapped qkv in their OWN small storage (a
    zero-pad clone of the whole prefix kept alive by a 4-column view was the old layout), values unchanged; and the
    kernel warm-up is a no-op off CUDA."""
    import torch.nn.functional as F

    _, tgt = pair
    n = 70
    g = torch.Generator().manual_seed(5)
    native = tgt.prefill(torch.randint(16, 97, (1, n), generator=g).to(tgt.input_device)).cache
    slots = {s: [None if t is None else t.detach().clone().requires_grad_(True) for t in per]
             for s, per in tgt.to_slots(native).items() if tgt.cache.slot(s).mapped}
    frozen = tgt.from_slots(slots, positions=torch.arange(n), dtype=tgt.dtype, frozen=True)
    kernel = int(tgt.model.config.linear_conv_kernel_dim)
    for i in tgt.delta_layers:
        cols = frozen.layers[i].conv_states[0]
        qkv = torch.cat([slots[s][i].to(tgt.dtype) for s in ("q_pre", "k_pre", "v_pre")], dim=-1).transpose(1, 2)
        old = F.pad(qkv, (max(0, kernel - qkv.shape[-1]), 0))[..., -kernel:]
        assert torch.equal(cols, old)
        assert cols.untyped_storage().nbytes() == cols.numel() * cols.element_size()
    assert gated_delta.warm("cpu", heads=2, dk=8, dv=8, max_tokens=100) == []
    assert tgt.warm_kernels(100) == [] or device().startswith("cuda")
    assert tgt.stage2_prefix_bytes() > 0


def test_fold_checkpoint_objective_equal(pair, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """One stage-2 step's per-example losses and adapter gradients equal with the fold checkpoint on and off."""
    res = []
    for ckpt in (False, True):
        monkeypatch.setattr(type(pair[1]), "fold_checkpoint", ckpt)
        tm, cfg, obj = _objective(pair, Stage2Speed(recompute=True, src_cache_bytes=0))
        losses = torch.stack([obj.loss(e, tm, cfg) for e in _examples(3, seed=23)])
        losses.sum().backward()
        res.append((losses.detach(), torch.cat([p.grad.flatten() for p in tm.parameters()])))
    assert torch.allclose(res[0][0], res[1][0], rtol=1e-6, atol=0)
    assert _rel(res[1][1], res[0][1]) < (5e-3 if _fast_differs() else 1e-5)


# ------------------------------------------------------------------------------------------------- objective
def _objective(pair, speed: Stage2Speed):  # noqa: ANN001, ANN202
    src, tgt = pair
    base = type_matched_map(src, tgt)
    torch.manual_seed(0)
    tm = TrainableMap(base, distill_cfg().adapter, [s.name for s in tgt.cache.slots if s.trainable],
                      device=tgt.input_device)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=torch.Generator().manual_seed(9)).to(p.device) * 0.05)
    cfg = loss_cfg()
    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=teacher_topk(cfg),
                        speed=speed, device=tgt.input_device, memo_train=True)
    return tm, cfg, obj


def _examples(n: int, seed: int, tag: str = "ex"):  # noqa: ANN202
    return toy_examples(n, seed=seed, vocab=97, prefix=(60, 80), cont=(1, 9), tag=tag)


def test_recompute_and_eval_path(pair) -> None:  # noqa: ANN001
    """Recompute on == off (losses and adapter grads); one example per forward (no pack); the eval path (folded map,
    plain cache) equals the training path (frozen prefix)."""
    res = []
    for rec in (False, True):
        tm, cfg, obj = _objective(pair, Stage2Speed(recompute=rec, src_cache_bytes=0, pack_bytes=10 ** 12))
        exs = _examples(3, seed=7)
        assert obj.packs(exs) == [[0], [1], [2]]
        loss = sum(obj.loss(e, tm, cfg) for e in exs)
        loss.backward()
        res.append((loss.detach(), [p.grad.clone() for p in tm.parameters()]))
    assert _rel(res[0][0], res[1][0]) < 1e-5
    for a, b in zip(res[0][1], res[1][1], strict=True):    # fla's backward is not bitwise deterministic
        assert _rel(a, b) < (5e-3 if _fast_differs() else 1e-5)
    held = _examples(3, seed=8, tag="h")
    train = obj.heldout_kls(held, tm)
    assert obj.heldout_kls(held, tm.fold().to(obj.device), map_dtype=torch.float32) == pytest.approx(train, rel=1e-3,
                                                                                                    abs=1e-6)


def _train(pair, root: Path, *, rule: str, steps: int, lr: float):  # noqa: ANN001, ANN202
    src, tgt = pair
    ctx = make_ctx(src, tgt, _examples(6, seed=11), _examples(3, seed=12, tag="h"), root=root)
    cfg = distill_cfg(steps=steps, rule=rule, patience=3, lr=lr)
    return KLDistill().train(cfg, type_matched_map(src, tgt), ctx)


def test_kl_distill_trains_and_selects(pair, tmp_path: Path) -> None:  # noqa: ANN001
    out, rec = _train(pair, tmp_path, rule="early_stop", steps=6, lr=5e-2)
    curve = dict(rec["curve"])
    assert sorted(curve) == [0, 2, 4, 6] and rec["best_kl"] == min(curve.values())
    assert rec["best_step"] > 0 and curve[rec["best_step"]] < curve[0]
    _, tgt = pair
    assert set(rec["trainable_slots"]) == {s.name for s in tgt.cache.slots if s.mapped}
    assert out.target_slots() == type_matched_map(*pair).target_slots()


def test_objective_grads_kernels_agree(pair) -> None:  # noqa: ANN001
    """One step's losses and adapter gradients (teacher, source prefill, fold, continuation) under the auto kernels
    equal those under the torch reference to float tolerance (fla runs bf16 / TF32-internal kernels on these fp32
    inputs)."""
    res = []
    for mode in ("auto", "reference"):
        with gated_delta.kernel(mode):
            tm, cfg, obj = _objective(pair, Stage2Speed(recompute=False, src_cache_bytes=0))
            losses = torch.stack([obj.loss(e, tm, cfg) for e in _examples(3, seed=13)])
            losses.sum().backward()
            res.append((losses.detach(), torch.cat([p.grad.flatten() for p in tm.parameters()])))
    tol = 2e-2 if _fast_differs() else 1e-6
    assert _rel(res[0][0], res[1][0]) < tol and _rel(res[0][1], res[1][1]) < tol, (res[0][0], res[1][0])


def test_kl_distill_kernels_agree(pair, tmp_path: Path) -> None:  # noqa: ANN001
    """A few kl_distill steps under the auto kernels and under the torch reference: the same held-out curve to
    float tolerance (the trained parameters themselves are not compared: AdamW's normalised steps amplify float
    noise in near-zero gradient entries)."""
    runs = []
    for mode in ("auto", "reference"):
        with gated_delta.kernel(mode):
            runs.append(_train(pair, tmp_path / mode, rule="fixed_best", steps=4, lr=2e-2)[1])
    ra, rb = runs
    tol = 2e-2 if _fast_differs() else 1e-6
    assert [s for s, _ in ra["curve"]] == [s for s, _ in rb["curve"]]
    assert [k for _, k in ra["curve"]] == pytest.approx([k for _, k in rb["curve"]], rel=tol, abs=1e-6)
