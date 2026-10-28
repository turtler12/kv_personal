"""Attention-map distillation (``stage2.loss.terms.attn_map``) made runnable at the real stage-2 shapes (attnmap-r5):

* ``PROBS_IMPL`` (eager probabilities on the traced layers only, ``CAUSAL_IMPL`` elsewhere) == the old whole-model
  eager capture: probabilities, attention outputs, logits and the gradients of a loss on them (tiny fp32 Qwen3);
* the teacher's traced pass as prefix + continuation on one native cache == one forward of the whole sequence, rows
  ``p..p+c-1`` (the reference is built here, the old way);
* the chunked, checkpointed attention KL == the plain formula (values and gradients);
* ``kl_distill`` with ``attn_map`` on a PACKABLE real-adapter pair (the plan packs short examples; the old step loss
  raised "per-layer loss terms run one example per forward") and with token features in the mapped prefix;
* ``resolve_speed(trace=None)`` is the old plan; with a trace the training forwards carry its bytes, never recompute.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.config.schema import SpeedConfig
from kvt.maps import tokfeat
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.maps.trainable import TrainableMap
from kvt.methods.kl_distill import KLDistill
from kvt.models import gqa
from kvt.models.base import Placement
from kvt.stats.base import SHARED_LAYER
from kvt.train import loss_terms
from kvt.train.batching import PairObjective, Stage2Speed, resolve_speed, trace_bytes
from kvt.train.loss_terms import segment_mean, traced
from kvt.train.teacher import TeacherCache
from tests.stage2.conftest import distill_cfg, loss_cfg, make_ctx, toy_examples, toy_map, toy_pair, with_rows

KIND = "embed_t_tm1"


@pytest.fixture(autouse=True)
def _attention_registry():  # noqa: ANN202
    """Restore transformers' attention / mask registries: with ``PROBS_IMPL`` patched to ``"eager"`` kvt registers its
    probability attention under that name process-wide, which would replace every later model's eager attention
    (DeepSeek-V4's with sinks among them)."""
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    saved = [(type(r), dict(type(r)._global_mapping)) for r in (ALL_ATTENTION_FUNCTIONS, ALL_MASK_ATTENTION_FUNCTIONS)]
    yield
    for cls, mapping in saved:
        cls._global_mapping.clear()
        cls._global_mapping.update(mapping)


def tiny_qwen3(tmp: Path):  # noqa: ANN201
    from tests.fixtures.tiny_models import build

    tiny = build("qwen3", tmp / "tiny")
    cpu = Placement(("cpu",))
    return (gqa.GqaAdapter.from_model(tiny.spec, tiny.reference(torch.float32), {"": "cpu"}, cpu),
            gqa.GqaAdapter.from_model(tiny.spec, tiny.reference(torch.float32), {"": "cpu"}, cpu, train=True))


def with_tokens(m: SlotMap, hidden: int, *, seed: int = 5) -> SlotMap:
    """``m`` with the token-feature block appended to every layer's inputs (random rows, as a fitted map has)."""
    g = torch.Generator().manual_seed(seed)
    layers = []
    for lm in m.layers:
        extra = torch.randn(2 * hidden, lm.d_out, generator=g) * (0.3 / (2 * hidden) ** 0.5)
        layers.append(replace(lm, inputs=(*lm.inputs, (SHARED_LAYER, tokfeat.TOK)), W=torch.cat([lm.W, extra]),
                              x_mean=None, y_mean=None))
    return replace(m, layers=tuple(layers))


def perturbed(base: SlotMap, tgt, *, seed: int = 9) -> TrainableMap:  # noqa: ANN001
    torch.manual_seed(0)
    tm = TrainableMap(base, distill_cfg().adapter, [s.name for s in tgt.cache.slots if s.trainable])
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    return tm


def objective(src, tgt, cfg, speed: Stage2Speed | None = None) -> PairObjective:  # noqa: ANN001
    return PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None),
                         teacher_topk=loss_terms.teacher_topk(cfg),
                         speed=speed or Stage2Speed(recompute=False, src_cache_bytes=0), device="cpu", memo_train=True)


def qwen_examples(n: int = 3):  # noqa: ANN201
    return toy_examples(n, seed=6, vocab=97, prefix=(16, 30), cont=(16, 24))


# ------------------------------------------------------------------------------------------------- PROBS_IMPL
@pytest.mark.parametrize("layers", [(1,), (0, 2), (0, 1, 2)])
def test_probs_impl_equals_whole_model_eager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             layers: tuple[int, ...]) -> None:
    _, tgt = tiny_qwen3(tmp_path)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(4, 97, (1, 40), generator=g)
    p = 28

    def run(impl: str):  # noqa: ANN202
        monkeypatch.setattr(gqa, "PROBS_IMPL", impl)
        with torch.no_grad():
            cache = tgt.new_cache(1)
            tgt.forward(ids[:, :p], cache, position_ids=torch.arange(p)[None], logits_to_keep=1)
        q = ids[:, p:]
        with tgt.per_layer_capture(layers, attn_out=True, attn_probs=True, hidden=True) as tr:
            out = tgt.forward(q, cache, position_ids=torch.arange(p, 40)[None], logits_to_keep=q.shape[1])
        loss = out.logits.float().square().mean() + sum(tr.attn_probs[i].float().pow(2).sum() for i in layers)
        params = [w for w in tgt.model.parameters() if w.requires_grad]
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        return out.logits.detach(), {i: tr.attn_probs[i].detach() for i in layers}, \
            {i: tr.attn_out[i].detach() for i in layers}, grads

    if not any(w.requires_grad for w in tgt.model.parameters()):
        for w in tgt.model.parameters():
            w.requires_grad_(True)
    new = run(gqa.PROBS_IMPL)
    old = run("eager")                               # the old capture: the whole model eager
    assert torch.allclose(new[0], old[0], atol=1e-5, rtol=1e-5)
    for i in layers:
        assert new[1][i].shape == (1, 4, 40 - p, 40)
        assert torch.allclose(new[1][i], old[1][i], atol=1e-6, rtol=1e-5)
        assert torch.allclose(new[2][i], old[2][i], atol=1e-6, rtol=1e-5)
        assert float(new[1][i][0, :, 0, p + 1:].abs().max()) == 0.0      # causal: row 0 sees keys 0..p only
    for a, b in zip(new[3], old[3], strict=True):
        if a is not None:
            assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)
    assert not gqa._PROBS_LAYERS                       # the capture's layer set is popped on exit


# ------------------------------------------------------------------------------------------------- teacher
def test_teacher_trace_two_phase_equals_one_forward(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, tgt = tiny_qwen3(tmp_path)
    cfg = loss_cfg(attn_out=0.5, hidden=0.25, attn_map=0.3, layer_every=1)
    obj = objective(src, tgt, cfg)
    ex = qwen_examples(1)[0]
    p, c = len(ex.prefix), len(ex.cont)
    hidden, tr = obj._teacher_forward(ex, cfg)
    # reference: the old single forward of the whole sequence, whole-model eager, rows p.. of its trace
    monkeypatch.setattr(gqa, "PROBS_IMPL", "eager")
    ids = torch.tensor([[*ex.prefix, *ex.cont]])
    with torch.no_grad(), tgt.per_layer_capture((0, 1, 2), attn_out=True, attn_probs=True, hidden=True) as ref:
        out = tgt.forward(ids, tgt.new_cache(1), position_ids=torch.arange(p + c)[None], logits_to_keep=c)
    assert torch.allclose(obj.logits(hidden), out.logits[0], atol=1e-5, rtol=1e-5)
    for i in (0, 1, 2):
        assert tr.attn_probs[i].shape == (1, 4, c, p + c)
        assert torch.allclose(tr.attn_probs[i], ref.attn_probs[i][:, :, p:], atol=1e-6, rtol=1e-5)
        assert torch.allclose(tr.attn_out[i], ref.attn_out[i][:, p:], atol=1e-5, rtol=1e-5)
        assert torch.allclose(tr.hidden[i], ref.hidden[i][:, p:], atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------------------------------------- loss
def test_chunked_attn_kl_equals_plain() -> None:
    g = torch.Generator().manual_seed(0)
    R, H, K = 3 * loss_terms.ATTN_KL_ROWS + 17, 4, 33
    logits = torch.randn(R, H, K, generator=g, dtype=torch.float64).float().requires_grad_()
    t = torch.softmax(torch.randn(R, H, K, generator=g), -1)
    t[:, :, -3:] = 0.0                                   # masked keys: exactly 0 on both sides
    example = torch.cat([torch.zeros(150, dtype=torch.long), torch.ones(R - 150, dtype=torch.long)])

    def value(fn):  # noqa: ANN001, ANN202
        s = torch.softmax(logits, -1)
        v = fn(s, t, example, 2)
        (gr,) = torch.autograd.grad(v.sum(), logits)
        return v.detach(), gr

    got = value(loss_terms._attn_kl)
    want = value(lambda s, t_, ex, n: segment_mean(loss_terms._attn_kl_rows(s, t_), ex, n))
    assert torch.allclose(got[0], want[0], rtol=1e-6, atol=0)
    assert torch.allclose(got[1], want[1], rtol=1e-5, atol=1e-9)
    with torch.no_grad():                                # no grad: the plain path itself
        assert torch.equal(loss_terms._attn_kl(torch.softmax(logits, -1), t, example, 2), want[0])


# ------------------------------------------------------------------------------------------------- end to end
def test_per_layer_loss_on_tiny_qwen3_matches_the_old_objective(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """PairObjective.losses (new: eager on traced layers, two-phase teacher, chunked KL) == the old objective (whole
    model eager, one teacher forward, rows p..) on the same examples, values and adapter gradients."""
    src, tgt = tiny_qwen3(tmp_path)
    cfg = loss_cfg(attn_map=0.7, layer_every=2)
    tm = perturbed(toy_map(src, tgt), tgt)
    exs = [*qwen_examples(2), with_rows(qwen_examples(3)[2], 2)]

    def old_loss(obj: PairObjective, ex):  # noqa: ANN001, ANN202
        p, c = len(ex.prefix), len(ex.cont)
        rows = obj.rows(ex)
        ids = torch.tensor([[*ex.prefix, *ex.cont]])
        with torch.no_grad(), obj._capture(cfg) as t_tr:
            t_out = tgt.forward(ids, tgt.new_cache(1), position_ids=torch.arange(p + c)[None], logits_to_keep=c)
        teacher_logits = t_out.logits[0] if rows is None else t_out.logits[0][rows]
        student, s_tr = obj.student([ex], tm, map_dtype=None, heldout=False, cfg=cfg)
        sr = slice(None) if rows is None else rows
        tr_ = slice(p, None) if rows is None else rows + p
        layers = sorted(s_tr.attn_probs)
        kl = loss_terms.forward_kl_rows(teacher_logits, student.logits).mean()
        attn = torch.stack([loss_terms._attn_kl_rows(s_tr.attn_probs[i][0][:, sr].transpose(0, 1),
                                                     t_tr.attn_probs[i][0][:, tr_].transpose(0, 1)).mean()
                            for i in layers]).mean()
        return kl + 0.7 * attn

    got, want = [], []
    for ex in exs:
        obj = objective(src, tgt, cfg)
        v = obj.loss(ex, tm, cfg)
        got.append((float(v.detach()), torch.autograd.grad(v, list(tm.parameters()))))
        monkeypatch.setattr(gqa, "PROBS_IMPL", "eager")
        w = old_loss(objective(src, tgt, cfg), ex)
        want.append((float(w.detach()), torch.autograd.grad(w, list(tm.parameters()))))
        monkeypatch.undo()
    for (gv, gg), (wv, wg) in zip(got, want, strict=True):
        assert gv == pytest.approx(wv, rel=1e-5)
        for a, b in zip(gg, wg, strict=True):
            assert torch.allclose(a, b, atol=1e-6, rtol=1e-4)


def test_kl_distill_attn_map_packable_pair_with_token_features(tmp_path: Path) -> None:
    src, tgt = tiny_qwen3(tmp_path)
    hidden = int(tokfeat.table(src).shape[1])
    tokfeat.enable(src, KIND)
    base = with_tokens(toy_map(src, tgt, centered=False), hidden)
    assert tokfeat.map_kind(base) == KIND
    train, held = qwen_examples(6), toy_examples(3, seed=7, vocab=97, prefix=(16, 30), cont=(16, 24), tag="h")
    cfg = distill_cfg(steps=2, eff_batch=3, rule="fixed_best", length=24, attn_map=0.4, layer_every=2)
    speed = SpeedConfig(heldout_src_cache_gb=0.0, recompute=False)
    plan = resolve_speed(speed, src=src, tgt=tgt, train=train, heldout=held, device="cpu")
    assert max(len(p) for p in objective(src, tgt, cfg.loss, plan).packs(train)) > 1   # the old step loss raised here
    seen: list[tuple[int, ...]] = []
    orig = PairObjective.student

    def spy(self, exs, mapper, **kw):  # noqa: ANN001, ANN202
        slots = self.source(exs, heldout=kw["heldout"])
        assert tokfeat.TOK in slots                     # the mapped prefix carries the token features
        out = orig(self, exs, mapper, **kw)
        if out[1] is not None:
            seen.extend(tuple(t.shape) for t in out[1].attn_probs.values())
        return out

    PairObjective.student = spy  # type: ignore[method-assign]
    try:
        out, rec = KLDistill().train(cfg, base, make_ctx(src, tgt, train, held, root=tmp_path, speed=speed))
    finally:
        PairObjective.student = orig  # type: ignore[method-assign]
    curve = dict(rec["curve"])
    assert sorted(curve) == [0, 2] and all(torch.isfinite(torch.tensor(v)) for v in curve.values())
    assert seen and all(s[0] == 1 and s[1] == 4 and s[3] >= s[2] for s in seen)   # one unpacked example per trace
    assert tokfeat.map_kind(out) == KIND and rec["speed"]["recompute"] is False


def test_kl_distill_mlp_adapter_packed_with_token_features(tmp_path: Path) -> None:
    """sup1k_tok_mlp's stage 2 on a packable real-adapter pair with token features: step 0 is the base map (V = 0), the
    KL-only objective packs, the folded map carries the mlp residual and still reads the token features."""
    from kvt.config.schema import MlpAdapter

    src, tgt = tiny_qwen3(tmp_path)
    tokfeat.enable(src, KIND)
    base = with_tokens(toy_map(src, tgt, centered=False), int(tokfeat.table(src).shape[1]))
    train, held = qwen_examples(6), toy_examples(3, seed=7, vocab=97, prefix=(16, 30), cont=(16, 24), tag="h")
    cfg = distill_cfg(steps=2, eff_batch=3, rule="fixed_best", length=24, adapter="mlp")
    cfg = replace(cfg, adapter=MlpAdapter(hidden=4, activation="gelu_erf", init_std=0.02, train_means=False))
    speed = SpeedConfig(heldout_src_cache_gb=0.0, recompute=False)
    lowrank = replace(cfg, adapter=distill_cfg().adapter)
    _, rec_lr = KLDistill().train(lowrank, base, make_ctx(src, tgt, train, held, root=tmp_path / "lr", speed=speed))
    out, rec = KLDistill().train(cfg, base, make_ctx(src, tgt, train, held, root=tmp_path / "mlp", speed=speed))
    assert rec["speed"]["pack_bytes"] > 0
    assert dict(rec["curve"])[0] == pytest.approx(dict(rec_lr["curve"])[0], rel=1e-5)     # both start at the base map
    assert all(m.mlp is not None for m in out.layers) and tokfeat.map_kind(out) == KIND


# ------------------------------------------------------------------------------------------------- plan
def test_resolve_speed_trace_none_is_the_old_plan_and_trace_adds_bytes() -> None:
    src, tgt = toy_pair("gqa")
    train, held = toy_examples(4, seed=1), toy_examples(2, seed=2, tag="h")
    speed = SpeedConfig(heldout_src_cache_gb="auto", recompute="auto")
    free = 2 ** 24
    old = resolve_speed(speed, src=src, tgt=tgt, train=train, heldout=held, device="cpu", free=free)
    assert resolve_speed(speed, src=src, tgt=tgt, train=train, heldout=held, device="cpu", free=free,
                         trace=None) == old
    cfg = loss_cfg(attn_map=0.3, layer_every=1)
    extra = trace_bytes(tgt, cfg)
    assert extra is not None and trace_bytes(tgt, loss_cfg()) is None and traced(cfg) == {"attn_probs"}
    e = train[0]
    c, k, heads = len(e.cont), len(e.prefix) + len(e.cont), max(s.heads for s in tgt.cache.slots)
    n_layers = tgt.cache.n_layers
    item, hd = tgt.dtype.itemsize, max(s.head_dim for s in tgt.cache.slots)
    a = c * heads * k
    assert extra(e) == n_layers * (a * (4 + 2 * item) + 2 * heads * k * hd * item) + a * (4 + item)
    plan = resolve_speed(speed, src=src, tgt=tgt, train=train, heldout=held, device="cpu", free=free, trace=extra)
    assert plan.recompute is False
    huge = resolve_speed(speed, src=src, tgt=tgt, train=train, heldout=held, device="cpu", free=free,
                         trace=lambda e: 2 ** 22)
    assert huge.recompute is False and huge.src_cache_bytes <= plan.src_cache_bytes
