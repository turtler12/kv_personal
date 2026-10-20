"""attn_calib behaviour beyond the golden parity: fold == the calibrated forward, the capability gate (MLA refused at
``check_capabilities`` and at train), resume after a pause (training and selection), finalize, layer groups, and the
input checks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.config.load import load_method
from kvt.maps.artifact import MlpResidual
from kvt.methods import attn_calib as ac
from kvt.methods.attn_calib import AttnCalib, apply_correction, fold_map
from kvt.methods.base import check_capabilities
from kvt.models.base import CapabilityError
from kvt.train.loop import TrainingPaused
from tests.attn_calib.ac_helpers import (
    ScriptedStop,
    base_map,
    corpus_cfg,
    corpus_data,
    make_ctx,
    max_rel,
    pair,
    trace_cfg,
    trace_data,
)


@pytest.fixture(scope="module")
def models(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    return pair(tmp_path_factory.mktemp("tiny_e2"))


# ------------------------------------------------------------------------------------------------- fold
@pytest.mark.parametrize("mlp", [False, True])
def test_fold_equals_calibrated_forward(models, mlp: bool) -> None:  # noqa: ANN001
    src, tgt = models
    base = base_map(src, tgt)
    g = torch.Generator().manual_seed(4)
    if mlp:
        layers = []
        for m in base.layers:
            h = 3
            layers.append(replace(m, mlp=MlpResidual(up=torch.randn(m.d_in, h, generator=g) * 0.1,
                                                     b1=torch.randn(h, generator=g) * 0.1,
                                                     down=torch.randn(h, m.d_out, generator=g) * 0.1,
                                                     activation="gelu_erf")))
        base = replace(base, layers=tuple(layers))
    w = tgt.cache.slot("k").width
    params = {t: tuple(torch.randn(*shape, generator=g) * 0.3 for shape in ((w, 4), (4, w), (w, 4), (4, w)))
              for t in range(tgt.cache.n_layers)}
    ids = torch.randint(16, 97, (1, 20), generator=g)
    with torch.no_grad():
        slots = src.to_slots(src.prefill(ids).cache)
        y0 = base.apply(slots, dtype=torch.float32)
        got = fold_map(base, params).apply(slots, dtype=torch.float32)
    for t, (bk, gk, bv, gv) in params.items():
        for s, (B, G) in (("k", (bk, gk)), ("v", (bv, gv))):
            want = apply_correction(y0[s][t], B, G)
            assert torch.allclose(got[s][t], want, rtol=1e-5, atol=1e-5), (t, s)


def test_fold_refuses_per_head_means(models) -> None:  # noqa: ANN001
    src, tgt = models
    base = base_map(src, tgt)
    m = base.layers[0]
    bad = replace(base, layers=(replace(m, x_mean=m.x_mean.expand(2, -1).clone()), *base.layers[1:]))
    w = m.d_out
    with pytest.raises(ValueError, match="x_mean groups"):
        fold_map(bad, {m.target_layer: (torch.zeros(w, 2), torch.zeros(2, w), torch.zeros(w, 2), torch.zeros(2, w))})


# ------------------------------------------------------------------------------------------------- capability gate
def test_mla_refused_at_check_capabilities() -> None:
    from kvt.models.gqa import GqaAdapter
    from kvt.models.mla_dsa import MlaDsaAdapter

    m = load_method("heterofold")
    assert m.stage2 is not None and m.stage2.kind == "attn_calib"
    check_capabilities(m, GqaAdapter, GqaAdapter)
    with pytest.raises(CapabilityError, match="ATTENTION_OUTPUT"):
        check_capabilities(m, MlaDsaAdapter, MlaDsaAdapter)


def test_mla_refused_at_train(tmp_path: Path) -> None:
    from tests.fakes.fake_adapter import FakeMlaAdapter, fake_pair

    s_cfg, t_cfg = fake_pair("mla_dsa")
    src, tgt = FakeMlaAdapter.build(s_cfg, name="s"), FakeMlaAdapter.build(t_cfg, name="t")
    with pytest.raises(CapabilityError, match="ATTENTION_OUTPUT"):
        AttnCalib().train(corpus_cfg(), None, make_ctx(src, tgt, corpus_data(), tmp_path))  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------- resume / stop
@pytest.mark.parametrize("which", ["corpus", "traces"])
def test_pause_resume_equals_uninterrupted(models, tmp_path: Path, which: str) -> None:  # noqa: ANN001
    src, tgt = models
    base = base_map(src, tgt)
    cfg, data = (corpus_cfg(), corpus_data()) if which == "corpus" else (trace_cfg(), trace_data())
    ref, ref_rec = AttnCalib().train(cfg, base, make_ctx(src, tgt, data, tmp_path / "ref"))
    root = tmp_path / "run"
    # pause after layer 1 (2nd stop query), then pause at the first selection check (stop calls 1-4 = layers)
    with pytest.raises(TrainingPaused):
        AttnCalib().train(cfg, base, make_ctx(src, tgt, data, root, stop=ScriptedStop(at=2)))
    ctx = make_ctx(src, tgt, data, root, stop=ScriptedStop(at=3))
    with pytest.raises(TrainingPaused):
        AttnCalib().train(cfg, base, ctx)
    assert any("resumed with 2/4 layers" in s for s in ctx.log.lines)  # type: ignore[attr-defined]
    ctx = make_ctx(src, tgt, data, root)
    out, rec = AttnCalib().train(cfg, base, ctx)
    assert any("resumed with 4/4 layers" in s for s in ctx.log.lines)  # type: ignore[attr-defined]
    assert out.digest() == ref.digest()
    assert rec["curve"] == ref_rec["curve"] and rec["best_step"] == ref_rec["best_step"]


def test_finalize_during_training_returns_base(models, tmp_path: Path) -> None:  # noqa: ANN001
    src, tgt = models
    base = base_map(src, tgt)
    out, rec = AttnCalib().train(corpus_cfg(), base, make_ctx(src, tgt, corpus_data(), tmp_path,
                                                              stop=ScriptedStop(at=1, answer="finalize")))
    assert out.digest() == base.digest()
    assert rec["stop_reason"] == "finalize" and rec["best_step"] == 0 and rec["trained_layers"] == [0]


def test_patience_stops_scoring(models, tmp_path: Path) -> None:  # noqa: ANN001
    src, tgt = models
    base = base_map(src, tgt)
    _out, full = AttnCalib().train(corpus_cfg(), base, make_ctx(src, tgt, corpus_data(), tmp_path / "a"))
    _out, rec = AttnCalib().train(corpus_cfg(patience=1), base, make_ctx(src, tgt, corpus_data(), tmp_path / "b"))
    # the golden curve is 0 -> 2 (better) -> 4 (worse): patience 1 stops at 4 and keeps 2
    assert [s for s, _ in rec["curve"]] == [0, 2, 4] and rec["best_step"] == 2 and rec["stop_reason"] == "early_stop"
    assert rec["curve"] == full["curve"][:3]


def test_layer_groups_identical(models, tmp_path: Path) -> None:  # noqa: ANN001
    src, tgt = models
    base = base_map(src, tgt)
    one, rec1 = AttnCalib().train(trace_cfg(), base, make_ctx(src, tgt, trace_data(), tmp_path / "one"))
    many, rec4 = AttnCalib().train(trace_cfg(), base, make_ctx(src, tgt, trace_data(), tmp_path / "many",
                                                               host_gb=1e-9))
    assert rec1["layer_groups"] == 1 and rec4["layer_groups"] == 4
    assert max_rel(one, many) == 0.0


def test_layer_groups_split() -> None:
    assert ac.layer_groups([0, 1, 2, 3, 4], 10, 100) == [[0, 1, 2, 3, 4]]
    assert ac.layer_groups([0, 1, 2, 3, 4], 10, 25) == [[0, 1], [2, 3], [4]]
    assert ac.layer_groups([3, 5], 10, 1) == [[3], [5]]


# ------------------------------------------------------------------------------------------------- input checks
def test_schedule_helpers() -> None:
    cfg = corpus_cfg(eval_every=4)
    assert ac.item_order(cfg, 3) == [0, 1, 2, 0, 1, 2]
    assert ac.snapshot_steps(cfg, 6) == [0, 4, 6]
    assert ac.item_order(trace_cfg(), 3) == [0, 1, 2, 0, 1]


def test_query_positions() -> None:
    ex = trace_data().train[0]
    p, n = len(ex.prefix), len(ex.prefix) + len(ex.cont)
    rows = [j for j, b in enumerate(ex.mask) if b]
    assert ac.query_positions(trace_cfg(), ex) == (p, tuple(p + r + 1 for r in rows))     # the old trace positions
    assert ac.query_positions(trace_cfg(queries="native"), ex) == (p, tuple(range(p, n)))
    doc = corpus_data().train[0]
    m = len(doc.prefix) + len(doc.cont)
    assert ac.query_positions(corpus_cfg(), doc) == (m, tuple(range(m - 8, m)))


def test_tail_window_not_clamped(models, tmp_path: Path) -> None:  # noqa: ANN001
    src, tgt = models
    with pytest.raises(ValueError, match="tail_window"):
        AttnCalib().train(corpus_cfg(tail_window=48), base_map(src, tgt),
                          make_ctx(src, tgt, corpus_data(), tmp_path))


def test_heldout_cont_must_be_cont_length(models, tmp_path: Path) -> None:  # noqa: ANN001
    src, tgt = models
    with pytest.raises(ValueError, match="cont.length"):
        AttnCalib().train(corpus_cfg(), base_map(src, tgt), make_ctx(src, tgt, corpus_data(cont=6), tmp_path))


def test_data_kind_must_match(models, tmp_path: Path) -> None:  # noqa: ANN001
    src, tgt = models
    with pytest.raises(ValueError, match="traces examples"):
        AttnCalib().train(corpus_cfg(), base_map(src, tgt), make_ctx(src, tgt, trace_data(), tmp_path))
