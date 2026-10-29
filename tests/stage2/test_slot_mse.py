"""fixq R5 slot_mse term: zero at identity, a hand-checked toy value, layer selection, and unchanged old run keys."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from kvt.config.schema import KLTerm, LossConfig, SlotMseTerm
from kvt.models.base import PerLayerTrace
from kvt.train.base import StudentOut, TeacherOut
from kvt.train.loss_terms import LOSS_TERMS, compute_loss, slot_mse_parts, slot_mse_term

PAIR = "qwen3.5-4b__qwen3.8-27b"
REAL_HOT = os.environ.get("KVT_HOT", "")      # captured before the per-test temp roots replace it


def _outs(s_k: dict, s_v: dict, t_k: dict, t_v: dict) -> tuple[StudentOut, TeacherOut]:
    logits = torch.zeros(3, 5)
    st = StudentOut(logits=logits, example=torch.zeros(3, dtype=torch.long), trace=PerLayerTrace(slot_k=s_k, slot_v=s_v))
    te = TeacherOut(logits=logits.clone(), topk_values=None, topk_indices=None,
                    trace=PerLayerTrace(slot_k=t_k, slot_v=t_v))
    return st, te


def test_registry_entry() -> None:
    assert LOSS_TERMS["slot_mse"].trace == "slot_kv"


def test_zero_at_identity() -> None:
    g = torch.Generator().manual_seed(0)
    k = {i: torch.randn(2, 6, 4, generator=g) for i in (3, 7)}
    v = {i: torch.randn(2, 6, 4, generator=g) for i in (3, 7)}
    st, te = _outs({i: x.clone() for i, x in k.items()}, {i: x.clone() for i, x in v.items()}, k, v)
    cfg = SlotMseTerm(weight=1.0, layer_every=4)
    assert float(slot_mse_term(cfg, st, te)[0]) == 0.0
    loss = LossConfig(terms={"kl": KLTerm(weight=1.0, divergence="forward", teacher_topk=None), "slot_mse": cfg},
                      reduce="example_mean")
    assert float(compute_loss(loss, st, te)[0]) == pytest.approx(0.0, abs=1e-7)


def test_hand_value_and_grad() -> None:
    # layer 3: k student [[1, 2]] vs native [[1, 0]] -> 4 / 1; v [[0, 0]] vs [[3, 4]] -> 25 / 25
    # layer 7: k [[2, 2]] vs [[2, 1]] -> 1 / 5; v [[1, 1]] vs [[1, 1]] -> 0
    sk3 = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
    s_k = {3: sk3, 7: torch.tensor([[[2.0, 2.0]]])}
    s_v = {3: torch.tensor([[[0.0, 0.0]]]), 7: torch.tensor([[[1.0, 1.0]]])}
    t_k = {3: torch.tensor([[[1.0, 0.0]]]), 7: torch.tensor([[[2.0, 1.0]]])}
    t_v = {3: torch.tensor([[[3.0, 4.0]]]), 7: torch.tensor([[[1.0, 1.0]]])}
    st, te = _outs(s_k, s_v, t_k, t_v)
    cfg = SlotMseTerm(weight=2.0, layer_every=4)
    val = slot_mse_term(cfg, st, te)
    want = (4.0 + 1.0 + 0.2 + 0.0) / 4
    assert float(val[0].detach()) == pytest.approx(want, rel=1e-5)
    parts = slot_mse_parts(cfg, st, te)
    assert parts["slot_k"] == pytest.approx((4.0 + 0.2) / 2, rel=1e-5)
    assert parts["slot_v"] == pytest.approx((1.0 + 0.0) / 2, rel=1e-5)
    val[0].backward()
    # d/d s of (|s - t|^2 / |t|^2) / 4 = 2 (s - t) / |t|^2 / 4
    assert torch.allclose(sk3.grad, torch.tensor([[[0.0, 1.0]]]), atol=1e-5)
    loss = LossConfig(terms={"slot_mse": cfg}, reduce="example_mean")
    assert float(compute_loss(loss, st, te)[0]) == pytest.approx(2 * want, rel=1e-5)


def test_layer_every_selects_and_last() -> None:
    g = torch.Generator().manual_seed(1)
    t_k = {i: torch.randn(1, 3, 2, generator=g) for i in (1, 3, 5)}
    t_v = {i: torch.randn(1, 3, 2, generator=g) for i in (1, 3, 5)}
    s_k = {i: x.clone() for i, x in t_k.items()}
    s_v = {i: x.clone() for i, x in t_v.items()}
    s_k[1] = s_k[1] + 10.0          # layer 1 is not selected by layer_every 4 ((1+1) % 4 != 0, not the last)
    st, te = _outs(s_k, s_v, t_k, t_v)
    assert float(slot_mse_term(SlotMseTerm(weight=1.0, layer_every=4), st, te)[0]) == 0.0
    s_k[5] = s_k[5] + 1.0           # the last layer always is
    st, te = _outs(s_k, s_v, t_k, t_v)
    assert float(slot_mse_term(SlotMseTerm(weight=1.0, layer_every=4), st, te)[0]) > 0.0


def test_mismatched_layers_refused() -> None:
    a = {3: torch.ones(1, 2, 2)}
    st, te = _outs(a, a, {7: torch.ones(1, 2, 2)}, {7: torch.ones(1, 2, 2)})
    with pytest.raises(ValueError):
        slot_mse_term(SlotMseTerm(weight=1.0, layer_every=4), st, te)


def test_old_run_keys_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.fit import config_context, fit_inputs

    if not (REAL_HOT and (Path(REAL_HOT) / "data").is_dir()):
        pytest.skip("run keys need the stage-1/2 data pins on a real hot root (pod)")
    monkeypatch.setenv("KVT_HOT", REAL_HOT)

    want = {"sup1k_s2_tok": "bde6c40991a72115", "sup1k_s2_tok_aout16": "b55ef7cc8cb0a58b",
            "sup1k_s1_tok": "8c0caac26d6ecfb6"}
    for name, key in want.items():
        assert fit_inputs(config_context((PAIR,), (name,)), PAIR, name).run_key == key, name
    new = fit_inputs(config_context((PAIR,), ("sup1k_s2_tok_kvmse16",)), PAIR, "sup1k_s2_tok_kvmse16")
    assert new.run_key not in want.values()
