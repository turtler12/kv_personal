"""Controls behaviour: LoRA merge == the adapter forward, full-weight round trip, digest checks, the recompute path,
pause / resume == uninterrupted, finalize, step-0 selection, windows and input checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from kvt.config.schema import EarlyStop, HeldoutConfig
from kvt.controls import finetune as ft
from kvt.controls.finetune import (
    LoraSet,
    apply_control,
    kaiming_init,
    load_control,
    logits_window,
    save_control,
    train_lora_kl,
    train_sft,
    window,
)
from kvt.data.base import Example
from kvt.train.loop import TrainingPaused
from tests.controls.ctl_helpers import (
    ScriptedStop,
    adapter,
    golden,
    lora_cfg,
    make_ctx,
    sft_cfg,
    target_data,
    trace_data,
)

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _ids(n: int = 24, seed: int = 0) -> tuple[int, ...]:
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randint(16, 97, (n,), generator=g).tolist())


def _logits(a, seq) -> torch.Tensor:  # noqa: ANN001
    with torch.no_grad():
        return logits_window(a, seq, 0, len(seq), recompute=False, autocast=None)


# ------------------------------------------------------------------------------------------------- checkpoint format
def test_lora_merge_equals_adapter_forward(tmp_path: Path) -> None:
    src = adapter("src", tmp_path, train=False)
    lora = LoraSet(src.model, TARGETS, 3, 6.0, kaiming_init(torch.Generator().manual_seed(1)))
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for b in lora.B:
            b.copy_(torch.randn(b.shape, generator=g) * 0.05)
    seq = _ids()
    with lora.attached():
        want = _logits(src, seq)
    base = _logits(src, seq)
    assert not torch.allclose(want, base, atol=1e-4)
    digest = save_control(tmp_path, "lora", rank=3, alpha=6.0, targets=TARGETS, tensors=lora.tensors())
    fresh = apply_control(adapter("src", tmp_path, train=False), tmp_path)
    assert torch.allclose(_logits(fresh, seq), want, rtol=1e-5, atol=1e-5)
    assert load_control(tmp_path)[2] == digest


def test_full_round_trip_and_digest_check(tmp_path: Path) -> None:
    src = adapter("src", tmp_path, train=False)
    with torch.no_grad():
        for p in src.model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    want = _logits(src, _ids())
    save_control(tmp_path, "full", rank=0, alpha=0.0, targets=(), tensors=dict(src.model.named_parameters()))
    fresh = apply_control(adapter("src", tmp_path, train=False), tmp_path)
    assert torch.equal(_logits(fresh, _ids()), want)
    tensors, meta = ft.atomic.load_safetensors(tmp_path / ft.WEIGHTS)
    name = sorted(tensors)[0]
    tensors[name] = tensors[name] + 1
    ft.atomic.save_safetensors_atomic(tmp_path / ft.WEIGHTS, tensors, meta)
    with pytest.raises(ValueError, match="digest"):
        load_control(tmp_path)


def test_empty_lora_is_the_source(tmp_path: Path) -> None:
    save_control(tmp_path, "lora", rank=3, alpha=3.0, targets=TARGETS, tensors={})
    base = adapter("src", tmp_path, train=False)
    want = _logits(base, _ids())
    assert torch.equal(_logits(apply_control(base, tmp_path), _ids()), want)


def test_recompute_path_equals_plain(tmp_path: Path) -> None:
    src = adapter("src", tmp_path, train=True)
    lora = LoraSet(src.model, TARGETS, 2, 2.0, kaiming_init(torch.Generator().manual_seed(3)))
    with torch.no_grad():
        for b in lora.B:
            b.fill_(0.01)
    seq, grads = _ids(), []
    with lora.attached():
        for recompute in (False, True):
            lora.zero_grad(set_to_none=True)
            out = logits_window(src, seq, 5, 20, recompute=recompute, autocast=None)
            out.float().pow(2).mean().backward()
            grads.append((out.detach(), [p.grad.clone() for p in lora.parameters()]))
    assert torch.allclose(grads[0][0], grads[1][0], rtol=1e-6, atol=1e-6)
    for a, b in zip(grads[0][1], grads[1][1], strict=True):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-7)


# ------------------------------------------------------------------------------------------------- windows
def test_windows() -> None:
    gold = Example(id="a", prefix=(1, 2), cont=(3, 4, 5), thinking=None, group="a", loss_rows=(True, True, False))
    w = window(gold)
    assert (w.lo, w.hi, w.sel, w.targets) == (2, 4, (0, 1), [4, 5])
    tr = Example(id="b", prefix=(1, 2), cont=(7, 8, 9, 10, 11), thinking=True, group="b",
                 loss_rows=(False, True, False, True, False))
    w = window(tr)
    assert (w.lo, w.hi, w.sel, w.targets) == (3, 6, (0, 2), [9, 11])
    with pytest.raises(ValueError, match="past the sequence"):
        _ = window(Example(id="c", prefix=(1,), cont=(2, 3), thinking=None, group="c")).targets


def test_schedule_helpers() -> None:
    cfg = sft_cfg("full")
    assert ft.sft_schedule(cfg, 5) == (3, 6, 1)
    assert sorted(ft.epoch_order(5, 0, 1, "s")) == list(range(5))
    assert ft.epoch_order(5, 0, 1, "s") != ft.epoch_order(5, 0, 2, "s")
    assert ft.sft_lr(0, cfg, 6, 1) == cfg.lr and ft.sft_lr(6, cfg, 6, 1) == pytest.approx(0.0)


# ------------------------------------------------------------------------------------------------- resume / stop
def _tensors(ctx) -> dict[str, torch.Tensor]:  # noqa: ANN001
    return load_control(ctx.out_dir)[1]


def test_lora_kl_pause_resume(tmp_path: Path) -> None:
    ref = make_ctx(lora_cfg(), trace_data(), tmp_path / "ref")
    train_lora_kl(lora_cfg(), ref)
    root = tmp_path / "run"
    with pytest.raises(TrainingPaused):
        train_lora_kl(lora_cfg(), make_ctx(lora_cfg(), trace_data(), root, stop=ScriptedStop(at=3)))
    ctx = make_ctx(lora_cfg(), trace_data(), root)
    train_lora_kl(lora_cfg(), ctx)
    assert any("resumed after step 3" in s for s in ctx.log.lines)  # type: ignore[attr-defined]
    a, b = _tensors(ref), _tensors(ctx)
    assert set(a) == set(b) and all(torch.allclose(a[k], b[k], rtol=1e-6, atol=1e-8) for k in a)
    rec = json.loads((ctx.out_dir / "record.json").read_text())
    assert rec["format"] == "kvt-control-record-v1" and rec["name"] == "ctl" and rec["data_key"] == "traces-k"
    with pytest.raises(FileExistsError):
        train_lora_kl(lora_cfg(), make_ctx(lora_cfg(), trace_data(), root))


def test_lora_kl_selects_step_0(tmp_path: Path) -> None:
    """finalized before any later check: step 0 (the source itself) wins and no tensors are stored."""
    cfg = lora_cfg(heldout=HeldoutConfig(every=100, source="same", path="train_fp32"),
                   stop=EarlyStop(patience=1, min_delta=0.0))
    ctx = make_ctx(cfg, trace_data(), tmp_path, stop=ScriptedStop(at=1, answer="finalize"))
    train_lora_kl(cfg, ctx)
    rec = json.loads((ctx.out_dir / "record.json").read_text())
    assert rec["selected_step"] == 0 and _tensors(ctx) == {}


@pytest.mark.parametrize("mode", ["full", "lora"])
def test_sft_pause_resume(tmp_path: Path, mode: str) -> None:
    cfg = sft_cfg(mode)
    ref = make_ctx(cfg, target_data(), tmp_path / "ref")
    train_sft(cfg, ref)
    root = tmp_path / "run"
    with pytest.raises(TrainingPaused):
        train_sft(cfg, make_ctx(cfg, target_data(), root, stop=ScriptedStop(at=2)))
    ctx = make_ctx(cfg, target_data(), root)
    train_sft(cfg, ctx)
    assert any("resumed after step 2" in s for s in ctx.log.lines)  # type: ignore[attr-defined]
    a, b = _tensors(ref), _tensors(ctx)
    assert set(a) == set(b) and all(torch.allclose(a[k], b[k], rtol=1e-6, atol=1e-8) for k in a)


def test_sft_finalize_keeps_current(tmp_path: Path) -> None:
    cfg = sft_cfg("full")
    ctx = make_ctx(cfg, target_data(), tmp_path, stop=ScriptedStop(at=2, answer="finalize"))
    train_sft(cfg, ctx)
    rec = json.loads((ctx.out_dir / "record.json").read_text())
    assert rec["stop_reason"] == "finalize" and rec["steps"] == 2 and len(rec["curve"]) == 2


# ------------------------------------------------------------------------------------------------- input checks
def test_input_checks(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="trace examples"):
        train_lora_kl(lora_cfg(), make_ctx(lora_cfg(), target_data(), tmp_path / "a"))
    with pytest.raises(ValueError, match="n_train"):
        train_sft(sft_cfg("full", n_train=2), make_ctx(sft_cfg("full"), target_data(), tmp_path / "b"))
    meta, _ = golden()
    assert len(meta["sft_data"]) == 5
