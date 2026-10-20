"""Controls vs the OLD code (golden file written by ``tests/golden/E-hf-controls/capture_old_controls.py``): the
A+LoRA task loop of ``reason_sft.fit_task`` (curve, selected step, LoRA tensors) and ``sft_small.train`` (full FT +
KD, and LoRA with dropout) after each epoch, on a tiny fp32 Qwen3 pair through the real GqaAdapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from kvt.controls.finetune import load_control, train_lora_kl, train_sft
from tests.controls.ctl_helpers import golden, lora_cfg, make_ctx, sft_cfg, target_data, trace_data


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12))


def test_lora_kl_matches_old(tmp_path: Path) -> None:
    meta, gold = golden()
    ctx = make_ctx(lora_cfg(), trace_data(), tmp_path)
    digest = train_lora_kl(lora_cfg(), ctx)
    structure, tensors, got = load_control(ctx.out_dir)
    assert got == digest and structure["kind"] == "lora"
    record = json.loads((ctx.out_dir / "record.json").read_text())
    want = {int(k): v for k, v in meta["lora"]["curve"].items()}
    assert dict((int(s), v) for s, v in record["curve"]) == pytest.approx(want, rel=1e-5)
    assert record["selected_step"] == meta["lora"]["best_step"]
    ref = {k[len("lora_out.lora."):]: v for k, v in gold.items() if k.startswith("lora_out.")}
    assert set(ref) == set(tensors)
    # AdamW turns float noise on the near-zero A gradients (B starts at 0) into ~1e-4 relative differences
    worst = max(_rel(tensors[k], v) for k, v in ref.items())
    assert worst < 1e-3, worst


@pytest.mark.parametrize("epoch", [1, 2])
@pytest.mark.parametrize("mode", ["full", "lora"])
def test_sft_matches_old(tmp_path: Path, mode: str, epoch: int) -> None:
    _meta, gold = golden()
    cfg = sft_cfg(mode, checkpoint_epoch=epoch)
    ctx = make_ctx(cfg, target_data(), tmp_path)
    train_sft(cfg, ctx)
    structure, tensors, _ = load_control(ctx.out_dir)
    prefix = f"sft_{mode}.ep{epoch}."
    ref = {k[len(prefix):]: v for k, v in gold.items() if k.startswith(prefix)}
    assert structure["kind"] == mode and set(ref) == set(tensors)
    worst = max(_rel(tensors[k], v) for k, v in ref.items())
    assert worst < 1e-4, worst
