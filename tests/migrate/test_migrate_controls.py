"""Legacy control checkpoints -> ``kvt-control-v2``: an old A+LoRA fit (tensors renamed, kept unmerged; a step-0 fit
stores nothing) and an old ``sft_small.save_checkpoint`` of a tiny Qwen3 model (full bf16 weights)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.config.load import load_model, load_pair
from kvt.controls.finetune import LORA_PREFIX, load_control
from kvt.migrate import controls as C
from kvt.store.atomic import load_safetensors
from tests.migrate.k_fixtures import LEGACY, expect

PAIR = "qwen3-1.7b__qwen3-8b"


def lora_paths(name: str) -> tuple[Path, Path]:
    st = LEGACY / "reason_mappers" / f"{name}.lora.safetensors"
    return st, st.with_suffix(".json")


def test_lora(tmp_path: Path) -> None:
    pair = load_pair(PAIR)
    cfg = pair.controls["lora_r3_task_quality"].control
    st, js = lora_paths("lora_r3_task_quality")
    tensors, rec = C.convert_lora(cfg, weights=st, record=js)  # type: ignore[arg-type]
    old, _ = load_safetensors(st)
    assert set(tensors) == {LORA_PREFIX + k for k in old}
    assert all(torch.equal(tensors[LORA_PREFIX + k], v) for k, v in old.items())
    digest = C.write_control(tmp_path, cfg=cfg, tensors=tensors, control_key="k" * 16, pair=PAIR,  # type: ignore[arg-type]
                             name="lora_r3_task_quality", source=load_model("qwen3-1.7b"),
                             receiver=load_model("qwen3-8b"), data_key="dk", legacy_path=str(js), legacy_record=rec,
                             notes=[])
    structure, back, got = load_control(tmp_path)
    assert got == digest and structure["kind"] == "lora" and structure["rank"] == 3
    import json

    record = json.loads((tmp_path / "record.json").read_text())
    assert record["selected_step"] == 10 and record["curve"]["10"] == 0.3
    assert "train_ids" not in record["migrated_from"]["legacy_record"]   # bulky lists stay in the legacy file


def test_lora_step0_and_mismatch(tmp_path: Path) -> None:
    pair = load_pair(PAIR)
    _st, js = lora_paths("lora_r3_task_qmsum")
    tensors, rec = C.convert_lora(pair.controls["lora_r3_task_qmsum"].control, weights=None, record=js)  # type: ignore[arg-type]
    assert tensors == {} and rec["selected_step_0"] == "A"
    st, js = lora_paths("lora_r3_task_quality")
    with pytest.raises(C.ControlMigrationError, match="rank"):
        C.convert_lora(pair.controls["lora_r32_task_quality"].control, weights=st, record=js)  # type: ignore[arg-type]


def test_sft(tmp_path: Path) -> None:
    pair = load_pair(PAIR)
    cfg = pair.controls["ft_distill_qmsum"].control
    tensors, rec, notes = C.convert_sft(cfg, ckpt_dir=LEGACY / "sft1015" / "q_fkdf_lr5e-06_s0-ep3")  # type: ignore[arg-type]
    assert rec["digest"] == expect()["sft_digest"] and not notes
    assert "lm_head.weight" not in tensors and all(t.dtype == torch.bfloat16 for t in tensors.values())
    digest = C.write_control(tmp_path, cfg=cfg, tensors=tensors, control_key="c" * 16, pair=PAIR, name="ft_distill_qmsum",  # type: ignore[arg-type]
                             source=load_model("qwen3-1.7b"), receiver=load_model("qwen3-8b"), data_key="dk",
                             legacy_path="sft1015/x", legacy_record=rec, notes=notes)
    structure, back, got = load_control(tmp_path)
    assert got == digest and structure["kind"] == "full" and set(back) == set(tensors)
