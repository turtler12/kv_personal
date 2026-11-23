"""Regression coverage for Qwen3.5 low-memory loads with meta RoPE buffers."""

from __future__ import annotations

from pathlib import Path

import torch

from tests.models_qwen35.q35_tiny import tiny_adapter


def test_from_model_materializes_meta_rotary_before_selfcheck(tmp_path: Path) -> None:
    adapter = tiny_adapter(tmp_path, blocks=1, name="meta-rotary", meta_rotary=True)

    rot = adapter.model.model.rotary_emb
    assert rot.inv_freq.device.type != "meta"
    assert rot.original_inv_freq.device.type != "meta"
    assert rot.inv_freq.device.type == "cpu"
    assert rot.inv_freq.dtype == torch.float32
    assert adapter.rope_provenance["slots"]["k"]["shift_err"] <= 2e-2
