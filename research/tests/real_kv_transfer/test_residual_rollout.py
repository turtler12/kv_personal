from __future__ import annotations

from pathlib import Path

import pytest
import torch

from router.research.real_kv_transfer.mapper import CacheLayer
from router.research.real_kv_transfer.residual_rollout import (
    SameLayerLowRankKVResidual,
    append_jsonl_atomic,
    apply_residual,
    oracle_forced_kl32,
    save_checkpoint,
    load_checkpoint,
)


class ScalingRope:
    def __init__(self) -> None:
        self.calls: list[tuple[torch.Tensor, int | None]] = []

    def strip_keys(
        self,
        keys: torch.Tensor,
        positions: torch.Tensor,
        layer_index: int | None = None,
    ) -> torch.Tensor:
        del positions, layer_index
        return keys

    def apply_keys(
        self,
        keys: torch.Tensor,
        positions: torch.Tensor,
        layer_index: int | None = None,
    ) -> torch.Tensor:
        self.calls.append((positions.detach().clone(), layer_index))
        return keys * 2.0


def test_zero_b_initialization_is_exact_identity_and_uses_rope_for_key_delta() -> None:
    torch.manual_seed(0)
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=2, head_dim=3, rank=2
    )
    layer = CacheLayer(
        keys=torch.randn(1, 2, 4, 3),
        values=torch.randn(1, 2, 4, 3),
    )
    rope = ScalingRope()
    positions = torch.arange(4)

    (out,) = apply_residual(
        (layer,), residual, positions=positions, source_rope=rope, target_rope=rope
    )

    assert torch.equal(out.keys, layer.keys)
    assert torch.equal(out.values, layer.values)
    assert len(rope.calls) == 1
    called_positions, called_layer = rope.calls[0]
    assert torch.equal(called_positions, positions)
    assert called_layer == 0


def test_low_rank_identity_initialization_has_trainable_gradient_path() -> None:
    torch.manual_seed(1)
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1
    )
    layer = CacheLayer(keys=torch.ones(1, 1, 2, 2), values=torch.ones(1, 1, 2, 2))

    (out,) = apply_residual(
        (layer,),
        residual,
        positions=torch.arange(2),
        source_rope=None,
        target_rope=None,
    )
    loss = out.keys.sum() + out.values.sum()
    loss.backward()

    assert residual.key_b.grad is not None
    assert residual.value_b.grad is not None
    assert residual.key_b.grad.abs().sum() > 0
    assert residual.value_b.grad.abs().sum() > 0


def test_oracle_forced_kl32_zero_for_identical_logits() -> None:
    logits = torch.randn(2, 32, 11)
    assert oracle_forced_kl32(logits, logits).item() == pytest.approx(0.0, abs=1e-7)


def test_checkpoint_round_trip_and_jsonl(tmp_path: Path) -> None:
    torch.manual_seed(2)
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1
    )
    optimizer = torch.optim.AdamW(residual.parameters(), lr=0.01)
    residual.key_b.data.fill_(3.0)

    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint, torch=torch, residual=residual, optimizer=optimizer, step=7
    )
    residual.key_b.data.zero_()
    step = load_checkpoint(
        checkpoint, torch=torch, residual=residual, optimizer=optimizer
    )

    assert step == 7
    assert torch.equal(residual.key_b, torch.full_like(residual.key_b, 3.0))

    metrics = tmp_path / "metrics.jsonl"
    append_jsonl_atomic(metrics, {"step": 1, "kl32": 0.5})
    append_jsonl_atomic(metrics, {"step": 2, "kl32": 0.25})
    assert metrics.read_text().count("\n") == 2
