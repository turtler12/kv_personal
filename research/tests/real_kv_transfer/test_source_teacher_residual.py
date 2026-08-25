from __future__ import annotations

from pathlib import Path

import pytest
import torch

from router.research.real_kv_transfer.mapper import CacheLayer
from router.research.real_kv_transfer.residual_rollout import (
    SameLayerLowRankKVResidual,
    apply_residual,
    load_residual_for_inference,
    parse_args,
    save_checkpoint,
)
from router.research.real_kv_transfer.source_teacher_residual import (
    SourceTeacherResidualConfig,
    kl_objective_mixture,
    kv_mse_warmstart_loss,
    rollout_token_parity_checked,
)


def test_mlp_zero_identity_and_gradient_path() -> None:
    torch.manual_seed(0)
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=3, kind="mlp"
    )
    layer = CacheLayer(keys=torch.randn(1, 1, 2, 2), values=torch.randn(1, 1, 2, 2))

    out = apply_residual(
        (layer,), residual, positions=torch.arange(2), source_rope=None, target_rope=None
    )[0]

    assert torch.equal(out.keys, layer.keys)
    assert torch.equal(out.values, layer.values)
    loss = out.keys.sum() + out.values.sum()
    loss.backward()
    assert residual.key_b.grad is not None
    assert residual.value_b.grad is not None
    assert residual.key_b.grad.abs().sum() > 0
    assert residual.value_b.grad.abs().sum() > 0


def test_mlp_is_nonlinear_and_rms_normalized() -> None:
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1, kind="mlp"
    )
    residual.key_a.data.copy_(torch.tensor([[[[1.0], [0.0]]]]))
    residual.key_b.data.copy_(torch.tensor([[[[1.0, -1.0]]]]))
    x = torch.tensor([[[[1.0, 1.0]]]])
    two_x = 2.0 * x

    one = residual.delta(x, layer_index=0, cache_kind="key")
    two = residual.delta(two_x, layer_index=0, cache_kind="key")

    assert torch.allclose(one, two, atol=1e-6)
    assert not torch.allclose(one, 2.0 * two, atol=1e-6)


def test_mlp_checkpoint_round_trip_records_source_teacher_metadata(tmp_path: Path) -> None:
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1, kind="mlp"
    )
    optimizer = torch.optim.SGD(residual.parameters(), lr=0.1)
    path = tmp_path / "ckpt.pt"

    save_checkpoint(
        path,
        torch=torch,
        residual=residual,
        optimizer=optimizer,
        step=7,
        feature_mode="base",
        mapper_digest="abc",
        objective="source_teacher_kl",
        source_teacher_pin="Qwen/Qwen3-32B@sha",
        target_decoder_pin="Qwen/Qwen3-8B@sha",
        native_8b_anchor_weight=0.25,
    )
    loaded, metadata = load_residual_for_inference(
        path,
        torch=torch,
        device=torch.device("cpu"),
        dtype=torch.float32,
        mapper_digest="abc",
    )

    assert loaded.kind == "mlp"
    assert metadata["architecture"]["kind"] == "mlp"
    assert metadata["objective"] == "source_teacher_kl"
    assert metadata["source_teacher_pin"] == "Qwen/Qwen3-32B@sha"
    assert metadata["target_decoder_pin"] == "Qwen/Qwen3-8B@sha"
    assert metadata["native_8b_anchor_weight"] == 0.25


def test_linear_checkpoint_backward_compatibility_still_loads(tmp_path: Path) -> None:
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1, kind="linear"
    )
    path = tmp_path / "legacy.pt"
    torch.save(
        {
            "format_version": "real-kv-residual-rollout-checkpoint-v3",
            "step": 1,
            "architecture": {
                "kind": "linear",
                "layers": 1,
                "heads": 1,
                "head_dim": 2,
                "rank": 1,
            },
            "model": residual.state_dict(),
        },
        path,
    )

    loaded, metadata = load_residual_for_inference(
        path, torch=torch, device=torch.device("cpu"), dtype=torch.float32
    )

    assert loaded.kind == "linear"
    assert metadata["feature_mode"] == "base"


def test_cross_device_agnostic_teacher_token_forcing_and_parity_failure() -> None:
    source_ids = torch.tensor([[10, 11]])
    target_ids = torch.tensor([[10, 11]])
    logits = torch.tensor([[[0.0, 2.0, 1.0], [3.0, 0.0, 1.0]]])

    forced = rollout_token_parity_checked(
        source_token_ids=source_ids, target_token_ids=target_ids, teacher_logits=logits
    )

    assert torch.equal(forced, torch.tensor([[10, 11, 1, 0]]))
    with pytest.raises(ValueError, match="identical"):
        rollout_token_parity_checked(
            source_token_ids=source_ids,
            target_token_ids=torch.tensor([[10, 12]]),
            teacher_logits=logits,
        )


def test_objective_mixture_and_kv_mse_warmstart() -> None:
    student = torch.tensor([[[1.0, 0.0]]], requires_grad=True)
    teacher = torch.tensor([[[0.0, 1.0]]], requires_grad=True)
    native_teacher = torch.tensor([[[0.0, 0.5]]], requires_grad=True)

    total, metrics = kl_objective_mixture(
        student_logits=student,
        source_teacher_logits=teacher,
        native_8b_logits=native_teacher,
        native_8b_anchor_weight=0.5,
    )
    total.backward()

    assert total.item() == pytest.approx(
        metrics["source_teacher_kl"] + 0.5 * metrics["native_8b_kl"]
    )
    assert student.grad is not None
    assert teacher.grad is None
    assert native_teacher.grad is None
    mse = kv_mse_warmstart_loss(
        [CacheLayer(keys=torch.ones(1, 1, 1, 1), values=torch.zeros(1, 1, 1, 1))],
        [CacheLayer(keys=torch.zeros(1, 1, 1, 1), values=torch.ones(1, 1, 1, 1))],
    )
    assert mse.item() == pytest.approx(1.0)


def test_source_teacher_config_validation_and_metadata() -> None:
    cfg = SourceTeacherResidualConfig(
        sample_manifest=Path("samples.jsonl"),
        ridge_checkpoint=Path("ridge.pt"),
        residual_checkpoint=None,
        mapper_path=Path("mapper.safetensors"),
        mapper_digest="digest",
        source_teacher_pin="Qwen/Qwen3-32B@sha",
        target_decoder_pin="Qwen/Qwen3-8B@sha",
        architecture={"kind": "mlp", "layers": 1, "heads": 1, "head_dim": 2, "rank": 1},
        feature_mode="base",
        native_8b_anchor_weight=0.1,
    )

    metadata = cfg.checkpoint_metadata()

    assert metadata["mapper_digest"] == "digest"
    assert metadata["architecture"]["kind"] == "mlp"
    with pytest.raises(ValueError, match="non-negative"):
        SourceTeacherResidualConfig(
            sample_manifest=Path("samples.jsonl"),
            ridge_checkpoint=Path("ridge.pt"),
            residual_checkpoint=None,
            mapper_path=Path("mapper.safetensors"),
            mapper_digest="digest",
            source_teacher_pin="src",
            target_decoder_pin="tgt",
            architecture={"kind": "mlp"},
            feature_mode="base",
            native_8b_anchor_weight=-1.0,
        ).validate()


def test_public_residual_cli_accepts_mlp() -> None:
    config = parse_args(
        [
            "--config",
            "protocol.json",
            "--mapper",
            "mapper.safetensors",
            "--residual-kind",
            "mlp",
            "--base-mode",
            "ridge",
        ]
    )

    assert config.residual_kind == "mlp"
    assert config.base_mode == "ridge"
