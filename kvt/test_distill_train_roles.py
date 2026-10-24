from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from kvt.distill import DistillConfig, init_trainable
from kvt.mapper import (
    LinearHeadMap,
    MlpResidual,
    TargetLayerMap,
    TransferMapArtifact,
    load_mapper_artifact,
    save_mapper_artifact,
)
from kvt.reason_distill import fold_lora
from kvt.runconfig import BaseFit, DistillStage, RunConfig


def _artifact(*, key_residual: bool = False) -> TransferMapArtifact:
    def head(kind: str, weights: torch.Tensor) -> LinearHeadMap:
        return LinearHeadMap(
            weights=weights.clone(),
            x_mean=torch.tensor([0.25, -0.5]),
            y_mean=torch.tensor([0.1, -0.2]),
            source_layers=(0,),
            target_layer=0,
            target_head=0,
            kind=kind,
        )

    layer = TargetLayerMap(
        target_layer=0,
        source_layers=(0,),
        key_maps=(head("key", torch.tensor([[1.0, 2.0], [3.0, 4.0]])),),
        value_maps=(head("value", torch.tensor([[5.0, 6.0], [7.0, 8.0]])),),
        key_mlp=(MlpResidual(torch.ones(2, 1), torch.tensor([0.5]), torch.ones(1, 2))
                 if key_residual else None),
    )
    return TransferMapArtifact("src", "r1", "dst", "r2", (layer,), source_kv_heads=1, head_dim=2)


def _stage(**overrides: object) -> DistillStage:
    values = dict(
        n_train=2, n_heldout=1, context_len=16, draw_len=0, steps=2, rank=2, continuation=4,
        eff_batch=1, lr=1e-3, weight_decay=0.0, warmup_frac=0.05, grad_clip=1.0, init_std=0.02,
        eval_every=1, train_means=False, teacher_topk=None, loss_kl=1.0, loss_attn_out=0.0,
        loss_attn_map=0.0, loss_hidden=0.0, loss_every=1,
    )
    values.update(overrides)
    return DistillStage(**values)


def _run(stage: DistillStage) -> RunConfig:
    return RunConfig(
        method="ridge_distill",
        base=BaseFit(corpus="fineweb", n_train=2, n_select=1, context_len=16, stride=1, draw_len=0,
                     scan_limit=None),
        learned=stage,
        kv_nu=2,
        kv_center_ridge=False,
    )


def test_default_role_is_backward_compatible_for_identity_and_artifact() -> None:
    implicit = _run(_stage())
    explicit = _run(_stage(train_roles="both"))
    assert implicit.run_hash() == explicit.run_hash()
    assert implicit.canonical_tag() == explicit.canonical_tag()
    assert implicit.to_dict() == explicit.to_dict()
    assert "train_roles" not in implicit.to_dict()["learned"]
    assert "roles:" not in implicit.slug()

    base = _artifact()
    torch.manual_seed(3)
    cfg = DistillConfig(distill_rank=2)
    _params, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
    folded = fold_lora(base, coefs, lora, means, None, rank=2, alpha=None)
    assert folded.digest() == base.digest()


def test_invalid_train_roles_fail() -> None:
    with pytest.raises(ValueError, match="train_roles"):
        DistillConfig(train_roles="queries")
    with pytest.raises(ValueError, match="train_roles"):
        _stage(train_roles="queries")


def test_value_only_allocates_gradients_and_updates_only_values() -> None:
    base = _artifact(key_residual=True)
    torch.manual_seed(7)
    cfg = DistillConfig(distill_rank=2, train_roles="value")
    params, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
    assert set(lora) == {(0, "value")}
    assert not coefs[(0, "key")].requires_grad

    a, b = lora[(0, "value")]
    before_key = base.layer_maps[0].key_maps[0].weights.clone()
    before_b = b.detach().clone()
    loss = ((torch.tensor([[1.0, -2.0]]) @ a) @ b).sum()
    loss.backward()
    assert a.grad is not None and b.grad is not None
    assert all(p.grad is not None for p in params)
    torch.optim.SGD(params, lr=0.1).step()
    assert not torch.equal(b.detach(), before_b)

    folded = fold_lora(base, coefs, lora, means, None, rank=2, alpha=None, train_roles="value")
    assert torch.equal(folded.layer_maps[0].key_maps[0].weights, before_key)
    assert folded.layer_maps[0].key_mlp is base.layer_maps[0].key_mlp
    assert torch.equal(folded.layer_maps[0].key_mlp.up, base.layer_maps[0].key_mlp.up)
    assert not torch.equal(folded.layer_maps[0].value_maps[0].weights, base.layer_maps[0].value_maps[0].weights)


def test_value_only_save_load_preserves_frozen_key_and_metadata(tmp_path) -> None:
    pytest.importorskip("safetensors")
    base = _artifact(key_residual=True)
    cfg = DistillConfig(distill_rank=2, train_roles="value")
    params, coefs, lora, means = init_trainable(base, cfg, torch.device("cpu"))
    a, b = lora[(0, "value")]
    with torch.no_grad():
        b.add_(0.25)
    art = fold_lora(base, coefs, lora, means, None, rank=2, alpha=None, train_roles="value")
    art = dataclasses.replace(art, metadata={**art.metadata, "distill_train_roles": "value"})
    path = tmp_path / "map.pt"
    save_mapper_artifact(art, path)
    loaded = load_mapper_artifact(path)

    assert loaded.digest() == art.digest()
    assert loaded.metadata["distill_train_roles"] == "value"
    assert torch.equal(loaded.layer_maps[0].key_maps[0].weights, base.layer_maps[0].key_maps[0].weights)
    assert loaded.layer_maps[0].key_mlp is not None
    assert torch.equal(loaded.layer_maps[0].key_mlp.up, base.layer_maps[0].key_mlp.up)
    assert torch.equal(loaded.layer_maps[0].key_mlp.bias, base.layer_maps[0].key_mlp.bias)
    assert torch.equal(loaded.layer_maps[0].key_mlp.down, base.layer_maps[0].key_mlp.down)
