from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest
import torch

from router.research.real_kv_transfer import cross_family_scale72 as scale72
from router.research.real_kv_transfer.cross_family_prefill import CacheTranslator


def _config_args(tmp_path: Path, **values: object) -> Namespace:
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "config.json").write_text("{}\n")
    (target / "config.json").write_text("{}\n")
    excluded = tmp_path / "excluded.json"
    excluded.write_text("[]\n")
    defaults: dict[str, object] = {
        "source": source,
        "target": target,
        "excluded_identities": excluded,
        "seed": 7,
        "rank": 64,
        "steps": 512,
        "ridge": 0.01,
        "lr": 7.5e-6,
        "mse_weight": 0.05,
        "train_count": 128,
        "paired_counterfactual_training": True,
        "ridge_accumulation": "fp64",
    }
    defaults.update(values)
    return Namespace(**defaults)


def test_residual_only_optimizer_preserves_affine_and_normalization() -> None:
    torch.manual_seed(3)
    mapper = CacheTranslator(2, 3, 2, 4, rank=2)
    with torch.no_grad():
        mapper.weight.normal_(std=0.1)
        mapper.bias.normal_(std=0.1)
        mapper.x_mean.normal_(std=0.1)
        mapper.x_scale.fill_(1.25)
        mapper.y_mean.normal_(std=0.1)
        mapper.y_scale.fill_(0.75)
    frozen_names = ("weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale")
    before = {name: mapper.state_dict()[name].clone() for name in frozen_names}
    residual_before = {name: mapper.state_dict()[name].clone() for name in ("down", "up")}
    parameters = scale72._mapper_optimizer_parameters(mapper, "residual-only")
    optimizer = torch.optim.AdamW(parameters, lr=0.03, weight_decay=0.001, foreach=False)
    aligned = torch.randn(2, 7, 3)
    target = torch.randn(2, 7, 4)
    initial = float((mapper(aligned) - target).square().mean().detach())

    for _ in range(30):
        optimizer.zero_grad(set_to_none=True)
        loss = (mapper(aligned) - target).square().mean()
        loss.backward()
        scale72._assert_mapper_training_gradients(mapper, "residual-only")
        optimizer.step()

    assert float((mapper(aligned) - target).square().mean().detach()) < initial
    assert [name for name, parameter in mapper.named_parameters() if parameter.requires_grad] == [
        "down",
        "up",
    ]
    assert all(torch.equal(mapper.state_dict()[name], value) for name, value in before.items())
    assert all(
        not torch.equal(mapper.state_dict()[name], value)
        for name, value in residual_before.items()
    )
    record = scale72._mapper_training_policy_record(
        mapper, "residual-only", stage="train", config_sha256="a" * 64
    )
    assert record["optimizer_parameter_count"] == sum(parameter.numel() for parameter in parameters)
    assert record["frozen_parameters"] == ["weight", "bias"]


def test_full_mode_is_the_legacy_default_and_adds_no_config_policy(tmp_path: Path) -> None:
    mapper = CacheTranslator(2, 3, 2, 4, rank=2)
    original = list(mapper.parameters())
    assert scale72._mapper_training_mode(Namespace()) == "full"
    selected = scale72._mapper_optimizer_parameters(mapper, "full")
    assert len(selected) == len(original)
    assert all(left is right for left, right in zip(selected, original, strict=True))
    assert all(parameter.requires_grad for parameter in mapper.parameters())
    assert "mapper_training_policy" not in scale72._config(_config_args(tmp_path))


def test_residual_only_config_and_invalid_policy(tmp_path: Path) -> None:
    config = scale72._config(_config_args(tmp_path, mapper_training="residual-only"))
    assert config["mapper_training_policy"] == scale72.RESIDUAL_ONLY_MAPPER_POLICY
    with pytest.raises(ValueError, match="mapper-training"):
        scale72._mapper_training_mode(Namespace(mapper_training="affine-only"))
    with pytest.raises(ValueError, match="mapper-training"):
        scale72._mapper_optimizer_parameters(
            CacheTranslator(2, 3, 2, 4, rank=2), "affine-only"
        )


def test_existing_campaign_enforces_residual_only_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _config_args(
        tmp_path,
        mapper_training="residual-only",
        paired_counterfactual_training=False,
        output=tmp_path / "campaign",
    )
    args.output.mkdir()
    config = scale72._config(args)
    scale72._write_json(args.output / "config.json", config)
    data = args.output / "data"
    data.mkdir()
    names = ("train.json", "dev.json", "test.json", "warmup.json", "final.json")
    for name in names:
        (data / name).write_text("[]\n")
    scale72._write_json(
        data / "hashes.json", {name: scale72.sha(data / name) for name in names}
    )
    scale72._write_json(
        args.output / "prepare" / "DONE.json",
        {
            "config_sha256": scale72.sha(args.output / "config.json"),
            "data_hash_manifest_sha256": scale72.sha(data / "hashes.json"),
            "excluded_identities_sha256": scale72.sha(args.excluded_identities),
        },
    )
    monkeypatch.setattr(scale72, "_validate_frozen_train_cases", lambda *_: None)
    monkeypatch.setattr(scale72, "_split_identities", lambda *_: set())
    monkeypatch.setattr(scale72, "_excluded_identities", lambda *_: set())
    assert scale72._validate_existing_campaign(args)["mapper_training_policy"] == (
        scale72.RESIDUAL_ONLY_MAPPER_POLICY
    )
    args.mapper_training = "full"
    with pytest.raises(ValueError, match="mapper_training_policy"):
        scale72._validate_existing_campaign(args)


def test_residual_only_guard_rejects_affine_gradients() -> None:
    mapper = CacheTranslator(2, 3, 2, 4, rank=2)
    scale72._apply_mapper_training_policy(mapper, "residual-only")
    mapper.weight.grad = torch.zeros_like(mapper.weight)
    with pytest.raises(AssertionError, match="frozen affine"):
        scale72._assert_mapper_training_gradients(mapper, "residual-only")
