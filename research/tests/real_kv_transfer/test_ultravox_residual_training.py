from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from router.research.real_kv_transfer.mapper import CacheLayer
from router.research.real_kv_transfer.residual_rollout import SameLayerLowRankKVResidual
from router.research.real_kv_transfer.ultravox_pairs import PAIR_V03

MODULE_PATH = (
    Path(__file__).parents[2]
    / "kv-transfer"
    / "ultravox_audio"
    / "train_ultravox_8b_to_1b_residual.py"
)
spec = importlib.util.spec_from_file_location("train_ultravox_residual", MODULE_PATH)
assert spec is not None and spec.loader is not None
trainer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = trainer
spec.loader.exec_module(trainer)


def test_split_is_fixed_disjoint_and_stops_before_final_partition() -> None:
    assert trainer.TRAIN_INDICES == tuple(range(320))
    assert trainer.VALIDATION_INDICES == tuple(range(320, 384))
    assert not set(trainer.TRAIN_INDICES) & set(trainer.VALIDATION_INDICES)
    with pytest.raises(ValueError, match="forbidden"):
        trainer.validate_indices((384,), split="test")
    with pytest.raises(ValueError, match="forbidden"):
        trainer.source_cache_path(Path("caches"), 454)


def test_bounded_references_never_requests_a_seventh_batch() -> None:
    requested: list[int] = []

    def batches():
        for batch_index in range(7):
            requested.append(batch_index)
            if batch_index == 6:
                raise AssertionError("read crossed into final-test labels")
            yield [trainer.CHOICES[index % 4] for index in range(64)]

    references = trainer.bounded_references(batches())

    assert len(references) == 384
    assert requested == list(range(6))


def test_bounded_references_rejects_crossing_batch() -> None:
    with pytest.raises(ValueError, match="crosses"):
        trainer.bounded_references([["A"] * 320, ["B"] * 65])


def test_mapper_filename_must_prove_development_split() -> None:
    trainer.verify_mapper_split_name(
        Path("normalized-k2-ridge-10-train0-319-eval320-383.safetensors")
    )
    with pytest.raises(ValueError, match="fit/selection split"):
        trainer.verify_mapper_split_name(Path("selected.safetensors"))


def test_cli_exposes_no_split_or_final_test_override() -> None:
    config = trainer.parse_args(
        [
            "--mapper",
            "normalized-k2-ridge-10-train0-319-eval320-383.safetensors",
            "--epochs",
            "2",
            "--rank",
            "4",
        ]
    )

    assert config.epochs == 2
    assert config.rank == 4
    assert config.objective == "choice_ce"
    assert config.stability_anchor_weight == 0.0
    assert config.max_invalid_rate == 1.0
    with pytest.raises(SystemExit):
        trainer.parse_args(
            [
                "--mapper",
                "normalized-k2-ridge-10-train0-319-eval320-383.safetensors",
                "--eval-start",
                "384",
            ]
        )


def test_cli_records_opt_in_greedy_objective_and_bounds_immutably() -> None:
    config = trainer.parse_args(
        [
            "--mapper",
            "normalized-k2-ridge-10-train0-319-eval320-383.safetensors",
            "--objective",
            "choice_nonchoice_margin",
            "--nonchoice-margin",
            "0.5",
            "--stability-anchor-weight",
            "0.001",
            "--max-invalid-rate",
            "0.1",
            "--min-promotion-accuracy-gain",
            "0.02",
        ]
    )

    assert config.objective == "choice_nonchoice_margin"
    assert config.nonchoice_margin == 0.5
    assert config.stability_anchor_weight == 0.001
    assert config.max_invalid_rate == 0.1
    assert config.min_promotion_accuracy_gain == 0.02
    with pytest.raises(Exception):
        config.objective = "choice_ce"


def test_full_vocab_ce_penalizes_greedy_nonchoice_winner() -> None:
    logits = torch.tensor([[0.0, 3.0, 2.0, 1.0, 0.0, 8.0]])
    choice_ids = (1, 2, 3, 4)

    choice_loss = trainer.objective_loss(
        logits, correct_token_id=1, choice_ids=choice_ids, objective="choice_ce"
    )
    full_loss = trainer.objective_loss(
        logits, correct_token_id=1, choice_ids=choice_ids, objective="full_vocab_ce"
    )

    assert full_loss > choice_loss


def test_nonchoice_margin_has_gradient_against_invalid_token() -> None:
    logits = torch.tensor([[0.0, 4.0, 1.0, 0.0, -1.0, 6.0]], requires_grad=True)
    loss = trainer.objective_loss(
        logits,
        correct_token_id=1,
        choice_ids=(1, 2, 3, 4),
        objective="choice_nonchoice_margin",
        nonchoice_margin=0.5,
    )
    loss.backward()

    assert logits.grad is not None
    assert logits.grad[0, 1] < 0
    assert logits.grad[0, 5] > 0


def test_stability_anchor_is_zero_at_ridge_and_positive_after_drift() -> None:
    base = (CacheLayer(keys=torch.zeros(1, 1, 2, 2), values=torch.zeros(1, 1, 2, 2)),)
    same = (CacheLayer(keys=base[0].keys.clone(), values=base[0].values.clone()),)
    drifted = (CacheLayer(keys=base[0].keys + 1, values=base[0].values.clone()),)

    assert trainer.stability_anchor(same, base).item() == 0.0
    assert trainer.stability_anchor(drifted, base).item() > 0.0


def test_exact_zero_mlp_is_bitwise_ridge_identity() -> None:
    torch.manual_seed(7)
    residual = SameLayerLowRankKVResidual(
        torch=torch,
        layers=2,
        heads=2,
        head_dim=4,
        rank=3,
        kind="mlp",
    )
    base = tuple(
        CacheLayer(
            keys=torch.randn(1, 2, 5, 4),
            values=torch.randn(1, 2, 5, 4),
        )
        for _ in range(2)
    )

    candidate = trainer.apply_candidate(
        base, residual, torch.arange(5), target_rope=None
    )
    trainer.assert_exact_zero_identity(base, candidate)

    loss = sum(layer.keys.sum() + layer.values.sum() for layer in candidate)
    loss.backward()
    assert residual.key_b.grad is not None and residual.key_b.grad.abs().sum() > 0
    assert residual.value_b.grad is not None and residual.value_b.grad.abs().sum() > 0


def test_choice_tokens_require_unique_single_token_labels() -> None:
    class Tokenizer:
        def encode(self, text: str, *, add_special_tokens: bool):
            assert not add_special_tokens
            return [ord(text)]

    assert trainer.choice_token_ids(Tokenizer()) == (65, 66, 67, 68)


def test_transformers_activation_compatibility_restores_removed_alias() -> None:
    gelu_tanh = object()
    activations = SimpleNamespace(GELUTanh=gelu_tanh)

    trainer.install_transformers_activation_compatibility(activations)

    assert activations.PytorchGELUTanh is gelu_tanh


def test_transformers_activation_compatibility_preserves_existing_alias() -> None:
    existing = object()
    activations = SimpleNamespace(GELUTanh=object(), PytorchGELUTanh=existing)

    trainer.install_transformers_activation_compatibility(activations)

    assert activations.PytorchGELUTanh is existing


def test_v03_mapper_requires_exact_pair_metadata_and_geometry() -> None:
    head_map = SimpleNamespace(weights=torch.zeros(1, 64))
    layers = tuple(
        SimpleNamespace(
            target_layer=index,
            source_layers=(round(index * 31 / 15),),
            kv_heads=8,
            key_maps=(head_map,),
        )
        for index in range(16)
    )
    artifact = SimpleNamespace(
        source_model_id=PAIR_V03.source.model_id,
        source_revision=PAIR_V03.source.revision,
        target_model_id=PAIR_V03.target.model_id,
        target_revision=PAIR_V03.target.revision,
        source_kv_heads=8,
        head_dim=128,
        metadata={
            "ultravox_pair": "v03",
            "greedy_alignment": "exact-prefix-token-ids",
        },
        layer_maps=layers,
    )

    assert trainer.mapper_geometry(artifact, PAIR_V03) == (16, 8, 64, 32)
    artifact.metadata["greedy_alignment"] = "boundary-only"
    with pytest.raises(ValueError, match="greedy_alignment"):
        trainer.mapper_geometry(artifact, PAIR_V03)
