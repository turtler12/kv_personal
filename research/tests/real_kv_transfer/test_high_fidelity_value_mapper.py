"""Tests for the standalone high-fidelity value mapper."""

from __future__ import annotations

import pytest
import torch
from router.research.real_kv_transfer.high_fidelity_value_mapper import (
    LayerHeadMLP,
    TrainConfig,
    evaluate_mapper,
    fit_mapper,
    gather_source_values,
    load_value_pair,
    nearest_normalized_depth_indices,
)


def test_layer_head_mlp_shapes_and_layer_head_specific_parameters() -> None:
    model = LayerHeadMLP(target_layers=3, kv_heads=2, input_dim=8, head_dim=4, rank=5)
    output = model(torch.randn(7, 3, 2, 8))
    assert output.shape == (7, 3, 2, 4)
    assert model.down.shape == (3, 2, 8, 5)
    assert model.up.shape == (3, 2, 5, 4)
    with pytest.raises(ValueError, match="x must have shape"):
        model(torch.randn(7, 2, 2, 8))


def test_safetensors_round_trip_preserves_stats_predictions_and_metadata(
    tmp_path,
) -> None:
    generator = torch.Generator().manual_seed(4)
    model = LayerHeadMLP(2, 2, 6, 3, rank=4)
    x = torch.randn(20, 2, 2, 6, generator=generator)
    y = torch.randn(20, 2, 2, 3, generator=generator)
    model.set_normalization(x, y)
    model.metadata = {"source_model": "Qwen3-8B"}
    path = tmp_path / "mapper.safetensors"
    model.save(path, {"target_model": "Qwen3-32B"})

    loaded = LayerHeadMLP.load(path)
    torch.testing.assert_close(loaded.predict(x), model.predict(x))
    torch.testing.assert_close(loaded.x_mean, model.x_mean)
    assert loaded.metadata == {
        "source_model": "Qwen3-8B",
        "target_model": "Qwen3-32B",
    }


def test_normalized_depth_indices_and_source_gathering() -> None:
    indices = nearest_normalized_depth_indices(4, 7, k=2)
    assert indices[:, 0].tolist() == [0, 0, 1, 2, 2, 2, 3]
    source = torch.arange(4 * 1 * 2 * 3 * 2).reshape(4, 1, 2, 3, 2)
    gathered = gather_source_values(source, indices)
    assert gathered.shape == (3, 7, 2, 4)
    torch.testing.assert_close(
        gathered[1, 3, 0], torch.cat((source[2, 0, 0, 1], source[1, 0, 0, 1]))
    )


def test_synthetic_mapping_learns_above_point_nine_heldout_cosine() -> None:
    generator = torch.Generator().manual_seed(19)
    x = torch.randn(600, 2, 2, 6, generator=generator)
    weight = torch.randn(2, 2, 6, 3, generator=generator)
    y = torch.einsum("nlhi,lhid->nlhd", x, weight) + 0.2
    train_x, eval_x = x[:480].clone(), x[480:].clone()
    train_y, eval_y = y[:480].clone(), y[480:].clone()
    torch.manual_seed(7)
    model = LayerHeadMLP(2, 2, 6, 3, rank=12)
    result = fit_mapper(
        model,
        train_x,
        train_y,
        eval_x,
        eval_y,
        config=TrainConfig(
            epochs=120,
            batch_size=80,
            learning_rate=8e-3,
            weight_decay=0.0,
            patience=20,
            seed=7,
        ),
    )
    metrics = evaluate_mapper(model, eval_x, eval_y)
    assert result["best_epoch"] >= 0
    assert metrics["aggregate"]["cosine"] > 0.9
    assert len(metrics["layers"]) == 2


def test_disjoint_train_eval_safetensors_and_leakage_guard(tmp_path) -> None:
    safetensors = pytest.importorskip("safetensors.torch")
    train_source = torch.zeros(2, 1, 1, 3, 2)
    train_target = torch.ones(3, 1, 1, 3, 2)
    eval_source = torch.full((2, 1, 1, 3, 2), 10.0)
    eval_target = torch.full((3, 1, 1, 3, 2), 20.0)
    paths = [
        tmp_path / name
        for name in (
            "train-s.safetensors",
            "train-t.safetensors",
            "eval-s.safetensors",
            "eval-t.safetensors",
        )
    ]
    for path, tensor in zip(
        paths, (train_source, train_target, eval_source, eval_target), strict=True
    ):
        safetensors.save_file({"values": tensor}, path)

    train_x, train_y, _ = load_value_pair(paths[0], paths[1], k=1)
    eval_x, eval_y, _ = load_value_pair(paths[2], paths[3], k=1)
    assert train_x.data_ptr() != eval_x.data_ptr()
    assert train_y.data_ptr() != eval_y.data_ptr()
    assert float(train_x.max()) == 0.0 and float(eval_x.min()) == 10.0
    model = LayerHeadMLP(3, 1, 2, 2, rank=2)
    with pytest.raises(ValueError, match="must be disjoint"):
        fit_mapper(model, train_x, train_y, train_x, train_y)
