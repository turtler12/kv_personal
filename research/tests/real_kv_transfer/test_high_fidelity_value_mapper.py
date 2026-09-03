"""Tests for the standalone high-fidelity value mapper."""

from __future__ import annotations

import pytest
import torch
from router.research.real_kv_transfer.high_fidelity_value_mapper import (
    CrossHeadValueMLP,
    LayerHeadMLP,
    RidgeResidualValueMapper,
    TrainConfig,
    evaluate_mapper,
    fit_mapper,
    fit_ridge_residual,
    gather_cross_head_values,
    gather_source_values,
    load_value_pair,
    nearest_normalized_depth_indices,
    main,
)


def _ridge_residual() -> RidgeResidualValueMapper:
    return RidgeResidualValueMapper(
        weights=torch.arange(48, dtype=torch.float32).reshape(2, 6, 4) / 50,
        x_mean=torch.randn(2, 6),
        x_std=torch.rand(2, 6) + 0.5,
        y_mean=torch.randn(2, 4),
        source_indices=torch.tensor([[0], [1]]),
        target_heads=2,
        target_head_dim=2,
        rank=3,
    )


def test_ridge_residual_zero_initialization_is_exact_ridge() -> None:
    torch.manual_seed(41)
    model = _ridge_residual()
    x = torch.randn(7, 2, 6)
    expected = (
        torch.einsum("bli,lio->blo", (x - model.x_mean) / model.x_std, model.weights)
        + model.y_mean
    )
    torch.testing.assert_close(
        model.predict(x).reshape_as(expected), expected, rtol=0, atol=0
    )
    assert not model.weights.requires_grad


def test_ridge_residual_save_load_and_layer_head_metrics(tmp_path) -> None:
    model = _ridge_residual()
    model.metadata = {"ridge_regularization": "1.0"}
    x = torch.randn(9, 2, 6)
    path = tmp_path / "residual.safetensors"
    model.save(path, {"source_model": "tiny"})
    loaded = RidgeResidualValueMapper.load(path)
    torch.testing.assert_close(loaded.predict(x), model.predict(x))
    assert loaded.metadata["source_model"] == "tiny"
    metrics = evaluate_mapper(loaded, x, loaded.predict(x))
    assert len(metrics["layers"]) == 2
    assert len(metrics["layers"][0]["heads"]) == 2
    assert metrics["aggregate"]["cosine"] == pytest.approx(1.0)


def test_ridge_residual_training_rejects_validation_alias() -> None:
    model = _ridge_residual()
    x = torch.randn(8, 2, 6)
    y = model.predict(x).detach()
    with pytest.raises(
        ValueError, match="train and validation tensors must be disjoint"
    ):
        fit_ridge_residual(
            model,
            x,
            y,
            x,
            y,
            config=TrainConfig(epochs=1, batch_size=4),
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


def test_cross_head_shapes_use_every_source_head() -> None:
    indices = torch.tensor([[0, 2], [1, 0]])
    source = torch.arange(3 * 2 * 3 * 4 * 5).reshape(3, 2, 3, 4, 5)
    x = gather_cross_head_values(source, indices)
    assert x.shape == (8, 2, 30)
    torch.testing.assert_close(
        x[1, 0], torch.cat((source[0, 0, :, 1].flatten(), source[2, 0, :, 1].flatten()))
    )
    model = CrossHeadValueMLP(2, 3, 5, 2, 4, indices, rank=7)
    assert model(x.float()).shape == (8, 2, 8)
    assert model.predict(x.float()).shape == (8, 2, 2, 4)


def test_cross_head_round_trip_preserves_indices_and_prediction(tmp_path) -> None:
    indices = torch.tensor([[2, 0], [1, 2]])
    model = CrossHeadValueMLP(2, 2, 3, 3, 2, indices, rank=5)
    x = torch.randn(12, 2, 12)
    y = torch.randn(12, 2, 3, 2)
    model.set_normalization(x, y)
    path = tmp_path / "cross.safetensors"
    model.save(path, {"selection": "prior"})
    loaded = CrossHeadValueMLP.load(path)
    torch.testing.assert_close(loaded.source_indices, indices)
    torch.testing.assert_close(loaded.predict(x), model.predict(x))
    assert loaded.metadata == {"selection": "prior"}


def test_cross_head_synthetic_heldout_cosine_above_point_nine() -> None:
    generator = torch.Generator().manual_seed(31)
    x = torch.randn(360, 2, 12, generator=generator)
    weight = torch.randn(2, 12, 6, generator=generator)
    y = (torch.einsum("nli,lio->nlo", x, weight) + 0.1).reshape(360, 2, 2, 3)
    model = CrossHeadValueMLP(2, 2, 3, 2, 3, torch.tensor([[0, 1], [2, 0]]), rank=24)
    fit_mapper(
        model,
        x[:288].clone(),
        y[:288].clone(),
        x[288:].clone(),
        y[288:].clone(),
        config=TrainConfig(
            epochs=100,
            batch_size=72,
            learning_rate=1e-2,
            weight_decay=0.0,
            patience=20,
            seed=9,
        ),
    )
    assert evaluate_mapper(model, x[288:], y[288:])["aggregate"]["cosine"] > 0.9


def test_cli_device_and_prior_mapper_selection(tmp_path, capsys) -> None:
    safetensors = pytest.importorskip("safetensors.torch")
    indices = torch.tensor([[1], [0]])
    prior = CrossHeadValueMLP(2, 2, 2, 1, 2, indices, rank=2)
    prior_path = tmp_path / "prior.safetensors"
    prior.save(prior_path)
    paths = [tmp_path / f"{name}.safetensors" for name in ("ts", "tt", "es", "et")]
    source = torch.randn(2, 1, 2, 4, 2)
    target = torch.randn(2, 1, 1, 4, 2)
    for path, value in zip(
        paths, (source, target, source + 1, target + 1), strict=True
    ):
        safetensors.save_file({"values": value}, path)
    output = tmp_path / "trained.safetensors"
    assert (
        main(
            [
                "train",
                "--train-source",
                str(paths[0]),
                "--train-target",
                str(paths[1]),
                "--eval-source",
                str(paths[2]),
                "--eval-target",
                str(paths[3]),
                "--output",
                str(output),
                "--prior-mapper",
                str(prior_path),
                "--k",
                "1",
                "--device",
                "cpu",
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--rank",
                "2",
            ]
        )
        == 0
    )
    assert output.exists()
    torch.testing.assert_close(CrossHeadValueMLP.load(output).source_indices, indices)
    assert '"evaluation"' in capsys.readouterr().out

    repeat = tmp_path / "trained-repeat.safetensors"
    assert (
        main(
            [
                "train",
                "--train-source",
                str(paths[0]),
                "--train-target",
                str(paths[1]),
                "--eval-source",
                str(paths[2]),
                "--eval-target",
                str(paths[3]),
                "--output",
                str(repeat),
                "--prior-mapper",
                str(prior_path),
                "--k",
                "1",
                "--device",
                "cpu",
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--rank",
                "2",
            ]
        )
        == 0
    )
    first_model = CrossHeadValueMLP.load(output)
    repeat_model = CrossHeadValueMLP.load(repeat)
    assert first_model.metadata == repeat_model.metadata
    for name, value in first_model.state_dict().items():
        torch.testing.assert_close(
            repeat_model.state_dict()[name], value, rtol=0, atol=0
        )

    rejected = tmp_path / "rejected.safetensors"
    with pytest.raises(ValueError, match="train and validation tensors must be disjoint"):
        main(
            [
                "train",
                "--train-source",
                str(paths[0]),
                "--train-target",
                str(paths[1]),
                "--eval-source",
                str(paths[0]),
                "--eval-target",
                str(paths[1]),
                "--output",
                str(rejected),
                "--epochs",
                "1",
            ]
        )
    assert not rejected.exists()
