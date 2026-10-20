from __future__ import annotations

import pytest
import torch

from kvt.qwen35_component_replay import (
    apply_affine_component_map,
    apply_component_affine,
    fit_affine_component_map,
    fit_target_layer_maps,
    gated_delta_net_recurrence,
    relative_frobenius_loss,
    replay_gated_delta_rule,
    replay_target_layer,
)


def test_component_affine_maps_vector_and_gate_heads() -> None:
    first = torch.tensor([[[[1.0, 10.0], [2.0, 20.0]]]])
    second = torch.tensor([[[[3.0, 30.0], [4.0, 40.0]]]])
    weight = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )
    actual = apply_component_affine([first, second], weight)
    expected = torch.tensor([[[[5.0, 50.0], [6.0, 60.0], [7.0, 70.0]]]])
    torch.testing.assert_close(actual, expected)

    gates = apply_component_affine(
        [first[..., 0], second[..., 0]],
        weight,
        x_mean=torch.zeros(1, 4),
        y_mean=torch.ones(1, 3),
    )
    torch.testing.assert_close(gates, expected[..., 0] + 1)


def test_component_affine_rejects_bad_geometry() -> None:
    source = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError, match="weight"):
        apply_component_affine([source], torch.zeros(2, 4))
    with pytest.raises(ValueError, match="source (shapes differ|tensors must share)"):
        apply_component_affine([source, torch.zeros(1, 3, 3)], torch.zeros(6, 4))


def test_replay_matches_manual_one_step_without_normalization() -> None:
    query = torch.tensor([[[[2.0, 3.0]]]])
    key = torch.tensor([[[[4.0, 5.0]]]])
    value = torch.tensor([[[[6.0, 7.0]]]])
    g = torch.zeros(1, 1, 1)
    beta = torch.full((1, 1, 1), 0.5)

    output, state = replay_gated_delta_rule(
        query, key, value, g, beta, normalize_qk=False
    )
    expected_state = key[:, 0].unsqueeze(-1) * (0.5 * value[:, 0]).unsqueeze(-2)
    expected_output = (expected_state * (query[:, 0] / (2**0.5)).unsqueeze(-1)).sum(
        dim=-2
    )
    torch.testing.assert_close(state, expected_state)
    torch.testing.assert_close(output[:, 0], expected_output)


def test_chunked_replay_preserves_state_and_outputs() -> None:
    generator = torch.Generator().manual_seed(7)
    query = torch.randn(2, 5, 3, 4, generator=generator)
    key = torch.randn(2, 5, 3, 4, generator=generator)
    value = torch.randn(2, 5, 3, 6, generator=generator)
    g = -torch.rand(2, 5, 3, generator=generator)
    beta = torch.rand(2, 5, 3, generator=generator)

    full_output, full_state = replay_gated_delta_rule(query, key, value, g, beta)
    first_output, first_state = replay_gated_delta_rule(
        query[:, :2], key[:, :2], value[:, :2], g[:, :2], beta[:, :2]
    )
    second_output, second_state = replay_gated_delta_rule(
        query[:, 2:],
        key[:, 2:],
        value[:, 2:],
        g[:, 2:],
        beta[:, 2:],
        initial_state=first_state,
    )

    torch.testing.assert_close(torch.cat([first_output, second_output], dim=1), full_output)
    torch.testing.assert_close(second_state, full_state)


def test_relative_frobenius_loss_is_scale_normalized() -> None:
    target = torch.tensor([1.0, 2.0])
    prediction = torch.tensor([2.0, 4.0])
    assert relative_frobenius_loss(prediction, target).item() == pytest.approx(1.0)
    assert relative_frobenius_loss(10 * prediction, 10 * target).item() == pytest.approx(1.0)


def test_gated_delta_net_recurrence_matches_manual_two_step_update() -> None:
    k = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]])  # [batch=1, seq=2, heads=1, key_dim=2]
    v = torch.tensor([[[[2.0, 3.0]], [[4.0, 5.0]]]])
    beta = torch.tensor([[[0.5], [1.0]]])
    g = torch.log(torch.tensor([[[1.0], [0.5]]]))  # exp(g) = 1.0, then 0.5

    final = gated_delta_net_recurrence(k, v, beta, g)

    state0 = torch.zeros(1, 1, 2, 2)
    state0 = 1.0 * state0
    pred0 = torch.einsum("bhk,bhkv->bhv", k[:, 0], state0)
    state0 = state0 + 0.5 * torch.einsum("bhk,bhv->bhkv", k[:, 0], v[:, 0] - pred0)
    state1 = 0.5 * state0
    pred1 = torch.einsum("bhk,bhkv->bhv", k[:, 1], state1)
    state1 = state1 + 1.0 * torch.einsum("bhk,bhv->bhkv", k[:, 1], v[:, 1] - pred1)

    torch.testing.assert_close(final, state1)


def test_gated_delta_net_recurrence_rejects_bad_shapes() -> None:
    k = torch.zeros(1, 3, 2, 4)
    v = torch.zeros(1, 3, 2, 5)
    beta = torch.zeros(1, 3, 2)
    g = torch.zeros(1, 3, 2)
    with pytest.raises(ValueError, match="key_dim"):
        gated_delta_net_recurrence(k.reshape(1, 3, 2, 4, 1), v, beta, g)
    with pytest.raises(ValueError, match="beta/g"):
        gated_delta_net_recurrence(k, v, torch.zeros(1, 3, 3), g)


def test_gated_delta_net_recurrence_resumes_from_initial_state() -> None:
    generator = torch.Generator().manual_seed(11)
    k = torch.randn(2, 6, 3, 4, generator=generator)
    v = torch.randn(2, 6, 3, 5, generator=generator)
    beta = torch.rand(2, 6, 3, generator=generator)
    g = -torch.rand(2, 6, 3, generator=generator)

    full = gated_delta_net_recurrence(k, v, beta, g)
    first = gated_delta_net_recurrence(k[:, :2], v[:, :2], beta[:, :2], g[:, :2])
    second = gated_delta_net_recurrence(
        k[:, 2:], v[:, 2:], beta[:, 2:], g[:, 2:], initial_state=first
    )

    torch.testing.assert_close(second, full)


def test_gated_delta_net_recurrence_trace_last_entry_matches_final_state() -> None:
    generator = torch.Generator().manual_seed(3)
    k = torch.randn(1, 4, 2, 3, generator=generator)
    v = torch.randn(1, 4, 2, 2, generator=generator)
    beta = torch.rand(1, 4, 2, generator=generator)
    g = -torch.rand(1, 4, 2, generator=generator)

    final, trace = gated_delta_net_recurrence(k, v, beta, g, return_trace=True)

    assert trace.shape == (1, 4, 2, 3, 2)
    torch.testing.assert_close(trace[:, -1], final)


def test_fit_affine_component_map_recovers_exact_linear_relationship() -> None:
    generator = torch.Generator().manual_seed(5)
    batch, seq, source_heads, target_heads = 2, 9, 3, 2
    first = torch.randn(batch, seq, source_heads, generator=generator)
    second = torch.randn(batch, seq, source_heads, generator=generator)
    true_weight = torch.randn(2 * source_heads, target_heads, generator=generator)
    true_bias = torch.tensor([0.25, -0.75])
    stacked = torch.cat([first, second], dim=-1)
    target = stacked @ true_weight + true_bias

    fitted = fit_affine_component_map([first, second], target, alpha=1e-8)
    assert fitted["train_nrmse"] < 1e-4
    predicted = apply_affine_component_map([first, second], fitted["weight"], fitted["bias"])
    torch.testing.assert_close(predicted, target, atol=1e-3, rtol=1e-3)


def test_fit_affine_component_map_handles_vector_trailing_dimension() -> None:
    generator = torch.Generator().manual_seed(9)
    batch, seq, source_heads, target_heads, dim = 2, 7, 2, 3, 4
    source = torch.randn(batch, seq, source_heads, dim, generator=generator)
    weight = torch.randn(source_heads, target_heads, generator=generator)
    bias = torch.randn(target_heads, generator=generator)
    target = torch.einsum("bthd,ho->btod", source, weight) + bias.reshape(1, 1, target_heads, 1)

    fitted = fit_affine_component_map([source], target, alpha=1e-8)
    predicted = apply_affine_component_map([source], fitted["weight"], fitted["bias"])
    torch.testing.assert_close(predicted, target, atol=1e-3, rtol=1e-3)


def test_fit_affine_component_map_rejects_mismatched_band_shapes() -> None:
    first = torch.zeros(1, 4, 2)
    second = torch.zeros(1, 4, 3)
    target = torch.zeros(1, 4, 2)
    with pytest.raises(ValueError, match="source tensors must share"):
        fit_affine_component_map([first, second], target)


def test_apply_affine_component_map_rejects_bad_weight_shape() -> None:
    source = torch.zeros(1, 3, 2)
    with pytest.raises(ValueError, match="weight is"):
        apply_affine_component_map([source], torch.zeros(5, 4), torch.zeros(4))


def test_fit_and_replay_target_layer_round_trip_on_synthetic_prefix() -> None:
    """End-to-end synthetic integration: fit k/v/beta/g maps, then replay the
    native recurrence and recover (close to) the ground-truth target state."""

    generator = torch.Generator().manual_seed(42)
    batch, seq, source_heads, target_heads, key_dim, value_dim = 1, 12, 2, 2, 3, 3
    band = 2  # two source DeltaNet layers feeding one target layer

    def banded(trailing: int | None) -> list[torch.Tensor]:
        shape = (batch, seq, source_heads) if trailing is None else (batch, seq, source_heads, trailing)
        return [torch.randn(*shape, generator=generator) for _ in range(band)]

    source_components = {
        "k": banded(key_dim),
        "v": banded(value_dim),
        "beta": banded(None),
        "g": banded(None),
    }

    # Ground-truth affine maps used to synthesize the "native target" tensors.
    # The targets must stay exactly affine in the sources so an affine fit can
    # recover them; small scales and a negative bias on `g` only keep the
    # resulting recurrence (exp(g), etc.) numerically well-behaved.
    true_weights = {
        "k": 0.3 * torch.randn(band * source_heads, target_heads, generator=generator),
        "v": 0.3 * torch.randn(band * source_heads, target_heads, generator=generator),
        "beta": 0.1 * torch.randn(band * source_heads, target_heads, generator=generator),
        "g": 0.1 * torch.randn(band * source_heads, target_heads, generator=generator),
    }
    true_biases = {
        "k": torch.zeros(target_heads),
        "v": torch.zeros(target_heads),
        "beta": torch.full((target_heads,), 0.5),
        "g": torch.full((target_heads,), -0.5),
    }

    target_components = {
        name: apply_affine_component_map(source_components[name], true_weights[name], true_biases[name])
        for name in ("k", "v", "beta", "g")
    }

    fitted = fit_target_layer_maps(source_components, target_components, alpha=1e-8)
    for variable in ("k", "v", "beta", "g"):
        assert fitted[variable]["train_nrmse"] < 1e-3

    replayed_state = replay_target_layer(source_components, fitted)
    ground_truth_state = gated_delta_net_recurrence(
        target_components["k"], target_components["v"], target_components["beta"], target_components["g"]
    )

    assert replayed_state.shape == (batch, target_heads, key_dim, value_dim)
    torch.testing.assert_close(replayed_state, ground_truth_state, atol=1e-2, rtol=1e-2)


def test_fit_target_layer_maps_requires_all_component_variables() -> None:
    partial = {"k": [torch.zeros(1, 2, 1)], "v": [torch.zeros(1, 2, 1)]}
    with pytest.raises(KeyError, match="missing component variable"):
        fit_target_layer_maps(partial, partial)
