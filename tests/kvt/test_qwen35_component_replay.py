from __future__ import annotations

import pytest
import torch

from kvt.qwen35_component_replay import (
    apply_component_affine,
    relative_frobenius_loss,
    replay_gated_delta_rule,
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
