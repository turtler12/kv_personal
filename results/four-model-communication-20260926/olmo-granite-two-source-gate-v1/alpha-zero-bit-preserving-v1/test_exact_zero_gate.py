from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent


def load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "exact_zero_gate", HERE / "exact_zero_gate.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_zero_alpha_preserves_positive_and_negative_zero_bits() -> None:
    module = load()
    primary = torch.tensor([0.0, -0.0, 2.0, -3.0], dtype=torch.float32)
    secondary = torch.tensor([-0.0, 0.0, -7.0, 8.0], dtype=torch.float32)
    alpha = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    output = module.exact_zero_blend(primary, secondary, alpha)
    assert torch.equal(output.view(torch.int32), primary.view(torch.int32))
    output.sum().backward()
    assert alpha.grad is not None
    assert alpha.grad.item() == pytest.approx(float((secondary - primary).sum()))
    assert alpha.grad.item() != 0.0
    epsilon = 1e-4
    numerical = (
        module.exact_zero_blend(primary, secondary, torch.tensor(epsilon)).sum()
        - module.exact_zero_blend(primary, secondary, torch.tensor(-epsilon)).sum()
    ) / (2 * epsilon)
    assert alpha.grad.item() == pytest.approx(numerical.item(), rel=1e-3, abs=1e-3)


def test_per_layer_mixed_zero_nonzero_and_negative_alpha() -> None:
    module = load()
    primary = torch.tensor([[0.0, -0.0], [2.0, 4.0], [1.0, -1.0]], requires_grad=True)
    secondary = torch.tensor([[-0.0, 0.0], [6.0, 8.0], [5.0, 3.0]], requires_grad=True)
    alpha = torch.tensor([0.0, 0.25, -0.5], requires_grad=True)
    output = module.exact_zero_blend(primary, secondary, alpha, layer_dim=0)
    assert torch.equal(output[0].view(torch.int32), primary[0].view(torch.int32))
    assert torch.equal(output[1], primary[1] + 0.25 * (secondary[1] - primary[1]))
    assert torch.equal(output[2], primary[2] - 0.5 * (secondary[2] - primary[2]))
    weights = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    (output * weights).sum().backward()
    assert primary.grad is not None
    assert secondary.grad is not None
    assert alpha.grad is not None
    assert torch.equal(primary.grad, weights * (1 - alpha[:, None]))
    assert torch.equal(secondary.grad, weights * alpha[:, None])
    assert torch.equal(
        alpha.grad, (weights * (secondary.detach() - primary.detach())).sum(1)
    )


def test_analytical_gradient_matches_finite_difference_and_gradcheck() -> None:
    module = load()
    primary = torch.tensor(
        [[0.3, -0.4], [0.7, 1.2]], dtype=torch.float64, requires_grad=True
    )
    secondary = torch.tensor(
        [[1.1, 0.2], [-0.5, 2.0]], dtype=torch.float64, requires_grad=True
    )
    alpha = torch.tensor([0.2, -0.3], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda left, right, gate: module.exact_zero_blend(left, right, gate),
        (primary, secondary, alpha),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    direction = torch.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=torch.float64)
    loss = (module.exact_zero_blend(primary, secondary, alpha) * direction).sum()
    alpha_gradient = torch.autograd.grad(loss, alpha)[0]
    epsilon = 1e-6
    for index in range(2):
        plus, minus = alpha.detach().clone(), alpha.detach().clone()
        plus[index] += epsilon
        minus[index] -= epsilon
        numerical = (
            (
                module.exact_zero_blend(primary.detach(), secondary.detach(), plus)
                * direction
            ).sum()
            - (
                module.exact_zero_blend(primary.detach(), secondary.detach(), minus)
                * direction
            ).sum()
        ) / (2 * epsilon)
        assert alpha_gradient[index].item() == pytest.approx(
            numerical.item(), rel=1e-7, abs=1e-7
        )


def test_frozen_source_and_recipient_remain_without_gradients() -> None:
    module = load()
    source = torch.tensor([[1.0, 2.0]], requires_grad=False)
    recipient = torch.nn.Parameter(torch.tensor(3.0), requires_grad=False)
    adapter = torch.nn.Parameter(torch.tensor([[2.0], [4.0]]))
    alpha = torch.nn.Parameter(torch.tensor(0.0))
    primary = source @ adapter
    secondary = primary + source.sum(dim=1, keepdim=True)
    output = module.exact_zero_blend(primary, secondary, alpha)
    (output * recipient.detach()).sum().backward()
    assert source.grad is None
    assert recipient.grad is None
    assert adapter.grad is not None and torch.isfinite(adapter.grad).all()
    assert (
        alpha.grad is not None
        and torch.isfinite(alpha.grad).all()
        and alpha.grad.item() > 0
    )


def test_backward_skips_frozen_primary_and_secondary_gradient_work() -> None:
    module = load()
    primary = torch.tensor([[1.0, -2.0]], requires_grad=False)
    secondary = torch.tensor([[4.0, 6.0]], requires_grad=False)
    alpha = torch.tensor(0.0, requires_grad=True)
    output = module.exact_zero_blend(primary, secondary, alpha)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as trace:
        output.sum().backward()
    operations = [event.key for event in trace.key_averages()]
    assert primary.grad is None
    assert secondary.grad is None
    assert alpha.grad is not None
    assert alpha.grad.item() == pytest.approx(11.0)
    assert "aten::rsub" not in operations
    assert operations.count("aten::mul") == 1


@pytest.mark.parametrize(
    ("primary", "secondary", "alpha", "layer_dim"),
    [
        (torch.zeros(2, 3), torch.zeros(2, 4), torch.tensor(0.0), 0),
        (
            torch.zeros(2, 3),
            torch.zeros(2, 3, dtype=torch.float64),
            torch.tensor(0.0),
            0,
        ),
        (torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(3), 0),
        (torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(2), 2),
        (torch.zeros(2, 3), torch.zeros(2, 3), torch.tensor(float("nan")), 0),
    ],
)
def test_malformed_contract_rejects(
    primary: torch.Tensor,
    secondary: torch.Tensor,
    alpha: torch.Tensor,
    layer_dim: int,
) -> None:
    module = load()
    with pytest.raises(module.ExactZeroGateError):
        module.exact_zero_blend(primary, secondary, alpha, layer_dim=layer_dim)
