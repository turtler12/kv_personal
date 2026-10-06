from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
ACCEPTED = HERE.parent / "feasibility-bit-preserving-v1/exact_zero_gate.py"
ACCEPTED_SHA256 = "6854c269bffb1f08de8633734f907903520f0f8d8e7f24c7c0a8bbb39e8a417b"


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def modules() -> tuple[Any, Any]:
    raw = ACCEPTED.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == ACCEPTED_SHA256
    return load(HERE / "exact_zero_gate.py", "recomputed_exact_zero_gate"), load(
        ACCEPTED, "accepted_exact_zero_gate"
    )


def accepted_output(
    accepted: Any,
    source: torch.Tensor,
    primary_indices: torch.Tensor,
    secondary_indices: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    return accepted.exact_zero_blend(
        source[primary_indices], source[secondary_indices], alpha, layer_dim=0
    )


def test_zero_alpha_preserves_raw_bits_and_exact_accepted_gradient() -> None:
    recomputed, accepted = modules()
    source = torch.tensor(
        [[0.0, -0.0, 2.0], [-0.0, 0.0, -7.0], [4.0, -3.0, 8.0]],
        dtype=torch.float32,
    )
    primary = torch.tensor([0, 1], dtype=torch.long)
    secondary = torch.tensor([1, 2], dtype=torch.long)
    alpha_new = torch.tensor([0.0, -0.0], requires_grad=True)
    alpha_old = alpha_new.detach().clone().requires_grad_()
    output_new = recomputed.exact_zero_blend(source, primary, secondary, alpha_new)
    output_old = accepted_output(accepted, source, primary, secondary, alpha_old)
    assert torch.equal(output_new.view(torch.int32), output_old.view(torch.int32))
    assert torch.equal(output_new.view(torch.int32), source[primary].view(torch.int32))
    weights = torch.tensor([[1.0, 2.0, -3.0], [4.0, -5.0, 6.0]])
    (output_new * weights).sum().backward()
    (output_old * weights).sum().backward()
    assert alpha_new.grad is not None and alpha_old.grad is not None
    assert torch.equal(alpha_new.grad.view(torch.int32), alpha_old.grad.view(torch.int32))
    assert torch.count_nonzero(alpha_new.grad).item() == 2


def test_nonzero_forward_alpha_and_downstream_normal_gradients_are_exact() -> None:
    recomputed, accepted = modules()
    source = torch.tensor(
        [[0.3, -0.4], [1.1, 0.2], [-0.5, 2.0], [0.7, 1.2]],
        dtype=torch.float64,
    )
    primary = torch.tensor([0, 2, 1], dtype=torch.long)
    secondary = torch.tensor([1, 3, 2], dtype=torch.long)
    alpha_new = torch.tensor([0.2, -0.3, 0.0], dtype=torch.float64, requires_grad=True)
    alpha_old = alpha_new.detach().clone().requires_grad_()
    weight_new = torch.nn.Parameter(torch.tensor([[0.5], [-1.25]], dtype=torch.float64))
    weight_old = torch.nn.Parameter(weight_new.detach().clone())
    output_new = recomputed.exact_zero_blend(source, primary, secondary, alpha_new)
    output_old = accepted_output(accepted, source, primary, secondary, alpha_old)
    assert torch.equal(output_new.view(torch.int64), output_old.view(torch.int64))
    (output_new @ weight_new).sum().backward()
    (output_old @ weight_old).sum().backward()
    assert alpha_new.grad is not None and alpha_old.grad is not None
    assert torch.equal(alpha_new.grad.view(torch.int64), alpha_old.grad.view(torch.int64))
    assert weight_new.grad is not None and weight_old.grad is not None
    assert torch.equal(weight_new.grad.view(torch.int64), weight_old.grad.view(torch.int64))
    assert source.grad is None


def test_alpha_gradient_matches_finite_difference_and_gradcheck() -> None:
    recomputed, _ = modules()
    source = torch.tensor(
        [[0.3, -0.4], [1.1, 0.2], [-0.5, 2.0]], dtype=torch.float64
    )
    primary = torch.tensor([0, 1], dtype=torch.long)
    secondary = torch.tensor([1, 2], dtype=torch.long)
    alpha = torch.tensor([0.2, -0.3], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda gate: recomputed.exact_zero_blend(
            source, primary, secondary, gate
        ),
        (alpha,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_saved_tensors_retain_source_reference_but_no_full_delta() -> None:
    recomputed, accepted = modules()
    source = torch.arange(4 * 3 * 5, dtype=torch.float32).reshape(4, 3, 5)
    primary = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long)
    secondary = torch.tensor([1, 2, 3, 0, 2, 3], dtype=torch.long)
    alpha_new = torch.zeros(6, requires_grad=True)
    output_new = recomputed.exact_zero_blend(
        source, primary, secondary, alpha_new
    )
    new_tensors = list(output_new.grad_fn.saved_tensors)
    new_saved = [
        (tuple(value.shape), value.numel() * value.element_size(), value.data_ptr())
        for value in new_tensors
    ]
    alpha_old = torch.zeros(6, requires_grad=True)
    output_old = accepted_output(accepted, source, primary, secondary, alpha_old)
    assert output_old.grad_fn is not None
    old_grad_fn: Any = output_old.grad_fn
    old_saved = [
        (tuple(value.shape), value.numel() * value.element_size(), value.data_ptr())
        for value in old_grad_fn.saved_tensors
    ]

    full_gate_shape = (6, 3, 5)
    assert [shape for shape, _, _ in new_saved] == [tuple(source.shape), (6,), (6,)]
    assert new_saved[0][2] == source.data_ptr()
    assert all(shape != full_gate_shape for shape, _, _ in new_saved)
    assert any(shape == full_gate_shape for shape, _, _ in old_saved)
    newly_allocated_saved_bytes = sum(
        size for _, size, pointer in new_saved if pointer != source.data_ptr()
    )
    assert newly_allocated_saved_bytes == 2 * primary.numel() * primary.element_size()
    output_new.sum().backward()
    output_old.sum().backward()


@pytest.mark.parametrize(
    ("source", "primary", "secondary", "alpha", "layer_dim"),
    [
        (
            torch.zeros(2, 3, requires_grad=True),
            torch.tensor([0]),
            torch.tensor([1]),
            torch.zeros(1),
            0,
        ),
        (torch.zeros(2, 3), torch.tensor([0.0]), torch.tensor([1]), torch.zeros(1), 0),
        (torch.zeros(2, 3), torch.tensor([0]), torch.tensor([2]), torch.zeros(1), 0),
        (torch.zeros(2, 3), torch.tensor([0]), torch.tensor([1, 0]), torch.zeros(1), 0),
        (torch.zeros(2, 3), torch.tensor([0]), torch.tensor([1]), torch.zeros(2), 0),
        (
            torch.zeros(2, 3),
            torch.tensor([0]),
            torch.tensor([1]),
            torch.tensor([float("nan")]),
            0,
        ),
        (torch.zeros(2, 3), torch.tensor([0]), torch.tensor([1]), torch.zeros(1), 2),
    ],
)
def test_malformed_contract_rejects(
    source: torch.Tensor,
    primary: torch.Tensor,
    secondary: torch.Tensor,
    alpha: torch.Tensor,
    layer_dim: int,
) -> None:
    recomputed, _ = modules()
    with pytest.raises(recomputed.ExactZeroGateError):
        recomputed.exact_zero_blend(
            source, primary, secondary, alpha, layer_dim=layer_dim
        )
