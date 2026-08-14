# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false
from __future__ import annotations

import subprocess
import sys

import pytest


def _torch_usable() -> bool:
    return (
        subprocess.run(
            [sys.executable, "-c", "import torch"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


pytestmark = pytest.mark.skipif(not _torch_usable(), reason="torch unavailable")


def test_centered_ridge_exact_recovery_batched_multi_output() -> None:
    import torch
    from router.research.real_kv_transfer.ridge import fit_centered_ridge

    torch.manual_seed(0)
    x = torch.randn(2, 3, 20, 4, dtype=torch.float64)
    coef = torch.randn(2, 3, 4, 5, dtype=torch.float64)
    bias = torch.randn(2, 3, 5, dtype=torch.float64)
    y = x @ coef + bias.unsqueeze(-2)

    model = fit_centered_ridge(x, y)
    prediction = model.predict(x)

    assert torch.allclose(prediction, y, atol=1e-10, rtol=1e-10)
    assert torch.allclose(model.coef, coef, atol=1e-10, rtol=1e-10)
    assert set(model.as_state_dict()) == {"x_mean", "y_mean", "coef", "regularization"}


def test_centered_ridge_regularization_shrinks_solution() -> None:
    import torch
    from router.research.real_kv_transfer.ridge import fit_centered_ridge

    x = torch.linspace(-2, 2, 9, dtype=torch.float64).unsqueeze(-1)
    y = 3.0 * x

    unregularized = fit_centered_ridge(x, y, regularization=0.0)
    regularized = fit_centered_ridge(x, y, regularization=10.0)

    assert torch.linalg.norm(regularized.coef) < torch.linalg.norm(unregularized.coef)
    assert torch.isfinite(regularized.predict(x)).all()


def test_centered_ridge_rejects_invalid_input() -> None:
    import torch
    from router.research.real_kv_transfer.ridge import fit_centered_ridge

    x = torch.randn(5, 2)
    y = torch.randn(4, 1)
    with pytest.raises(ValueError, match="sample"):
        fit_centered_ridge(x, y)

    bad = x.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        fit_centered_ridge(bad, torch.randn(5, 1))


def test_bfloat16_inputs_are_solved_in_float32() -> None:
    import torch
    from router.research.real_kv_transfer.ridge import fit_centered_ridge

    x = torch.arange(32, dtype=torch.bfloat16).reshape(16, 2)
    y = (x.float() @ torch.tensor([[2.0], [-0.5]]) + 1.0).to(torch.bfloat16)

    model = fit_centered_ridge(x, y, regularization=0.01)

    assert model.coef.dtype == torch.float32
    assert torch.isfinite(model.coef).all()


def test_explicit_float64_solve_upcasts_low_precision_inputs() -> None:
    import torch
    from router.research.real_kv_transfer.ridge import fit_centered_ridge

    x = torch.arange(32, dtype=torch.bfloat16).reshape(16, 2)
    y = (x.float() @ torch.tensor([[2.0], [-0.5]]) + 1.0).to(torch.bfloat16)

    model = fit_centered_ridge(x, y, regularization=0.01, solve_dtype="float64")

    assert model.coef.dtype == torch.float64
    assert model.x_mean.dtype == torch.float64
    assert model.y_mean.dtype == torch.float64
    assert torch.isfinite(model.coef).all()


def test_standardized_ridge_is_invariant_to_feature_units() -> None:
    import torch
    from router.research.real_kv_transfer.ridge import fit_centered_ridge

    generator = torch.Generator().manual_seed(17)
    x = torch.randn(128, 3, generator=generator, dtype=torch.float64)
    y = x @ torch.tensor([[2.0], [-0.5], [1.25]], dtype=torch.float64)
    units = torch.tensor([1e-4, 1.0, 1e4], dtype=torch.float64)

    original = fit_centered_ridge(
        x, y, regularization=1.0, solve_dtype="float64", standardize=True
    )
    rescaled = fit_centered_ridge(
        x * units, y, regularization=1.0, solve_dtype="float64", standardize=True
    )

    assert torch.allclose(
        original.predict(x), rescaled.predict(x * units), atol=1e-10, rtol=1e-10
    )


def test_centered_ridge_rejects_unknown_solve_dtype() -> None:
    import torch
    from router.research.real_kv_transfer.ridge import fit_centered_ridge

    with pytest.raises(ValueError, match="solve_dtype"):
        fit_centered_ridge(torch.randn(5, 2), torch.randn(5, 1), solve_dtype="float128")


def test_underdetermined_dual_solve_matches_primal_ridge_equation() -> None:
    import torch
    from router.research.real_kv_transfer.ridge import fit_centered_ridge

    torch.manual_seed(19)
    x = torch.randn(5, 12, dtype=torch.float64)
    y = torch.randn(5, 3, dtype=torch.float64)
    regularization = 0.3

    model = fit_centered_ridge(x, y, regularization=regularization)
    centered_x = x - x.mean(dim=0)
    centered_y = y - y.mean(dim=0)
    expected = torch.linalg.solve(
        centered_x.T @ centered_x + regularization * torch.eye(x.shape[1], dtype=x.dtype),
        centered_x.T @ centered_y,
    )

    assert torch.allclose(model.coef, expected, atol=1e-12, rtol=1e-12)
