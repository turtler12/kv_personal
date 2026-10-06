from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from router.research.real_kv_transfer.cross_family_prefill import CacheTranslator


def _capture(rows: int = 256) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(7)
    latent = torch.randn(rows, 1, generator=generator)
    noise = 1e-3 * torch.randn(rows, 1, generator=generator)
    layer0 = torch.cat((latent, latent + noise), dim=1)
    layer1 = torch.cat((2.0 * latent - noise, -latent + noise), dim=1)
    source = torch.stack((layer0, layer1)).to(torch.bfloat16)
    features = torch.cat((layer0, layer0), dim=1)
    target = torch.stack(
        (
            torch.cat(
                (
                    0.7 * features[:, :1] - 0.2 * features[:, 2:3],
                    -0.4 * features[:, 1:2] + 0.5 * features[:, 3:4],
                ),
                dim=1,
            ),
        )
    ).to(torch.bfloat16)
    return {"source": source, "target": target}


def _normalized_design(
    translator: CacheTranslator, captures: list[dict[str, Any]], layer: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    source_index = int(translator.selected[layer])
    x = torch.cat(
        [
            torch.cat(
                (capture["source"][source_index], capture["source"][0]), dim=-1
            )
            for capture in captures
        ]
    ).float()
    y = torch.cat([capture["target"][layer] for capture in captures]).float()
    x = (x - x.mean(0, keepdim=True)) / x.std(0, keepdim=True).clamp_min(0.01)
    y = (y - y.mean(0, keepdim=True)) / y.std(0, keepdim=True).clamp_min(0.01)
    return x, y


def _fp64_reference(
    translator: CacheTranslator,
    captures: list[dict[str, Any]],
    regularization: float,
) -> torch.Tensor:
    x, y = _normalized_design(translator, captures)
    rows = x.shape[0]
    gram = x.double().T @ x.double() / rows
    gram.diagonal().add_(regularization)
    rhs = x.double().T @ y.double() / rows
    return torch.linalg.solve(gram, rhs).float()


def test_fp64_accumulation_matches_explicit_reference_on_correlated_bf16() -> None:
    captures = [_capture()]
    translator = CacheTranslator(2, 2, 1, 2, rank=2)

    diagnostics = translator.fit(
        captures, 0.01, torch.device("cpu"), accumulation="fp64", chunk_rows=31
    )

    expected = _fp64_reference(translator, captures, 0.01)
    torch.testing.assert_close(translator.weight[0], expected, rtol=1e-5, atol=1e-6)
    assert diagnostics is not None and len(diagnostics) == 1
    assert diagnostics[0]["relative_residual"] < 1e-8
    assert diagnostics[0]["finite_weight"] is True


def test_fp64_solution_respects_per_output_ridge_bound() -> None:
    captures = [_capture()]
    translator = CacheTranslator(2, 2, 1, 2, rank=2)
    regularization = 0.01

    diagnostics = translator.fit(
        captures, regularization, "cpu", accumulation="fp64", chunk_rows=64
    )

    _, normalized_y = _normalized_design(translator, captures)
    bounds = torch.linalg.vector_norm(normalized_y.double(), dim=0) / (
        2.0 * math.sqrt(regularization * normalized_y.shape[0])
    )
    norms = torch.linalg.vector_norm(translator.weight[0].double(), dim=0)
    assert torch.all(norms <= bounds + 1e-5 * bounds.clamp_min(1.0))
    assert diagnostics is not None
    assert diagnostics[0]["bound_satisfied"] is True


def test_fp64_fit_is_stable_when_captures_are_duplicated() -> None:
    capture = _capture(rows=1024)
    single = CacheTranslator(2, 2, 1, 2, rank=2)
    duplicated = CacheTranslator(2, 2, 1, 2, rank=2)

    single.fit([capture], 0.01, "cpu", accumulation="fp64", chunk_rows=113)
    duplicated.fit(
        [capture, capture], 0.01, "cpu", accumulation="fp64", chunk_rows=113
    )

    # torch.std uses the legacy unbiased estimator, so exact duplication changes
    # normalization by O(1/n); the stable solver should differ by only that term.
    torch.testing.assert_close(single.weight, duplicated.weight, rtol=2e-3, atol=2e-4)


def test_default_fp32_fit_preserves_legacy_equation_and_return_value() -> None:
    captures = [_capture(rows=64)]
    translator = CacheTranslator(2, 2, 1, 2, rank=2)
    x, y = _normalized_design(translator, captures)
    gram = x.T @ x
    gram.diagonal().add_(0.01 * x.shape[0])
    rhs = x.T @ y
    expected = torch.linalg.solve(gram.double(), rhs.double()).float()

    result = translator.fit(captures, 0.01, "cpu")

    assert result is None
    assert torch.equal(translator.weight[0], expected)


@pytest.mark.parametrize("regularization", [-0.01, float("nan"), float("inf")])
def test_fit_rejects_invalid_regularization(regularization: float) -> None:
    translator = CacheTranslator(2, 2, 1, 2, rank=2)
    with pytest.raises(ValueError, match="regularization"):
        translator.fit([_capture(rows=16)], regularization, "cpu")


def test_fp64_fit_rejects_invalid_mode_chunk_and_zero_regularization() -> None:
    translator = CacheTranslator(2, 2, 1, 2, rank=2)
    capture = _capture(rows=16)
    with pytest.raises(ValueError, match="accumulation"):
        translator.fit([capture], 0.01, "cpu", accumulation="float128")
    with pytest.raises(ValueError, match="chunk_rows"):
        translator.fit([capture], 0.01, "cpu", accumulation="fp64", chunk_rows=0)
    with pytest.raises(ValueError, match="positive regularization"):
        translator.fit([capture], 0.0, "cpu", accumulation="fp64")


def test_fp64_fit_rejects_nonfinite_normalized_inputs() -> None:
    capture = _capture(rows=16)
    capture["source"][0, 0, 0] = float("nan")
    translator = CacheTranslator(2, 2, 1, 2, rank=2)

    with pytest.raises(FloatingPointError, match="nonfinite"):
        translator.fit([capture], 0.01, "cpu", accumulation="fp64")
