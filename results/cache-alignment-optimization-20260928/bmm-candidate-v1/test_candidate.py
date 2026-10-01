from __future__ import annotations

import ast
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import candidate  # noqa: E402
from router.research.real_kv_transfer.cross_family_alignment_fast import (  # noqa: E402
    SparseTokenAlignment,
    apply_alignment,
    token_overlap_plan,
)


def _manual_plan(degrees: tuple[int, ...]) -> SparseTokenAlignment:
    target_index: list[int] = []
    source_index: list[int] = []
    weight: list[float] = []
    source_tokens = max(degrees, default=0) + 2
    for row, degree in enumerate(degrees):
        target_index.extend([row] * degree)
        source_index.extend(range(degree))
        denominator = degree * (degree + 1) / 2
        weight.extend((index + 1) / denominator for index in range(degree))
    return SparseTokenAlignment(
        torch.tensor(target_index, dtype=torch.long),
        torch.tensor(source_index, dtype=torch.long),
        torch.tensor(weight, dtype=torch.float32),
        len(degrees),
        source_tokens,
    )


def _plans() -> list[tuple[str, SparseTokenAlignment, int]]:
    zero_span_and_padding = token_overlap_plan(
        [(0, 0), (0, 0), (0, 1), (1, 2), (2, 4), (4, 5)],
        [(0, 0), (0, 0), (0, 2), (2, 5)],
        text_length=5,
    )
    duplicate_span = token_overlap_plan(
        [(0, 2), (0, 2), (2, 3), (3, 5)],
        [(0, 3), (3, 5)],
        text_length=5,
    )
    return [
        ("zero-span-padding", zero_span_and_padding, 4),
        ("duplicate-span", duplicate_span, 4),
        ("degree-and-row-chunks", _manual_plan((1, 2, 3, 2, 1, 3)), 4),
        ("degree-over-bound-fallback", _manual_plan((7, 1, 7)), 3),
        ("exact-chunk-boundary", _manual_plan((4, 4, 2)), 4),
    ]


def _interval_plan(text_length: int) -> SparseTokenAlignment:
    source = [(0, 0), *[(start, min(start + 2, text_length)) for start in range(0, text_length, 2)]]
    target = [(0, 0), *[(start, min(start + 3, text_length)) for start in range(0, text_length, 3)]]
    return token_overlap_plan(source, target, text_length=text_length)


@pytest.mark.parametrize(("name", "plan", "chunk"), _plans(), ids=lambda value: value if isinstance(value, str) else None)
@pytest.mark.parametrize("prefix_shape", [(), (2,), (2, 3)])
def test_candidate_matches_dense_existing_and_float64_reference(
    name: str,
    plan: SparseTokenAlignment,
    chunk: int,
    prefix_shape: tuple[int, ...],
) -> None:
    del name
    generator = torch.Generator().manual_seed(20260928 + plan.target_tokens)
    features = torch.randn(
        (*prefix_shape, plan.source_tokens, 11), generator=generator, dtype=torch.float32
    )
    dense = torch.matmul(plan.to_dense(), features)
    existing = apply_alignment(features, plan, edge_chunk_size=chunk)
    actual = candidate.apply_alignment_bmm(features, plan, edge_chunk_size=chunk)
    reference = torch.matmul(plan.to_dense().double(), features.double())

    torch.testing.assert_close(actual, dense, rtol=1e-6, atol=3e-7)
    torch.testing.assert_close(actual, existing, rtol=1e-6, atol=3e-7)
    candidate_error = (actual.double() - reference).abs().max().item()
    existing_error = (existing.double() - reference).abs().max().item()
    assert candidate_error <= 5e-7
    assert existing_error <= 5e-7


@pytest.mark.parametrize("text_length", [15, 63, 255])
def test_variable_length_interval_plans_preserve_outputs_and_gradients(
    text_length: int,
) -> None:
    plan = _interval_plan(text_length)
    generator = torch.Generator().manual_seed(1000 + text_length)
    base = torch.randn((2, plan.source_tokens, 7), generator=generator)
    probe = torch.randn((2, plan.target_tokens, 7), generator=generator)

    dense_features = base.clone().requires_grad_(True)
    actual_features = base.clone().requires_grad_(True)
    dense = torch.matmul(plan.to_dense(), dense_features)
    actual = candidate.apply_alignment_bmm(
        actual_features, plan, edge_chunk_size=17
    )
    dense_gradient = torch.autograd.grad((dense * probe).sum(), dense_features)[0]
    actual_gradient = torch.autograd.grad((actual * probe).sum(), actual_features)[0]
    reference = torch.matmul(plan.to_dense().double(), base.double())

    torch.testing.assert_close(actual, dense, rtol=1e-6, atol=3e-7)
    torch.testing.assert_close(actual_gradient, dense_gradient, rtol=1e-6, atol=3e-7)
    assert (actual.double() - reference).abs().max().item() <= 5e-7


@pytest.mark.parametrize(("plan", "chunk"), [(_manual_plan((1, 2, 5, 3)), 4), (_manual_plan((7, 2)), 3)])
def test_gradients_match_dense_and_existing(
    plan: SparseTokenAlignment, chunk: int
) -> None:
    generator = torch.Generator().manual_seed(91 + plan.target_tokens)
    base = torch.randn((2, plan.source_tokens, 7), generator=generator)
    probe = torch.randn((2, plan.target_tokens, 7), generator=generator)

    gradients = []
    outputs = []
    for operation in (
        lambda value: torch.matmul(plan.to_dense(), value),
        lambda value: apply_alignment(value, plan, edge_chunk_size=chunk),
        lambda value: candidate.apply_alignment_bmm(value, plan, edge_chunk_size=chunk),
    ):
        features = base.clone().requires_grad_(True)
        output = operation(features)
        gradients.append(torch.autograd.grad((output * probe).sum(), features)[0])
        outputs.append(output)

    torch.testing.assert_close(outputs[2], outputs[0], rtol=1e-6, atol=3e-7)
    torch.testing.assert_close(outputs[2], outputs[1], rtol=1e-6, atol=3e-7)
    torch.testing.assert_close(gradients[2], gradients[0], rtol=1e-6, atol=3e-7)
    torch.testing.assert_close(gradients[2], gradients[1], rtol=1e-6, atol=3e-7)


def test_repeated_cpu_results_are_bitwise_deterministic() -> None:
    plan = _manual_plan((1, 2, 3, 7, 2, 7))
    features = torch.randn((2, 3, plan.source_tokens, 13), generator=torch.Generator().manual_seed(5))
    first = candidate.apply_alignment_bmm(features, plan, edge_chunk_size=4)
    for _ in range(5):
        assert torch.equal(
            first, candidate.apply_alignment_bmm(features, plan, edge_chunk_size=4)
        )


def test_each_gather_respects_edge_chunk_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _manual_plan((1, 2, 4, 7, 4, 7))
    features = torch.randn((2, plan.source_tokens, 5))
    observed: list[int] = []
    original = candidate._gather_edge_chunk

    def recording_gather(value: torch.Tensor, source_index: torch.Tensor) -> torch.Tensor:
        observed.append(source_index.numel())
        return original(value, source_index)

    monkeypatch.setattr(candidate, "_gather_edge_chunk", recording_gather)
    candidate.apply_alignment_bmm(features, plan, edge_chunk_size=4)
    assert observed
    assert max(observed) <= 4


def test_empty_target_and_validation() -> None:
    empty = SparseTokenAlignment(
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.float32),
        0,
        3,
    )
    features = torch.randn((2, 3, 5), requires_grad=True)
    result = candidate.apply_alignment_bmm(features, empty)
    assert result.shape == (2, 0, 5)
    assert result.requires_grad

    plan = _manual_plan((1, 2))
    with pytest.raises(ValueError, match="source dimension"):
        candidate.apply_alignment_bmm(torch.randn(3, 5), plan)
    for invalid in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            candidate.apply_alignment_bmm(
                torch.randn(plan.source_tokens, 5), plan, edge_chunk_size=invalid  # type: ignore[arg-type]
            )


def test_candidate_contains_no_dense_plan_construction() -> None:
    tree = ast.parse(Path(candidate.__file__).read_text())
    attributes = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    assert "to_dense" not in attributes
