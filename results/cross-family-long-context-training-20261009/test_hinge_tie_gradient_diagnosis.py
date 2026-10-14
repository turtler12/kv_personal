from __future__ import annotations

import ast
import hashlib
import importlib.util
from pathlib import Path
import sys

import pytest
import torch


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
HISTORICAL = REPO_ROOT / "results/cross-family-scale72-20261003"
RESEARCH = REPO_ROOT / "research"
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(HERE))

import long_context_runtime_v2 as runtime  # noqa: E402


def _load_historical(name: str):
    path = HISTORICAL / f"{name}.py"
    sys.path.insert(0, str(HISTORICAL))
    try:
        spec = importlib.util.spec_from_file_location(f"_tie_diagnosis_{name}", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


historical_objective = _load_historical("hardest_record_color_objective_v1")


def _scalar_reference_hinge(
    logits: torch.Tensor,
    gold: int,
    negatives: tuple[int, ...],
    margin: float,
) -> torch.Tensor:
    """The scalar-max expression in canonical_qualification_runner.reference_update."""

    return torch.relu(margin - (logits[gold] - logits[list(negatives)].max()))


def _gradient(which: str) -> tuple[torch.Tensor, torch.Tensor]:
    logits = torch.tensor([0.0, 2.0, -1.0, 2.0, -2.0, 1.0, 0.0], requires_grad=True)
    gold, negatives, margin = 6, (1, 3, 5), 1.0
    if which == "historical":
        hinge, _ = historical_objective.hardest_color_hinge(logits, gold, negatives, margin)
    elif which == "runtime":
        hinge = runtime.hardest_color_hinge(logits, gold, negatives, margin)
    elif which == "scalar-reference":
        hinge = _scalar_reference_hinge(logits, gold, negatives, margin)
    else:
        raise AssertionError(which)
    hinge.backward()
    return hinge.detach(), logits.grad.detach().clone()


def test_tied_negative_forward_is_equal_but_scalar_max_splits_the_gradient() -> None:
    historical_hinge, historical_grad = _gradient("historical")
    runtime_hinge, runtime_grad = _gradient("runtime")
    scalar_hinge, scalar_grad = _gradient("scalar-reference")

    assert historical_hinge.item() == runtime_hinge.item() == scalar_hinge.item() == 3.0
    torch.testing.assert_close(runtime_grad, historical_grad, rtol=0, atol=0)
    assert historical_grad.tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    assert scalar_grad.tolist() == [0.0, 0.5, 0.0, 0.5, 0.0, 0.0, -1.0]


def test_one_adamw_step_diverges_despite_identical_forward_hinge() -> None:
    initial = torch.tensor([0.0, 2.0, -1.0, 2.0, -2.0, 1.0, 0.0])
    results = {}
    for name in ("historical", "scalar-reference"):
        parameter = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.AdamW(
            [parameter], lr=3.75e-6, eps=1e-6, weight_decay=0.001, foreach=False
        )
        if name == "historical":
            loss, _ = historical_objective.hardest_color_hinge(parameter, 6, (1, 3, 5), 1.0)
        else:
            loss = _scalar_reference_hinge(parameter, 6, (1, 3, 5), 1.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        results[name] = (float(loss.detach()), parameter.detach().clone())

    assert results["historical"][0] == results["scalar-reference"][0] == 3.0
    historical_after = results["historical"][1]
    scalar_after = results["scalar-reference"][1]
    assert historical_after[1] < historical_after[3]
    assert scalar_after[1].item() == scalar_after[3].item()
    assert not torch.equal(historical_after, scalar_after)


def test_historical_candidates_require_sorted_tie_break_order() -> None:
    logits = torch.zeros(8)
    with pytest.raises(ValueError, match="candidates or margin"):
        historical_objective.hardest_color_hinge(logits, 7, (3, 1, 5), 1.0)

    source = (HISTORICAL / "hardest_record_color_objective_v1.py").read_text()
    assert "negative_tokens = tuple(sorted(" in source
    assert ".max(dim=-1).values" in source


def test_actual_parent_trainer_resolves_and_calls_the_bound_historical_objective() -> None:
    trainer = _load_historical("train_hardest_record_color_v1")
    resolved = trainer.objective_module()
    assert Path(resolved.__file__).resolve() == (
        HISTORICAL / "hardest_record_color_objective_v1.py"
    ).resolve()

    expanded = (HISTORICAL / "train_expanded_facts_v1.py").read_text()
    assert "objective = legacy.objective_module()" in expanded
    assert "metrics = objective.train_update(" in expanded
    preparer = (HISTORICAL / "prepare_expanded_facts_v1.py").read_text()
    assert 'f"{LEGACY_SOURCE}/train_hardest_record_color_v1.py"' in preparer


def test_current_qualification_reference_uses_argumentless_scalar_max() -> None:
    path = HERE / "canonical_qualification_runner.py"
    tree = ast.parse(path.read_text())
    reference = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "reference_update"
    )
    scalar_maxes = [
        node for node in ast.walk(reference)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "max"
        and not node.args
        and not node.keywords
    ]
    assert len(scalar_maxes) == 1


def test_historical_source_hashes_are_the_diagnosed_inputs() -> None:
    expected = {
        "hardest_record_color_objective_v1.py":
            "7cf537fddec68c75c2d48d9552636bbf7f5e886864a634de60abf9a4ec1f0def",
        "train_hardest_record_color_v1.py":
            "97e577a13588abad28771913c56467cf5e462b779a9961ec1e315d20d99aa1d0",
        "train_expanded_facts_v1.py":
            "68e960ad8b5b2772d8b161fc5d2373c7846142f22bf4f352ea1145a3fd70de35",
    }
    actual = {
        name: hashlib.sha256((HISTORICAL / name).read_bytes()).hexdigest()
        for name in expected
    }
    assert actual == expected
