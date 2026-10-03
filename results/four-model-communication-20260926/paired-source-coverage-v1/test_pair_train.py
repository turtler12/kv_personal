"""CPU tests for the matched paired-source objective core."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("paired_source_train_test", HERE / "pair_train.py")
assert SPEC and SPEC.loader
TRAIN = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = TRAIN
SPEC.loader.exec_module(TRAIN)


class TinyAdapter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.25, dtype=torch.float32))


def _pairs() -> list[Any]:
    result = []
    categories = ("comparison", "lookup", "prose", "relation")
    for category, count in zip(categories, (7, 4, 7, 11), strict=True):
        for index in range(count):
            original = TRAIN.PairVariant(
                "original",
                torch.tensor([[[1.0], [0.5]]], dtype=torch.float32),
                {"variant": "original"},
                2,
                (10, 11),
                (20,),
                (1, 2),
                2,
            )
            counterfactual = TRAIN.PairVariant(
                "counterfactual",
                torch.tensor([[[-1.0], [-0.5]]], dtype=torch.float32),
                {"variant": "counterfactual"},
                2,
                (12, 13),
                (20,),
                (0, 2),
                2,
            )
            result.append(TRAIN.PairedCase(
                f"{category}-{index}", category, "same question", original, counterfactual,
            ))
    return result



def _schedule(pairs: list[Any], arm: str) -> list[str]:
    broad = [pair.case_id for pair in pairs] * 4
    if arm == "broad":
        return broad
    subset = {name: [pair.case_id for pair in pairs if pair.category == name][:4]
              for name in ("comparison", "lookup", "prose", "relation")}
    counters = {name: 0 for name in subset}
    result = []
    indexed = {pair.case_id: pair for pair in pairs}
    for case_id in broad:
        category = indexed[case_id].category
        values = subset[category]
        result.append(values[counters[category] % 4])
        counters[category] += 1
    return result


def _runtime(*, mutate_source: bool = False) -> tuple[Any, dict[str, Any]]:
    calls: dict[str, Any] = {"teacher": [], "mapped": [], "recipient": [], "mse": []}

    def ids(values: Any) -> torch.Tensor:
        return torch.tensor(list(values), dtype=torch.long)

    def teacher(variant: Any) -> Any:
        calls["teacher"].append(variant.name)
        return TRAIN.TeacherResult(
            torch.zeros((1, len(variant.gold_ids), 3), dtype=torch.float32),
            variant.source.detach().clone(),
        )

    def map_source(adapter: Any, source: torch.Tensor, alignment: Any) -> Any:
        calls["mapped"].append(alignment["variant"])
        if mutate_source:
            with torch.no_grad():
                source.add_(1)
        content = adapter.weight * source
        return TRAIN.MappedResult(content, content)

    def prefix_mse(_adapter: Any, predicted: torch.Tensor, target: torch.Tensor) -> Any:
        calls["mse"].append((tuple(predicted.shape), tuple(target.shape)))
        return torch.nn.functional.mse_loss(predicted, target)

    expected_inputs = {(20, 1), (20, 0)}

    def forward_cached(
        input_ids: torch.Tensor, cache: torch.Tensor, logits_to_keep: int, purpose: str,
    ) -> Any:
        assert cache is not None
        assert logits_to_keep == 2
        assert tuple(input_ids.tolist()) in expected_inputs
        assert tuple(input_ids.tolist()) not in {(10, 11, 20, 1), (12, 13, 20, 0)}
        calls["recipient"].append((purpose, tuple(input_ids.tolist())))
        score = cache.mean()
        one = torch.stack((-score, score, score * 0))
        return SimpleNamespace(logits=one.reshape(1, 1, 3).repeat(1, input_ids.numel(), 1))

    return TRAIN.PairRuntime(ids, teacher, map_source, prefix_mse, forward_cached), calls


def test_ranking_gradient_prefers_matching_source() -> None:
    own = torch.zeros((1, 2, 3), requires_grad=True)
    crossed = torch.zeros((1, 2, 3), requires_grad=True)
    labels = torch.tensor([1, 2])
    loss, own_nll, crossed_nll = TRAIN.token_normalized_ranking_loss(
        torch, own, crossed, labels
    )
    assert loss.item() == pytest.approx(1.0)
    assert own_nll.item() == pytest.approx(crossed_nll.item())
    loss.backward()
    assert own.grad is not None and crossed.grad is not None
    assert own.grad[0, 0, 1] < 0 and own.grad[0, 1, 2] < 0
    assert crossed.grad[0, 0, 1] > 0 and crossed.grad[0, 1, 2] > 0


@pytest.mark.parametrize("arm,coefficient", [("broad", 1.0), ("repetition", 1.0)])
def test_matched_arm_exact_schedule_calls_and_source_only_forwarding(
    arm: str, coefficient: float,
) -> None:
    pairs = _pairs()
    runtime, calls = _runtime()
    observed: list[dict[str, Any]] = []
    result = TRAIN.run_matched_arm(
        torch, runtime, TinyAdapter(), pairs, arm=arm, schedule=_schedule(pairs, arm), observer=lambda row: observed.append(dict(row))
    )
    assert result["updates"] == 116 and result["epochs"] == 4
    assert result["mapped_forward_count"] == 464
    assert result["teacher_forward_count"] == 232
    assert result["ranking_coefficient"] == coefficient
    assert len(calls["mapped"]) == 464 and len(calls["recipient"]) == 464
    assert len(calls["teacher"]) == 232 and len(calls["mse"]) == 232
    assert len(observed) == 116
    assert [row["case_id"] for row in observed] == _schedule(pairs, arm)
    assert all(row["mapped_forward_count"] == 4 and row["teacher_forward_count"] == 2
               and row["optimizer_updates"] == 1 for row in observed)
    assert result["quality_certified"] is False and result["promotion_allowed"] is False


def test_broad_and_repetition_have_identical_forward_call_counts() -> None:
    traces = []
    for arm in ("broad", "repetition"):
        runtime, calls = _runtime()
        pairs = _pairs()
        TRAIN.run_matched_arm(torch, runtime, TinyAdapter(), pairs, arm=arm, schedule=_schedule(pairs, arm))
        traces.append({key: list(value) for key, value in calls.items()})
    assert traces[0] == traces[1]


def test_source_mutation_is_rejected() -> None:
    runtime, _calls = _runtime(mutate_source=True)
    with pytest.raises(TRAIN.PairTrainingError, match="source capture mutated"):
        TRAIN.run_matched_arm(torch, runtime, TinyAdapter(), _pairs(), arm="broad", schedule=_schedule(_pairs(), "broad"))


def test_schedule_must_be_exactly_116_bound_case_ids() -> None:
    pairs = _pairs()
    runtime, _calls = _runtime()
    with pytest.raises(TRAIN.PairTrainingError, match="116 bound updates"):
        TRAIN.run_matched_arm(
            torch, runtime, TinyAdapter(), pairs, arm="broad",
            schedule=_schedule(pairs, "broad")[:-1],
        )


def test_pair_geometry_and_eos_fail_closed() -> None:
    pairs = _pairs()
    bad = pairs[0]
    changed = TRAIN.PairVariant(
        bad.counterfactual.name,
        bad.counterfactual.source,
        bad.counterfactual.alignment,
        bad.counterfactual.source_tokens,
        bad.counterfactual.prefix_ids,
        (21,),
        (0, 1),
        2,
    )
    pairs[0] = TRAIN.PairedCase(
        bad.case_id, bad.category, bad.question, bad.original, changed,
    )
    with pytest.raises(TRAIN.PairTrainingError, match="geometry|EOS"):
        TRAIN.validate_pairs(torch, pairs)


def test_teacher_must_be_frozen_and_adapter_fp32() -> None:
    runtime, _calls = _runtime()

    def connected_teacher(variant: Any) -> Any:
        return TRAIN.TeacherResult(
            torch.zeros((1, 2, 3), requires_grad=True), variant.source.clone(),
        )

    bad_runtime = TRAIN.PairRuntime(
        runtime.ids, connected_teacher, runtime.map_source, runtime.prefix_mse,
        runtime.forward_cached_training,
    )
    with pytest.raises(TRAIN.PairTrainingError, match="teacher"):
        TRAIN.run_matched_arm(torch, bad_runtime, TinyAdapter(), _pairs(), arm="broad", schedule=_schedule(_pairs(), "broad"))
    adapter = TinyAdapter().double()
    with pytest.raises(TRAIN.PairTrainingError, match="finite FP32"):
        TRAIN.run_matched_arm(torch, runtime, adapter, _pairs(), arm="broad", schedule=_schedule(_pairs(), "broad"))


def test_detached_mapped_graph_is_rejected() -> None:
    runtime, _calls = _runtime()

    def detached_map(adapter: Any, source: torch.Tensor, _alignment: Any) -> Any:
        content = (adapter.weight * source).detach()
        return TRAIN.MappedResult(content, content)

    bad_runtime = TRAIN.PairRuntime(
        runtime.ids, runtime.teacher, detached_map, runtime.prefix_mse,
        runtime.forward_cached_training,
    )
    with pytest.raises(TRAIN.PairTrainingError, match="graph"):
        TRAIN.run_matched_arm(torch, bad_runtime, TinyAdapter(), _pairs(), arm="broad", schedule=_schedule(_pairs(), "broad"))
