"""CPU-only tests for the explicit synthetic training budget schedule."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest


def _stub_module(name: str, **attributes):
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _load_experiment(monkeypatch: pytest.MonkeyPatch):
    inert = lambda *args, **kwargs: None
    no_grad = lambda: (lambda function: function)
    monkeypatch.setitem(sys.modules, "torch", _stub_module("torch", no_grad=no_grad))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        _stub_module(
            "transformers",
            AutoModelForCausalLM=object,
            AutoModelForImageTextToText=object,
            AutoTokenizer=object,
            MistralCommonBackend=object,
        ),
    )
    monkeypatch.setitem(sys.modules, "chat_protocol", _stub_module("chat_protocol", ChatProtocol=object))
    monkeypatch.setitem(sys.modules, "data", _stub_module("data", generate_case=inert))
    monkeypatch.setitem(
        sys.modules,
        "modeling",
        _stub_module(
            "modeling",
            CacheMapper=object,
            FrozenLM=object,
            raw_join=inert,
            raw_slice=inert,
            raw_to=inert,
            supervised_objective=inert,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "tokenization",
        _stub_module("tokenization", encode_with_offsets=inert, boundary_alignment=inert),
    )
    monkeypatch.setitem(
        sys.modules,
        "natural_data",
        _stub_module(
            "natural_data",
            parse_natural_answer=inert,
            select_natural_wrong_source_case=inert,
        ),
    )
    path = Path(__file__).with_name("experiment.py")
    spec = importlib.util.spec_from_file_location("qwen_ministral_experiment_schedule", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_custom_training_cycle_drives_case_budgets_not_evaluation_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_experiment(monkeypatch)
    experiment = module.Experiment.__new__(module.Experiment)
    experiment.args = SimpleNamespace(
        training_budgets=[16_384, 32_768],
        training_index_policy="sequential",
        budgets=[2_048, 4_096],
        calibration_cases=60,
    )
    requests = []

    def case(split, index, budget):
        requests.append((split, index, budget))
        return {"budget": budget}

    experiment.case = case
    scheduled = [experiment.synthetic_training_case(step) for step in range(5)]

    assert [budget for _, budget in scheduled] == [16_384, 32_768, 16_384, 32_768, 16_384]
    assert requests == [
        ("train", 60, 16_384),
        ("train", 61, 32_768),
        ("train", 62, 16_384),
        ("train", 63, 32_768),
        ("train", 64, 16_384),
    ]
    assert experiment.args.budgets == [2_048, 4_096]


def test_per_budget_policy_balances_strata_and_tasks_with_duplicate_cycle_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_experiment(monkeypatch)
    experiment = module.Experiment.__new__(module.Experiment)
    experiment.args = SimpleNamespace(
        training_budgets=[16_384, 32_768, 16_384],
        training_index_policy="per-budget",
        budgets=[2_048],
        calibration_cases=60,
    )
    requests = []

    def case(split, index, budget):
        requests.append((split, index, budget))
        return {"budget": budget, "index": index}

    experiment.case = case
    for step in range(36):
        experiment.synthetic_training_case(step)

    assert len({(budget, index) for _, index, budget in requests}) == len(requests)
    by_budget = {
        budget: [index for _, index, value in requests if value == budget]
        for budget in {16_384, 32_768}
    }
    assert by_budget[16_384] == list(range(60, 84))
    assert by_budget[32_768] == list(range(60, 72))
    for indexes in by_budget.values():
        strata = [index % 4 for index in indexes]
        tasks = [index % 3 for index in indexes]
        assert len(set(strata)) == 4
        assert max(strata.count(value) for value in range(4)) - min(
            strata.count(value) for value in range(4)
        ) <= 1
        assert len(set(tasks)) == 3
        assert max(tasks.count(value) for value in range(3)) - min(
            tasks.count(value) for value in range(3)
        ) <= 1


def test_mixed_training_advances_schedule_only_on_synthetic_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_experiment(monkeypatch)
    experiment = module.Experiment.__new__(module.Experiment)
    experiment.args = SimpleNamespace(
        training_budgets=[16_384, 32_768],
        training_index_policy="per-budget",
        budgets=[2_048],
        calibration_cases=60,
        natural_bundle="frozen-natural",
    )
    synthetic_requests = []
    natural = [
        {"id": f"natural-{index}", "budget": 16_384 if index % 2 == 0 else 32_768}
        for index in range(64)
    ]

    def case(split, index, budget):
        synthetic_requests.append((split, index, budget))
        return {"id": f"synthetic-{budget}-{index}", "budget": budget, "index": index}

    experiment.case = case
    experiment.natural_cases = lambda split: natural
    selected = [experiment.training_case_for_step(step) for step in range(48)]

    synthetic_selected = [case for step, (case, _) in enumerate(selected) if step % 2 == 0]
    natural_selected = [case for step, (case, _) in enumerate(selected) if step % 2 == 1]
    assert {case["budget"] for case in synthetic_selected} == {16_384, 32_768}
    assert len(synthetic_requests) == 24
    assert [case["id"] for case in natural_selected] == [
        natural[(30 + occurrence) % len(natural)]["id"] for occurrence in range(24)
    ]
    by_budget = {
        budget: [index for _, index, value in synthetic_requests if value == budget]
        for budget in (16_384, 32_768)
    }
    assert by_budget[16_384] == list(range(60, 72))
    assert by_budget[32_768] == list(range(60, 72))
    for indexes in by_budget.values():
        assert {index % 4 for index in indexes} == {0, 1, 2, 3}
        assert {index % 3 for index in indexes} == {0, 1, 2}


def test_no_natural_training_selection_preserves_global_step_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_experiment(monkeypatch)
    experiment = module.Experiment.__new__(module.Experiment)
    experiment.args = SimpleNamespace(
        training_budgets=[16_384, 32_768],
        training_index_policy="sequential",
        budgets=[2_048],
        calibration_cases=60,
        natural_bundle=None,
    )
    requests = []

    def case(split, index, budget):
        requests.append((split, index, budget))
        return {"budget": budget, "index": index}

    experiment.case = case
    selected = [experiment.training_case_for_step(step) for step in range(6)]

    assert [budget for _, budget in selected] == [16_384, 32_768] * 3
    assert requests == [
        ("train", 60, 16_384),
        ("train", 61, 32_768),
        ("train", 62, 16_384),
        ("train", 63, 32_768),
        ("train", 64, 16_384),
        ("train", 65, 32_768),
    ]


def test_default_cycle_is_preserved_and_invalid_cli_values_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_experiment(monkeypatch)
    args = module.parse_args(
        ["train", "--root", "/tmp/root", "--output", "/tmp/out"]
    )
    assert args.training_budgets == [2048, 4096, 2048, 8192, 2048, 16384, 4096, 32768]
    assert args.training_index_policy == "sequential"
    evaluation = module.parse_args(
        ["evaluate", "--root", "/tmp/root", "--output", "/tmp/out"]
    )
    assert evaluation.training_budgets is None
    assert evaluation.training_index_policy is None

    with pytest.raises(SystemExit):
        module.parse_args(
            [
                "train",
                "--root", "/tmp/root",
                "--output", "/tmp/out",
                "--training-budgets", "16384", "0",
            ]
        )
    with pytest.raises(SystemExit):
        module.parse_args(
            [
                "evaluate",
                "--root", "/tmp/root",
                "--output", "/tmp/out",
                "--training-budgets", "16384", "32768",
            ]
        )
    with pytest.raises(SystemExit):
        module.parse_args(
            [
                "evaluate",
                "--root", "/tmp/root",
                "--output", "/tmp/out",
                "--training-index-policy", "per-budget",
            ]
        )
