from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


HERE = Path(__file__).resolve().parent


def load():
    spec = importlib.util.spec_from_file_location("endpoint_diagnostic", HERE / "endpoint_diagnostic.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


diagnostic = load()


def inventory():
    pairs = []
    for index in range(29):
        variants = []
        for name, length in (("original", 2), ("counterfactual", 3)):
            variants.append(SimpleNamespace(
                name=name, source=torch.zeros(1), alignment=None,
                suffix_ids=(7,), gold_ids=tuple(range(1, length + 1)),
            ))
        pairs.append(SimpleNamespace(
            case_id=f"case-{index:02d}", category=("comparison", "lookup", "prose", "relation")[index % 4],
            original=variants[0], counterfactual=variants[1],
        ))
    return pairs


class Bridge:
    def __init__(self):
        self.teacher_calls = 0
        self.mapped_calls = 0

    def teacher(self, matching):
        self.teacher_calls += 1
        length = len(matching.gold_ids)
        return SimpleNamespace(logits=torch.zeros(1, length, 5), target_content=torch.zeros(1))

    def map_source(self, adapter, source, alignment):
        del source, alignment
        self.mapped_calls += 1
        return SimpleNamespace(cache=adapter)

    @staticmethod
    def ids(values):
        return torch.tensor([values], dtype=torch.long)

    @staticmethod
    def forward_cached_training(input_ids, cache, keep, purpose):
        del input_ids, purpose
        logits = torch.zeros(1, keep, 5)
        logits[..., 1] = float(cache.value)
        return SimpleNamespace(logits=logits)


def base():
    def loss(torch_module, own, crossed, labels):
        own_nll = torch_module.nn.functional.cross_entropy(own.reshape(-1, 5), labels.flatten())
        crossed_nll = torch_module.nn.functional.cross_entropy(crossed.reshape(-1, 5), labels.flatten())
        return torch_module.relu(own_nll - crossed_nll + 1), own_nll, crossed_nll

    return SimpleNamespace(
        validate_pairs=lambda *_: None,
        _logits=lambda output: output.logits,
        _source_snapshot=lambda runtime, source: (id(source), source.clone().numpy().tobytes()),
        token_normalized_ranking_loss=loss,
    )


def run(frozen_rows=None):
    pairs = inventory()
    bridge = Bridge()
    released = []
    adapters = {"rank1": SimpleNamespace(value=0.2), "rank4": SimpleNamespace(value=0.5)}
    # Build the exact replay reference with the same numerical path.
    rank1 = diagnostic._measure_endpoint(torch, base(), bridge, adapters["rank1"], pairs, "rank1")
    bridge.teacher_calls = bridge.mapped_calls = 0
    result = diagnostic.run_endpoint_diagnostic(
        torch, base(), bridge, pairs, load_adapter=lambda role: adapters[role],
        rank1_margin_rows=rank1 if frozen_rows is None else frozen_rows,
        parameter_manifest=lambda adapter: {"value": adapter.value}, sync=lambda: None,
        release_adapter=lambda adapter: released.append(adapter),
        frozen_manifest=lambda: {"recipient": "frozen"},
        cleanup=lambda: {"allocated": 0},
        cleanup_ok=lambda record: record == {"allocated": 0},
    )
    return result, bridge, released


def test_exact_symmetric_endpoint_inventory_and_schema() -> None:
    result, bridge, released = run()
    assert len(result["rows"]) == 116
    assert bridge.teacher_calls == 116
    assert bridge.mapped_calls == 232
    assert result["total_diagnostic_forwards"] == 348
    assert result["total_study_forwards_including_rank4_training"] == 1160
    assert [row["checkpoint_role"] for row in result["rows"][:58]] == ["rank1"] * 58
    assert [row["checkpoint_role"] for row in result["rows"][58:]] == ["rank4"] * 58
    assert {row["answer_tokens_including_eos"] for row in result["rows"]} == {2, 3}
    assert len(released) == 2
    expected = {
        "checkpoint_role", "case_id", "category", "variant",
        "answer_tokens_including_eos", "own_nll", "crossed_nll", "margin", "teacher_kl",
    }
    assert all(set(row) == expected for row in result["rows"])


def test_rank1_replay_is_fail_closed() -> None:
    pairs = inventory()
    bridge = Bridge()
    rows = diagnostic._measure_endpoint(
        torch, base(), bridge, SimpleNamespace(value=0.2), pairs, "rank1"
    )
    rows[0] = {**rows[0], "margin": rows[0]["margin"] + 2e-5}
    with pytest.raises(diagnostic.EndpointDiagnosticError, match="replay"):
        run(rows)


@pytest.mark.parametrize("mutation", ("nan", "duplicate"))
def test_rank1_replay_rejects_nonfinite_or_duplicate_inventory(mutation) -> None:
    pairs = inventory()
    rows = diagnostic._measure_endpoint(
        torch, base(), Bridge(), SimpleNamespace(value=0.2), pairs, "rank1"
    )
    if mutation == "nan":
        rows[0] = {**rows[0], "own_nll": float("nan")}
    else:
        rows.append(dict(rows[0]))
    with pytest.raises(diagnostic.EndpointDiagnosticError, match="replay"):
        run(rows)


def test_adapter_mutation_is_rejected() -> None:
    pairs = inventory()
    bridge = Bridge()
    calls = 0

    def manifest(adapter):
        nonlocal calls
        calls += 1
        return {"value": adapter.value, "call": calls if calls == 2 else 0}

    rank1_adapter = SimpleNamespace(value=0.2)
    rows = diagnostic._measure_endpoint(torch, base(), bridge, rank1_adapter, pairs, "rank1")
    with pytest.raises(diagnostic.EndpointDiagnosticError, match="mutated"):
        diagnostic.run_endpoint_diagnostic(
            torch, base(), Bridge(), pairs,
            load_adapter=lambda role: rank1_adapter,
            rank1_margin_rows=rows, parameter_manifest=manifest,
            sync=lambda: None, release_adapter=lambda _: None,
            frozen_manifest=lambda: {"recipient": "frozen"},
            cleanup=lambda: {"allocated": 0}, cleanup_ok=lambda _: True,
        )


def test_teacher_kl_is_normalized_by_answer_tokens_including_eos() -> None:
    result, _, _ = run()
    rows = result["rows"][:2]
    assert rows[0]["answer_tokens_including_eos"] == 2
    assert rows[1]["answer_tokens_including_eos"] == 3
    assert rows[0]["teacher_kl"] == pytest.approx(rows[1]["teacher_kl"], abs=1e-7)


def test_teacher_logits_cannot_broadcast_over_gold_tokens() -> None:
    pairs = inventory()

    class BadTeacher(Bridge):
        def teacher(self, matching):
            del matching
            return SimpleNamespace(logits=torch.zeros(1, 1, 5), target_content=torch.zeros(1))

    with pytest.raises(diagnostic.EndpointDiagnosticError, match="shape"):
        diagnostic._measure_endpoint(
            torch, base(), BadTeacher(), SimpleNamespace(value=0.2), pairs, "rank1"
        )


def test_replay_failure_still_releases_adapter_and_cleans_up() -> None:
    pairs = inventory()
    bridge = Bridge()
    adapter = SimpleNamespace(value=0.2)
    rows = diagnostic._measure_endpoint(torch, base(), bridge, adapter, pairs, "rank1")
    rows[0] = {**rows[0], "own_nll": rows[0]["own_nll"] + 1.0}
    released = []
    cleaned = []
    with pytest.raises(diagnostic.EndpointDiagnosticError, match="replay"):
        diagnostic.run_endpoint_diagnostic(
            torch, base(), Bridge(), pairs, load_adapter=lambda _: adapter,
            rank1_margin_rows=rows, parameter_manifest=lambda _: {"state": "same"},
            frozen_manifest=lambda: {"recipient": "frozen"}, sync=lambda: None,
            release_adapter=lambda value: released.append(value),
            cleanup=lambda: cleaned.append(True) or {"allocated": 0},
            cleanup_ok=lambda _: True,
        )
    assert released == [adapter]
    assert cleaned == [True]


def test_primary_release_and_nonzero_cleanup_failures_are_combined() -> None:
    pairs = inventory()
    adapter = SimpleNamespace(value=0.2)
    rows = diagnostic._measure_endpoint(torch, base(), Bridge(), adapter, pairs, "rank1")
    rows[0] = {**rows[0], "margin": rows[0]["margin"] + 1.0}
    with pytest.raises(diagnostic.EndpointDiagnosticError) as caught:
        diagnostic.run_endpoint_diagnostic(
            torch, base(), Bridge(), pairs, load_adapter=lambda _: adapter,
            rank1_margin_rows=rows, parameter_manifest=lambda _: {"state": "same"},
            frozen_manifest=lambda: {"recipient": "frozen"}, sync=lambda: None,
            release_adapter=lambda _: (_ for _ in ()).throw(RuntimeError("release")),
            cleanup=lambda: {"allocated": 1}, cleanup_ok=lambda _: False,
        )
    message = str(caught.value)
    assert "replay" in message and "release" in message and "strict zero" in message
