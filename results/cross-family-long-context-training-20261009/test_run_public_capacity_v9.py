from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import run_public_capacity_v9 as capacity
from test_long_context_runtime import ToyReceiver, _capture, _mapper, _questions


@pytest.fixture(autouse=True)
def execution_policy(monkeypatch: pytest.MonkeyPatch):
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    monkeypatch.setenv(capacity.ALLOCATOR_ENVIRONMENT, capacity.ALLOCATOR_VALUE)
    yield
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


def _run_args(tmp_path: Path) -> dict[str, Any]:
    return {
        "output": tmp_path / "capacity-v9",
        "public_manifest": tmp_path / "public-manifest.json",
        "source_model": tmp_path / "source",
        "target_model": tmp_path / "target",
        "canonical_qualification_done": tmp_path / "canonical" / "DONE.json",
        "canonical_qualification_done_sha256": "c" * 64,
        "vjp_qualification_done": tmp_path / "vjp" / "DONE.json",
        "vjp_qualification_done_sha256": "d" * 64,
    }


def _metrics() -> dict[str, Any]:
    return {
        "contexts": 4,
        "questions": 32,
        "supervised_tokens": 64,
        "ce": 2.0,
        "mse": 3.0,
        "hinge": 4.0,
        "loss": 2.55,
        "gradient_norm": 0.7,
    }


def test_source_closure_extends_exact_v8_with_only_relocation_successor() -> None:
    old = capacity.capacity_v8.source_index(
        capacity.predecessor.source_index(
            capacity.predecessor.predecessor.source_index()
        )
    )
    actual = capacity.source_index(old)
    assert set(actual) - set(old) == {
        "verify_vjp_qualification_v2.py",
        "run_public_capacity_v9.py",
    }
    assert all(actual[name] == value for name, value in old.items())
    for name, value in actual.items():
        assert capacity.training.sha(Path(value["path"])) == value["sha256"], name


@pytest.mark.parametrize(
    "attribute",
    [
        "RUNTIME_V7_SHA256",
        "VERIFY_VJP_QUALIFICATION_SHA256",
        "VJP_QUALIFICATION_RUNNER_SHA256",
    ],
)
def test_source_closure_rejects_unresolved_or_changed_dependencies(
    monkeypatch: pytest.MonkeyPatch, attribute: str
) -> None:
    old = capacity.capacity_v8.source_index(
        capacity.predecessor.source_index(
            capacity.predecessor.predecessor.source_index()
        )
    )
    monkeypatch.setattr(capacity, attribute, None)
    with pytest.raises(ValueError, match="source pin is unresolved"):
        capacity.source_index(old)


def test_capacity_matrix_and_cli_preserve_all_five_public_budgets() -> None:
    assert capacity.SCHEMA == "long-context-public-capacity/v9"
    assert capacity.CAPACITY_MATRIX == {
        "budgets": [8192, 16384, 32768, 49152, 65536],
        "contexts_per_budget": 4,
        "questions_per_context": 8,
        "questions_per_full_update": 32,
        "supervised_tokens_per_full_update": 64,
        "optimizer_steps_per_budget": 2,
        "full_objective_updates_per_budget": 1,
        "canonical_token_chunk_size": 1024,
    }
    assert set(inspect.signature(capacity.run).parameters) == set(
        _run_args(Path("/tmp"))
    )
    assert capacity.CAPACITY_ONLY["training_admissible"] is False
    assert capacity.CAPACITY_ONLY["detached_receiver_cache_vjp"] is True
    assert not any("quality" in key for key in capacity.CAPACITY_MATRIX)


def test_unresolved_external_vjp_done_pin_fails_before_any_evidence_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(capacity, "VJP_QUALIFICATION_DONE_SHA256", None)
    monkeypatch.setattr(capacity.training, "sha", lambda _path: capacity.smoke.MACHINE_SHA256)
    monkeypatch.setattr(capacity.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(capacity.smoke, "verify_leases", lambda _environment: {"held": True})
    monkeypatch.setattr(capacity.smoke, "validate_output", lambda path: path)
    monkeypatch.setattr(
        capacity.predecessor.predecessor,
        "source_index",
        lambda: pytest.fail("evidence read despite unresolved VJP DONE pin"),
    )
    with pytest.raises(ValueError, match="DONE pin is unresolved"):
        capacity.run(**_run_args(tmp_path))
    assert not (tmp_path / "capacity-v9").exists()


def test_vjp_qualification_replayed_before_capacity_source_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ExpectedStop(RuntimeError):
        pass

    args = _run_args(tmp_path)
    args["vjp_qualification_done_sha256"] = "d" * 64
    monkeypatch.setattr(capacity, "VJP_QUALIFICATION_DONE_SHA256", "d" * 64)
    monkeypatch.setattr(capacity.training, "sha", lambda _path: capacity.smoke.MACHINE_SHA256)
    monkeypatch.setattr(capacity.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(capacity.smoke, "verify_leases", lambda _environment: {"held": True})
    monkeypatch.setattr(capacity.smoke, "validate_output", lambda path: path)
    canonical_sources = {"old.py": {"path": "/root/old.py", "sha256": "a" * 64}}
    monkeypatch.setattr(
        capacity.predecessor.predecessor, "source_index", lambda: canonical_sources
    )
    monkeypatch.setattr(
        capacity.predecessor.predecessor,
        "verify_canonical_qualification",
        lambda *_args: {"canonical": True},
    )
    monkeypatch.setattr(
        capacity.vjp_verifier,
        "verify_vjp_qualification",
        lambda *_args: (_ for _ in ()).throw(ExpectedStop()),
    )
    monkeypatch.setattr(
        capacity,
        "source_index",
        lambda *_args: pytest.fail("capacity closure built before VJP proof"),
    )
    with pytest.raises(ExpectedStop):
        capacity.run(**args)
    assert not args["output"].exists()


def test_actual_full_update_retains_moments_and_validates_exact_vjp_receipt() -> None:
    mapper = _mapper()
    capacity.initialize_random_mapper(mapper)
    optimizer = torch.optim.AdamW([mapper.down, mapper.up], **capacity.smoke.OPTIMIZER)
    capacity.prime_optimizer(optimizer, mapper)
    resident = capacity.moment_storages(optimizer, mapper)
    captures = [
        _capture(tokens, 8101 + index) for index, tokens in enumerate((3, 4, 5, 6))
    ]
    groups: Any = [_questions(index) for index in range(4)]
    report = capacity.full_update_with_resident_moments(
        mapper,
        ToyReceiver(),
        captures,
        groups,
        optimizer,
        resident,
        [3, 4, 5, 6],
    )
    assert report["metrics"]["questions"] == 32
    assert report["optimizer_state_before"]["parameters"]["down"]["step"] == 1
    assert report["optimizer_state_after"]["parameters"]["down"]["step"] == 2
    assert report["detached_cache_vjp_validated"] is True
    assert report["detached_cache_vjp_counters"] == {
        "receiver_backward_calls": 32,
        "receiver_leaf_groups": 64,
        "receiver_leaf_tensors": 128,
        "cotangent_tensors_cpu": 128,
        "mapper_replay_chunks": 64,
        "mapper_vjp_calls": 64,
        "live_mapper_chunks": 0,
        "max_live_mapper_chunks": 1,
    }
    assert capacity.moment_storages(optimizer, mapper) == resident


def test_counter_mutation_rejected_even_when_objective_metrics_are_finite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapper = _mapper()
    capacity.initialize_random_mapper(mapper)
    optimizer = torch.optim.AdamW([mapper.down, mapper.up], **capacity.smoke.OPTIMIZER)
    capacity.prime_optimizer(optimizer, mapper)
    resident = capacity.moment_storages(optimizer, mapper)
    captures = [_capture(2, 8200 + index) for index in range(4)]
    groups: Any = [_questions(index) for index in range(4)]
    original = capacity.implementation.vjp_counters

    def changed() -> dict[str, int]:
        value = original()
        value["max_live_mapper_chunks"] = 2
        return value

    monkeypatch.setattr(capacity.implementation, "vjp_counters", changed)
    with pytest.raises(ValueError, match="VJP execution"):
        capacity.full_update_with_resident_moments(
            mapper,
            ToyReceiver(),
            captures,
            groups,
            optimizer,
            resident,
            [2, 2, 2, 2],
        )


def test_runtime_identity_excludes_only_live_counters() -> None:
    binding = {
        "source_device_map": {"": 0},
        "detached_cache_vjp_policy": capacity.implementation.vjp_policy(),
        "detached_cache_vjp_counters": {"receiver_backward_calls": 0},
    }
    expected = capacity.static_runtime_binding(binding)
    changed = dict(binding)
    changed["detached_cache_vjp_counters"] = {"receiver_backward_calls": 32}
    assert capacity.static_runtime_binding(changed) == expected
    changed["detached_cache_vjp_policy"] = {"schema": "changed"}
    assert capacity.static_runtime_binding(changed) != expected
    with pytest.raises(ValueError, match="lacks live counters"):
        capacity.static_runtime_binding({"source_device_map": {"": 0}})


def test_runtime_binding_routes_through_runtime7_and_checks_vjp_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = {
        "actual_target_device_map": capacity.PLACEMENT_POLICY["target_device_map"],
        "qwen_mlp": {"chunk_wrapper_installed": False},
        "bf16_reduced_precision_reduction": True,
        "placement_change_only": True,
        "detached_cache_vjp_policy": capacity.implementation.vjp_policy(),
        "detached_cache_vjp_counters": capacity.implementation.vjp_counters(),
    }
    runtime = SimpleNamespace(
        source=SimpleNamespace(
            parameters=lambda: [SimpleNamespace(device=torch.device("cuda:0"))]
        )
    )
    calls: list[Any] = []

    def verify(actual: Any, config: Any) -> dict[str, Any]:
        calls.append((actual, config))
        return binding

    monkeypatch.setattr(capacity.implementation, "verify_vjp_runtime", verify)
    monkeypatch.setattr(
        capacity.predecessor,
        "verify_loaded_runtime",
        lambda *_args: pytest.fail("capacity-v7 runtime verifier invoked"),
        raising=False,
    )
    config = {"target_runtime_config": "fixture"}
    assert capacity.verify_loaded_runtime(runtime, config) is binding
    assert calls == [(runtime, config)]
    binding["detached_cache_vjp_policy"] = {"schema": "changed"}
    with pytest.raises(ValueError, match="VJP receiver binding"):
        capacity.verify_loaded_runtime(runtime, config)


def test_execute_budgets_writes_all_five_terminal_receipts(tmp_path: Path) -> None:
    output = tmp_path / "capacity"
    output.mkdir()
    capacity.smoke.write_new(output / "RESERVED.json", {"status": "reserved"})
    seen: list[int] = []

    def run_one(budget: int) -> dict[str, Any]:
        seen.append(budget)
        return {"metrics": _metrics(), "receipt": str(budget)}

    completed = capacity.execute_budgets(output, run_one)
    assert seen == list(capacity.BUDGETS)
    assert [row["budget"] for row in completed] == list(capacity.BUDGETS)
    assert all((output / f"budget-{budget:05d}" / "DONE.json").is_file() for budget in seen)


def test_execute_budgets_stops_and_preserves_failure_without_later_attempts(
    tmp_path: Path,
) -> None:
    output = tmp_path / "capacity"
    output.mkdir()
    capacity.smoke.write_new(output / "RESERVED.json", {"status": "reserved"})
    seen: list[int] = []

    def run_one(budget: int) -> dict[str, Any]:
        seen.append(budget)
        if budget == capacity.BUDGETS[1]:
            raise RuntimeError("fixed failure")
        return {"metrics": _metrics()}

    with pytest.raises(RuntimeError, match="fixed failure"):
        capacity.execute_budgets(output, run_one)
    assert seen == list(capacity.BUDGETS[:2])
    assert (output / f"budget-{capacity.BUDGETS[0]:05d}" / "DONE.json").is_file()
    assert (output / f"budget-{capacity.BUDGETS[1]:05d}" / "FAILED.json").is_file()
    assert not (output / f"budget-{capacity.BUDGETS[2]:05d}").exists()
